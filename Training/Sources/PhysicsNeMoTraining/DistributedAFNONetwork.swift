import Foundation
import MLX

/// Constructor configuration for upstream PhysicsNeMo `DistributedAFNO` / `DistributedAFNONet`.
public struct DistributedAFNOConfiguration: Codable, Equatable {
    public let inpShape: [Int]
    public let patchSize: [Int]
    public let inChannels: Int
    public let outChannels: Int
    public let embedDim: Int
    public let depth: Int
    public let mlpRatio: Double
    public let numBlocks: Int
    public let sparsityThreshold: Double
    public let hardThresholdingFraction: Double

    public init(
        inpShape: [Int],
        patchSize: [Int] = [16, 16],
        inChannels: Int,
        outChannels: Int? = nil,
        embedDim: Int = 256,
        depth: Int = 4,
        mlpRatio: Double = 4.0,
        numBlocks: Int = 4,
        sparsityThreshold: Double = 0.01,
        hardThresholdingFraction: Double = 1.0
    ) {
        self.inpShape = inpShape
        self.patchSize = patchSize
        self.inChannels = inChannels
        self.outChannels = outChannels ?? inChannels
        self.embedDim = embedDim
        self.depth = depth
        self.mlpRatio = mlpRatio
        self.numBlocks = numBlocks
        self.sparsityThreshold = sparsityThreshold
        self.hardThresholdingFraction = hardThresholdingFraction
    }
}

/// Native Apple Silicon MLX Swift implementation of `DistributedAFNO` (channel-first layout,
/// spatial LayerNorm over `(h, w)`, block-diagonal spectral filter with ReLU + softshrink,
/// and 1x1 conv MLP/head; supports both single-rank and sharded multi-rank parameter layouts).
public struct DistributedAFNONetwork {
    public let configuration: DistributedAFNOConfiguration
    public let state: [String: MLXArray]

    public init(configuration c: DistributedAFNOConfiguration, state: [String: MLXArray]) throws {
        guard c.inpShape.count == 2, c.patchSize.count == 2,
              c.inpShape[0].isMultiple(of: c.patchSize[0]),
              c.inpShape[1].isMultiple(of: c.patchSize[1]),
              c.embedDim.isMultiple(of: c.numBlocks) else {
            throw TrainingError("Invalid DistributedAFNO configuration")
        }
        for (k, v) in state {
            guard v.dtype == .float32, isFinite(v).all().item(Bool.self) else {
                throw TrainingError("Invalid DistributedAFNO tensor: " + k)
            }
        }
        self.configuration = c
        self.state = state
    }

    public init(contentsOf url: URL) throws {
        let (arrays, meta) = try loadArraysAndMetadata(url: url)
        guard meta["schema"] == "PhysicsNeMo.DistributedAFNO.1", let cfg = meta["configuration"] else {
            throw TrainingError("Expected a DistributedAFNO safetensors checkpoint")
        }
        let decoded = try JSONDecoder().decode(DistributedAFNOConfiguration.self, from: Data(cfg.utf8))
        try self.init(configuration: decoded, state: arrays)
    }

    public func save(to file: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: state, metadata: ["schema": "PhysicsNeMo.DistributedAFNO.1", "configuration": cfg])
            .write(to: file, options: .atomic)
    }

    public func callAsFunction(_ x: MLXArray, replacing overrides: [String: MLXArray] = [:]) throws -> MLXArray {
        let c = configuration
        guard x.ndim == 4, x.dim(1) == c.inChannels, x.dim(2) == c.inpShape[0], x.dim(3) == c.inpShape[1] else {
            throw TrainingError("Invalid DistributedAFNO input shape")
        }
        let p = overrides.isEmpty ? state : state.merging(overrides) { _, r in r }
        let pfx = p["_impl.pos_embed"] != nil ? "_impl." : ""
        let b = x.dim(0)
        let ph = c.patchSize[0], pw = c.patchSize[1]
        let h = c.inpShape[0] / ph, w = c.inpShape[1] / pw

        // DistributedPatchEmbed: Conv2d(inChannels, embedDim, kernel=(ph,pw), stride=(ph,pw))
        let xNHWC = x.transposed(0, 2, 3, 1)
        let projW = p[pfx + "patch_embed.proj.weight"]!.transposed(0, 2, 3, 1)
        var feat = MLX.conv2d(xNHWC, projW, stride: [ph, pw], padding: [0, 0]).transposed(0, 3, 1, 2)
        if let projB = p[pfx + "patch_embed.proj.bias"] {
            feat = feat + projB.reshaped([1, c.embedDim, 1, 1])
        }
        feat = (feat.reshaped([b, c.embedDim, h * w]) + p[pfx + "pos_embed"]!).reshaped([b, c.embedDim, h, w])

        func spatialLayerNorm(_ v: MLXArray, key: String) -> MLXArray {
            // PyTorch LayerNorm((h, w), eps=1e-6) normalizes over last two dims (-2, -1)
            let flat = v.reshaped([b, c.embedDim, h * w])
            let mean = flat.mean(axis: 2, keepDims: true)
            let diff = flat - mean
            let variance = (diff * diff).mean(axis: 2, keepDims: true)
            let normed = (diff * rsqrt(variance + Float(1e-6))).reshaped([b, c.embedDim, h, w])
            let nw = p[key + ".weight"]!.reshaped([1, 1, h, w])
            let nb = p[key + ".bias"]!.reshaped([1, 1, h, w])
            return normed * nw + nb
        }

        func conv1x1(_ v: MLXArray, weight: MLXArray, bias: MLXArray?) -> MLXArray {
            let cIn = v.dim(1), cOut = weight.dim(0)
            let flat = v.reshaped([b, cIn, h * w]).transposed(0, 2, 1) // (B, HW, C_in)
            var out = flat.matmul(weight.reshaped([cOut, cIn]).transposed())
            if let bias {
                out = out + bias
            }
            return out.transposed(0, 2, 1).reshaped([b, cOut, h, w])
        }

        func spectralFilter(_ v: MLXArray, prefix fp: String) -> MLXArray {
            let blockSize = c.embedDim / c.numBlocks
            let totalModes = h / 2 + 1
            let kept = Int(Double(totalModes) * c.hardThresholdingFraction)
            let wHalf = w / 2 + 1
            let lo = totalModes - kept
            let hi = min(h, totalModes + kept)
            let right = min(wHalf, kept)

            let z = MLXFFT.rfftn(v, s: [h, w], axes: [2, 3], norm: .ortho)
                .reshaped([b, c.numBlocks, blockSize, h, wHalf])
            let sub = z[0..<b, 0..<c.numBlocks, 0..<blockSize, lo..<hi, 0..<right]
            let r0 = sub.realPart(), i0 = sub.imaginaryPart()

            func complMulAdd(_ ar: MLXArray, _ ai: MLXArray, wKey: String, bKey: String) -> (MLXArray, MLXArray) {
                let wt = p[fp + wKey]! // (K, I, O, 2)
                let bi = p[fp + bKey]! // (K, O, 1, 1, 2)
                let wr = wt[0..., 0..., 0..., 0], wi = wt[0..., 0..., 0..., 1]
                let br = bi[0..., 0..., 0..., 0..., 0], biI = bi[0..., 0..., 0..., 0..., 1]
                let or_ = einsum("bkixy,kio->bkoxy", ar, wr) - einsum("bkixy,kio->bkoxy", ai, wi) + br
                let oi_ = einsum("bkixy,kio->bkoxy", ai, wr) + einsum("bkixy,kio->bkoxy", ar, wi) + biI
                return (or_, oi_)
            }

            let (r1, i1) = complMulAdd(r0, i0, wKey: "w1", bKey: "b1")
            let (r2, i2) = complMulAdd(maximum(r1, MLXArray(Float(0))), maximum(i1, MLXArray(Float(0))), wKey: "w2", bKey: "b2")

            func softshrink(_ a: MLXArray) -> MLXArray {
                let lam = Float(c.sparsityThreshold)
                return sign(a) * maximum(abs(a) - lam, MLXArray(Float(0)))
            }

            let sr = softshrink(r2), si = softshrink(i2)
            let mixed = (sr.asType(.complex64) + si.asImaginary()).reshaped([b, c.embedDim, hi - lo, right])
            let filled = padded(
                mixed,
                widths: [IntOrPair(0), IntOrPair(0), IntOrPair((lo, h - hi)), IntOrPair((0, wHalf - right))]
            )
            return v + MLXFFT.irfftn(filled, s: [h, w], axes: [2, 3], norm: .ortho)
        }

        for i in 0..<c.depth {
            let blk = pfx + "blocks.\(i)."
            let res1 = feat
            let filtered = spectralFilter(spatialLayerNorm(feat, key: blk + "norm1"), prefix: blk + "filter.")
            let afterFilter = filtered + res1 // double_skip = True default in DistributedAFNONet
            let n2 = spatialLayerNorm(afterFilter, key: blk + "norm2")
            let h1 = conv1x1(n2, weight: p[blk + "mlp.w1"]!, bias: p[blk + "mlp.b1"]!)
            let act = Float(0.5) * h1 * (Float(1.0) + erf(h1 * Float(1.0 / sqrt(2.0))))
            let h2 = conv1x1(act, weight: p[blk + "mlp.w2"]!, bias: p[blk + "mlp.b2"]!)
            feat = h2 + afterFilter
        }

        // Output head: Conv2d(embedDim, outChannels*ph*pw, kernel=1, bias=False) + unpatchify
        let headOut = conv1x1(feat, weight: p[pfx + "head.weight"]!, bias: p[pfx + "head.bias"])
        return headOut.reshaped([b, ph, pw, c.outChannels, h, w])
            .transposed(0, 3, 4, 1, 5, 2)
            .reshaped([b, c.outChannels, h * ph, w * pw])
    }
}
