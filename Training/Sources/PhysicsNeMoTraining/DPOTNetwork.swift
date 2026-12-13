import Foundation
import MLX

/// Constructor configuration for upstream PhysicsNeMo 2D `DPOTNet` and 3D `DPOTNet3D`.
public struct DPOTConfiguration: Codable, Equatable {
    public let inputShape: [Int]
    public let patchSize: [Int]
    public let inputChannels: Int
    public let outputChannels: Int
    public let inputTimesteps: Int
    public let outputTimesteps: Int
    public let numBlocks: Int
    public let embedDim: Int
    public let outLayerDim: Int
    public let depth: Int
    public let modes: Int
    public let temporalModes: Int?
    public let mlpRatio: Double
    public let normalize: Bool
    public let activation: String
    public let timeAgg: String
    public let normGroups: Int

    public init(
        inputShape: [Int],
        patchSize: [Int],
        inputChannels: Int = 1,
        outputChannels: Int = 4,
        inputTimesteps: Int = 1,
        outputTimesteps: Int = 1,
        numBlocks: Int = 4,
        embedDim: Int = 768,
        outLayerDim: Int = 32,
        depth: Int = 12,
        modes: Int = 32,
        temporalModes: Int? = nil,
        mlpRatio: Double = 1.0,
        normalize: Bool = false,
        activation: String = "gelu",
        timeAgg: String = "exp_mlp",
        normGroups: Int = 8
    ) {
        self.inputShape = inputShape
        self.patchSize = patchSize
        self.inputChannels = inputChannels
        self.outputChannels = outputChannels
        self.inputTimesteps = inputTimesteps
        self.outputTimesteps = outputTimesteps
        self.numBlocks = numBlocks
        self.embedDim = embedDim
        self.outLayerDim = outLayerDim
        self.depth = depth
        self.modes = modes
        self.temporalModes = temporalModes
        self.mlpRatio = mlpRatio
        self.normalize = normalize
        self.activation = activation
        self.timeAgg = timeAgg
        self.normGroups = normGroups
    }

    enum CodingKeys: String, CodingKey {
        case inputShape = "inp_shape"
        case patchSize = "patch_size"
        case inputChannels = "in_channels"
        case outputChannels = "out_channels"
        case inputTimesteps = "in_timesteps"
        case outputTimesteps = "out_timesteps"
        case numBlocks = "num_blocks"
        case embedDim = "embed_dim"
        case outLayerDim = "out_layer_dim"
        case depth
        case modes
        case temporalModes = "temporal_modes"
        case mlpRatio = "mlp_ratio"
        case normalize
        case activation
        case timeAgg = "time_agg"
        case normGroups = "norm_groups"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if let arr = try? c.decode([Int].self, forKey: .inputShape) {
            inputShape = arr
        } else {
            let s = try c.decode(Int.self, forKey: .inputShape)
            inputShape = [s, s]
        }
        let ndim = inputShape.count
        if let arr = try? c.decode([Int].self, forKey: .patchSize) {
            patchSize = arr
        } else {
            let p = try c.decode(Int.self, forKey: .patchSize)
            patchSize = Array(repeating: p, count: ndim)
        }
        inputChannels = try c.decodeIfPresent(Int.self, forKey: .inputChannels) ?? 1
        outputChannels = try c.decodeIfPresent(Int.self, forKey: .outputChannels) ?? 4
        inputTimesteps = try c.decodeIfPresent(Int.self, forKey: .inputTimesteps) ?? 1
        outputTimesteps = try c.decodeIfPresent(Int.self, forKey: .outputTimesteps) ?? 1
        numBlocks = try c.decodeIfPresent(Int.self, forKey: .numBlocks) ?? 4
        embedDim = try c.decodeIfPresent(Int.self, forKey: .embedDim) ?? 768
        outLayerDim = try c.decodeIfPresent(Int.self, forKey: .outLayerDim) ?? 32
        depth = try c.decodeIfPresent(Int.self, forKey: .depth) ?? 12
        modes = try c.decodeIfPresent(Int.self, forKey: .modes) ?? 32
        temporalModes = try c.decodeIfPresent(Int.self, forKey: .temporalModes)
        mlpRatio = try c.decodeIfPresent(Double.self, forKey: .mlpRatio) ?? 1.0
        normalize = try c.decodeIfPresent(Bool.self, forKey: .normalize) ?? false
        activation = try c.decodeIfPresent(String.self, forKey: .activation) ?? "gelu"
        timeAgg = try c.decodeIfPresent(String.self, forKey: .timeAgg) ?? "exp_mlp"
        normGroups = try c.decodeIfPresent(Int.self, forKey: .normGroups) ?? 8
    }

    public var is3D: Bool { inputShape.count == 3 }

    func validate() throws {
        guard (inputShape.count == 2 || inputShape.count == 3),
              patchSize.count == inputShape.count,
              min(inputChannels, outputChannels, inputTimesteps, outputTimesteps, numBlocks, embedDim, outLayerDim, modes, normGroups) > 0,
              depth >= 0,
              embedDim.isMultiple(of: numBlocks),
              embedDim.isMultiple(of: normGroups),
              ["mlp", "exp_mlp"].contains(timeAgg),
              zip(inputShape, patchSize).allSatisfy({ n, p in p > 0 && n > 0 && n.isMultiple(of: p) }) else {
            throw TrainingError("Invalid DPOT constructor arguments")
        }
    }

    var layout: [String: [Int]] {
        let grid = zip(inputShape, patchSize).map { $0 / $1 }
        let coordDim = is3D ? 4 : 3
        let patchMid = outputChannels * (patchSize.max() ?? 1) + coordDim
        let blockSize = embedDim / numBlocks
        let hidden = Int(Double(embedDim) * mlpRatio)
        let ones = Array(repeating: 1, count: inputShape.count)

        var shapes: [String: [Int]] = [
            "patch_embed.proj.0.weight": [patchMid, inputChannels + coordDim] + patchSize,
            "patch_embed.proj.0.bias": [patchMid],
            "patch_embed.proj.2.weight": [embedDim, patchMid] + ones,
            "patch_embed.proj.2.bias": [embedDim],
            "pos_embed": [1, embedDim] + grid,
            "time_agg_layer.w": [inputTimesteps, embedDim, embedDim],
            "reconstruct.0.weight": [embedDim, outLayerDim] + patchSize,
            "reconstruct.0.bias": [outLayerDim],
            "reconstruct.2.weight": [outLayerDim, outLayerDim] + ones,
            "reconstruct.2.bias": [outLayerDim],
            "reconstruct.4.weight": [outputChannels * outputTimesteps, outLayerDim] + ones,
            "reconstruct.4.bias": [outputChannels * outputTimesteps],
        ]
        if timeAgg == "exp_mlp" {
            shapes["time_agg_layer.gamma"] = [1, embedDim]
        }
        if normalize {
            shapes["scale_mu.weight"] = [embedDim, 2 * inputChannels]
            shapes["scale_mu.bias"] = [embedDim]
            shapes["scale_sigma.weight"] = [embedDim, 2 * inputChannels]
            shapes["scale_sigma.bias"] = [embedDim]
        }
        for i in 0..<depth {
            let b = "blocks.\(i)."
            shapes[b + "norm1.weight"] = [embedDim]
            shapes[b + "norm1.bias"] = [embedDim]
            shapes[b + "norm2.weight"] = [embedDim]
            shapes[b + "norm2.bias"] = [embedDim]
            shapes[b + "filter.w1"] = [2, numBlocks, blockSize, blockSize]
            shapes[b + "filter.b1"] = [2, numBlocks, blockSize]
            shapes[b + "filter.w2"] = [2, numBlocks, blockSize, blockSize]
            shapes[b + "filter.b2"] = [2, numBlocks, blockSize]
            shapes[b + "mlp.fc1.weight"] = [hidden, embedDim] + ones
            shapes[b + "mlp.fc1.bias"] = [hidden]
            shapes[b + "mlp.fc2.weight"] = [embedDim, hidden] + ones
            shapes[b + "mlp.fc2.bias"] = [embedDim]
        }
        return shapes
    }
}

/// Native Apple Silicon MLX Swift implementation of `DPOTNet` (2D) and `DPOTNet3D` (3D).
public struct DPOTNetwork {
    public let configuration: DPOTConfiguration
    public let parameters: [String: MLXArray]

    public init(configuration c: DPOTConfiguration, state: [String: MLXArray]) throws {
        try c.validate()
        let expected = c.layout
        guard Set(expected.keys) == Set(state.keys) else {
            throw TrainingError("Incorrect DPOT parameter keys")
        }
        for (name, shape) in expected {
            guard let w = state[name], w.shape == shape, w.dtype == .float32, isFinite(w).all().item(Bool.self) else {
                throw TrainingError("Invalid DPOT parameter for " + name)
            }
        }
        self.configuration = c
        self.parameters = state
    }

    public init(configuration c: DPOTConfiguration, seed: UInt64) throws {
        try c.validate()
        var weights: [String: MLXArray] = [:]
        var key = MLXRandom.key(seed)
        let layout = c.layout
        for name in layout.keys.sorted() {
            let shape = layout[name]!
            let (next, k) = MLXRandom.split(key: key)
            key = next
            if name == "time_agg_layer.gamma" {
                let g = MLXArray.linspace(Float(-10), Float(10), count: c.embedDim)
                weights[name] = pow(MLXArray(Float(2.0)), g).reshaped([1, c.embedDim])
            } else if name.hasSuffix(".bias") {
                weights[name] = MLXArray.zeros(shape)
            } else if name.contains(".norm") && name.hasSuffix(".weight") {
                weights[name] = MLXArray.ones(shape)
            } else {
                weights[name] = 0.02 * MLXRandom.truncatedNormal(Float(-2)..<Float(2), shape, key: k)
            }
        }
        try self.init(configuration: c, state: weights)
    }

    public init(contentsOf url: URL) throws {
        let (weights, metadata) = try loadArraysAndMetadata(url: url)
        guard metadata["schema"] == "PhysicsNeMo.DPOT.1", let cfg = metadata["configuration"] else {
            throw TrainingError("Expected a DPOT safetensors checkpoint")
        }
        let decoded = try JSONDecoder().decode(DPOTConfiguration.self, from: Data(cfg.utf8))
        try self.init(configuration: decoded, state: weights)
    }

    public func save(to file: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: parameters, metadata: ["schema": "PhysicsNeMo.DPOT.1", "configuration": cfg])
            .write(to: file, options: .atomic)
    }

    public func callAsFunction(_ input: MLXArray, replacing overrides: [String: MLXArray] = [:]) throws -> MLXArray {
        let c = configuration
        let expectedTail = c.inputShape + [c.inputTimesteps, c.inputChannels]
        guard input.ndim == expectedTail.count + 1,
              input.dim(0) > 0,
              Array(input.shape.dropFirst()) == expectedTail,
              input.dtype == .float32 else {
            throw TrainingError("Invalid DPOT input shape or dtype")
        }
        let p = overrides.isEmpty ? parameters : parameters.merging(overrides) { _, r in r }
        return c.forward(input, weights: p)
    }
}

private extension DPOTConfiguration {
    func activate(_ x: MLXArray) -> MLXArray {
        switch activation.lowercased() {
        case "gelu":
            return 0.5 * x * (1.0 + erf(x * Float(1.0 / sqrt(2.0))))
        case "relu":
            return maximum(x, MLXArray(Float(0)))
        case "leaky_relu":
            return maximum(x, Float(0.1) * x)
        case "silu":
            return x * sigmoid(x)
        case "tanh":
            return tanh(x)
        case "sigmoid":
            return sigmoid(x)
        case "softplus":
            return log(1.0 + exp(x))
        case "elu":
            return which(x .> 0, x, exp(x) - 1.0)
        default:
            return 0.5 * x * (1.0 + erf(x * Float(1.0 / sqrt(2.0))))
        }
    }

    func groupNorm(_ x: MLXArray, weight: MLXArray, bias: MLXArray) -> MLXArray {
        // x: (B, C, *spatial)
        let b = x.dim(0)
        let c = x.dim(1)
        let spatial = Array(x.shape.dropFirst(2))
        let groupSize = c / normGroups
        let g = x.reshaped([b, normGroups, groupSize * spatial.reduce(1, *)])
        let mean = g.mean(axis: 2, keepDims: true)
        let centered = g - mean
        let variance = (centered * centered).mean(axis: 2, keepDims: true)
        let normed = (centered * rsqrt(variance + Float(1e-5))).reshaped([b, c] + spatial)
        let wbShape = [1, c] + Array(repeating: 1, count: spatial.count)
        return normed * weight.reshaped(wbShape) + bias.reshaped(wbShape)
    }

    func conv1x1(_ x: MLXArray, weight: MLXArray, bias: MLXArray) -> MLXArray {
        // x: (B, C_in, *spatial), weight: (C_out, C_in, 1, ...)
        let b = x.dim(0)
        let cIn = x.dim(1)
        let spatial = Array(x.shape.dropFirst(2))
        let n = spatial.reduce(1, *)
        let cOut = weight.dim(0)
        let flat = x.reshaped([b, cIn, n]).transposed(0, 2, 1) // (B, N, C_in)
        let w = weight.reshaped([cOut, cIn])
        let y = flat.matmul(w.transposed()) + bias // (B, N, C_out)
        return y.transposed(0, 2, 1).reshaped([b, cOut] + spatial)
    }

    func timeAggregate(_ x: MLXArray, weights p: [String: MLXArray]) -> MLXArray {
        // x: (B, *grid, T, E)
        let w = p["time_agg_layer.w"]! // (T, E, E)
        var inp = x
        if timeAgg == "exp_mlp" {
            let gamma = p["time_agg_layer.gamma"]! // (1, E)
            let tVals: MLXArray
            if inputTimesteps == 1 {
                tVals = MLXArray([Float(0)]).reshaped([1, 1])
            } else {
                tVals = MLXArray.linspace(Float(0), Float(1), count: inputTimesteps).reshaped([inputTimesteps, 1])
            }
            let tEmbed = cos(tVals.matmul(gamma)) // (T, E)
            inp = x * tEmbed
        }
        let lead = Array(x.shape.dropLast(2))
        let flat = inp.reshaped([-1, inputTimesteps, embedDim]) // (M, T, E)
        let out = einsum("tij,mti->mj", w, flat)
        return out.reshaped(lead + [embedDim])
    }

    func spectralFilter2D(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        // x: (B, C, H, W)
        let b = x.dim(0), c = x.dim(1), h = x.dim(2), w = x.dim(3)
        let xnhwc = x.transposed(0, 2, 3, 1) // (B, H, W, C)
        let blockSize = c / numBlocks
        let wHalf = w / 2 + 1
        let kept = min(modes, h, wHalf)
        let xFt = MLXFFT.rfftn(xnhwc, s: [h, w], axes: [1, 2], norm: .ortho)
            .reshaped([b, h, wHalf, numBlocks, blockSize])
        let sub = xFt[0..<b, 0..<kept, 0..<kept, 0..<numBlocks, 0..<blockSize]
        let r0 = sub.realPart(), i0 = sub.imaginaryPart()
        let w1 = p[prefix + "w1"]!, b1 = p[prefix + "b1"]!
        let w2 = p[prefix + "w2"]!, b2 = p[prefix + "b2"]!
        let o1r = activate(einsum("nhwbi,bio->nhwbo", r0, w1[0]) - einsum("nhwbi,bio->nhwbo", i0, w1[1]) + b1[0])
        let o1i = activate(einsum("nhwbi,bio->nhwbo", i0, w1[0]) + einsum("nhwbi,bio->nhwbo", r0, w1[1]) + b1[1])
        let o2r = einsum("nhwbi,bio->nhwbo", o1r, w2[0]) - einsum("nhwbi,bio->nhwbo", o1i, w2[1]) + b2[0]
        let o2i = einsum("nhwbi,bio->nhwbo", o1i, w2[0]) + einsum("nhwbi,bio->nhwbo", o1r, w2[1]) + b2[1]
        let mixed = (o2r.asType(.complex64) + o2i.asImaginary()).reshaped([b, kept, kept, c])
        let filled = padded(
            mixed,
            widths: [IntOrPair(0), IntOrPair((0, h - kept)), IntOrPair((0, wHalf - kept)), IntOrPair(0)]
        )
        let xOut = MLXFFT.irfftn(filled, s: [h, w], axes: [1, 2], norm: .ortho) + xnhwc
        return xOut.transposed(0, 3, 1, 2)
    }

    func spectralFilter3D(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        // x: (B, C, X, Y, Z)
        let b = x.dim(0), c = x.dim(1), hx = x.dim(2), hy = x.dim(3), hz = x.dim(4)
        let xndhwc = x.transposed(0, 2, 3, 4, 1) // (B, X, Y, Z, C)
        let blockSize = c / numBlocks
        let zHalf = hz / 2 + 1
        let kx = min(modes, hx)
        let ky = min(modes, hy)
        let kz = min(temporalModes ?? modes, zHalf)
        let xFt = MLXFFT.rfftn(xndhwc, s: [hx, hy, hz], axes: [1, 2, 3], norm: .ortho)
            .reshaped([b, hx, hy, zHalf, numBlocks, blockSize])
        let sub = xFt[0..<b, 0..<kx, 0..<ky, 0..<kz, 0..<numBlocks, 0..<blockSize]
        let r0 = sub.realPart(), i0 = sub.imaginaryPart()
        let w1 = p[prefix + "w1"]!, b1 = p[prefix + "b1"]!
        let w2 = p[prefix + "w2"]!, b2 = p[prefix + "b2"]!
        let o1r = activate(einsum("nxyzbi,bio->nxyzbo", r0, w1[0]) - einsum("nxyzbi,bio->nxyzbo", i0, w1[1]) + b1[0])
        let o1i = activate(einsum("nxyzbi,bio->nxyzbo", i0, w1[0]) + einsum("nxyzbi,bio->nxyzbo", r0, w1[1]) + b1[1])
        let o2r = einsum("nxyzbi,bio->nxyzbo", o1r, w2[0]) - einsum("nxyzbi,bio->nxyzbo", o1i, w2[1]) + b2[0]
        let o2i = einsum("nxyzbi,bio->nxyzbo", o1i, w2[0]) + einsum("nxyzbi,bio->nxyzbo", o1r, w2[1]) + b2[1]
        let mixed = (o2r.asType(.complex64) + o2i.asImaginary()).reshaped([b, kx, ky, kz, c])
        let filled = padded(
            mixed,
            widths: [
                IntOrPair(0),
                IntOrPair((0, hx - kx)),
                IntOrPair((0, hy - ky)),
                IntOrPair((0, zHalf - kz)),
                IntOrPair(0),
            ]
        )
        let xOut = MLXFFT.irfftn(filled, s: [hx, hy, hz], axes: [1, 2, 3], norm: .ortho) + xndhwc
        return xOut.transposed(0, 4, 1, 2, 3)
    }

    func forward(_ x: MLXArray, weights p: [String: MLXArray]) -> MLXArray {
        if is3D {
            return forward3D(x, weights: p)
        } else {
            return forward2D(x, weights: p)
        }
    }

    func linspaceCoord(_ count: Int) -> MLXArray {
        if count == 1 { return MLXArray([Float(0)]) }
        return MLXArray.linspace(Float(0), Float(1), count: count)
    }

    func forward2D(_ x: MLXArray, weights p: [String: MLXArray]) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), t = x.dim(3), c = x.dim(4)
        let ph = patchSize[0], pw = patchSize[1]
        let hp = h / ph, wp = w / pw

        var mu: MLXArray? = nil
        var sigma: MLXArray? = nil
        var xNorm = x
        if normalize {
            let m = x.mean(axes: [1, 2, 3], keepDims: true)
            let diff = x - m
            let nElem = Float(h * w * t)
            let s = sqrt((diff * diff).sum(axes: [1, 2, 3], keepDims: true) / max(nElem - 1.0, 1.0)) + Float(1e-6)
            xNorm = diff / s
            mu = m
            sigma = s
        }

        let gx = broadcast(linspaceCoord(h).reshaped([1, h, 1, 1, 1]), to: [b, h, w, t, 1])
        let gy = broadcast(linspaceCoord(w).reshaped([1, 1, w, 1, 1]), to: [b, h, w, t, 1])
        let gt = broadcast(linspaceCoord(t).reshaped([1, 1, 1, t, 1]), to: [b, h, w, t, 1])
        let xCat = concatenated([xNorm, gx, gy, gt], axis: -1) // (B, H, W, T, C+3)
        // PatchEmbed.proj.0: Conv2d(C+3, mid, k=(ph,pw), s=(ph,pw))
        let xBT = xCat.transposed(0, 3, 4, 1, 2).reshaped([b * t, c + 3, hp, ph, wp, pw])
            .transposed(0, 2, 4, 1, 3, 5).reshaped([b * t, hp * wp, (c + 3) * ph * pw])
        let w0 = p["patch_embed.proj.0.weight"]!
        let mid = w0.dim(0)
        var feat = (xBT.matmul(w0.reshaped([mid, -1]).transposed()) + p["patch_embed.proj.0.bias"]!)
            .transposed(0, 2, 1).reshaped([b * t, mid, hp, wp])
        feat = activate(feat)
        feat = conv1x1(feat, weight: p["patch_embed.proj.2.weight"]!, bias: p["patch_embed.proj.2.bias"]!)
        feat = feat + p["pos_embed"]! // (B*T, E, hp, wp)

        // Temporal aggregation
        let featSeq = feat.reshaped([b, t, embedDim, hp, wp]).transposed(0, 3, 4, 1, 2) // (B, hp, wp, T, E)
        feat = timeAggregate(featSeq, weights: p).transposed(0, 3, 1, 2) // (B, E, hp, wp)

        if normalize, let mu, let sigma {
            let stats = concatenated([mu, sigma], axis: -1).reshaped([b, 2 * c])
            let sMu = (stats.matmul(p["scale_mu.weight"]!.transposed()) + p["scale_mu.bias"]!).reshaped([b, embedDim, 1, 1])
            let sSig = (stats.matmul(p["scale_sigma.weight"]!.transposed()) + p["scale_sigma.bias"]!).reshaped([b, embedDim, 1, 1])
            feat = sSig * feat + sMu
        }

        for i in 0..<depth {
            let name = "blocks.\(i)."
            let residual = feat
            let h1 = spectralFilter2D(
                groupNorm(feat, weight: p[name + "norm1.weight"]!, bias: p[name + "norm1.bias"]!),
                prefix: name + "filter.",
                weights: p
            )
            let h2 = groupNorm(h1, weight: p[name + "norm2.weight"]!, bias: p[name + "norm2.bias"]!)
            let mlpOut = conv1x1(
                activate(conv1x1(h2, weight: p[name + "mlp.fc1.weight"]!, bias: p[name + "mlp.fc1.bias"]!)),
                weight: p[name + "mlp.fc2.weight"]!,
                bias: p[name + "mlp.fc2.bias"]!
            )
            feat = mlpOut + residual
        }

        // Reconstruct: ConvTranspose2d(E, outLayerDim, k=(ph,pw), s=(ph,pw))
        let wr0 = p["reconstruct.0.weight"]! // (E, outLayerDim, ph, pw)
        let fFlat = feat.transposed(0, 2, 3, 1).reshaped([b, hp * wp, embedDim])
        let up = fFlat.matmul(wr0.reshaped([embedDim, outLayerDim * ph * pw]))
            .reshaped([b, hp, wp, outLayerDim, ph, pw])
            .transposed(0, 3, 1, 4, 2, 5)
            .reshaped([b, outLayerDim, h, w]) + p["reconstruct.0.bias"]!.reshaped([1, outLayerDim, 1, 1])
        var y = activate(up)
        y = activate(conv1x1(y, weight: p["reconstruct.2.weight"]!, bias: p["reconstruct.2.bias"]!))
        y = conv1x1(y, weight: p["reconstruct.4.weight"]!, bias: p["reconstruct.4.bias"]!)
        y = y.transposed(0, 2, 3, 1).reshaped([b, h, w, outputTimesteps, outputChannels])
        if normalize, let mu, let sigma {
            y = y * sigma + mu
        }
        return y
    }

    func forward3D(_ x: MLXArray, weights p: [String: MLXArray]) -> MLXArray {
        let b = x.dim(0), sx = x.dim(1), sy = x.dim(2), sz = x.dim(3), t = x.dim(4), c = x.dim(5)
        let px = patchSize[0], py = patchSize[1], pz = patchSize[2]
        let gxN = sx / px, gyN = sy / py, gzN = sz / pz

        var mu: MLXArray? = nil
        var sigma: MLXArray? = nil
        var xNorm = x
        if normalize {
            let m = x.mean(axes: [1, 2, 3, 4], keepDims: true)
            let diff = x - m
            let nElem = Float(sx * sy * sz * t)
            let s = sqrt((diff * diff).sum(axes: [1, 2, 3, 4], keepDims: true) / max(nElem - 1.0, 1.0)) + Float(1e-6)
            xNorm = diff / s
            mu = m
            sigma = s
        }

        let gx = broadcast(linspaceCoord(sx).reshaped([1, sx, 1, 1, 1, 1]), to: [b, sx, sy, sz, t, 1])
        let gy = broadcast(linspaceCoord(sy).reshaped([1, 1, sy, 1, 1, 1]), to: [b, sx, sy, sz, t, 1])
        let gz = broadcast(linspaceCoord(sz).reshaped([1, 1, 1, sz, 1, 1]), to: [b, sx, sy, sz, t, 1])
        let gt = broadcast(linspaceCoord(t).reshaped([1, 1, 1, 1, t, 1]), to: [b, sx, sy, sz, t, 1])
        let xCat = concatenated([xNorm, gx, gy, gz, gt], axis: -1) // (B, X, Y, Z, T, C+4)

        let xBT = xCat.transposed(0, 4, 5, 1, 2, 3).reshaped([b * t, c + 4, gxN, px, gyN, py, gzN, pz])
            .transposed(0, 2, 4, 6, 1, 3, 5, 7).reshaped([b * t, gxN * gyN * gzN, (c + 4) * px * py * pz])
        let w0 = p["patch_embed.proj.0.weight"]!
        let mid = w0.dim(0)
        var feat = (xBT.matmul(w0.reshaped([mid, -1]).transposed()) + p["patch_embed.proj.0.bias"]!)
            .transposed(0, 2, 1).reshaped([b * t, mid, gxN, gyN, gzN])
        feat = activate(feat)
        feat = conv1x1(feat, weight: p["patch_embed.proj.2.weight"]!, bias: p["patch_embed.proj.2.bias"]!)
        feat = feat + p["pos_embed"]!

        let featSeq = feat.reshaped([b, t, embedDim, gxN, gyN, gzN]).transposed(0, 3, 4, 5, 1, 2)
        feat = timeAggregate(featSeq, weights: p).transposed(0, 4, 1, 2, 3)

        if normalize, let mu, let sigma {
            let stats = concatenated([mu, sigma], axis: -1).reshaped([b, 2 * c])
            let sMu = (stats.matmul(p["scale_mu.weight"]!.transposed()) + p["scale_mu.bias"]!).reshaped([b, embedDim, 1, 1, 1])
            let sSig = (stats.matmul(p["scale_sigma.weight"]!.transposed()) + p["scale_sigma.bias"]!).reshaped([b, embedDim, 1, 1, 1])
            feat = sSig * feat + sMu
        }

        for i in 0..<depth {
            let name = "blocks.\(i)."
            let residual = feat
            let h1 = spectralFilter3D(
                groupNorm(feat, weight: p[name + "norm1.weight"]!, bias: p[name + "norm1.bias"]!),
                prefix: name + "filter.",
                weights: p
            )
            let h2 = groupNorm(h1, weight: p[name + "norm2.weight"]!, bias: p[name + "norm2.bias"]!)
            let mlpOut = conv1x1(
                activate(conv1x1(h2, weight: p[name + "mlp.fc1.weight"]!, bias: p[name + "mlp.fc1.bias"]!)),
                weight: p[name + "mlp.fc2.weight"]!,
                bias: p[name + "mlp.fc2.bias"]!
            )
            feat = mlpOut + residual
        }

        let wr0 = p["reconstruct.0.weight"]! // (E, outLayerDim, px, py, pz)
        let fFlat = feat.transposed(0, 2, 3, 4, 1).reshaped([b, gxN * gyN * gzN, embedDim])
        let up = fFlat.matmul(wr0.reshaped([embedDim, outLayerDim * px * py * pz]))
            .reshaped([b, gxN, gyN, gzN, outLayerDim, px, py, pz])
            .transposed(0, 4, 1, 5, 2, 6, 3, 7)
            .reshaped([b, outLayerDim, sx, sy, sz]) + p["reconstruct.0.bias"]!.reshaped([1, outLayerDim, 1, 1, 1])
        var y = activate(up)
        y = activate(conv1x1(y, weight: p["reconstruct.2.weight"]!, bias: p["reconstruct.2.bias"]!))
        y = conv1x1(y, weight: p["reconstruct.4.weight"]!, bias: p["reconstruct.4.bias"]!)
        y = y.transposed(0, 2, 3, 4, 1).reshaped([b, sx, sy, sz, outputTimesteps, outputChannels])
        if normalize, let mu, let sigma {
            y = y * sigma + mu
        }
        return y
    }
}
