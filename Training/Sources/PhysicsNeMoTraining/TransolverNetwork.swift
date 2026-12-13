import Foundation
import MLX

/// Constructor configuration for upstream PhysicsNeMo `Transolver`.
public struct TransolverConfiguration: Codable, Equatable {
    public let functionalDim: Int
    public let outDim: Int
    public let embeddingDim: Int?
    public let nLayers: Int
    public let nHidden: Int
    public let nHead: Int
    public let mlpRatio: Int
    public let sliceNum: Int
    public let act: String
    public let timeInput: Bool

    public init(
        functionalDim: Int,
        outDim: Int,
        embeddingDim: Int? = nil,
        nLayers: Int = 4,
        nHidden: Int = 256,
        nHead: Int = 8,
        mlpRatio: Int = 4,
        sliceNum: Int = 32,
        act: String = "gelu",
        timeInput: Bool = false
    ) {
        self.functionalDim = functionalDim
        self.outDim = outDim
        self.embeddingDim = embeddingDim
        self.nLayers = nLayers
        self.nHidden = nHidden
        self.nHead = nHead
        self.mlpRatio = mlpRatio
        self.sliceNum = sliceNum
        self.act = act
        self.timeInput = timeInput
    }
}

/// Native Apple Silicon MLX Swift trainable implementation of `Transolver`
/// (irregular-mesh Physics Attention with slice temperature softmax, optional sinusoidal time
/// embedding, MLP residual blocks, and final output projection).
public struct TransolverNetwork {
    public let configuration: TransolverConfiguration
    public let state: [String: MLXArray]

    public init(configuration c: TransolverConfiguration, state: [String: MLXArray]) throws {
        guard c.functionalDim > 0, c.outDim > 0, c.nLayers > 0,
              c.nHidden > 0, c.nHead > 0, c.nHidden.isMultiple(of: c.nHead), c.sliceNum > 0 else {
            throw TrainingError("Invalid Transolver configuration")
        }
        for (k, v) in state {
            guard v.dtype == .float32, isFinite(v).all().item(Bool.self) else {
                throw TrainingError("Invalid Transolver tensor: " + k)
            }
        }
        self.configuration = c
        self.state = state
    }

    public init(contentsOf url: URL) throws {
        let (arrays, meta) = try loadArraysAndMetadata(url: url)
        guard meta["schema"] == "PhysicsNeMo.Transolver.1", let cfg = meta["configuration"] else {
            throw TrainingError("Expected a Transolver safetensors checkpoint")
        }
        let decoded = try JSONDecoder().decode(TransolverConfiguration.self, from: Data(cfg.utf8))
        try self.init(configuration: decoded, state: arrays)
    }

    public func save(to file: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: state, metadata: ["schema": "PhysicsNeMo.Transolver.1", "configuration": cfg])
            .write(to: file, options: .atomic)
    }

    public func callAsFunction(
        fx: MLXArray,
        embedding: MLXArray? = nil,
        time: MLXArray? = nil,
        replacing overrides: [String: MLXArray] = [:]
    ) throws -> MLXArray {
        let c = configuration
        let p = overrides.isEmpty ? state : state.merging(overrides) { _, r in r }
        let b = fx.dim(0), n = fx.dim(1)

        var x: MLXArray
        if let emb = embedding {
            x = concatenated([emb, fx], axis: -1)
        } else {
            x = fx
        }

        // Preprocess MLP: layers.0 -> act -> layers.2
        x = c.linear(x, prefix: "preprocess.layers.0.", weights: p)
        x = c.activate(x)
        x = c.linear(x, prefix: "preprocess.layers.2.", weights: p)

        // Optional time embedding
        if c.timeInput, let t = time {
            let freqs = p["time_embed.freqs"]!
            let angles = t.reshaped([-1, 1]) * freqs.reshaped([1, -1])
            let raw = concatenated([cos(angles), sin(angles)], axis: 1) // (B, nHidden)
            let rep = broadcast(raw.reshaped([b, 1, c.nHidden]), to: [b, n, c.nHidden])
            let tePre = c.linear(rep, prefix: "time_fc.0.", weights: p)
            let te0 = tePre * sigmoid(tePre) // upstream time_fc uses SiLU regardless of block act
            let te = c.linear(te0, prefix: "time_fc.2.", weights: p)
            x = x + te
        }

        let headDim = c.nHidden / c.nHead
        let scale = Float(1.0 / sqrt(Double(headDim)))

        for i in 0..<c.nLayers {
            let bp = "blocks.\(i)."
            let n1 = c.layerNorm(x, prefix: bp + "ln_1.", weights: p)
            let ap = bp + "Attn."
            let xMid = c.linear(n1, prefix: ap + "in_project_x.", weights: p)
                .reshaped([b, n, c.nHead, headDim])
            let fxMid = c.linear(n1, prefix: ap + "in_project_fx.", weights: p)
                .reshaped([b, n, c.nHead, headDim])
            let sliceProj = c.linear(xMid, prefix: ap + "in_project_slice.", weights: p) // (B, N, H, S)
            let temp = clip(p[ap + "temperature"]!, min: Float(0.5), max: Float(5.0))
            let sliceWeights = softmax(sliceProj / temp, axis: -1) // (B, N, H, S)
            let sliceNorm = sliceWeights.sum(axis: 1, keepDims: true) + Float(1e-2) // (B, 1, H, S)
            let normedWeights = sliceWeights / sliceNorm
            // (B, H, S, N) @ (B, H, N, D) -> (B, H, S, D)
            let sliceTokens = normedWeights.transposed(0, 2, 3, 1).matmul(fxMid.transposed(0, 2, 1, 3))

            // Slice attention
            let qkv = c.linear(sliceTokens, prefix: ap + "qkv_project.", weights: p)
                .reshaped([b, c.nHead, c.sliceNum, 3, headDim])
            let q = qkv[0..., 0..., 0..., 0, 0...]
            let k = qkv[0..., 0..., 0..., 1, 0...]
            let v = qkv[0..., 0..., 0..., 2, 0...]
            let attnWeights = softmax(q.matmul(k.transposed(0, 1, 3, 2)) * scale, axis: -1)
            let outSlice = attnWeights.matmul(v) // (B, H, S, D)

            // Deslice: (B, N, H, S) @ (B, H, S, D) -> (B, N, H, D)
            let desliced = einsum("bths,bhsd->bthd", sliceWeights, outSlice)
                .reshaped([b, n, c.nHidden])
            let attnOut = c.linear(desliced, prefix: ap + "out_linear.", weights: p)
            x = x + attnOut

            // MLP residual: ln_mlp1.0 (LN) -> ln_mlp1.1.layers.0 -> act -> ln_mlp1.1.layers.2
            let m0 = c.layerNorm(x, prefix: bp + "ln_mlp1.0.", weights: p)
            let m1 = c.activate(c.linear(m0, prefix: bp + "ln_mlp1.1.layers.0.", weights: p))
            let m2 = c.linear(m1, prefix: bp + "ln_mlp1.1.layers.2.", weights: p)
            x = x + m2

            if i == c.nLayers - 1 {
                let fn = c.layerNorm(x, prefix: bp + "ln_mlp2.0.", weights: p)
                x = c.linear(fn, prefix: bp + "ln_mlp2.1.", weights: p)
            }
        }
        return x
    }
}

private extension TransolverConfiguration {
    func activate(_ x: MLXArray) -> MLXArray {
        switch act.lowercased() {
        case "gelu":
            return Float(0.5) * x * (Float(1.0) + erf(x * Float(1.0 / sqrt(2.0))))
        case "silu":
            return x * sigmoid(x)
        case "relu":
            return maximum(x, MLXArray(Float(0)))
        case "tanh":
            return tanh(x)
        default:
            return Float(0.5) * x * (Float(1.0) + erf(x * Float(1.0 / sqrt(2.0))))
        }
    }

    func linear(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        var y = x.matmul(p[prefix + "weight"]!.transposed())
        if let b = p[prefix + "bias"] { y = y + b }
        return y
    }

    func layerNorm(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        MLXFast.layerNorm(x, weight: p[prefix + "weight"]!, bias: p[prefix + "bias"]!, eps: 1e-5)
    }
}
