import Foundation
import MLX

/// Variant discriminator covering the six PhysicsNeMo 2.1.1 diffusion & regression U-Nets.
public enum DiffusionUNetVariant: String, Codable, Equatable {
    case songUNet = "SongUNet"
    case songUNetPosEmbd = "SongUNetPosEmbd"
    case songUNetPosLtEmbd = "SongUNetPosLtEmbd"
    case corrdiffRegressionUNet = "CorrDiffRegressionUNet"
    case stormCastUNet = "StormCastUNet"
    case dhariwalUNet = "DhariwalUNet"
    case topoDiff = "TopoDiff"
}

/// Constructor configuration for the PhysicsNeMo diffusion U-Net family.
public struct DiffusionUNetConfiguration: Codable, Equatable {
    public let variant: DiffusionUNetVariant
    public let wrappedVariant: DiffusionUNetVariant?
    public let imgResolution: [Int]
    public let inChannels: Int
    public let outChannels: Int
    public let labelDim: Int
    public let augmentDim: Int
    public let modelChannels: Int
    public let channelMult: [Int]
    public let channelMultEmb: Int
    public let numBlocks: Int
    public let attnResolutions: [Int]
    public let embeddingType: String
    public let channelMultNoise: Int
    public let encoderType: String
    public let decoderType: String
    public let resampleFilter: [Int]
    public let additivePosEmbed: Bool
    public let bottleneckAttention: Bool
    public let act: String
    public let posEmbdChannels: Int
    public let leadTimeChannels: Int
    public let leadTimeSteps: Int
    public let probChannels: [Int]
    public let channelsPerHead: Int

    public init(
        variant: DiffusionUNetVariant,
        wrappedVariant: DiffusionUNetVariant? = nil,
        imgResolution: [Int],
        inChannels: Int,
        outChannels: Int,
        labelDim: Int = 0,
        augmentDim: Int = 0,
        modelChannels: Int = 128,
        channelMult: [Int] = [1, 2, 2, 2],
        channelMultEmb: Int = 4,
        numBlocks: Int = 4,
        attnResolutions: [Int] = [16],
        embeddingType: String = "positional",
        channelMultNoise: Int = 1,
        encoderType: String = "standard",
        decoderType: String = "standard",
        resampleFilter: [Int] = [1, 1],
        additivePosEmbed: Bool = false,
        bottleneckAttention: Bool = true,
        act: String = "silu",
        posEmbdChannels: Int = 0,
        leadTimeChannels: Int = 0,
        leadTimeSteps: Int = 0,
        probChannels: [Int] = [],
        channelsPerHead: Int = 64
    ) {
        self.variant = variant
        self.wrappedVariant = wrappedVariant
        self.imgResolution = imgResolution
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.labelDim = labelDim
        self.augmentDim = augmentDim
        self.modelChannels = modelChannels
        self.channelMult = channelMult
        self.channelMultEmb = channelMultEmb
        self.numBlocks = numBlocks
        self.attnResolutions = attnResolutions
        self.embeddingType = embeddingType
        self.channelMultNoise = channelMultNoise
        self.encoderType = encoderType
        self.decoderType = decoderType
        self.resampleFilter = resampleFilter
        self.additivePosEmbed = additivePosEmbed
        self.bottleneckAttention = bottleneckAttention
        self.act = act
        self.posEmbdChannels = posEmbdChannels
        self.leadTimeChannels = leadTimeChannels
        self.leadTimeSteps = leadTimeSteps
        self.probChannels = probChannels
        self.channelsPerHead = channelsPerHead
    }

    public var effectiveCore: DiffusionUNetVariant {
        if variant == .corrdiffRegressionUNet || variant == .stormCastUNet {
            return wrappedVariant ?? .songUNetPosEmbd
        }
        return variant
    }

    public var isDhariwal: Bool { effectiveCore == .dhariwalUNet || effectiveCore == .topoDiff }
    public var isWrapped: Bool { variant == .corrdiffRegressionUNet || variant == .stormCastUNet }
    public var statePrefix: String { isWrapped ? "model." : "" }
}

/// Native Apple Silicon MLX Swift implementation of `SongUNet`, `SongUNetPosEmbd`,
/// `SongUNetPosLtEmbd`, `CorrDiffRegressionUNet`, `StormCastUNet`, and `DhariwalUNet`.
public struct DiffusionUNetNetwork {
    public let configuration: DiffusionUNetConfiguration
    public let state: [String: MLXArray]

    public init(configuration: DiffusionUNetConfiguration, state: [String: MLXArray]) throws {
        guard configuration.imgResolution.count == 2,
              configuration.inChannels > 0,
              configuration.outChannels > 0,
              configuration.modelChannels > 0,
              !configuration.channelMult.isEmpty else {
            throw TrainingError("Invalid DiffusionUNet configuration")
        }
        for (name, tensor) in state {
            guard tensor.dtype == .float32, isFinite(tensor).all().item(Bool.self) else {
                throw TrainingError("Non-FP32 or non-finite state tensor: " + name)
            }
        }
        self.configuration = configuration
        self.state = state
    }

    public init(contentsOf url: URL) throws {
        let (arrays, metadata) = try loadArraysAndMetadata(url: url)
        guard metadata["schema"] == "PhysicsNeMo.DiffusionUNet.1", let cfg = metadata["configuration"] else {
            throw TrainingError("Expected a DiffusionUNet safetensors checkpoint")
        }
        let decoded = try JSONDecoder().decode(DiffusionUNetConfiguration.self, from: Data(cfg.utf8))
        try self.init(configuration: decoded, state: arrays)
    }

    public func save(to file: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: state, metadata: ["schema": "PhysicsNeMo.DiffusionUNet.1", "configuration": cfg])
            .write(to: file, options: .atomic)
    }

    public func callAsFunction(
        _ x: MLXArray,
        noiseLabels: MLXArray? = nil,
        classLabels: MLXArray? = nil,
        augmentLabels: MLXArray? = nil,
        imgLR: MLXArray? = nil,
        leadTimeLabel: MLXArray? = nil,
        training: Bool = false,
        replacing overrides: [String: MLXArray] = [:]
    ) throws -> MLXArray {
        let p = overrides.isEmpty ? state : state.merging(overrides) { _, r in r }
        let c = configuration
        var input = x
        if (c.variant == .corrdiffRegressionUNet || c.variant == .topoDiff), let lr = imgLR {
            input = concatenated([x, lr], axis: 1)
        }
        let b = input.dim(0)
        let effectiveNoise: MLXArray
        if c.isWrapped {
            effectiveNoise = MLXArray.zeros([b], dtype: .float32)
        } else if let n = noiseLabels {
            effectiveNoise = n
        } else {
            effectiveNoise = MLXArray.zeros([b], dtype: .float32)
        }
        let effectiveClass = c.isWrapped ? nil : classLabels
        let effectiveAug = c.isWrapped ? nil : augmentLabels
        return c.forwardCore(
            input,
            noiseLabels: effectiveNoise,
            classLabels: effectiveClass,
            augmentLabels: effectiveAug,
            leadTimeLabel: leadTimeLabel,
            training: training,
            weights: p
        )
    }
}

private extension DiffusionUNetConfiguration {
    func activate(_ x: MLXArray, name: String? = nil) -> MLXArray {
        switch (name ?? act).lowercased() {
        case "silu":
            return x * sigmoid(x)
        case "gelu":
            return 0.5 * x * (1.0 + erf(x * Float(1.0 / sqrt(2.0))))
        case "relu":
            return maximum(x, MLXArray(Float(0)))
        case "leaky_relu":
            return maximum(x, Float(0.01) * x)
        case "tanh":
            return tanh(x)
        case "elu":
            return which(x .> 0, x, exp(x) - 1.0)
        default:
            return x * sigmoid(x)
        }
    }

    func computeGroups(_ channels: Int, maxGroups: Int = 32, minPerGroup: Int = 4) -> Int {
        min(maxGroups, (channels + minPerGroup - 1) / minPerGroup)
    }

    func groupNorm(_ x: MLXArray, prefix: String, eps: Float, actName: String?, training: Bool, weights p: [String: MLXArray]) -> MLXArray {
        let b = x.dim(0), c = x.dim(1), h = x.dim(2), w = x.dim(3)
        let groups = computeGroups(c)
        let nElem = (c / groups) * h * w
        let g = x.reshaped([b, groups, nElem])
        let mean = g.mean(axis: 2, keepDims: true)
        let centered = g - mean
        // Upstream PhysicsNeMo GroupNorm uses biased variance (ddof=0) in train mode
        // and torch.Tensor.var (Bessel ddof=1) in eval mode.
        let denom = training ? Float(nElem) : Float(max(nElem - 1, 1))
        let variance = (centered * centered).sum(axis: 2, keepDims: true) / denom
        var y = (centered * rsqrt(variance + eps)).reshaped([b, c, h, w])
        if let weight = p[prefix + "weight"] {
            y = y * weight.reshaped([1, c, 1, 1])
        }
        if let bias = p[prefix + "bias"] {
            y = y + bias.reshaped([1, c, 1, 1])
        }
        if let actName {
            y = activate(y, name: actName)
        }
        return y
    }

    func linear(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        let w = p[prefix + "weight"]!
        var y = x.matmul(w.transposed())
        if let b = p[prefix + "bias"] {
            y = y + b
        }
        return y
    }

    func depthwiseUp(_ x: MLXArray, filter f: MLXArray, pad: Int) -> MLXArray {
        // x: (B, C, H, W), f: (1, 1, kf, kf)
        let b = x.dim(0), c = x.dim(1), h = x.dim(2), w = x.dim(3)
        let kf = f.dim(2)
        let xBC = x.reshaped([b * c, h, w, 1])
        let k = (f * Float(4.0)).reshaped([1, kf, kf, 1])
        let y = MLX.convTransposed2d(xBC, k, stride: [2, 2], padding: [pad, pad])
        return y.reshaped([b, c, y.dim(1), y.dim(2)])
    }

    func depthwiseDown(_ x: MLXArray, filter f: MLXArray, pad: Int) -> MLXArray {
        // x: (B, C, H, W), f: (1, 1, kf, kf)
        let b = x.dim(0), c = x.dim(1), h = x.dim(2), w = x.dim(3)
        let kf = f.dim(2)
        let xBC = x.reshaped([b * c, h, w, 1])
        let k = f.reshaped([1, kf, kf, 1])
        let y = MLX.conv2d(xBC, k, stride: [2, 2], padding: [pad, pad])
        return y.reshaped([b, c, y.dim(1), y.dim(2)])
    }

    func stdConv2d(_ x: MLXArray, weight: MLXArray, pad: Int) -> MLXArray {
        // x: (B, C_in, H, W), weight: (C_out, C_in, kH, kW)
        let xNHWC = x.transposed(0, 2, 3, 1)
        let wOHWI = weight.transposed(0, 2, 3, 1)
        let yNHWC = MLX.conv2d(xNHWC, wOHWI, stride: [1, 1], padding: [pad, pad])
        return yNHWC.transposed(0, 3, 1, 2)
    }

    func unetConv2d(
        _ x: MLXArray,
        prefix: String,
        up: Bool = false,
        down: Bool = false,
        fusedResample: Bool = false,
        weights p: [String: MLXArray]
    ) -> MLXArray {
        let w = p[prefix + "weight"]
        let b = p[prefix + "bias"]
        let f = p[prefix + "resample_filter"]
        let wPad = w != nil ? (w!.dim(3) / 2) : 0
        let fPad = f != nil ? ((f!.dim(3) - 1) / 2) : 0

        var h = x
        if fusedResample && up, let w, let f {
            h = depthwiseUp(h, filter: f, pad: max(fPad - wPad, 0))
            h = stdConv2d(h, weight: w, pad: max(wPad - fPad, 0))
        } else if fusedResample && down, let w, let f {
            h = stdConv2d(h, weight: w, pad: wPad + fPad)
            h = depthwiseDown(h, filter: f, pad: 0)
        } else {
            if up, let f {
                h = depthwiseUp(h, filter: f, pad: fPad)
            }
            if down, let f {
                h = depthwiseDown(h, filter: f, pad: fPad)
            }
            if let w {
                h = stdConv2d(h, weight: w, pad: wPad)
            }
        }
        if let b {
            h = h + b.reshaped([1, -1, 1, 1])
        }
        return h
    }

    func unetAttention(_ x: MLXArray, prefix: String, numHeads: Int, eps: Float, training: Bool, weights p: [String: MLXArray]) -> MLXArray {
        let b = x.dim(0), c = x.dim(1), h = x.dim(2), w = x.dim(3)
        let headDim = c / numHeads
        let normed = groupNorm(x, prefix: prefix + "norm.", eps: eps, actName: nil, training: training, weights: p)
        let x1 = unetConv2d(normed, prefix: prefix + "qkv.", weights: p) // (B, 3C, H, W)
        let qkv = x1.reshaped([b, numHeads, headDim, 3, h * w]).transposed(0, 1, 4, 3, 2) // (B, nh, HW, 3, hd)
        let q = qkv[0..<b, 0..<numHeads, 0..<(h * w), 0, 0..<headDim]
        let k = qkv[0..<b, 0..<numHeads, 0..<(h * w), 1, 0..<headDim]
        let v = qkv[0..<b, 0..<numHeads, 0..<(h * w), 2, 0..<headDim]
        let scale = Float(1.0 / sqrt(Double(headDim)))
        let logits = q.matmul(k.transposed(0, 1, 3, 2)) * scale
        let probs = softmax(logits, axis: -1)
        let attn = probs.matmul(v).transposed(0, 1, 3, 2).reshaped([b, c, h, w])
        return unetConv2d(attn, prefix: prefix + "proj.", weights: p) + x
    }

    func unetBlock(
        _ x: MLXArray,
        emb: MLXArray,
        prefix: String,
        inCh: Int,
        outCh: Int,
        up: Bool,
        down: Bool,
        attention: Bool,
        numHeads: Int,
        adaptiveScale: Bool,
        skipScale: Float,
        eps: Float,
        training: Bool,
        weights p: [String: MLXArray]
    ) -> MLXArray {
        let orig = x
        var h = groupNorm(x, prefix: prefix + "norm0.", eps: eps, actName: isDhariwal ? "silu" : act, training: training, weights: p)
        h = unetConv2d(h, prefix: prefix + "conv0.", up: up, down: down, weights: p)
        let params = linear(emb, prefix: prefix + "affine.", weights: p).reshaped([emb.dim(0), -1, 1, 1])
        if adaptiveScale {
            let half = params.dim(1) / 2
            let scale = params[0..., 0..<half, 0..., 0...]
            let shift = params[0..., half..<(2 * half), 0..., 0...]
            let n1 = groupNorm(h, prefix: prefix + "norm1.", eps: eps, actName: nil, training: training, weights: p)
            h = activate(shift + n1 * (scale + Float(1.0)), name: "silu")
        } else {
            h = groupNorm(h + params, prefix: prefix + "norm1.", eps: eps, actName: act, training: training, weights: p)
        }
        h = unetConv2d(h, prefix: prefix + "conv1.", weights: p)
        let skip: MLXArray
        if outCh != inCh || up || down {
            skip = unetConv2d(orig, prefix: prefix + "skip.", up: up, down: down, weights: p)
        } else {
            skip = orig
        }
        h = (h + skip) * skipScale
        if attention {
            h = unetAttention(h, prefix: prefix + "attn.", numHeads: numHeads, eps: eps, training: training, weights: p) * skipScale
        }
        return h
    }

    func mapNoise(_ noiseLabels: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        if let freqs = p[prefix + "map_noise.freqs"] {
            // PositionalEmbedding: outer(x, freqs) -> cat([cos, sin], dim=1)
            let angles = noiseLabels.reshaped([-1, 1]) * freqs.reshaped([1, -1])
            return concatenated([cos(angles), sin(angles)], axis: 1)
        } else {
            // FourierEmbedding: outer(2*pi*x, freqs) -> cat([cos, sin], dim=1)
            let freqs = p[prefix + "map_noise.freqs"] ?? MLXArray.zeros([1])
            let angles = (Float(2.0 * Double.pi) * noiseLabels).reshaped([-1, 1]) * freqs.reshaped([1, -1])
            return concatenated([cos(angles), sin(angles)], axis: 1)
        }
    }

    func forwardCore(
        _ xIn: MLXArray,
        noiseLabels: MLXArray,
        classLabels: MLXArray?,
        augmentLabels: MLXArray?,
        leadTimeLabel: MLXArray?,
        training: Bool,
        weights p: [String: MLXArray]
    ) -> MLXArray {
        let pfx = statePrefix
        let b = xIn.dim(0)
        var x = xIn

        // Positional and lead-time embeddings for SongUNetPosEmbd / SongUNetPosLtEmbd
        var extraEmbs: [MLXArray] = []
        if let posEmbd = p[pfx + "pos_embd"] {
            // pos_embd: (C_pe, H, W) -> broadcast to (B, C_pe, H, W)
            let pe = broadcast(posEmbd.reshaped([1, posEmbd.dim(0), posEmbd.dim(1), posEmbd.dim(2)]),
                               to: [b, posEmbd.dim(0), posEmbd.dim(1), posEmbd.dim(2)])
            extraEmbs.append(pe)
        }
        if let ltEmbd = p[pfx + "lt_embd"], let ltLabel = leadTimeLabel {
            // lt_embd: (lead_time_steps, C_lt, H, W), ltLabel: (B,) int32/float32
            let idx = ltLabel.asType(.int32)
            let selected = ltEmbd[idx]
            extraEmbs.append(selected)
        }
        if !extraEmbs.isEmpty {
            x = concatenated([x] + extraEmbs, axis: 1)
        }

        if isDhariwal {
            return forwardDhariwal(x, noiseLabels: noiseLabels, classLabels: classLabels, augmentLabels: augmentLabels, prefix: pfx, training: training, weights: p)
        }

        var out = forwardSong(x, noiseLabels: noiseLabels, classLabels: classLabels, augmentLabels: augmentLabels, prefix: pfx, training: training, weights: p)

        // Lead-time probability channels scaling/softmax (SongUNetPosEmbd / SongUNetPosLtEmbd)
        if !probChannels.isEmpty, let scalar = p[pfx + "scalar"] {
            let idx = MLXArray(probChannels.map(Int32.init))
            var selected = out.take(idx, axis: 1) * scalar
            if !training {
                selected = softmax(selected, axis: 1)
            }
            var parts: [MLXArray] = []
            let probPos = Dictionary(uniqueKeysWithValues: probChannels.enumerated().map { ($1, $0) })
            for ch in 0..<out.dim(1) {
                if let pos = probPos[ch] {
                    parts.append(selected[0..., pos..<(pos + 1), 0..., 0...])
                } else {
                    parts.append(out[0..., ch..<(ch + 1), 0..., 0...])
                }
            }
            out = concatenated(parts, axis: 1)
        }
        return out
    }

    func forwardSong(
        _ xStart: MLXArray,
        noiseLabels: MLXArray,
        classLabels: MLXArray?,
        augmentLabels: MLXArray?,
        prefix pfx: String,
        training: Bool,
        weights p: [String: MLXArray]
    ) -> MLXArray {
        let embChannels = modelChannels * channelMultEmb
        let skipScale = Float(0.7071067811865476)
        let eps: Float = 1e-6

        // 1. Conditioning embedding
        var emb: MLXArray
        if embeddingType != "zero" {
            let raw: MLXArray
            if embeddingType == "fourier" {
                let freqs = p[pfx + "map_noise.freqs"]!
                let angles = (Float(2.0 * Double.pi) * noiseLabels).reshaped([-1, 1]) * freqs.reshaped([1, -1])
                raw = concatenated([cos(angles), sin(angles)], axis: 1)
            } else {
                let freqs = p[pfx + "map_noise.freqs"]!
                let angles = noiseLabels.reshaped([-1, 1]) * freqs.reshaped([1, -1])
                raw = concatenated([cos(angles), sin(angles)], axis: 1)
            }
            // SongUNet swaps sin/cos halves: reshape(B, 2, -1) -> concat([:, 1:], [:, :1])
            let nb = raw.dim(0), half = raw.dim(1) / 2
            emb = concatenated([raw[0..<nb, half..<(2 * half)], raw[0..<nb, 0..<half]], axis: 1)
            if labelDim > 0, let cls = classLabels {
                emb = emb + linear(cls * Float(sqrt(Double(labelDim))), prefix: pfx + "map_label.", weights: p)
            }
            if augmentDim > 0, let aug = augmentLabels {
                emb = emb + linear(aug, prefix: pfx + "map_augment.", weights: p)
            }
            emb = activate(linear(emb, prefix: pfx + "map_layer0.", weights: p), name: "silu")
            emb = activate(linear(emb, prefix: pfx + "map_layer1.", weights: p), name: "silu")
        } else {
            emb = MLXArray.zeros([noiseLabels.dim(0), embChannels], dtype: .float32)
        }

        // 2. Encoder
        var x = xStart
        var aux: MLXArray? = xStart
        var skips: [MLXArray] = []
        var skipCh: [Int] = []
        var cout = xStart.dim(1)
        var caux = xStart.dim(1)
        let imgY = imgResolution[0]

        for (level, mult) in channelMult.enumerated() {
            let res = imgY >> level
            if level == 0 {
                cout = modelChannels
                x = unetConv2d(x, prefix: pfx + "enc.\(res)x\(res)_conv.", weights: p)
                if additivePosEmbed, let sp = p[pfx + "spatial_emb"] {
                    x = x + sp
                }
                skips.append(x)
                skipCh.append(cout)
            } else {
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "enc.\(res)x\(res)_down.",
                    inCh: cout, outCh: cout, up: false, down: true, attention: false,
                    numHeads: 1, adaptiveScale: false, skipScale: skipScale, eps: eps, training: training, weights: p
                )
                skips.append(x)
                skipCh.append(cout)
                if encoderType == "skip" {
                    aux = unetConv2d(aux!, prefix: pfx + "enc.\(res)x\(res)_aux_down.", down: true, weights: p)
                    x = x + unetConv2d(aux!, prefix: pfx + "enc.\(res)x\(res)_aux_skip.", weights: p)
                    skips[skips.count - 1] = x
                } else if encoderType == "residual" {
                    let resAux = unetConv2d(aux!, prefix: pfx + "enc.\(res)x\(res)_aux_residual.", down: true, fusedResample: true, weights: p)
                    x = (x + resAux) * skipScale
                    aux = x
                    skips[skips.count - 1] = x
                    caux = cout
                    _ = caux
                }
            }
            for idx in 0..<numBlocks {
                let cin = cout
                cout = modelChannels * mult
                let attn = attnResolutions.contains(res)
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "enc.\(res)x\(res)_block\(idx).",
                    inCh: cin, outCh: cout, up: false, down: false, attention: attn,
                    numHeads: 1, adaptiveScale: false, skipScale: skipScale, eps: eps, training: training, weights: p
                )
                skips.append(x)
                skipCh.append(cout)
            }
        }

        // 3. Decoder
        var decAux: MLXArray? = nil
        for (level, mult) in channelMult.enumerated().reversed() {
            let res = imgY >> level
            if level == channelMult.count - 1 {
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "dec.\(res)x\(res)_in0.",
                    inCh: cout, outCh: cout, up: false, down: false, attention: bottleneckAttention,
                    numHeads: 1, adaptiveScale: false, skipScale: skipScale, eps: eps, training: training, weights: p
                )
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "dec.\(res)x\(res)_in1.",
                    inCh: cout, outCh: cout, up: false, down: false, attention: false,
                    numHeads: 1, adaptiveScale: false, skipScale: skipScale, eps: eps, training: training, weights: p
                )
            } else {
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "dec.\(res)x\(res)_up.",
                    inCh: cout, outCh: cout, up: true, down: false, attention: false,
                    numHeads: 1, adaptiveScale: false, skipScale: skipScale, eps: eps, training: training, weights: p
                )
            }
            for idx in 0..<(numBlocks + 1) {
                let s = skips.removeLast()
                let sCh = skipCh.removeLast()
                let cin = cout + sCh
                cout = modelChannels * mult
                x = concatenated([x, s], axis: 1)
                let attn = (idx == numBlocks) && attnResolutions.contains(res)
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "dec.\(res)x\(res)_block\(idx).",
                    inCh: cin, outCh: cout, up: false, down: false, attention: attn,
                    numHeads: 1, adaptiveScale: false, skipScale: skipScale, eps: eps, training: training, weights: p
                )
            }
            if decoderType == "skip" || level == 0 {
                if decoderType == "skip" && level < channelMult.count - 1 {
                    decAux = unetConv2d(decAux!, prefix: pfx + "dec.\(res)x\(res)_aux_up.", up: true, weights: p)
                }
                let tmp = unetConv2d(
                    activate(groupNorm(x, prefix: pfx + "dec.\(res)x\(res)_aux_norm.", eps: eps, actName: nil, training: training, weights: p), name: "silu"),
                    prefix: pfx + "dec.\(res)x\(res)_aux_conv.",
                    weights: p
                )
                decAux = decAux == nil ? tmp : (tmp + decAux!)
            }
        }
        return decAux!
    }

    func forwardDhariwal(
        _ xStart: MLXArray,
        noiseLabels: MLXArray,
        classLabels: MLXArray?,
        augmentLabels: MLXArray?,
        prefix pfx: String,
        training: Bool,
        weights p: [String: MLXArray]
    ) -> MLXArray {
        let eps: Float = 1e-5
        let skipScale: Float = 1.0
        let freqs = p[pfx + "map_noise.freqs"]!
        let angles = noiseLabels.reshaped([-1, 1]) * freqs.reshaped([1, -1])
        var emb = concatenated([cos(angles), sin(angles)], axis: 1)
        if augmentDim > 0, let aug = augmentLabels {
            emb = emb + linear(aug, prefix: pfx + "map_augment.", weights: p)
        }
        emb = activate(linear(emb, prefix: pfx + "map_layer0.", weights: p), name: "silu")
        emb = linear(emb, prefix: pfx + "map_layer1.", weights: p)
        if labelDim > 0, let cls = classLabels {
            emb = emb + linear(cls, prefix: pfx + "map_label.", weights: p)
        }
        emb = activate(emb, name: "silu")

        var x = xStart
        var skips: [MLXArray] = []
        var skipCh: [Int] = []
        var cout = xStart.dim(1)
        let imgY = imgResolution[0]

        for (level, mult) in channelMult.enumerated() {
            let res = imgY >> level
            if level == 0 {
                cout = modelChannels * mult
                x = unetConv2d(x, prefix: pfx + "enc.\(res)x\(res)_conv.", weights: p)
                skips.append(x)
                skipCh.append(cout)
            } else {
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "enc.\(res)x\(res)_down.",
                    inCh: cout, outCh: cout, up: false, down: true, attention: false,
                    numHeads: max(1, cout / channelsPerHead), adaptiveScale: true, skipScale: skipScale, eps: eps, training: training, weights: p
                )
                skips.append(x)
                skipCh.append(cout)
            }
            for idx in 0..<numBlocks {
                let cin = cout
                cout = modelChannels * mult
                let attn = attnResolutions.contains(res)
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "enc.\(res)x\(res)_block\(idx).",
                    inCh: cin, outCh: cout, up: false, down: false, attention: attn,
                    numHeads: max(1, cout / channelsPerHead), adaptiveScale: true, skipScale: skipScale, eps: eps, training: training, weights: p
                )
                skips.append(x)
                skipCh.append(cout)
            }
        }

        for (level, mult) in channelMult.enumerated().reversed() {
            let res = imgY >> level
            if level == channelMult.count - 1 {
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "dec.\(res)x\(res)_in0.",
                    inCh: cout, outCh: cout, up: false, down: false, attention: true,
                    numHeads: max(1, cout / channelsPerHead), adaptiveScale: true, skipScale: skipScale, eps: eps, training: training, weights: p
                )
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "dec.\(res)x\(res)_in1.",
                    inCh: cout, outCh: cout, up: false, down: false, attention: false,
                    numHeads: max(1, cout / channelsPerHead), adaptiveScale: true, skipScale: skipScale, eps: eps, training: training, weights: p
                )
            } else {
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "dec.\(res)x\(res)_up.",
                    inCh: cout, outCh: cout, up: true, down: false, attention: false,
                    numHeads: max(1, cout / channelsPerHead), adaptiveScale: true, skipScale: skipScale, eps: eps, training: training, weights: p
                )
            }
            for idx in 0..<(numBlocks + 1) {
                let s = skips.removeLast()
                let sCh = skipCh.removeLast()
                let cin = cout + sCh
                cout = modelChannels * mult
                x = concatenated([x, s], axis: 1)
                let attn = attnResolutions.contains(res)
                x = unetBlock(
                    x, emb: emb, prefix: pfx + "dec.\(res)x\(res)_block\(idx).",
                    inCh: cin, outCh: cout, up: false, down: false, attention: attn,
                    numHeads: max(1, cout / channelsPerHead), adaptiveScale: true, skipScale: skipScale, eps: eps, training: training, weights: p
                )
            }
        }
        x = activate(groupNorm(x, prefix: pfx + "out_norm.", eps: eps, actName: nil, training: training, weights: p), name: "silu")
        return unetConv2d(x, prefix: pfx + "out_conv.", weights: p)
    }
}
