import Foundation
import MLX

/// Constructor configuration for upstream PhysicsNeMo `SwinRNN`.
public struct SwinRNNConfiguration: Codable, Equatable {
    public let imgSize: [Int]       // [T, H, W]
    public let patchSize: [Int]     // [pT, pH, pW]
    public let inChans: Int
    public let outChans: Int
    public let embedDim: Int
    public let numGroups: Int
    public let numHeads: Int
    public let windowSize: Int

    public init(
        imgSize: [Int] = [2, 721, 1440],
        patchSize: [Int] = [2, 4, 4],
        inChans: Int = 70,
        outChans: Int = 70,
        embedDim: Int = 1536,
        numGroups: Int = 32,
        numHeads: Int = 8,
        windowSize: Int = 7
    ) {
        self.imgSize = imgSize
        self.patchSize = patchSize
        self.inChans = inChans
        self.outChans = outChans
        self.embedDim = embedDim
        self.numGroups = numGroups
        self.numHeads = numHeads
        self.windowSize = windowSize
    }
}

/// Native Apple Silicon MLX Swift implementation of `SwinRNN` (CubeEmbedding, 4-level
/// shifted-window SwinTransformer encoder/decoder stages, ConvBlock down/up skip paths).
public struct SwinRNNNetwork {
    public let configuration: SwinRNNConfiguration
    public let state: [String: MLXArray]

    public init(configuration c: SwinRNNConfiguration, state: [String: MLXArray]) throws {
        guard c.imgSize.count == 3, c.patchSize.count == 3,
              c.embedDim.isMultiple(of: c.numHeads),
              c.embedDim.isMultiple(of: c.numGroups) else {
            throw TrainingError("Invalid SwinRNN configuration")
        }
        for (k, v) in state {
            guard v.dtype == .float32, isFinite(v).all().item(Bool.self) else {
                throw TrainingError("Invalid SwinRNN tensor: " + k)
            }
        }
        self.configuration = c
        self.state = state
    }

    public init(contentsOf url: URL) throws {
        let (arrays, meta) = try loadArraysAndMetadata(url: url)
        guard meta["schema"] == "PhysicsNeMo.SwinRNN.1", let cfg = meta["configuration"] else {
            throw TrainingError("Expected a SwinRNN safetensors checkpoint")
        }
        let decoded = try JSONDecoder().decode(SwinRNNConfiguration.self, from: Data(cfg.utf8))
        try self.init(configuration: decoded, state: arrays)
    }

    public func save(to file: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: state, metadata: ["schema": "PhysicsNeMo.SwinRNN.1", "configuration": cfg])
            .write(to: file, options: .atomic)
    }

    public func callAsFunction(_ x: MLXArray, replacing overrides: [String: MLXArray] = [:]) throws -> MLXArray {
        let c = configuration
        guard x.ndim == 5, x.dim(1) == c.inChans,
              x.dim(2) == c.imgSize[0], x.dim(3) == c.imgSize[1], x.dim(4) == c.imgSize[2] else {
            throw TrainingError("Invalid SwinRNN input shape")
        }
        let p = overrides.isEmpty ? state : state.merging(overrides) { _, r in r }
        return c.forward(x, weights: p)
    }
}

private extension SwinRNNConfiguration {
    func linear(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        var y = x.matmul(p[prefix + "weight"]!.transposed())
        if let b = p[prefix + "bias"] {
            y = y + b
        }
        return y
    }

    func layerNorm(_ x: MLXArray, prefix: String, eps: Float = 1e-5, weights p: [String: MLXArray]) -> MLXArray {
        MLXFast.layerNorm(x, weight: p[prefix + "weight"]!, bias: p[prefix + "bias"]!, eps: eps)
    }

    func groupNorm(_ x: MLXArray, groups: Int, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        let b = x.dim(0), c = x.dim(1), h = x.dim(2), w = x.dim(3)
        let g = x.reshaped([b, groups, (c / groups) * h * w])
        let mean = g.mean(axis: 2, keepDims: true)
        let diff = g - mean
        let variance = (diff * diff).mean(axis: 2, keepDims: true)
        var y = (diff * rsqrt(variance + Float(1e-5))).reshaped([b, c, h, w])
        if let wt = p[prefix + "weight"] { y = y * wt.reshaped([1, c, 1, 1]) }
        if let bi = p[prefix + "bias"] { y = y + bi.reshaped([1, c, 1, 1]) }
        return y
    }

    func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }
    func gelu(_ x: MLXArray) -> MLXArray { Float(0.5) * x * (Float(1.0) + erf(x * Float(1.0 / sqrt(2.0)))) }

    func conv2dNCHW(_ x: MLXArray, prefix: String, stride: Int, pad: Int, weights p: [String: MLXArray]) -> MLXArray {
        let xNHWC = x.transposed(0, 2, 3, 1)
        let wOHWI = p[prefix + "weight"]!.transposed(0, 2, 3, 1)
        var y = MLX.conv2d(xNHWC, wOHWI, stride: [stride, stride], padding: [pad, pad]).transposed(0, 3, 1, 2)
        if let b = p[prefix + "bias"] {
            y = y + b.reshaped([1, -1, 1, 1])
        }
        return y
    }

    func convTranspose2d2x(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        // PyTorch ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2): weight (C_in, C_out, 2, 2)
        let b = x.dim(0), cIn = x.dim(1), h = x.dim(2), w = x.dim(3)
        let wt = p[prefix + "weight"]!
        let cOut = wt.dim(1)
        let flat = x.transposed(0, 2, 3, 1).reshaped([b, h * w, cIn])
        var y = flat.matmul(wt.reshaped([cIn, cOut * 4]))
            .reshaped([b, h, w, cOut, 2, 2])
            .transposed(0, 3, 1, 4, 2, 5)
            .reshaped([b, cOut, h * 2, w * 2])
        if let bi = p[prefix + "bias"] {
            y = y + bi.reshaped([1, cOut, 1, 1])
        }
        return y
    }

    func convBlock(_ x: MLXArray, prefix: String, groups: Int, upsample: Int, weights p: [String: MLXArray]) -> MLXArray {
        let h0: MLXArray
        if upsample == 1 {
            h0 = convTranspose2d2x(x, prefix: prefix + "conv.", weights: p)
        } else if upsample == -1 {
            h0 = conv2dNCHW(x, prefix: prefix + "conv.", stride: 2, pad: 1, weights: p)
        } else {
            h0 = conv2dNCHW(x, prefix: prefix + "conv.", stride: 1, pad: 1, weights: p)
        }
        var h = h0
        // num_residuals = 2: b.0 (conv), b.1 (gn), b.2 (silu), b.3 (conv), b.4 (gn), b.5 (silu)
        h = silu(groupNorm(conv2dNCHW(h, prefix: prefix + "b.0.", stride: 1, pad: 1, weights: p), groups: groups, prefix: prefix + "b.1.", weights: p))
        h = silu(groupNorm(conv2dNCHW(h, prefix: prefix + "b.3.", stride: 1, pad: 1, weights: p), groups: groups, prefix: prefix + "b.4.", weights: p))
        return h + h0
    }

    func cubeEmbedding(_ x: MLXArray, weights p: [String: MLXArray]) -> MLXArray {
        // x: (B, C, T, H, W), proj: Conv3d(C, embedDim, kernel=patchSize, stride=patchSize)
        let b = x.dim(0), c = x.dim(1), t = x.dim(2), h = x.dim(3), w = x.dim(4)
        let pt = patchSize[0], ph = patchSize[1], pw = patchSize[2]
        let nt = t / pt, nh = h / ph, nw = w / pw
        let patches = x.reshaped([b, c, nt, pt, nh, ph, nw, pw])
            .transposed(0, 2, 4, 6, 1, 3, 5, 7)
            .reshaped([b, nt * nh * nw, c * pt * ph * pw])
        let wProj = p["cube_embedding.proj.weight"]!.reshaped([embedDim, -1])
        var y = patches.matmul(wProj.transposed()) + p["cube_embedding.proj.bias"]!
        y = layerNorm(y, prefix: "cube_embedding.norm.", weights: p)
        return y.transposed(0, 2, 1).reshaped([b, embedDim, nt, nh, nw])
    }

    func cyclicRoll2D(_ x: MLXArray, shiftH: Int, shiftW: Int) -> MLXArray {
        // x: (B, H, W, C)
        let h = x.dim(1), w = x.dim(2)
        var y = x
        if shiftH != 0 {
            let s = ((shiftH % h) + h) % h
            let split = h - s
            y = concatenated([y[0..., split..<h, 0..., 0...], y[0..., 0..<split, 0..., 0...]], axis: 1)
        }
        if shiftW != 0 {
            let s = ((shiftW % w) + w) % w
            let split = w - s
            y = concatenated([y[0..., 0..., split..<w, 0...], y[0..., 0..., 0..<split, 0...]], axis: 2)
        }
        return y
    }

    func relativePositionIndex(wh: Int, ww: Int) -> MLXArray {
        var flat: [Int32] = []
        flat.reserveCapacity(wh * ww * wh * ww)
        let coords: [(Int, Int)] = (0..<wh).flatMap { r in (0..<ww).map { c in (r, c) } }
        for (r1, c1) in coords {
            for (r2, c2) in coords {
                let dr = r1 - r2 + (wh - 1)
                let dc = c1 - c2 + (ww - 1)
                flat.append(Int32(dr * (2 * ww - 1) + dc))
            }
        }
        return MLXArray(flat)
    }

    func buildAttnMask(h: Int, w: Int, wh: Int, ww: Int, sh: Int, sw: Int) -> MLXArray {
        var imgMask = [Int](repeating: 0, count: h * w)
        let hSlices = [0..<(h - wh), (h - wh)..<(h - sh), (h - sh)..<h]
        let wSlices = [0..<(w - ww), (w - ww)..<(w - sw), (w - sw)..<w]
        var cnt = 0
        for hs in hSlices {
            for ws in wSlices {
                for r in hs {
                    for c in ws {
                        imgMask[r * w + c] = cnt
                    }
                }
                cnt += 1
            }
        }
        let nWh = h / wh, nWw = w / ww
        let nWin = nWh * nWw
        let area = wh * ww
        var maskVals = [Float](repeating: 0, count: nWin * area * area)
        for wr in 0..<nWh {
            for wc in 0..<nWw {
                let winIdx = wr * nWw + wc
                var winLabels = [Int](repeating: 0, count: area)
                for r in 0..<wh {
                    for c in 0..<ww {
                        winLabels[r * ww + c] = imgMask[(wr * wh + r) * w + (wc * ww + c)]
                    }
                }
                let base = winIdx * area * area
                for i in 0..<area {
                    for j in 0..<area {
                        if winLabels[i] != winLabels[j] {
                            maskVals[base + i * area + j] = -100.0
                        }
                    }
                }
            }
        }
        return MLXArray(maskVals, [nWin, area, area])
    }

    func swinStage(_ xIn: MLXArray, prefix: String, depth: Int, weights p: [String: MLXArray]) -> MLXArray {
        let b = xIn.dim(0), c = xIn.dim(1), origH = xIn.dim(2), origW = xIn.dim(3)
        // get_pad2d(input_resolution, (windowSize, windowSize))
        let padH = (windowSize - (origH % windowSize)) % windowSize
        let padW = (windowSize - (origW % windowSize)) % windowSize
        let padTop = padH / 2, padBottom = padH - padTop
        let padLeft = padW / 2, padRight = padW - padLeft

        var x = xIn
        if padH > 0 || padW > 0 {
            x = padded(x, widths: [IntOrPair(0), IntOrPair(0), IntOrPair((padTop, padBottom)), IntOrPair((padLeft, padRight))])
        }
        let h = x.dim(2), w = x.dim(3)
        var feat = x.transposed(0, 2, 3, 1) // (B, H, W, C)

        let wh = min(windowSize, h), ww = min(windowSize, w)
        let area = wh * ww
        let headDim = embedDim / numHeads
        let scale = Float(1.0 / sqrt(Double(headDim)))
        let relIdx = relativePositionIndex(wh: wh, ww: ww)

        for i in 0..<depth {
            let bp = prefix + "layer.blocks.\(i)."
            let sh = (i % 2 == 1 && h > wh) ? (wh / 2) : 0
            let sw = (i % 2 == 1 && w > ww) ? (ww / 2) : 0

            // 1. Attention block
            var hNorm = layerNorm(feat, prefix: bp + "norm1.", weights: p)
            if sh > 0 || sw > 0 {
                hNorm = cyclicRoll2D(hNorm, shiftH: -sh, shiftW: -sw)
            }
            let nWh = h / wh, nWw = w / ww, nWin = nWh * nWw
            let xWin = hNorm.reshaped([b, nWh, wh, nWw, ww, c])
                .transposed(0, 1, 3, 2, 4, 5)
                .reshaped([b * nWin, area, c])

            let qkv = linear(xWin, prefix: bp + "attn.qkv.", weights: p)
                .reshaped([b * nWin, area, 3, numHeads, headDim])
                .transposed(2, 0, 3, 1, 4) // (3, B*nWin, numHeads, area, headDim)
            let q = qkv[0] * scale
            let k = qkv[1]
            let v = qkv[2]
            var scores = q.matmul(k.transposed(0, 1, 3, 2)) // (B*nWin, numHeads, area, area)

            let rpbTable = p[bp + "attn.relative_position_bias_table"]! // ((2wh-1)*(2ww-1), numHeads)
            let rpb = rpbTable.take(relIdx, axis: 0)
                .reshaped([area, area, numHeads])
                .transposed(2, 0, 1)
                .reshaped([1, numHeads, area, area])
            scores = scores + rpb
            if sh > 0 || sw > 0 {
                let mask = buildAttnMask(h: h, w: w, wh: wh, ww: ww, sh: sh, sw: sw)
                    .reshaped([1, nWin, 1, area, area])
                scores = (scores.reshaped([b, nWin, numHeads, area, area]) + mask)
                    .reshaped([b * nWin, numHeads, area, area])
            }
            let attnOut = softmax(scores, axis: -1).matmul(v)
                .transposed(0, 2, 1, 3)
                .reshaped([b * nWin, area, c])
            let projOut = linear(attnOut, prefix: bp + "attn.proj.", weights: p)

            var merged = projOut.reshaped([b, nWh, nWw, wh, ww, c])
                .transposed(0, 1, 3, 2, 4, 5)
                .reshaped([b, h, w, c])
            if sh > 0 || sw > 0 {
                merged = cyclicRoll2D(merged, shiftH: sh, shiftW: sw)
            }
            feat = feat + merged

            // 2. MLP block
            let flat = feat.reshaped([b, h * w, c])
            let n2 = layerNorm(flat, prefix: bp + "norm2.", weights: p)
            let m1 = gelu(linear(n2, prefix: bp + "mlp.fc1.", weights: p))
            let m2 = linear(m1, prefix: bp + "mlp.fc2.", weights: p)
            feat = (flat + m2).reshaped([b, h, w, c])
        }

        var out = feat.transposed(0, 3, 1, 2) // (B, C, H, W)
        if padH > 0 || padW > 0 {
            out = out[0..<b, 0..<c, padTop..<(h - padBottom), padLeft..<(w - padRight)]
        }
        return out
    }

    func forward(_ x: MLXArray, weights p: [String: MLXArray]) -> MLXArray {
        let b = x.dim(0), cIn = x.dim(1), t = x.dim(2)
        let xT = x[0..<b, 0..<cIn, t - 1, 0..., 0...] // (B, C_in, H, W)

        let embedded = cubeEmbedding(x, weights: p).squeezed(axis: 2) // (B, E, H, W)
        var h1 = swinStage(embedded, prefix: "swin_block1.", depth: 2, weights: p)
        let d1 = convBlock(h1, prefix: "down1.", groups: numGroups, upsample: -1, weights: p)
        var h2 = swinStage(d1, prefix: "swin_block2.", depth: 2, weights: p)
        let d2 = convBlock(h2, prefix: "down2.", groups: numGroups, upsample: -1, weights: p)
        var h3 = swinStage(d2, prefix: "swin_block3.", depth: 2, weights: p)
        let d3 = convBlock(h3, prefix: "down3.", groups: numGroups, upsample: -1, weights: p)
        var h4 = swinStage(d3, prefix: "swin_block4.", depth: 2, weights: p)

        func decodeLevel(_ xCur: MLXArray, _ hCur: MLXArray, projKey: String, decKey: String) -> MLXArray {
            let lh = xCur.dim(2), lw = xCur.dim(3)
            let cat = concatenated(
                [xCur.reshaped([b, cIn, lh * lw]), hCur.reshaped([b, embedDim, lh * lw])],
                axis: 1
            ).transposed(0, 2, 1) // (B, HW, C_in + E)
            let projected = linear(cat, prefix: projKey, weights: p)
                .transposed(0, 2, 1)
                .reshaped([b, embedDim, lh, lw])
            return hCur + swinStage(projected, prefix: decKey, depth: 12, weights: p)
        }

        h1 = decodeLevel(xT, h1, projKey: "lin_proj1.", decKey: "swin_decoder1.")
        let x2T = convBlock(xT, prefix: "down1x.", groups: inChans, upsample: -1, weights: p)
        h2 = decodeLevel(x2T, h2, projKey: "lin_proj2.", decKey: "swin_decoder2.")
        let x3T = convBlock(x2T, prefix: "down2x.", groups: inChans, upsample: -1, weights: p)
        h3 = decodeLevel(x3T, h3, projKey: "lin_proj3.", decKey: "swin_decoder3.")
        let x4T = convBlock(x3T, prefix: "down3x.", groups: inChans, upsample: -1, weights: p)
        h4 = decodeLevel(x4T, h4, projKey: "lin_proj4.", decKey: "swin_decoder4.")

        let h4Up = convBlock(h4, prefix: "up3x.", groups: numGroups, upsample: 1, weights: p)
        let h3Up = convBlock(concatenated([h3, h4Up], axis: 1), prefix: "up2x.", groups: numGroups, upsample: 1, weights: p)
        let h2Up = convBlock(concatenated([h2, h3Up], axis: 1), prefix: "up1x.", groups: numGroups, upsample: 1, weights: p)
        let h1Up = convBlock(concatenated([h1, h2Up], axis: 1), prefix: "pred.", groups: outChans, upsample: 0, weights: p)
        return xT + h1Up
    }
}
