import Foundation
import MLX

/// Constructor configuration for upstream PhysicsNeMo `FIGConvUNet` (trainable MLX Swift port).
public struct FIGConvUNetConfiguration: Codable, Equatable {
    public let inChannels: Int
    public let outChannels: Int
    public let kernelSize: Int
    public let hiddenChannels: [Int]
    public let numLevels: Int
    public let aabbMin: [Float]
    public let aabbMax: [Float]
    public let resolutions: [[Int]]      // 3 factorized grids, e.g. [[2,4,4],[4,2,4],[4,4,2]]
    public let memoryFormats: [String]   // ["b_xc_y_z", "b_yc_x_z", "b_zc_x_y"]
    public let posEncodeDim: Int
    public let vertexDataRange: Float
    public let relPosDataRange: Float
    public let useScalarOutput: Bool
    public let poolingLayers: [Int]

    public init(
        inChannels: Int,
        outChannels: Int,
        kernelSize: Int = 3,
        hiddenChannels: [Int],
        numLevels: Int = 1,
        aabbMin: [Float] = [-1, -1, -1],
        aabbMax: [Float] = [1, 1, 1],
        resolutions: [[Int]],
        memoryFormats: [String] = ["b_xc_y_z", "b_yc_x_z", "b_zc_x_y"],
        posEncodeDim: Int = 8,
        vertexDataRange: Float = 2.0,
        relPosDataRange: Float = 4.0,
        useScalarOutput: Bool = true,
        poolingLayers: [Int] = [0]
    ) {
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.kernelSize = kernelSize
        self.hiddenChannels = hiddenChannels
        self.numLevels = numLevels
        self.aabbMin = aabbMin
        self.aabbMax = aabbMax
        self.resolutions = resolutions
        self.memoryFormats = memoryFormats
        self.posEncodeDim = posEncodeDim
        self.vertexDataRange = vertexDataRange
        self.relPosDataRange = relPosDataRange
        self.useScalarOutput = useScalarOutput
        self.poolingLayers = poolingLayers
    }
}

/// Native Apple Silicon MLX Swift trainable implementation of `FIGConvUNet`
/// (VerticesToPointFeatures sinusoidal encoder, PointFeatureConv over padded neighbor tables,
/// factorized 2D-channel-folded grid U-Net with trilinear inter-grid communication,
/// scalar drag/pooling head, and additive+multiplicative GridFeatureGroupToPoint fusion).
public struct FIGConvUNetNetwork {
    public let configuration: FIGConvUNetConfiguration
    public let state: [String: MLXArray]

    public init(configuration c: FIGConvUNetConfiguration, state: [String: MLXArray]) throws {
        guard c.resolutions.count == 3, c.memoryFormats.count == 3, c.numLevels >= 1 else {
            throw TrainingError("Invalid FIGConvUNet configuration")
        }
        for (k, v) in state {
            guard v.dtype == .float32, isFinite(v).all().item(Bool.self) else {
                throw TrainingError("Invalid FIGConvUNet tensor: " + k)
            }
        }
        self.configuration = c
        self.state = state
    }

    public init(contentsOf url: URL) throws {
        let (arrays, meta) = try loadArraysAndMetadata(url: url)
        guard meta["schema"] == "PhysicsNeMo.FIGConvUNet.1", let cfg = meta["configuration"] else {
            throw TrainingError("Expected a FIGConvUNet safetensors checkpoint")
        }
        let decoded = try JSONDecoder().decode(FIGConvUNetConfiguration.self, from: Data(cfg.utf8))
        try self.init(configuration: decoded, state: arrays)
    }

    public func save(to file: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: state, metadata: ["schema": "PhysicsNeMo.FIGConvUNet.1", "configuration": cfg])
            .write(to: file, options: .atomic)
    }

    public func callAsFunction(
        vertices: MLXArray,
        p2gTables: [MLXArray],
        g2pTables: [MLXArray],
        gridVertices: [MLXArray],
        gridInitFeatures: [MLXArray],
        replacing overrides: [String: MLXArray] = [:]
    ) throws -> (fields: MLXArray, scalar: MLXArray?) {
        let c = configuration
        let p = overrides.isEmpty ? state : state.merging(overrides) { _, r in r }
        return c.forward(
            vertices: vertices,
            p2gTables: p2gTables,
            g2pTables: g2pTables,
            gridVertices: gridVertices,
            gridInitFeatures: gridInitFeatures,
            weights: p
        )
    }
}

private extension FIGConvUNetConfiguration {
    func gelu(_ x: MLXArray) -> MLXArray {
        Float(0.5) * x * (Float(1.0) + erf(x * Float(1.0 / sqrt(2.0))))
    }

    func linear(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        var y = x.matmul(p[prefix + "weight"]!.transposed())
        if let b = p[prefix + "bias"] { y = y + b }
        return y
    }

    func layerNorm(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        MLXFast.layerNorm(x, weight: p[prefix + "weight"]!, bias: p[prefix + "bias"]!, eps: 1e-5)
    }

    func layerNorm2d(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        // LayerNorm2d normalizes along channel dim=1 of (B, C, H, W)
        let nhwc = x.transposed(0, 2, 3, 1)
        let normed = layerNorm(nhwc, prefix: prefix, weights: p)
        return normed.transposed(0, 3, 1, 2)
    }

    func sinusoidalEncode(_ x: MLXArray, numChannels: Int, dataRange: Float) -> MLXArray {
        // x: (..., 3) -> (..., 3 * numChannels)
        let half = numChannels / 2
        let exps = MLXArray((0..<half).map { Float(pow(2.0, Double($0))) })
        let freqs = (Float(2.0 * Double.pi) / dataRange) * exps // (half,)
        let shapePrefix = Array(x.shape)
        let scaled = x.reshaped(shapePrefix + [1]) * freqs.reshaped(Array(repeating: 1, count: shapePrefix.count) + [half])
        let cat = concatenated([cos(scaled), sin(scaled)], axis: -1) // (..., 3, numChannels)
        return cat.reshaped(Array(shapePrefix.dropLast()) + [shapePrefix.last! * numChannels])
    }

    func mlpBlock(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        // fc1 -> norm1 -> gelu -> fc2 -> norm2 -> + shortcut(x) -> gelu
        let h1 = gelu(layerNorm(linear(x, prefix: prefix + "fc1.", weights: p), prefix: prefix + "norm1.", weights: p))
        let h2 = layerNorm(linear(h1, prefix: prefix + "fc2.", weights: p), prefix: prefix + "norm2.", weights: p)
        let sc: MLXArray
        if p[prefix + "shortcut.weight"] != nil {
            sc = linear(x, prefix: prefix + "shortcut.", weights: p)
        } else {
            sc = x
        }
        return gelu(h2 + sc)
    }

    func pointFeatureConv(
        inVerts: MLXArray,
        inFeats: MLXArray,
        outVerts: MLXArray,
        outFeats: MLXArray,
        table: MLXArray,
        prefix: String,
        posRange: Float,
        weights p: [String: MLXArray]
    ) -> MLXArray {
        // inVerts: (1, N_in, 3), inFeats: (1, N_in, C_in)
        // outVerts: (1, N_out, 3), outFeats: (1, N_out, C_self), table: (N_out, K) Int32
        let nOut = table.dim(0), k = table.dim(1)
        let valid = (table .>= Int32(0)).asType(.float32).reshaped([nOut, k, 1])
        let safe = maximum(table, MLXArray(Int32(0))).reshaped([nOut * k])

        let cIn = inFeats.dim(2), cSelf = outFeats.dim(2)
        let repIn = inFeats[0].take(safe, axis: 0).reshaped([nOut, k, cIn])
        let selfF = broadcast(outFeats[0].reshaped([nOut, 1, cSelf]), to: [nOut, k, cSelf])
        let inV = inVerts[0].take(safe, axis: 0).reshaped([nOut, k, 3])
        let outV = broadcast(outVerts[0].reshaped([nOut, 1, 3]), to: [nOut, k, 3])
        let rel = (inV - outV).reshaped([nOut * k, 3])
        let pe = sinusoidalEncode(rel, numChannels: posEncodeDim, dataRange: posRange).reshaped([nOut, k, 3 * posEncodeDim])

        let edge = concatenated([repIn, selfF, pe], axis: -1).reshaped([nOut * k, cIn + cSelf + 3 * posEncodeDim])
        let ef = mlpBlock(edge, prefix: prefix + "edge_transform_mlp.", weights: p)
            .reshaped([nOut, k, -1]) * valid
        let denom = maximum(valid.sum(axis: 1), MLXArray(Float(1.0)))
        let reduced = ef.sum(axis: 1) / denom
        let out = mlpBlock(reduced, prefix: prefix + "out_transform_mlp.", weights: p)
        return out.reshaped([1, nOut, -1])
    }

    func toCompressed4D(_ x5d: MLXArray, format: String) -> MLXArray {
        // x5d: (B, X, Y, Z, C)
        let b = x5d.dim(0), gx = x5d.dim(1), gy = x5d.dim(2), gz = x5d.dim(3), c = x5d.dim(4)
        switch format {
        case "b_xc_y_z":
            return x5d.transposed(0, 1, 4, 2, 3).reshaped([b, gx * c, gy, gz])
        case "b_yc_x_z":
            return x5d.transposed(0, 2, 4, 1, 3).reshaped([b, gy * c, gx, gz])
        case "b_zc_x_y":
            return x5d.transposed(0, 3, 4, 1, 2).reshaped([b, gz * c, gx, gy])
        default:
            return x5d.transposed(0, 1, 4, 2, 3).reshaped([b, gx * c, gy, gz])
        }
    }

    func toBCXYZ(_ x4d: MLXArray, format: String, compressedDim: Int) -> MLXArray {
        // x4d: (B, compressedDim*C, H2, W2) -> (B, C, X, Y, Z)
        let b = x4d.dim(0), ch = x4d.dim(1), h2 = x4d.dim(2), w2 = x4d.dim(3)
        let c = ch / compressedDim
        switch format {
        case "b_xc_y_z":
            return x4d.reshaped([b, compressedDim, c, h2, w2]).transposed(0, 2, 1, 3, 4) // (B, C, X, Y, Z)
        case "b_yc_x_z":
            return x4d.reshaped([b, compressedDim, c, h2, w2]).transposed(0, 2, 3, 1, 4) // (B, C, X, Y, Z)
        case "b_zc_x_y":
            return x4d.reshaped([b, compressedDim, c, h2, w2]).transposed(0, 2, 3, 4, 1) // (B, C, X, Y, Z)
        default:
            return x4d.reshaped([b, compressedDim, c, h2, w2]).transposed(0, 2, 1, 3, 4)
        }
    }

    func fromBCXYZTo4D(_ x5d: MLXArray, format: String) -> MLXArray {
        // x5d: (B, C, X, Y, Z)
        let b = x5d.dim(0), c = x5d.dim(1), gx = x5d.dim(2), gy = x5d.dim(3), gz = x5d.dim(4)
        switch format {
        case "b_xc_y_z":
            return x5d.transposed(0, 2, 1, 3, 4).reshaped([b, gx * c, gy, gz])
        case "b_yc_x_z":
            return x5d.transposed(0, 3, 1, 2, 4).reshaped([b, gy * c, gx, gz])
        case "b_zc_x_y":
            return x5d.transposed(0, 4, 1, 2, 3).reshaped([b, gz * c, gx, gy])
        default:
            return x5d.transposed(0, 2, 1, 3, 4).reshaped([b, gx * c, gy, gz])
        }
    }

    func compressedAxisSize(format: String, res: [Int]) -> Int {
        switch format {
        case "b_xc_y_z": return res[0]
        case "b_yc_x_z": return res[1]
        case "b_zc_x_y": return res[2]
        default: return res[0]
        }
    }

    func gridSample3D(inp: MLXArray, grid: MLXArray) -> MLXArray {
        // inp: (1, C, D, H, W), grid: (1, Do, Ho, Wo, 3) with (x->W, y->H, z->D), align_corners=True
        let c = inp.dim(1), d = inp.dim(2), h = inp.dim(3), w = inp.dim(4)
        let do_ = grid.dim(1), ho = grid.dim(2), wo = grid.dim(3)
        let gx = grid[0, 0..., 0..., 0..., 0]
        let gy = grid[0, 0..., 0..., 0..., 1]
        let gz = grid[0, 0..., 0..., 0..., 2]

        let ix = (gx + Float(1.0)) * Float(0.5) * Float(w - 1)
        let iy = (gy + Float(1.0)) * Float(0.5) * Float(h - 1)
        let iz = (gz + Float(1.0)) * Float(0.5) * Float(d - 1)

        let ix0 = floor(ix).asType(.int32), ix1 = ix0 + Int32(1)
        let iy0 = floor(iy).asType(.int32), iy1 = iy0 + Int32(1)
        let iz0 = floor(iz).asType(.int32), iz1 = iz0 + Int32(1)

        let dx = ix - ix0.asType(.float32), wx0 = Float(1.0) - dx, wx1 = dx
        let dy = iy - iy0.asType(.float32), wy0 = Float(1.0) - dy, wy1 = dy
        let dz = iz - iz0.asType(.float32), wz0 = Float(1.0) - dz, wz1 = dz

        let flatInp = inp[0].reshaped([c, d * h * w]) // (C, DHW)
        var acc: MLXArray? = nil
        for (zi, wz) in [(iz0, wz0), (iz1, wz1)] {
            let vz = (zi .>= Int32(0)) .&& (zi .< Int32(d))
            let zc = clip(zi, min: Int32(0), max: Int32(d - 1))
            for (yi, wy) in [(iy0, wy0), (iy1, wy1)] {
                let vy = vz .&& (yi .>= Int32(0)) .&& (yi .< Int32(h))
                let yc = clip(yi, min: Int32(0), max: Int32(h - 1))
                for (xi, wx) in [(ix0, wx0), (ix1, wx1)] {
                    let valid = (vy .&& (xi .>= Int32(0)) .&& (xi .< Int32(w))).asType(.float32)
                    let xc = clip(xi, min: Int32(0), max: Int32(w - 1))
                    let lin = ((zc * Int32(h) + yc) * Int32(w) + xc).reshaped([-1])
                    let vals = flatInp.take(lin, axis: 1).reshaped([1, c, do_, ho, wo])
                    let wt = (wz * wy * wx * valid).reshaped([1, 1, do_, ho, wo])
                    let term = vals * wt
                    acc = acc == nil ? term : (acc! + term)
                }
            }
        }
        return acc!
    }

    func conv2d(_ x: MLXArray, prefix: String, stride: Int, pad: Int, weights p: [String: MLXArray]) -> MLXArray {
        let xNHWC = x.transposed(0, 2, 3, 1)
        let wOHWI = p[prefix + "weight"]!.transposed(0, 2, 3, 1)
        var y = MLX.conv2d(xNHWC, wOHWI, stride: [stride, stride], padding: [pad, pad]).transposed(0, 3, 1, 2)
        if let b = p[prefix + "bias"] { y = y + b.reshaped([1, -1, 1, 1]) }
        return y
    }

    func convTranspose2d(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        let b = x.dim(0), cIn = x.dim(1), h = x.dim(2), w = x.dim(3)
        let wt = p[prefix + "weight"]! // (C_in, C_out, 2, 2)
        let cOut = wt.dim(1)
        let flat = x.transposed(0, 2, 3, 1).reshaped([b, h * w, cIn])
        var y = flat.matmul(wt.reshaped([cIn, cOut * 4]))
            .reshaped([b, h, w, cOut, 2, 2])
            .transposed(0, 3, 1, 4, 2, 5)
            .reshaped([b, cOut, h * 2, w * 2])
        if let bi = p[prefix + "bias"] { y = y + bi.reshaped([1, cOut, 1, 1]) }
        return y
    }

    func gridConv2dBlock(_ x: MLXArray, prefix: String, isUp: Bool, weights p: [String: MLXArray]) -> MLXArray {
        let pad1 = (kernelSize - 1) / 2
        let h1: MLXArray
        if isUp {
            h1 = convTranspose2d(x, prefix: prefix + "conv1.conv.", weights: p)
        } else {
            h1 = conv2d(x, prefix: prefix + "conv1.conv.", stride: 2, pad: pad1, weights: p)
        }
        let h1n = gelu(layerNorm2d(h1, prefix: prefix + "norm1.feature_transform.", weights: p))
        let h2 = conv2d(h1n, prefix: prefix + "conv2.conv.", stride: 1, pad: pad1, weights: p)
        let h2n = layerNorm2d(h2, prefix: prefix + "norm2.feature_transform.", weights: p)

        let sc: MLXArray
        if isUp {
            sc = convTranspose2d(x, prefix: prefix + "shortcut.conv.", weights: p)
        } else {
            sc = conv2d(x, prefix: prefix + "shortcut.conv.", stride: 2, pad: 0, weights: p)
        }
        return h2n + sc
    }

    func makeNormalizedGridCoords(shape5d: [Int]) -> MLXArray {
        // shape5d: (B, C, X, Y, Z) -> normalized [-1, 1] grid in (B, X, Y, Z, 3) with (x, y, z)
        // Note: PyTorch FIGConvUNet vertices linspace over [aabbMin, aabbMax], normalized back to [-1, 1]
        // and passed directly to grid_sample (which interprets grid[..., 0]=W(z), 1=H(y), 2=D(x) in PyTorch!
        // Wait: in IntraComm, vertices[..., 0] is x in [-1,1], [..., 1] is y, [..., 2] is z, passed AS-IS!)
        let b = shape5d[0], gx = shape5d[2], gy = shape5d[3], gz = shape5d[4]
        let lx = gx == 1 ? MLXArray([Float(0)]) : MLXArray.linspace(Float(-1), Float(1), count: gx)
        let ly = gy == 1 ? MLXArray([Float(0)]) : MLXArray.linspace(Float(-1), Float(1), count: gy)
        let lz = gz == 1 ? MLXArray([Float(0)]) : MLXArray.linspace(Float(-1), Float(1), count: gz)
        let vx = broadcast(lx.reshaped([1, gx, 1, 1, 1]), to: [b, gx, gy, gz, 1])
        let vy = broadcast(ly.reshaped([1, 1, gy, 1, 1]), to: [b, gx, gy, gz, 1])
        let vz = broadcast(lz.reshaped([1, 1, 1, gz, 1]), to: [b, gx, gy, gz, 1])
        return concatenated([vx, vy, vz], axis: -1)
    }

    func intraCommSum(_ grids4d: [MLXArray], weights p: [String: MLXArray]) -> [MLXArray] {
        var orig5d: [MLXArray] = []
        var normGrids: [MLXArray] = []
        for i in 0..<3 {
            let comp = compressedAxisSize(format: memoryFormats[i], res: resolutions[i])
            let g5 = toBCXYZ(grids4d[i], format: memoryFormats[i], compressedDim: comp)
            orig5d.append(g5)
            normGrids.append(makeNormalizedGridCoords(shape5d: g5.shape))
        }
        var out4d: [MLXArray] = []
        for i in 0..<3 {
            var acc = orig5d[i]
            for j in 0..<3 where j != i {
                acc = acc + gridSample3D(inp: orig5d[j], grid: normGrids[i])
            }
            out4d.append(gelu(fromBCXYZTo4D(acc, format: memoryFormats[i])))
        }
        return out4d
    }

    func forward(
        vertices: MLXArray,
        p2gTables: [MLXArray],
        g2pTables: [MLXArray],
        gridVertices: [MLXArray],
        gridInitFeatures: [MLXArray],
        weights p: [String: MLXArray]
    ) -> (fields: MLXArray, scalar: MLXArray?) {
        // 1. VerticesToPointFeatures: SinusoidalEncoding(data_range=vertexDataRange) -> LinearBlock(weight, LN, GELU)
        let vEnc = sinusoidalEncode(vertices, numChannels: posEncodeDim, dataRange: vertexDataRange)
        let pfFeat = gelu(layerNorm(
            linear(vEnc, prefix: "vertex_to_point_features.mlp.layers.0.block.0.", weights: p),
            prefix: "vertex_to_point_features.mlp.layers.0.block.1.",
            weights: p
        ))

        // 2. point_feature_to_grids (3 factorized grids)
        var grids0: [MLXArray] = []
        for i in 0..<3 {
            let res = resolutions[i]
            let gFeatFlat = pointFeatureConv(
                inVerts: vertices,
                inFeats: pfFeat,
                outVerts: gridVertices[i],
                outFeats: gridInitFeatures[i],
                table: p2gTables[i],
                prefix: "point_feature_to_grids.\(i).0.conv.",
                posRange: relPosDataRange,
                weights: p
            )
            let g5d = gFeatFlat.reshaped([1, res[0], res[1], res[2], -1])
            grids0.append(toCompressed4D(g5d, format: memoryFormats[i]))
        }

        // 3. Down blocks
        var levels: [[MLXArray]] = [grids0]
        for lvl in 0..<numLevels {
            let prev = levels.last!
            var convOut: [MLXArray] = []
            for i in 0..<3 {
                convOut.append(gridConv2dBlock(prev[i], prefix: "down_blocks.\(lvl).0.convs.\(i).", isUp: false, weights: p))
            }
            levels.append(intraCommSum(convOut, weights: p))
        }

        // 4. Scalar output head (if enabled)
        var scalarOut: MLXArray? = nil
        if useScalarOutput {
            var pooledAll: [MLXArray] = []
            for (pi, layerIdx) in poolingLayers.enumerated() {
                let grp = levels[layerIdx]
                var perGrid: [MLXArray] = []
                for gi in 0..<3 {
                    let pp = "grid_pools.\(pi).pools.\(gi)."
                    let cOut = conv2d(grp[gi], prefix: pp + "conv.", stride: 1, pad: 0, weights: p)
                    let maxP = cOut.max(axes: [2, 3]) // (B, C_out)
                    perGrid.append(layerNorm(maxP, prefix: pp + "norm.", weights: p))
                }
                pooledAll.append(concatenated(perGrid, axis: -1))
            }
            var h = pooledAll.count == 1 ? pooledAll[0] : concatenated(pooledAll, axis: -1)
            // mlp.layers.0 (ResidualLinearBlock), mlp.layers.1 (ResidualLinearBlock), mlp.layers.2 (LinearBlock)
            for li in 0..<2 {
                let lp = "mlp.layers.\(li)."
                let b0 = gelu(layerNorm(linear(h, prefix: lp + "blocks.0.", weights: p), prefix: lp + "blocks.1.", weights: p))
                let b1 = layerNorm(linear(b0, prefix: lp + "blocks.3.", weights: p), prefix: lp + "blocks.4.", weights: p)
                let sc = p[lp + "shortcut.weight"] != nil ? linear(h, prefix: lp + "shortcut.", weights: p) : h
                h = gelu(b1 + sc)
            }
            let lp2 = "mlp.layers.2.block."
            h = gelu(layerNorm(linear(h, prefix: lp2 + "0.", weights: p), prefix: lp2 + "1.", weights: p))
            scalarOut = linear(h, prefix: "mlp_projection.", weights: p)
        }

        // 5. Up blocks + skip connections
        for lvl in (0..<numLevels).reversed() {
            let prev = levels[lvl + 1]
            var convOut: [MLXArray] = []
            for i in 0..<3 {
                convOut.append(gridConv2dBlock(prev[i], prefix: "up_blocks.\(lvl).0.convs.\(i).", isUp: true, weights: p))
            }
            let upGroup = intraCommSum(convOut, weights: p)
            var merged: [MLXArray] = []
            for i in 0..<3 {
                merged.append(upGroup[i] + levels[lvl][i])
            }
            levels[lvl] = merged
        }

        // 6. Convert to b_x_y_z_c and GridFeatureGroupToPoint (add + mul fusion)
        var addFeat: MLXArray? = nil
        var mulFeat: MLXArray? = nil
        for i in 0..<3 {
            let res = resolutions[i]
            let comp = compressedAxisSize(format: memoryFormats[i], res: res)
            let g5 = toBCXYZ(levels[0][i], format: memoryFormats[i], compressedDim: comp)
                .transposed(0, 2, 3, 4, 1) // (1, X, Y, Z, C)
            let gFlat = g5.reshaped([1, res[0] * res[1] * res[2], -1])
            let curr = pointFeatureConv(
                inVerts: gridVertices[i],
                inFeats: gFlat,
                outVerts: vertices,
                outFeats: pfFeat,
                table: g2pTables[i],
                prefix: "to_point.conv_list.\(i).conv.conv.",
                posRange: relPosDataRange,
                weights: p
            )
            addFeat = addFeat == nil ? curr : (addFeat! + curr)
            mulFeat = mulFeat == nil ? curr : (mulFeat! * curr)
        }

        // 7. Projection: Linear -> LayerNorm -> GELU -> Linear
        let fused = concatenated([addFeat!, mulFeat!], axis: -1)
        let pr0 = gelu(layerNorm(
            linear(fused, prefix: "projection.feature_transform.0.", weights: p),
            prefix: "projection.feature_transform.1.",
            weights: p
        ))
        let fields = linear(pr0, prefix: "projection.feature_transform.3.", weights: p)
        return (fields, scalarOut)
    }
}
