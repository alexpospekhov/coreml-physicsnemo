import Foundation
import MLX

/// Constructor configuration for upstream PhysicsNeMo `VFGNLearnedSimulator`.
public struct VFGNConfiguration: Codable, Equatable {
    public let numDimensions: Int
    public let numSeq: Int
    public let numParticleTypes: Int
    public let particleTypeEmbeddingSize: Int
    public let connectivityParam: Float
    public let latentSize: Int
    public let mlpHiddenSize: Int
    public let mlpNumHiddenLayers: Int
    public let numMessagePassingSteps: Int
    public let velocityMean: [Float]
    public let velocityStd: [Float]
    public let accelerationMean: [Float]
    public let accelerationStd: [Float]

    public init(
        numDimensions: Int = 3,
        numSeq: Int = 5,
        numParticleTypes: Int = 3,
        particleTypeEmbeddingSize: Int = 16,
        connectivityParam: Float = 0.015,
        latentSize: Int = 128,
        mlpHiddenSize: Int = 128,
        mlpNumHiddenLayers: Int = 2,
        numMessagePassingSteps: Int = 10,
        velocityMean: [Float] = [0, 0, 0],
        velocityStd: [Float] = [1, 1, 1],
        accelerationMean: [Float] = [0, 0, 0],
        accelerationStd: [Float] = [1, 1, 1]
    ) {
        self.numDimensions = numDimensions
        self.numSeq = numSeq
        self.numParticleTypes = numParticleTypes
        self.particleTypeEmbeddingSize = particleTypeEmbeddingSize
        self.connectivityParam = connectivityParam
        self.latentSize = latentSize
        self.mlpHiddenSize = mlpHiddenSize
        self.mlpNumHiddenLayers = mlpNumHiddenLayers
        self.numMessagePassingSteps = numMessagePassingSteps
        self.velocityMean = velocityMean
        self.velocityStd = velocityStd
        self.accelerationMean = accelerationMean
        self.accelerationStd = accelerationStd
    }
}

/// Native Apple Silicon MLX Swift implementation of `VFGNLearnedSimulator`
/// (particle velocity/acceleration feature encoder, 10-step residual Encode-Process-Decode GNN,
/// and inverted Euler acceleration postprocessor).
public struct VFGNNetwork {
    public let configuration: VFGNConfiguration
    public let state: [String: MLXArray]

    public init(configuration c: VFGNConfiguration, state: [String: MLXArray]) throws {
        guard c.numDimensions > 0, c.numSeq >= 3, c.numMessagePassingSteps > 0 else {
            throw TrainingError("Invalid VFGN configuration")
        }
        for (k, v) in state {
            guard v.dtype == .float32, isFinite(v).all().item(Bool.self) else {
                throw TrainingError("Invalid VFGN tensor: " + k)
            }
        }
        self.configuration = c
        self.state = state
    }

    public init(contentsOf url: URL) throws {
        let (arrays, meta) = try loadArraysAndMetadata(url: url)
        guard meta["schema"] == "PhysicsNeMo.VFGN.1", let cfg = meta["configuration"] else {
            throw TrainingError("Expected a VFGN safetensors checkpoint")
        }
        let decoded = try JSONDecoder().decode(VFGNConfiguration.self, from: Data(cfg.utf8))
        try self.init(configuration: decoded, state: arrays)
    }

    public func save(to file: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: state, metadata: ["schema": "PhysicsNeMo.VFGN.1", "configuration": cfg])
            .write(to: file, options: .atomic)
    }

    /// Forward pass returning `(predictedNormalizedAccelerations, targetNormalizedAccelerations)`.
    public func callAsFunction(
        nextPositions: MLXArray,
        positionSequenceNoise: MLXArray,
        positionSequence: MLXArray,
        senders: MLXArray,
        receivers: MLXArray,
        particleTypes: MLXArray? = nil,
        replacing overrides: [String: MLXArray] = [:]
    ) throws -> (predicted: MLXArray, target: MLXArray) {
        let c = configuration
        let p = overrides.isEmpty ? state : state.merging(overrides) { _, r in r }
        let noisy = positionSequence + positionSequenceNoise // (N, T, D)
        let nNodes = noisy.dim(0), tLen = noisy.dim(1), d = noisy.dim(2)

        // 1. EncodingFeature
        let mostRecentPos = noisy[0..<nNodes, tLen - 1, 0..<d]
        let velSeq = noisy[0..<nNodes, 1..<tLen, 0..<d] - noisy[0..<nNodes, 0..<(tLen - 1), 0..<d]
        let accSeq = velSeq[0..<nNodes, 1..<(tLen - 1), 0..<d] - velSeq[0..<nNodes, 0..<(tLen - 2), 0..<d]

        let vMean = MLXArray(c.velocityMean).reshaped([1, 1, d])
        let vStd = MLXArray(c.velocityStd).reshaped([1, 1, d])
        let aMean = MLXArray(c.accelerationMean).reshaped([1, 1, d])
        let aStd = MLXArray(c.accelerationStd).reshaped([1, 1, d])

        let normVelLast = ((velSeq - vMean) / vStd)[0..<nNodes, tLen - 2, 0..<d].reshaped([nNodes, -1])
        let normAccFlat = ((accSeq - aMean) / aStd).reshaped([nNodes, -1])

        var nodeParts: [MLXArray] = [normVelLast, normAccFlat]
        if c.numParticleTypes > 1, let pTypes = particleTypes {
            let embTable = p["embedding.weight"]!
            nodeParts.append(embTable.take(pTypes.asType(.int32), axis: 0))
        }
        let xFeat = concatenated(nodeParts, axis: -1)

        let sIdx = senders.asType(.int32)
        let rIdx = receivers.asType(.int32)
        let relDisp = (mostRecentPos.take(sIdx, axis: 0) - mostRecentPos.take(rIdx, axis: 0)) / c.connectivityParam
        let relDist = sqrt((relDisp * relDisp).sum(axis: -1, keepDims: true))
        let edgeAttr = concatenated([relDisp, relDist], axis: -1)

        // 2. EncodeProcessDecode
        // Upstream EncodingFeature returns (x, edge_attr, senders, receivers) and passes them
        // directly to EncodeProcessDecode.forward(x, edge_attr, receivers, senders).
        let gnReceivers = sIdx
        let gnSenders = rIdx

        let encNode = c.mlpNet(xFeat, prefix: "_graph_network._encoder_network.node_mlp.", layerNorm: true, weights: p)
        let encEdge = c.mlpNet(edgeAttr, prefix: "_graph_network._encoder_network.edge_mlp.", layerNorm: true, weights: p)

        var preX = encNode
        var preEdge = encEdge

        for step in 0..<c.numMessagePassingSteps {
            let sp = "_graph_network._processor_networks.\(step)."
            // Upstream InteractionNet passes node_dim=0 into EdgeBlock's use_receiver_nodes positional arg,
            // so upstream EdgeBlock concatenates [edge_attr, node_attr[senders]] only.
            let edgeIn = concatenated([preEdge, preX.take(gnSenders, axis: 0)], axis: -1)
            let diffEdge = c.mlpNet(edgeIn, prefix: sp + "_edge_block._edge_model.", layerNorm: true, weights: p)

            // NodeBlock: scatter-add received edges into receivers (exact differentiable matrix/scatter sum)
            let nEdges = diffEdge.dim(0)
            let recAgg = c.scatterAdd(src: diffEdge, index: gnReceivers, numNodes: nNodes, numEdges: nEdges)
            let nodeIn = concatenated([preX, recAgg], axis: -1)
            let diffX = c.mlpNet(nodeIn, prefix: sp + "_node_block._node_model.", layerNorm: true, weights: p)

            // Upstream VFGN adds original encoded features (encNode, encEdge) at every step!
            preX = encNode + diffX
            preEdge = encEdge + diffEdge
        }

        let predicted = c.mlpNet(preX, prefix: "_graph_network._decoder_network.mlp.", layerNorm: false, weights: p)

        // 3. Target normalized acceleration (_inverse_decoder_postprocessor)
        let mostRecentNoise = positionSequenceNoise[0..<nNodes, tLen - 1, 0..<d]
        let nextAdj = (nextPositions + mostRecentNoise).reshaped([nNodes, 1, d])
        let prevPos = noisy[0..<nNodes, (tLen - 2)..<tLen, 0..<d] // (N, 2, D)
        let posPair = concatenated([noisy[0..<nNodes, (tLen - 1)..<tLen, 0..<d], nextAdj], axis: 1) // (N, 2, D)
        let vels = posPair - prevPos // (N, 2, D)
        let acc = vels[0..<nNodes, 1..<2, 0..<d] - vels[0..<nNodes, 0..<1, 0..<d] // (N, 1, D)
        let target = ((acc - aMean) / aStd).reshaped([nNodes, d])

        return (predicted, target)
    }
}

private extension VFGNConfiguration {
    func linear(_ x: MLXArray, prefix: String, weights p: [String: MLXArray]) -> MLXArray {
        var y = x.matmul(p[prefix + "weight"]!.transposed())
        if let b = p[prefix + "bias"] { y = y + b }
        return y
    }

    func mlpNet(_ xIn: MLXArray, prefix: String, layerNorm: Bool, weights p: [String: MLXArray]) -> MLXArray {
        var x = maximum(linear(xIn, prefix: prefix + "lin_s.", weights: p), MLXArray(Float(0)))
        if mlpNumHiddenLayers > 1 {
            for i in 0..<(mlpNumHiddenLayers - 1) {
                x = maximum(linear(x, prefix: prefix + "lins.\(i).", weights: p), MLXArray(Float(0)))
            }
        }
        x = linear(x, prefix: prefix + "lin_e.", weights: p)
        if layerNorm {
            let mean = x.mean(axis: -1, keepDims: true)
            let diff = x - mean
            let variance = (diff * diff).mean(axis: -1, keepDims: true)
            x = diff * rsqrt(variance + Float(1e-5))
        }
        return x
    }

    func scatterAdd(src: MLXArray, index: MLXArray, numNodes: Int, numEdges: Int) -> MLXArray {
        // Exact differentiable scatter-add using MLX `at[index].add(src)`
        let zeros = MLXArray.zeros([numNodes, src.dim(1)], dtype: src.dtype)
        return zeros.at[index].add(src)
    }
}
