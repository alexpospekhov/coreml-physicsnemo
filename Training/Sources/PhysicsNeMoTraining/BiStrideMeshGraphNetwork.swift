import Foundation
import MLX

public struct BiStrideConfiguration: Codable, Equatable {
    public let graph: MeshGraphConfiguration
    public let meshLevels, positionDimensions, hiddenLayers, passes: Int

    public init(graph: MeshGraphConfiguration, meshLevels: Int = 2, positionDimensions: Int = 3,
                hiddenLayers: Int = 2, passes: Int = 1) {
        self.graph = graph
        self.meshLevels = meshLevels
        self.positionDimensions = positionDimensions
        self.hiddenLayers = hiddenLayers
        self.passes = passes
    }

    func validate() throws {
        guard graph.nodeHarmonics == nil, meshLevels >= 0, passes >= 0, hiddenLayers > 0,
              positionDimensions > 0, positionDimensions < Int(Int32.max) - 2 * graph.width else {
            throw TrainingError("Invalid BiStrideMeshGraphNet configuration")
        }
    }
}

/// Coarser COO rows use local node IDs. Kept indices address the preceding graph.
public struct BiStridePooling {
    public let graphs: [DirectedMeshGraph]
    public let retained: [[Int32]]
    let indices, coefficients: [MLXArray]

    public init(nodeCount: Int, edges: [[[Int32]]], retained: [[Int32]]) throws {
        guard edges.count == retained.count + 1 else { throw TrainingError("Expected one edge list per resolution") }
        var count = nodeCount
        var graphs = [DirectedMeshGraph](), indices = [MLXArray](), coefficients = [MLXArray]()
        var weights = [Float]()
        for (level, edge) in edges.enumerated() {
            guard edge.count == 2 else { throw TrainingError("Expected two COO rows") }
            let graph = try DirectedMeshGraph(nodeCount: count, sources: edge[0], destinations: edge[1])
            graphs.append(graph)
            guard level < retained.count else { break }
            let keep = retained[level]
            guard !keep.isEmpty, Set(keep).count == keep.count, keep.allSatisfy({ $0 >= 0 && Int($0) < count }) else {
                throw TrainingError("Invalid retained node indices")
            }
            if weights.isEmpty { weights = Array(repeating: 1, count: count) }
            var degree = Array(repeating: 0, count: count)
            for sender in graph.sources { degree[Int(sender)] += 1 }
            let outgoing = graph.sources.map { weights[Int($0)] / Float(degree[Int($0)]) }
            var incoming = Array(repeating: Float.zero, count: count)
            for (receiver, value) in zip(graph.destinations, outgoing) { incoming[Int(receiver)] += value }
            incoming = incoming.map { $0 + 1e-12 }
            let normalized = zip(graph.destinations, outgoing).map { $1 / incoming[Int($0)] }
            coefficients.append(MLXArray(normalized).reshaped([normalized.count, 1]))
            indices.append(MLXArray(keep))
            weights = keep.map { incoming[Int($0)] }
            count = keep.count
        }
        self.graphs = graphs
        self.retained = retained
        self.indices = indices
        self.coefficients = coefficients
    }

    func transfer(_ x: MLXArray, at level: Int, reverse: Bool = false) -> MLXArray {
        let g = graphs[level]
        let zero = MLXArray.zeros(like: x)
        if g.sources.isEmpty { return zero }
        let from = reverse ? g.receivers : g.senders
        let to = reverse ? g.senders : g.receivers
        return zero.at[to].add(x[from] * coefficients[level])
    }
}

public struct BiStridePullback: Encodable {
    public let prediction, loss, nodeGradient, edgeGradient, positionGradient: FloatTensor
    public let parameterGradients: [String: FloatTensor]
}

public struct BiStrideMeshGraphNetwork {
    public let configuration: BiStrideConfiguration
    public let parameters: [String: MLXArray]
    private static let schema = "PhysicsNeMo.BiStrideMeshGraphNet.1"

    public init(configuration: BiStrideConfiguration, parameters: [String: MLXArray]) throws {
        try configuration.graph.validateParameters(parameters, biStride: configuration)
        self.configuration = configuration
        self.parameters = parameters
    }

    public init(configuration: BiStrideConfiguration, seed: UInt64) throws {
        try self.init(configuration: configuration,
                      parameters: configuration.graph.initialParameters(seed: seed, biStride: configuration))
    }

    public init(contentsOf url: URL) throws {
        let (weights, metadata) = try loadArraysAndMetadata(url: url)
        guard metadata["schema"] == Self.schema, let cfg = metadata["configuration"] else {
            throw TrainingError("Expected BiStrideMeshGraphNet safetensors")
        }
        try self.init(configuration: JSONDecoder().decode(BiStrideConfiguration.self, from: Data(cfg.utf8)),
                      parameters: weights)
    }

    public func save(to url: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: parameters, metadata: ["schema": Self.schema, "configuration": cfg])
            .write(to: url, options: .atomic)
    }

    private func message(_ x: MLXArray, _ pos: MLXArray, _ graph: DirectedMeshGraph, _ block: String,
                         _ weights: [String: MLXArray]) -> MLXArray {
        let c = configuration.graph
        let key = "bistride_processor." + block
        var aggregate = MLXArray.zeros(like: x)
        if !graph.sources.isEmpty {
            let delta = pos[graph.senders] - pos[graph.receivers]
            let squared = (delta * delta).sum(axis: 1, keepDims: true)
            // PyTorch defines the derivative of the Euclidean norm at zero as zero.
            let positive = squared .> 0
            let length = which(positive, sqrt(which(positive, squared, MLXArray(Float(1)))), MLXArray(Float(0)))
            let edge = concatenated([delta, length, x[graph.senders], x[graph.receivers]], axis: 1)
            let value = c.mlp(weights, edge, key+".mlp_edge", configuration.hiddenLayers, using: .silu)
            aggregate = aggregate.at[graph.receivers].add(value)
        }
        let result = c.mlp(weights, concatenated([x, aggregate], axis: 1),
                           key+".mlp_node", configuration.hiddenLayers, using: .silu)
        return result + x
    }

    private func multiscale(_ x: MLXArray, _ positions: MLXArray, _ pool: BiStridePooling,
                            _ weights: [String: MLXArray]) -> MLXArray {
        var h = x, pos = positions
        var skips = [MLXArray](), geometry = [MLXArray]()
        for i in pool.indices.indices {
            h = message(h, pos, pool.graphs[i], "down_gmps.\(i)", weights)
            skips.append(h)
            geometry.append(pos)
            h = pool.transfer(h, at: i)[pool.indices[i]]
            pos = pool.transfer(pos, at: i)[pool.indices[i]]
        }
        h = message(h, pos, pool.graphs[pool.indices.count], "bottom_gmp", weights)
        for (i, level) in pool.indices.indices.reversed().enumerated() {
            let expanded = MLXArray.zeros(like: skips[level]).at[pool.indices[level]].add(h)
            let moved = pool.transfer(expanded, at: level, reverse: true)
            h = message(moved, geometry[level], pool.graphs[level], "up_gmps.\(i)", weights) + skips[level]
        }
        return h
    }

    private func forward(_ nodes: MLXArray, _ edges: MLXArray, _ positions: MLXArray, _ graph: DirectedMeshGraph,
                         _ hierarchy: BiStridePooling, _ weights: [String: MLXArray]) -> MLXArray {
        let c = configuration.graph
        var h = c.process(nodes, edges, graph, weights)
        for _ in 0..<configuration.passes { h = multiscale(h, positions, hierarchy, weights) }
        return c.mlp(weights, h, "node_decoder", c.decoderLayers, norm: false)
    }

    public func callAsFunction(nodes: MLXArray, edges: MLXArray, positions: MLXArray, graph: DirectedMeshGraph,
                               hierarchy: BiStridePooling, replacing overrides: [String: MLXArray] = [:]) throws -> MLXArray {
        let c = configuration.graph
        guard graph.nodeCount == hierarchy.graphs[0].nodeCount, hierarchy.retained.count == configuration.meshLevels,
              nodes.shape == [graph.nodeCount,c.nodeInputs], edges.shape == [graph.sources.count,c.edgeInputs],
              positions.shape == [graph.nodeCount,configuration.positionDimensions],
              [nodes,edges,positions].allSatisfy({ $0.dtype == .float32 }) else {
            throw TrainingError("Bi-stride hierarchy or input dimensions differ from the model")
        }
        for (name, value) in overrides {
            guard value.dtype == .float32, parameters[name]?.shape == value.shape else {
                throw TrainingError("Invalid replacement for " + name)
            }
        }
        return forward(nodes, edges, positions, graph, hierarchy, parameters.merging(overrides) { _, new in new })
    }

    public func pullback(nodes: FloatTensor, edges: FloatTensor, positions: FloatTensor, graph: DirectedMeshGraph,
                         hierarchy: BiStridePooling, cotangent: FloatTensor) throws -> BiStridePullback {
        let n = try nodes.checked("nodes"), e = try edges.edgeArray(width: configuration.graph.edgeInputs)
        let pos = try positions.checked("positions"), q = try cotangent.checked("cotangent")
        let y = try self(nodes: n, edges: e, positions: pos, graph: graph, hierarchy: hierarchy)
        guard y.shape == q.shape else { throw TrainingError("Invalid bi-stride cotangent dimensions") }
        let names = parameters.keys.sorted()
        let inputs = [n,e,pos] + names.map { parameters[$0]! }
        let loss: ([MLXArray]) -> [MLXArray] = { args in
            let weights = Dictionary(uniqueKeysWithValues: zip(names,args.dropFirst(3)))
            return [(forward(args[0],args[1],args[2],graph,hierarchy,weights)*q).sum()]
        }
        let (values,g) = valueAndGrad(loss, argumentNumbers: Array(inputs.indices))(inputs)
        return BiStridePullback(prediction: FloatTensor(y), loss: FloatTensor(values[0]), nodeGradient: FloatTensor(g[0]),
            edgeGradient: FloatTensor(g[1]), positionGradient: FloatTensor(g[2]),
            parameterGradients: Dictionary(uniqueKeysWithValues: zip(names,g.dropFirst(3).map(FloatTensor.init))))
    }
}
