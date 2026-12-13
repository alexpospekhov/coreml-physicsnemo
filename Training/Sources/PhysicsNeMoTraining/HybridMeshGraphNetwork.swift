import Foundation
import MLX

/// Mesh and world edges address the same nodes. NVIDIA orders the mesh messages first.
public struct HybridMeshGraph {
    public let mesh, world: DirectedMeshGraph
    let joined: DirectedMeshGraph

    public init(mesh: DirectedMeshGraph, world: DirectedMeshGraph) throws {
        guard mesh.nodeCount == world.nodeCount else { throw TrainingError("Hybrid edge sets need a common node domain") }
        self.mesh = mesh
        self.world = world
        joined = try DirectedMeshGraph(nodeCount: mesh.nodeCount, sources: mesh.sources + world.sources,
                                       destinations: mesh.destinations + world.destinations)
    }
}

public struct HybridMeshGraphPullback: Encodable {
    public let prediction, loss, nodeGradient, meshEdgeGradient, worldEdgeGradient: FloatTensor
    public let parameterGradients: [String: FloatTensor]
}

public struct HybridMeshGraphNetwork {
    public let configuration: MeshGraphConfiguration
    public let parameters: [String: MLXArray]

    public init(configuration: MeshGraphConfiguration, parameters: [String: MLXArray]) throws {
        try configuration.validateParameters(parameters, hybrid: true)
        self.configuration = configuration
        self.parameters = parameters
    }

    public init(configuration: MeshGraphConfiguration, seed: UInt64) throws {
        try self.init(configuration: configuration, parameters: configuration.initialParameters(seed: seed, hybrid: true))
    }

    public init(contentsOf url: URL) throws {
        let (weights, metadata) = try loadArraysAndMetadata(url: url)
        guard metadata["schema"] == "PhysicsNeMo.HybridMeshGraphNet.1", let cfg = metadata["configuration"] else {
            throw TrainingError("Expected HybridMeshGraphNet safetensors")
        }
        try self.init(configuration: JSONDecoder().decode(MeshGraphConfiguration.self, from: Data(cfg.utf8)),
                      parameters: weights)
    }

    public func save(to url: URL) throws {
        let cfg = String(decoding: try JSONEncoder().encode(configuration), as: UTF8.self)
        try saveToData(arrays: parameters, metadata: ["schema":"PhysicsNeMo.HybridMeshGraphNet.1", "configuration":cfg])
            .write(to: url, options: .atomic)
    }

    private func forward(_ n0: MLXArray, _ mesh0: MLXArray, _ world0: MLXArray,
                         _ graph: HybridMeshGraph, _ p: [String: MLXArray]) -> MLXArray {
        let c = configuration
        func encode(_ x: MLXArray, _ name: String) -> MLXArray {
            x.dim(0) == 0 ? MLXArray.zeros([0,c.width]) : c.mlp(p,x,name,c.edgeEncoderLayers)
        }
        func update(_ edges: MLXArray, _ nodes: MLXArray, _ index: DirectedMeshGraph, _ key: String) -> MLXArray {
            guard !index.sources.isEmpty else { return edges }
            let inputs = concatenated([edges,nodes[index.senders],nodes[index.receivers]], axis: 1)
            return edges + c.mlp(p,inputs,key,c.edgeUpdateLayers)
        }
        var n = c.mlp(p,n0,"node_encoder",c.nodeEncoderLayers)
        var mesh = encode(mesh0,"mesh_edge_encoder"), world = encode(world0,"world_edge_encoder")
        for round in 0..<c.rounds {
            let edgeKey = "processor.processor_layers.\(2*round).edge_mlp."
            mesh = update(mesh,n,graph.mesh,edgeKey+"mesh_mlp")
            world = update(world,n,graph.world,edgeKey+"world_mlp")
            var agg = MLXArray.zeros(like: n)
            if !graph.joined.sources.isEmpty {
                let messages: MLXArray
                if graph.mesh.sources.isEmpty { messages = world }
                else if graph.world.sources.isEmpty { messages = mesh }
                else { messages = concatenated([mesh,world], axis: 0) }
                agg = agg.at[graph.joined.receivers].add(messages)
                if c.aggregation == .mean { agg = agg / graph.joined.degree }
            }
            let nodeKey = "processor.processor_layers.\(2*round+1).node_mlp"
            n = n + c.mlp(p,concatenated([agg,n],axis:1),nodeKey,c.nodeUpdateLayers)
        }
        return c.mlp(p,n,"node_decoder",c.decoderLayers,norm:false)
    }

    public func callAsFunction(nodes: MLXArray, meshEdges: MLXArray, worldEdges: MLXArray,
                               graph: HybridMeshGraph, replacing overrides: [String: MLXArray] = [:]) throws -> MLXArray {
        let c = configuration
        guard nodes.shape == [graph.mesh.nodeCount,c.nodeInputs],
              meshEdges.shape == [graph.mesh.sources.count,c.edgeInputs],
              worldEdges.shape == [graph.world.sources.count,c.edgeInputs],
              [nodes,meshEdges,worldEdges].allSatisfy({ $0.dtype == .float32 }) else {
            throw TrainingError("Invalid HybridMeshGraphNet feature shape or dtype")
        }
        for (name,t) in overrides {
            guard parameters[name]?.shape == t.shape, t.dtype == .float32 else {
                throw TrainingError("Invalid hybrid parameter replacement "+name)
            }
        }
        return forward(nodes,meshEdges,worldEdges,graph,parameters.merging(overrides){_,new in new})
    }

    public func pullback(nodes: FloatTensor, meshEdges: FloatTensor, worldEdges: FloatTensor,
                         graph: HybridMeshGraph, cotangent: FloatTensor) throws -> HybridMeshGraphPullback {
        let n = try nodes.checked("nodes")
        let mesh = try meshEdges.edgeArray(width: configuration.edgeInputs)
        let world = try worldEdges.edgeArray(width: configuration.edgeInputs)
        let prediction = try self(nodes:n,meshEdges:mesh,worldEdges:world,graph:graph)
        guard prediction.shape == cotangent.shape else { throw TrainingError("Invalid hybrid cotangent shape") }
        let probe = try cotangent.checked("cotangent"), names = parameters.keys.sorted()
        let args = [n,mesh,world] + names.map { parameters[$0]! }
        let objective: ([MLXArray]) -> [MLXArray] = { args in
            let p = Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst(3)))
            return [(forward(args[0],args[1],args[2],graph,p)*probe).sum()]
        }
        let (v,g) = valueAndGrad(objective,argumentNumbers:Array(args.indices))(args)
        return HybridMeshGraphPullback(prediction:FloatTensor(prediction),loss:FloatTensor(v[0]),
            nodeGradient:FloatTensor(g[0]),meshEdgeGradient:FloatTensor(g[1]),worldEdgeGradient:FloatTensor(g[2]),
            parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,g.dropFirst(3).map(FloatTensor.init))))
    }
}
