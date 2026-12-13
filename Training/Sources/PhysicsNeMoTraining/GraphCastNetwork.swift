import Foundation
import MLX
import PhysicsNeMoMesh

/// Single-device GraphCast configuration for the PyG message-passing processor.
public struct GraphCastConfiguration: Codable, Equatable {
    public let height, width, gridInputs, gridOutputs, latent, hiddenLayers, processorLayers, refinements: Int
    public let multimesh, splitEdgeProjection: Bool
    public let activation: MeshGraphConfiguration.Activation
    public let aggregation: MeshGraphConfiguration.Aggregation
    public let decoderFaceOverrides: [Int:Int32]?

    public init(height: Int, width: Int, gridInputs: Int, gridOutputs: Int, latent: Int = 512,
                hiddenLayers: Int = 1, processorLayers: Int = 16, refinements: Int = 6,
                multimesh: Bool = true, splitEdgeProjection: Bool = false,
                activation: MeshGraphConfiguration.Activation = .silu, aggregation: MeshGraphConfiguration.Aggregation = .sum,
                decoderFaceOverrides: [Int:Int32]? = nil) {
        self.height = height; self.width = width; self.gridInputs = gridInputs; self.gridOutputs = gridOutputs
        self.latent = latent; self.hiddenLayers = hiddenLayers; self.processorLayers = processorLayers
        self.refinements = refinements; self.multimesh = multimesh; self.splitEdgeProjection = splitEdgeProjection
        self.activation = activation; self.aggregation = aggregation
        self.decoderFaceOverrides = decoderFaceOverrides
    }

    func validate() throws {
        guard height > 0, width > 0, height <= Int(Int32.max) / 3 / width, gridInputs > 0, gridOutputs > 0,
              latent > 0, latent <= Int(Int32.max)/3, hiddenLayers > 0, processorLayers >= 3,
              processorLayers < Int(Int32.max)/2, refinements >= 0 else { throw TrainingError("Invalid GraphCast configuration") }
    }

    fileprivate var rounds: [(String, Int)] {
        [("processor_encoder",1),("processor",processorLayers-2),("processor_decoder",1)]
    }

    fileprivate func layout() -> [String:[Int]] {
        var shapes = [String:[Int]]()
        func mlp(_ key: String,_ input: Int,_ output: Int, norm: Bool = true, split: Bool = false) {
            GraphMLP.register(&shapes,key,input:input,hidden:latent,output:output,depth:hiddenLayers,
                              norm:norm,splitWidth:split ? latent : nil)
        }
        mlp("encoder_embedder.grid_node_mlp",gridInputs,latent)
        mlp("encoder_embedder.mesh_node_mlp",3,latent)
        for key in ["encoder_embedder.grid2mesh_edge_mlp","encoder_embedder.mesh_edge_mlp","decoder_embedder.mesh2grid_edge_mlp"] {
            mlp(key,4,latent)
        }
        mlp("encoder.edge_mlp",3*latent,latent,split:splitEdgeProjection)
        mlp("encoder.src_node_mlp",latent,latent)
        mlp("encoder.dst_node_mlp",2*latent,latent)
        for (group,count) in rounds {
            for j in 0..<count {
                mlp("\(group).processor_layers.\(2*j).edge_mlp",3*latent,latent,split:splitEdgeProjection)
                mlp("\(group).processor_layers.\(2*j+1).node_mlp",2*latent,latent)
            }
        }
        mlp("decoder.edge_mlp",3*latent,latent,split:splitEdgeProjection)
        mlp("decoder.node_mlp",2*latent,latent)
        mlp("finale",latent,gridOutputs,norm:false)
        return shapes
    }
}

private struct GraphCastRelation {
    let sources, destinations, features, degree: MLXArray
    let targetCount: Int

    init(index: MLXArray, features: MLXArray, from: Int, to: Int) throws {
        guard index.ndim == 2, index.dim(0) == 2, index.dim(1) > 0, index.dtype == .int32,
              features.shape == [index.dim(1),4], features.dtype == .float32, isFinite(features).all().item(Bool.self) else {
            throw TrainingError("Invalid GraphCast relation tensors")
        }
        let s = index[0], d = index[1]
        guard s.min().item(Int32.self) >= 0, s.max().item(Int32.self) < from,
              d.min().item(Int32.self) >= 0, d.max().item(Int32.self) < to else {
            throw TrainingError("Invalid GraphCast COO index")
        }
        sources = s; destinations = d; self.features = features; targetCount = to
        let ones = MLXArray.ones([index.dim(1),1])
        degree = maximum(MLXArray.zeros([to,1]).at[d].add(ones),MLXArray(Float(1)))
    }

    func aggregate(_ messages: MLXArray, method: MeshGraphConfiguration.Aggregation) -> MLXArray {
        let added = MLXArray.zeros([targetCount,messages.dim(1)]).at[destinations].add(messages)
        return method == .sum ? added : added / degree
    }
}

/// Reusable static vertex features and three directed relations. Supply a pinned graph or build from spherical coordinates.
public struct GraphCastFeatures {
    public let gridCount, meshCount: Int
    fileprivate let nodes: MLXArray
    fileprivate let encoder, processor, decoder: GraphCastRelation

    public init(tensors: [String:MLXArray], gridCount: Int) throws {
        guard gridCount > 0, gridCount <= Int(Int32.max), let nodes = tensors["mesh_node_features"],
              nodes.ndim == 2, nodes.dim(1) == 3, nodes.dim(0) > 0, nodes.dtype == .float32,
              isFinite(nodes).all().item(Bool.self) else { throw TrainingError("Invalid GraphCast mesh features") }
        let n = nodes.dim(0)
        func relation(_ name: String,_ from: Int,_ to: Int) throws -> GraphCastRelation {
            guard let idx = tensors[name+"_index"], let feat = tensors[name+"_features"] else { throw TrainingError("Missing "+name) }
            return try GraphCastRelation(index:idx,features:feat,from:from,to:to)
        }
        self.nodes = nodes; self.gridCount = gridCount; meshCount = n
        encoder = try relation("grid_to_mesh",gridCount,n)
        processor = try relation("mesh",n,n)
        decoder = try relation("mesh_to_grid",n,gridCount)
    }

    public init(geometry: GraphCastGeometry) throws {
        var data = [String:MLXArray]()
        let values = geometry.meshNodeFeatures
        data["mesh_node_features"] = MLXArray(values.flatMap { [$0.x,$0.y,$0.z] }, [values.count,3])
        for (key,g) in [("grid_to_mesh",geometry.gridToMesh),("mesh",geometry.mesh),("mesh_to_grid",geometry.meshToGrid)] {
            data[key+"_index"] = MLXArray(g.senders+g.receivers,[2,g.senders.count])
            data[key+"_features"] = MLXArray(g.features.flatMap { [$0.x,$0.y,$0.z,$0.w] },[g.features.count,4])
        }
        try self.init(tensors:data,gridCount:geometry.gridPositions.count)
    }

    public init(configuration: GraphCastConfiguration) throws {
        try configuration.validate()
        func coordinate(_ start: Float,_ end: Float,_ index: Int,_ intervals: Int) -> Float {
            guard intervals > 0 else { return start }
            let step = (end-start)/Float(intervals)
            return index < (intervals+1)/2 ? start.addingProduct(Float(index),step) : end.addingProduct(-Float(intervals-index),step)
        }
        var grid = [SIMD2<Float>]()
        grid.reserveCapacity(configuration.width*configuration.height)
        for j in 0..<configuration.height {
            let lat = coordinate(-90,90,j,configuration.height-1)
            for i in 1...configuration.width { grid.append(SIMD2(lat,coordinate(-180,180,i,configuration.width))) }
        }
        try self.init(geometry: GraphCastGeometry(gridDegrees:grid,refinements:configuration.refinements,
              multimesh:configuration.multimesh,decoderFaceOverrides:configuration.decoderFaceOverrides ?? [:]))
    }
}

public struct GraphCastPullback: Encodable {
    public let prediction, loss, inputGradient: FloatTensor
    public let parameterGradients: [String:FloatTensor]
}

public struct GraphCastNetwork {
    public let configuration: GraphCastConfiguration
    public let graph: GraphCastFeatures
    public let parameters: [String:MLXArray]
    private static let schema = "PhysicsNeMo.GraphCastNet.MessagePassing.1"

    public init(configuration c: GraphCastConfiguration, graph: GraphCastFeatures, parameters: [String:MLXArray]) throws {
        try c.validate()
        guard graph.gridCount == c.height*c.width else { throw TrainingError("GraphCast grid size disagrees with configuration") }
        try GraphMLP.validate(parameters,layout:c.layout())
        self.configuration = c; self.graph = graph; self.parameters = parameters
    }

    public init(configuration c: GraphCastConfiguration, graph: GraphCastFeatures, seed: UInt64) throws {
        try c.validate()
        try self.init(configuration:c,graph:graph,parameters:GraphMLP.initialize(layout:c.layout(),width:c.latent,seed:seed))
    }

    public init(contentsOf url: URL, graph: GraphCastFeatures? = nil) throws {
        let (p,m) = try loadArraysAndMetadata(url:url)
        guard m["schema"] == Self.schema, let text = m["configuration"] else { throw TrainingError("Expected GraphCast safetensors") }
        let c = try JSONDecoder().decode(GraphCastConfiguration.self,from:Data(text.utf8))
        try self.init(configuration:c,graph:graph ?? GraphCastFeatures(configuration:c),parameters:p)
    }

    public func save(to url: URL) throws {
        let text = String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:parameters,metadata:["schema":Self.schema,"configuration":text]).write(to:url,options:.atomic)
    }

    private func forward(_ input: MLXArray,_ p: [String:MLXArray]) -> MLXArray {
        let c = configuration
        func mlp(_ x: MLXArray,_ name: String,norm: Bool = true,split: Bool = false) -> MLXArray {
            GraphMLP.forward(p,x,name,c.hiddenLayers,activation:c.activation,norm:norm,split:split)
        }
        func messages(_ g: GraphCastRelation,_ edge: MLXArray,_ from: MLXArray,_ to: MLXArray,_ key: String) -> MLXArray {
            if c.splitEdgeProjection {
                let src = from.matmul(p[key+".lin_src"]!.transposed())
                let dst = to.matmul(p[key+".lin_dst"]!.transposed()) + p[key+".bias"]!
                let sum = edge.matmul(p[key+".lin_efeat"]!.transposed()) + src[g.sources] + dst[g.destinations]
                return mlp(sum,key,split:true)
            }
            return mlp(concatenated([edge,from[g.sources],to[g.destinations]],axis:1),key)
        }
        func updated(_ g: GraphCastRelation,_ messages: MLXArray,_ nodes: MLXArray,_ key: String) -> MLXArray {
            let agg = g.aggregate(messages,method:c.aggregation)
            return nodes + mlp(concatenated([agg,nodes],axis:1),key)
        }
        var grid = mlp(input.reshaped([c.gridInputs,graph.gridCount]).transposed(),"encoder_embedder.grid_node_mlp")
        var mesh = mlp(graph.nodes,"encoder_embedder.mesh_node_mlp")
        var edges = mlp(graph.processor.features,"encoder_embedder.mesh_edge_mlp")
        let ge = mlp(graph.encoder.features,"encoder_embedder.grid2mesh_edge_mlp")
        mesh = updated(graph.encoder,messages(graph.encoder,ge,grid,mesh,"encoder.edge_mlp"),mesh,"encoder.dst_node_mlp")
        grid = grid + mlp(grid,"encoder.src_node_mlp")
        for (name,count) in c.rounds {
            for j in 0..<count {
                edges = edges + messages(graph.processor,edges,mesh,mesh,"\(name).processor_layers.\(2*j).edge_mlp")
                mesh = updated(graph.processor,edges,mesh,"\(name).processor_layers.\(2*j+1).node_mlp")
            }
        }
        let me = mlp(graph.decoder.features,"decoder_embedder.mesh2grid_edge_mlp")
        grid = updated(graph.decoder,messages(graph.decoder,me,mesh,grid,"decoder.edge_mlp"),grid,"decoder.node_mlp")
        return mlp(grid,"finale",norm:false).transposed().reshaped([1,c.gridOutputs,c.height,c.width])
    }

    public func callAsFunction(_ input: MLXArray, replacing overrides: [String:MLXArray] = [:]) throws -> MLXArray {
        let c = configuration
        guard input.dtype == .float32, input.shape == [1,c.gridInputs,c.height,c.width] else { throw TrainingError("Unexpected GraphCast input") }
        for (key,tensor) in overrides {
            guard tensor.dtype == .float32, parameters[key]?.shape == tensor.shape else { throw TrainingError("Invalid replacement for "+key) }
        }
        return forward(input,parameters.merging(overrides) { _,v in v })
    }

    public func pullback(_ input: FloatTensor, cotangent: FloatTensor) throws -> GraphCastPullback {
        let x = try input.checked("grid"), q = try cotangent.checked("cotangent")
        let prediction = try self(x)
        guard q.shape == prediction.shape else { throw TrainingError("Unexpected GraphCast cotangent") }
        let names = parameters.keys.sorted()
        let inputs = [x]+names.map { parameters[$0]! }
        let loss: ([MLXArray]) -> [MLXArray] = { args in
            let p = Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst()))
            return [(forward(args[0],p)*q).sum()]
        }
        let (values,grads) = valueAndGrad(loss,argumentNumbers:Array(inputs.indices))(inputs)
        return GraphCastPullback(prediction:FloatTensor(prediction),loss:FloatTensor(values[0]),inputGradient:FloatTensor(grads[0]),
            parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,grads.dropFirst().map(FloatTensor.init))))
    }
}
