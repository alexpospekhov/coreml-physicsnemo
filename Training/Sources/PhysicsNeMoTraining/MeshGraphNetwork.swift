import Foundation
import MLX

/// Directed COO connectivity, including self-loops, parallel edges and isolated nodes.
public struct DirectedMeshGraph {
    public let nodeCount: Int
    public let sources, destinations: [Int32]
    let senders, receivers, degree: MLXArray
    public init(nodeCount: Int, sources: [Int32], destinations: [Int32]) throws {
        guard nodeCount>0, nodeCount<=Int(Int32.max), sources.count==destinations.count,
              sources.allSatisfy({$0>=0 && Int($0)<nodeCount}), destinations.allSatisfy({$0>=0 && Int($0)<nodeCount}) else {
            throw TrainingError("Invalid directed graph connectivity")
        }
        self.nodeCount=nodeCount; self.sources=sources; self.destinations=destinations
        senders=MLXArray(sources); receivers=MLXArray(destinations)
        var counts=[Int](repeating:0,count:nodeCount)
        for i in destinations { counts[Int(i)]+=1 }
        degree=MLXArray(counts.map { Float(max(1,$0)) }).reshaped([nodeCount,1])
    }
}

public struct MeshGraphConfiguration: Codable, Equatable {
    public enum Aggregation: String, Codable { case sum, mean }
    public enum Activation: String, Codable {
        case relu, silu, gelu, tanh, identity
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            switch self {
            case .relu: return which(x .> 0,x,MLXArray(Float(0)))
            case .silu: return x*sigmoid(x)
            case .gelu: return 0.5 * x * (1 + erf(x * Float(1 / sqrt(2.0))))
            case .tanh: return MLX.tanh(x)
            case .identity: return x
            }
        }
    }
    public let nodeInputs, edgeInputs, outputs, rounds, width: Int
    public let nodeEncoderWidth, nodeEncoderLayers, edgeEncoderWidth, edgeEncoderLayers: Int
    public let decoderWidth, decoderLayers, nodeUpdateLayers, edgeUpdateLayers: Int
    public let activation: Activation
    public let aggregation: Aggregation
    public let splitEdgeProjection: Bool
    /// Number of Fourier harmonics in a MeshGraphKAN node encoder. Omit for the standard MLP.
    public let nodeHarmonics: Int?

    var checkpointSchema: String {
        nodeHarmonics == nil ? "PhysicsNeMo.MeshGraphNet.1" : "PhysicsNeMo.MeshGraphKAN.1"
    }

    public init(nodeInputs: Int, edgeInputs: Int, outputs: Int, rounds: Int = 15, width: Int = 128,
                nodeEncoderWidth: Int = 128, nodeEncoderLayers: Int = 2, edgeEncoderWidth: Int = 128,
                edgeEncoderLayers: Int = 2, decoderWidth: Int = 128, decoderLayers: Int = 2,
                nodeUpdateLayers: Int = 2, edgeUpdateLayers: Int = 2, activation: Activation = .relu,
                aggregation: Aggregation = .sum, splitEdgeProjection: Bool = false, nodeHarmonics: Int? = nil) {
        self.nodeInputs=nodeInputs; self.edgeInputs=edgeInputs; self.outputs=outputs; self.rounds=rounds
        self.width=width; self.nodeEncoderWidth=nodeEncoderWidth; self.nodeEncoderLayers=nodeEncoderLayers
        self.edgeEncoderWidth=edgeEncoderWidth; self.edgeEncoderLayers=edgeEncoderLayers
        self.decoderWidth=decoderWidth; self.decoderLayers=decoderLayers; self.nodeUpdateLayers=nodeUpdateLayers
        self.edgeUpdateLayers=edgeUpdateLayers; self.activation=activation; self.aggregation=aggregation
        self.splitEdgeProjection=splitEdgeProjection
        self.nodeHarmonics = nodeHarmonics
    }
    func validate(hybrid: Bool = false) throws {
        guard min(nodeInputs,edgeInputs,outputs,width,nodeEncoderWidth,edgeEncoderWidth,decoderWidth)>0,
              rounds>=0, rounds<Int(Int32.max)/2, width<=Int(Int32.max)/3,
              min(nodeEncoderLayers,edgeEncoderLayers,decoderLayers,nodeUpdateLayers,edgeUpdateLayers)>=1 else {
            throw TrainingError("Invalid MeshGraphNet configuration")
        }
        if let harmonics = nodeHarmonics {
            guard !hybrid, harmonics > 0, harmonics <= Int(Int32.max) / nodeInputs else {
                throw TrainingError("Invalid MeshGraphKAN node encoder")
            }
        }
        if hybrid && splitEdgeProjection { throw TrainingError("HybridMeshGraphNet requires concatenated edge projections") }
    }

    func layout(hybrid: Bool = false, biStride: BiStrideConfiguration? = nil) -> [String:[Int]] {
        var shapes=[String:[Int]]()
        func mlp(_ key: String, _ input: Int, _ hidden: Int, _ output: Int, _ depth: Int, norm: Bool, split: Bool = false) {
            GraphMLP.register(&shapes,key,input:input,hidden:hidden,output:output,depth:depth,norm:norm,splitWidth:split ? width : nil)
        }
        let encoders = hybrid ? ["mesh_edge_encoder","world_edge_encoder"] : ["edge_encoder"]
        for key in encoders { mlp(key,edgeInputs,edgeEncoderWidth,width,edgeEncoderLayers,norm:true) }
        if let harmonics = nodeHarmonics {
            shapes["node_encoder.fourier_coeffs"] = [2, width, nodeInputs, harmonics]
            shapes["node_encoder.bias"] = [1, width]
        } else {
            mlp("node_encoder",nodeInputs,nodeEncoderWidth,width,nodeEncoderLayers,norm:true)
        }
        mlp("node_decoder",width,decoderWidth,outputs,decoderLayers,norm:false)
        for i in 0..<rounds {
            let prefix = "processor.processor_layers.\(2*i).edge_mlp"
            for suffix in hybrid ? [".mesh_mlp",".world_mlp"] : [""] {
                mlp(prefix+suffix,3*width,width,width,edgeUpdateLayers,norm:true,split:splitEdgeProjection)
            }
            mlp("processor.processor_layers.\(2*i+1).node_mlp",2*width,width,width,nodeUpdateLayers,norm:true)
        }
        if let options = biStride {
            var blocks = ["bistride_processor.bottom_gmp"]
            for i in 0..<options.meshLevels {
                blocks.append("bistride_processor.down_gmps.\(i)")
                blocks.append("bistride_processor.up_gmps.\(i)")
            }
            for block in blocks {
                mlp(block+".mlp_node",2*width,width,width,options.hiddenLayers,norm:true)
                mlp(block+".mlp_edge",2*width+options.positionDimensions+1,width,width,options.hiddenLayers,norm:true)
            }
        }
        return shapes
    }
}

public struct MeshGraphPullback: Encodable {
    public let prediction,loss,nodeGradient,edgeGradient: FloatTensor
    public let parameterGradients: [String:FloatTensor]
}

public struct MeshGraphNetwork {
    public let configuration: MeshGraphConfiguration
    public let parameters: [String:MLXArray]

    public init(configuration c: MeshGraphConfiguration, parameters p: [String:MLXArray]) throws {
        try c.validateParameters(p)
        configuration=c; parameters=p
    }

    public init(configuration c: MeshGraphConfiguration, seed: UInt64) throws {
        try self.init(configuration:c,parameters:c.initialParameters(seed:seed))
    }

    public init(contentsOf url: URL) throws {
        let (w,m)=try loadArraysAndMetadata(url:url)
        guard let cfg = m["configuration"] else { throw TrainingError("Missing graph configuration") }
        let configuration = try JSONDecoder().decode(MeshGraphConfiguration.self, from: Data(cfg.utf8))
        guard m["schema"] == configuration.checkpointSchema else {
            throw TrainingError("Graph checkpoint schema and node encoder disagree")
        }
        try self.init(configuration: configuration, parameters: w)
    }

    public func save(to url: URL) throws {
        let cfg=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:parameters,metadata:["schema":configuration.checkpointSchema,"configuration":cfg]).write(to:url,options:.atomic)
    }

    private func forward(_ nodes: MLXArray,_ edges: MLXArray,_ graph: DirectedMeshGraph,_ p: [String:MLXArray]) -> MLXArray {
        let c=configuration
        let n = c.process(nodes,edges,graph,p)
        return c.mlp(p,n,"node_decoder",c.decoderLayers,norm:false)
    }
}

extension MeshGraphConfiguration {
    func process(_ nodes: MLXArray,_ edges: MLXArray,_ graph: DirectedMeshGraph,_ p: [String:MLXArray]) -> MLXArray {
        let c=self
        var n = c.encodeNodes(nodes, parameters: p)
        var e=graph.sources.isEmpty ? MLXArray.zeros([0,c.width]) : c.mlp(p,edges,"edge_encoder",c.edgeEncoderLayers)
        for i in 0..<c.rounds {
            let ek="processor.processor_layers.\(2*i).edge_mlp", nk="processor.processor_layers.\(2*i+1).node_mlp"
            var agg=MLXArray.zeros(like:n)
            if !graph.sources.isEmpty {
                let message: MLXArray
                if c.splitEdgeProjection {
                    let src=n.matmul(p[ek+".lin_src"]!.transposed())
                    let dst=n.matmul(p[ek+".lin_dst"]!.transposed())+p[ek+".bias"]!
                    message=e.matmul(p[ek+".lin_efeat"]!.transposed())+src[graph.senders]+dst[graph.receivers]
                } else {
                    message=concatenated([e,n[graph.senders],n[graph.receivers]],axis:1)
                }
                e=e+c.mlp(p,message,ek,c.edgeUpdateLayers,split:c.splitEdgeProjection)
                agg=agg.at[graph.receivers].add(e)
                if c.aggregation == .mean { agg=agg/graph.degree }
            }
            n=n+c.mlp(p,concatenated([agg,n],axis:1),nk,c.nodeUpdateLayers)
        }
        return n
    }
}

extension MeshGraphNetwork {
    public func callAsFunction(nodes: MLXArray, edges: MLXArray, graph: DirectedMeshGraph,
                               replacing overrides: [String:MLXArray] = [:]) throws -> MLXArray {
        let c=configuration
        guard nodes.shape==[graph.nodeCount,c.nodeInputs],edges.shape==[graph.sources.count,c.edgeInputs],
              nodes.dtype == .float32,edges.dtype == .float32 else { throw TrainingError("MeshGraphNet feature shape/dtype mismatch") }
        for (name,v) in overrides {
            guard v.dtype == .float32,v.shape==parameters[name]?.shape else { throw TrainingError("Invalid replacement "+name) }
        }
        return forward(nodes,edges,graph,parameters.merging(overrides) { _,u in u })
    }

    public func pullback(nodes: FloatTensor, edges: FloatTensor, graph: DirectedMeshGraph,
                         cotangent: FloatTensor) throws -> MeshGraphPullback {
        let n=try nodes.checked("nodes")
        let e=try edges.edgeArray(width:configuration.edgeInputs)
        let y=try self(nodes:n,edges:e,graph:graph)
        guard y.shape==cotangent.shape else { throw TrainingError("Invalid cotangent shape") }
        let probe=try cotangent.checked("cotangent"),names=parameters.keys.sorted()
        let xs=[n,e]+names.map { parameters[$0]! }
        let loss: ([MLXArray])->[MLXArray] = { args in
            let p=Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst(2)))
            return [(forward(args[0],args[1],graph,p)*probe).sum()]
        }
        let (values,g)=valueAndGrad(loss,argumentNumbers:Array(xs.indices))(xs)
        return MeshGraphPullback(prediction:FloatTensor(y),loss:FloatTensor(values[0]),nodeGradient:FloatTensor(g[0]),
                                 edgeGradient:FloatTensor(g[1]),parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,g.dropFirst(2).map(FloatTensor.init))))
    }
}

extension MeshGraphConfiguration {
    func encodeNodes(_ nodes: MLXArray, parameters: [String: MLXArray]) -> MLXArray {
        guard let harmonics = nodeHarmonics else {
            return mlp(parameters, nodes, "node_encoder", nodeEncoderLayers)
        }
        let frequencies = MLXArray(1...harmonics).asType(.float32)
        let phases = nodes.expandedDimensions(axis: 2) * frequencies
        let flattened = [nodes.dim(0), nodeInputs * harmonics]
        let weights = parameters["node_encoder.fourier_coeffs"]!.reshaped([2, width, nodeInputs * harmonics])
        let cosine = cos(phases).reshaped(flattened).matmul(weights[0].transposed())
        let sine = sin(phases).reshaped(flattened).matmul(weights[1].transposed())
        return cosine + sine + parameters["node_encoder.bias"]!
    }

    func validateParameters(_ p: [String:MLXArray], hybrid: Bool = false, biStride: BiStrideConfiguration? = nil) throws {
        try validate(hybrid: hybrid)
        try biStride?.validate()
        let layout=layout(hybrid:hybrid,biStride:biStride)
        try GraphMLP.validate(p,layout:layout)
    }

    func initialParameters(seed: UInt64, hybrid: Bool = false, biStride: BiStrideConfiguration? = nil) throws -> [String:MLXArray] {
        try validate(hybrid: hybrid)
        try biStride?.validate()
        let layout=layout(hybrid:hybrid,biStride:biStride)
        return GraphMLP.initialize(layout:layout,width:width,seed:seed)
    }

    func mlp(_ p: [String:MLXArray], _ x: MLXArray,_ key: String,_ depth: Int,norm: Bool = true,split: Bool = false,
             using nonlinearity: Activation? = nil) -> MLXArray {
        GraphMLP.forward(p,x,key,depth,activation:nonlinearity ?? self.activation,norm:norm,split:split)
    }
}

extension FloatTensor {
    func edgeArray(width: Int) throws -> MLXArray {
        if shape == [0,width], dtype == "float32", values.isEmpty { return MLXArray.zeros(shape) }
        return try checked("edge features")
    }
}
