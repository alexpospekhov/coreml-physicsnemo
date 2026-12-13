import Foundation
import MLX

/// ModAFNO shares the spatial AFNO configuration and adds a per-sample conditioning network.
public struct ModAFNOConfiguration: Codable, Equatable {
    public enum Embedding: String, Codable { case sinusoidal, onehot, identity }
    public enum ScaleShift: String, Codable { case real, complex }
    public let base: AFNOConfiguration
    public let dimension, embeddingDepth: Int
    public let embedding: Embedding
    public let maxTime: Float
    public let modulateFilter, modulateMLP: Bool
    public let scaleShift: ScaleShift

    public init(base: AFNOConfiguration, dimension: Int = 64, embeddingDepth: Int = 1,
                embedding: Embedding = .sinusoidal, maxTime: Float = 1, modulateFilter: Bool = true,
                modulateMLP: Bool = true, scaleShift: ScaleShift = .complex) {
        self.base = base; self.dimension = dimension; self.embeddingDepth = embeddingDepth
        self.embedding = embedding; self.maxTime = maxTime
        self.modulateFilter = modulateFilter; self.modulateMLP = modulateMLP; self.scaleShift = scaleShift
    }

    func validate() throws {
        try base.validate()
        guard dimension>0, embeddingDepth>=0, maxTime.isFinite, maxTime>0,
              (embedding == .identity) == !(modulateFilter || modulateMLP),
              embedding != .sinusoidal || dimension.isMultiple(of:2) else {
            throw TrainingError("Invalid ModAFNO conditioning configuration")
        }
    }

    var bufferKey: String? {
        switch embedding {
        case .identity: return nil
        case .sinusoidal: return "mod_embed_net.sinusoid_embed.freqs"
        case .onehot: return "mod_embed_net.onehot_embed.indices"
        }
    }

    var layout: [String:[Int]] {
        var shapes=base.layout
        func linear(_ key: String, _ n: Int, _ m: Int) {
            shapes[key+".weight"]=[m,n]; shapes[key+".bias"]=[m]
        }
        linear("mod_additive_proj",dimension,base.width)
        if let name=bufferKey {
            shapes[name]=embedding == .sinusoidal ? [dimension/2] : [1,dimension]
            for i in 0..<embeddingDepth { linear("mod_embed_net.mlp.\(2*i)",dimension,dimension) }
        }
        for i in 0..<base.depth {
            let b="blocks.\(i)."
            func scaleShift(_ key: String,_ out: Int) {
                linear(b+key+".scale_shift.net.layers.0",dimension,out*2)
                linear(b+key+".scale_shift.net.layers.2",out*2,out*2)
            }
            if modulateFilter { scaleShift("filter",base.width*(self.scaleShift == .complex ? 2 : 1)) }
            if modulateMLP { scaleShift("mlp",Int(Double(base.width)*base.mlpRatio)) }
        }
        return shapes
    }
}

private func geluMod(_ x: MLXArray) -> MLXArray { 0.5*x*(1+erf(x*Float(1/sqrt(2.0)))) }
private func affineMod(_ x: MLXArray, _ prefix: String, _ p: [String:MLXArray]) -> MLXArray {
    x.matmul(p[prefix+".weight"]!.transposed()) + p[prefix+".bias"]!
}

struct ModAFNOFeatures {
    let config: ModAFNOConfiguration
    let embedding, additive: MLXArray
    init(_ mod: MLXArray, _ c: ModAFNOConfiguration, _ p: [String:MLXArray]) {
        config=c
        var e: MLXArray
        switch c.embedding {
        case .identity: e=mod
        case .sinusoidal:
            let phase=mod.reshaped([-1,1]) / c.maxTime * p[c.bufferKey!]!
            e=concatenated([cos(phase),sin(phase)],axis:1)
        case .onehot:
            let dif=mod.reshaped([-1,1])/c.maxTime*Float(c.dimension-1)-p[c.bufferKey!]!
            let magnitude=which(dif .> 0,dif,which(dif .< 0,-dif,MLXArray(Float(0))))
            let raw=1-magnitude
            e=which(raw .>= 0,raw,MLXArray(Float(0)))
        }
        if c.embedding != .identity {
            for i in 0..<c.embeddingDepth { e=geluMod(affineMod(e,"mod_embed_net.mlp.\(2*i)",p)) }
        }
        embedding=e
        additive=affineMod(e,"mod_additive_proj",p)
    }
    private func scaleAndShift(_ prefix: String,_ p: [String:MLXArray]) -> (MLXArray,MLXArray) {
        let stem=prefix+"scale_shift.net.layers."
        let v=affineMod(geluMod(affineMod(embedding,stem+"0",p)),stem+"2",p)
        let n=v.dim(1)/2
        return (1+v[0...,0..<n],v[0...,n...])
    }
    func mlp(_ x: MLXArray,prefix: String,weights p: [String:MLXArray]) -> MLXArray {
        let (s,b)=scaleAndShift(prefix,p)
        return x*s.reshaped([x.dim(0),1,1,-1])+b.reshaped([x.dim(0),1,1,-1])
    }
    func spectral(real: MLXArray,imag: MLXArray,prefix: String,weights p: [String:MLXArray]) -> (MLXArray,MLXArray) {
        let (s,b)=scaleAndShift(prefix,p), n=config.base.blocks, k=config.base.width/n
        let m=real.dim(0)
        func plane(_ v: MLXArray,_ i: Int) -> MLXArray {
            v[0...,i*n*k..<(i+1)*n*k].reshaped([m,1,1,n,k])
        }
        let sr=plane(s,0), br=plane(b,0)
        if config.scaleShift == .real { return (real*sr+br,imag*sr+br) }
        let si=plane(s,1), bi=plane(b,1)
        return (real*sr-imag*si+br,imag*sr+real*si+bi)
    }
}

public struct ModAFNOPullback: Encodable {
    public let prediction,loss,inputGradient,modulationGradient: FloatTensor
    public let parameterGradients: [String:FloatTensor]
}

public struct ModulatedFourierOperator {
    public let configuration: ModAFNOConfiguration
    public let state: [String:MLXArray]
    public var trainableNames: [String] { state.keys.filter { $0 != configuration.bufferKey }.sorted() }

    public init(configuration c: ModAFNOConfiguration, state: [String:MLXArray]) throws {
        try c.validate()
        let layout=c.layout
        guard Set(layout.keys)==Set(state.keys) else { throw TrainingError("Wrong ModAFNO state keys") }
        for (name,shape) in layout {
            guard let t=state[name], t.shape==shape, t.dtype == .float32, isFinite(t).all().item(Bool.self) else {
                throw TrainingError("Invalid ModAFNO tensor: "+name)
            }
        }
        configuration=c; self.state=state
    }

    public init(configuration c: ModAFNOConfiguration, seed: UInt64) throws {
        try c.validate()
        let (baseKey, modKey)=MLXRandom.split(key:MLXRandom.key(seed))
        let words=baseKey.asArray(UInt32.self)
        let baseSeed=UInt64(words[0]) << 32 | UInt64(words[1])
        var tensors=try AdaptiveFourierOperator(configuration:c.base,seed:baseSeed).parameters
        var key=modKey
        let layout=c.layout
        for name in layout.keys.sorted() where tensors[name] == nil {
            let shape=layout[name]!
            if name==c.bufferKey {
                if c.embedding == .onehot { tensors[name]=MLXArray((0..<c.dimension).map(Float.init)).reshaped(shape) }
                else { tensors[name]=MLXArray((1...c.dimension/2).map { Float.pi*Float($0) }) }
                continue
            }
            let (next,draw)=MLXRandom.split(key:key); key=next
            if name.hasPrefix("mod_additive_proj.") || name.hasPrefix("mod_embed_net.mlp.") {
                let bound=1/sqrt(Float(c.dimension))
                tensors[name]=MLXRandom.uniform(-bound..<bound,shape,key:draw)
            } else if name.hasSuffix(".bias") { tensors[name]=MLXArray.zeros(shape) }
            else { tensors[name]=0.02*MLXRandom.truncatedNormal(Float(-100)..<Float(100),shape,key:draw) }
        }
        try self.init(configuration:c,state:tensors)
    }

    public init(contentsOf url: URL) throws {
        let (w,md)=try loadArraysAndMetadata(url:url)
        guard md["schema"]=="PhysicsNeMo.ModAFNO.1",let json=md["configuration"] else {
            throw TrainingError("Expected ModAFNO safetensors")
        }
        try self.init(configuration:JSONDecoder().decode(ModAFNOConfiguration.self,from:Data(json.utf8)),state:w)
    }
    public func save(to url: URL) throws {
        let cfg=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:state,metadata:["schema":"PhysicsNeMo.ModAFNO.1","configuration":cfg]).write(to:url,options:.atomic)
    }

    private func graph(_ x: MLXArray,_ t: MLXArray,_ p: [String:MLXArray],_ seed: UInt64?) -> MLXArray {
        configuration.base.graph(x,weights:p,dropoutSeed:seed,condition:ModAFNOFeatures(t,configuration,p))
    }
    public func callAsFunction(_ x: MLXArray, modulation t: MLXArray, replacing parameters: [String:MLXArray] = [:],
                               dropoutSeed: UInt64? = nil) throws -> MLXArray {
        let c=configuration, n=x.shape.first ?? 0
        let timeShapeOK = c.embedding == .identity ? t.shape == [n,c.dimension] : (t.shape == [n] || t.shape == [n,1])
        guard x.ndim==4,n>0,Array(x.shape.dropFirst())==[c.base.inputChannels]+c.base.image,
              x.dtype == .float32,t.dtype == .float32,timeShapeOK else { throw TrainingError("Invalid grid or modulation shape") }
        for (name,v) in parameters {
            guard name != c.bufferKey, v.shape==state[name]?.shape, v.dtype == .float32 else {
                throw TrainingError("Invalid replacement: "+name)
            }
        }
        return graph(x,t,state.merging(parameters){_ ,new in new},dropoutSeed)
    }
    public func pullback(_ input: FloatTensor, modulation: FloatTensor, cotangent: FloatTensor,
                         dropoutSeed: UInt64? = nil) throws -> ModAFNOPullback {
        let x=try input.checked("input"), t=try modulation.checked("modulation")
        let y=try self(x,modulation:t,dropoutSeed:dropoutSeed)
        guard cotangent.shape==y.shape else { throw TrainingError("Invalid output cotangent") }
        let sensitivity=try cotangent.checked("cotangent"), names=trainableNames
        let xs=[x,t]+names.map {state[$0]!}
        let f: ([MLXArray])->[MLXArray] = { args in
            var p=state
            for (name,value) in zip(names,args.dropFirst(2)) {p[name]=value}
            return [(graph(args[0],args[1],p,dropoutSeed)*sensitivity).sum()]
        }
        let (v,g)=valueAndGrad(f,argumentNumbers:Array(xs.indices))(xs)
        return ModAFNOPullback(prediction:FloatTensor(y),loss:FloatTensor(v[0]),inputGradient:FloatTensor(g[0]),
                               modulationGradient:FloatTensor(g[1]),
                               parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,g.dropFirst(2).map(FloatTensor.init))))
    }
}
