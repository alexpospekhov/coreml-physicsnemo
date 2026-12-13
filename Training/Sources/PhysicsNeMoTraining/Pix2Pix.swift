import Foundation
import MLX


public struct Pix2PixConfiguration: Codable, Equatable {
    public enum Family: String, Codable { case residual, unet }
    public enum Padding: String, Codable { case reflect, replicate, zero }
    public let family: Family
    public let inputChannels, outputChannels, dimension, width, downsampling, upsampling, residualBlocks: Int
    public let activation: SRResNetConfiguration.Activation
    public let padding: Padding
    public let normalization: SpatialNormalization
    public let dropout: Bool

    public init(inputChannels: Int, outputChannels: Int, dimension: Int, width: Int = 64,
                downsampling: Int = 3, upsampling: Int = 3, residualBlocks: Int = 3,
                activation: SRResNetConfiguration.Activation = .relu, batchNorm: Bool = false, padding: Padding = .reflect) {
        family = .residual
        self.inputChannels=inputChannels; self.outputChannels=outputChannels; self.dimension=dimension; self.width=width
        self.downsampling=downsampling; self.upsampling=upsampling; self.residualBlocks=residualBlocks
        self.activation=activation; self.padding=padding; normalization=SpatialNormalization(batchNorm ? .batch : .none)
        dropout=false
    }

    public init(unetInputChannels: Int, outputChannels: Int, downsampling: Int, width: Int = 64,
                normalization: SpatialNormalization = SpatialNormalization(.batch), dropout: Bool = false) {
        family = .unet; inputChannels=unetInputChannels; self.outputChannels=outputChannels; dimension=2
        self.downsampling=downsampling; upsampling=downsampling; self.width=width; residualBlocks=0
        activation = .relu; padding = .zero; self.normalization=normalization; self.dropout=dropout
    }

    func validate() throws {
        guard min(inputChannels,outputChannels,width)>0, (1...3).contains(dimension), downsampling>=0, upsampling>=0,
              downsampling<31, upsampling<31, residualBlocks>=0, normalization.epsilon.isFinite, normalization.epsilon>0,
              normalization.momentum?.isFinite != false else { throw TrainingError("Invalid Pix2Pix configuration") }
        switch family {
        case .unet:
            guard dimension==2,width<=Int(Int32.max)/16 else { throw TrainingError("Invalid U-Net width or rank") }
        case .residual:
            guard width<=Int(Int32.max)/(1<<downsampling),normalization.kind != .instance,!dropout else {
                throw TrainingError("Invalid residual generator width or normalization")
            }
        }
    }
}


private indirect enum PixLayer {
    case pad(Int,Pix2PixConfiguration.Padding), conv(SpatialConvolution), norm(String), activation(SRResNetConfiguration.Activation)
    case residual([PixLayer]), skip([PixLayer]), dropout(String)
}

private struct PixProgram {
    var layers=[PixLayer](), parameters=[String:[Int]](), buffers=[String:[Int]](), aliases=[String:String]()
    var shared: String?
    let c: Pix2PixConfiguration

    init(_ c: Pix2PixConfiguration) {
        self.c=c
        if c.family == .unet { layers=unet(level:0,depth:max(c.downsampling,5),prefix:"netG.model.model") }
        else { layers=residualGenerator() }
    }

    private mutating func convolution(_ key: String,_ n: Int,_ m: Int,_ k: Int,_ stride: Int,_ padding: Int,
                                      transpose: Bool = false,outputPadding: Int = 0,bias: Bool = true) -> PixLayer {
        parameters[key+".weight"]=(transpose ? [n,m] : [m,n])+Array(repeating:k,count:c.dimension)
        if bias { parameters[key+".bias"]=[m] }
        return .conv(SpatialConvolution(key:key,kernel:k,stride:stride,padding:padding,outputPadding:outputPadding,
                                    input:n,output:m,transpose:transpose,bias:bias))
    }

    private mutating func normalization(_ key: String,_ channels: Int) -> PixLayer {
        if c.normalization.kind != .none {
            if c.normalization.affine {
                parameters[key+".weight"]=[channels];parameters[key+".bias"]=[channels]
            }
            if c.normalization.trackRunning {
                buffers[key+".running_mean"]=[channels];buffers[key+".running_var"]=[channels]
                buffers[key+".num_batches_tracked"]=[]
            }
        }
        return .norm(key)
    }

    private mutating func activation(_ key: String) -> PixLayer {
        if let suffix=c.activation.sharedTensor {
            let name=key+"."+suffix
            if let shared { aliases[name]=shared }
            else {
                shared=name
                if suffix=="cap" { buffers[name]=[] } else { parameters[name]=[1] }
            }
        }
        return .activation(c.activation)
    }

    private mutating func residualGenerator() -> [PixLayer] {
        var stages: [PixLayer]=[.pad(3,.reflect)]
        var channels=c.width
        func key() -> String { "model.\(stages.count)" }
        stages.append(convolution(key(),c.inputChannels,channels,7,1,0))
        if c.normalization.kind == .batch { stages.append(normalization(key(),channels)) }
        stages.append(activation(key()))
        for _ in 0..<c.downsampling {
            stages.append(convolution(key(),channels,2*channels,3,2,1))
            channels *= 2
            if c.normalization.kind == .batch { stages.append(normalization(key(),channels)) }
            stages.append(activation(key()))
        }
        for _ in 0..<c.residualBlocks {
            let base=key()+".conv_block."
            var block=[PixLayer]()
            for i in 0..<2 {
                if c.padding != .zero { block.append(.pad(1,c.padding)) }
                block.append(convolution(base+String(block.count),channels,channels,3,1,c.padding == .zero ? 1 : 0))
                if c.normalization.kind == .batch { block.append(normalization(base+String(block.count),channels)) }
                if i==0 { block.append(activation(base+String(block.count))) }
            }
            stages.append(.residual(block))
        }
        for i in 0..<max(c.downsampling,c.upsampling) {
            let newWidth=i<c.downsampling ? channels/2 : channels
            stages.append(convolution(key(),channels,newWidth,3,2,1,transpose:true,outputPadding:1))
            channels=newWidth
            if c.normalization.kind == .batch { stages.append(normalization(key(),channels)) }
            stages.append(activation(key()))
        }
        stages.append(.pad(3,.reflect))
        stages.append(convolution(key(),channels,c.outputChannels,7,1,0))
        return stages
    }

    private mutating func unet(level: Int,depth: Int,prefix: String) -> [PixLayer] {
        let outer=level==0,inner=level==depth-1
        let n=outer ? c.inputChannels : c.width*(1<<min(level-1,3))
        let m=c.width*(1<<min(level,3))
        let convBias=c.normalization.kind == .instance
        var sequence=[convolution(prefix+(outer ? ".0" : ".1"),n,m,4,2,1,bias:convBias)]
        if !outer && !inner { sequence.append(normalization(prefix+".2",m)) }
        if !inner { sequence += unet(level:level+1,depth:depth,prefix:prefix+(outer ? ".1.model" : ".3.model")) }
        sequence.append(.activation(.relu))
        let last=outer ? c.outputChannels : n
        let index=outer || inner ? 3 : 5
        sequence.append(convolution(prefix+".\(index)",inner ? m : m*2,last,4,2,1,transpose:true,bias:outer || convBias))
        if outer { sequence.append(.activation(.tanh)); return sequence }
        sequence.append(normalization(prefix+".\(index+1)",last))
        if c.dropout && level>=4 && !inner { sequence.append(.dropout(prefix+".7")) }
        return [.skip(sequence)]
    }
}

public struct Pix2PixPullback: Encodable {
    public let prediction, loss, inputGradient: FloatTensor
    public let parameterGradients: [String:FloatTensor]
}

/// PhysicsNeMo's residual generator and recursive two-dimensional U-Net.
public struct Pix2PixNetwork {
    public let configuration: Pix2PixConfiguration
    public let parameters: [String:MLXArray]
    public private(set) var buffers: [String:MLXArray]
    private let program: PixProgram
    private static let schema="PhysicsNeMo.Pix2Pix.1"

    public init(configuration c: Pix2PixConfiguration, parameters p: [String:MLXArray], buffers b: [String:MLXArray]) throws {
        try c.validate()
        let plan=PixProgram(c)
        guard Set(p.keys)==Set(plan.parameters.keys),Set(b.keys)==Set(plan.buffers.keys) else {
            throw TrainingError("Incorrect Pix2Pix parameter or buffer names")
        }
        for (key,shape) in plan.parameters.merging(plan.buffers,uniquingKeysWith:{ a,_ in a }) {
            guard let v=p[key] ?? b[key],v.shape==shape else { throw TrainingError("Invalid tensor dimensions for "+key) }
            if key.hasSuffix(".num_batches_tracked") {
                guard v.dtype == .int64,v.item(Int64.self)>=0 else { throw TrainingError("Invalid normalization counter") }
            } else {
                guard v.dtype == .float32,isFinite(v).all().item(Bool.self) else { throw TrainingError("Invalid Pix2Pix tensor "+key) }
                if key.hasSuffix(".running_var"),v.min().item(Float.self)<0 { throw TrainingError("Negative normalization variance") }
            }
        }
        configuration=c;program=plan;parameters=p;buffers=b
    }

    public init(configuration c: Pix2PixConfiguration, seed: UInt64) throws {
        try c.validate()
        let plan=PixProgram(c);var p=[String:MLXArray](), b=[String:MLXArray](),key=MLXRandom.key(seed)
        for name in plan.parameters.keys.sorted() {
            let shape=plan.parameters[name]!
            let prefix=name.split(separator:".").dropLast().joined(separator:".")
            if let w=plan.parameters[prefix+".weight"],w.count>=3 {
                let bound=1/sqrt(w.dropFirst().reduce(Float(1)) { $0*Float($1) })
                let (next,k)=MLXRandom.split(key:key);key=next
                p[name]=MLXRandom.uniform(-bound..<bound,shape,key:k)
            } else if name==plan.shared && c.activation == .prelu {
                p[name]=MLXArray([Float(0.25)])
            } else {
                p[name]=name.hasSuffix(".bias") ? MLXArray.zeros(shape) : MLXArray.ones(shape)
            }
        }
        for (name,shape) in plan.buffers {
            if name.hasSuffix(".num_batches_tracked") { b[name]=MLXArray(Int64(0)) }
            else if name.hasSuffix(".running_mean") { b[name]=MLXArray.zeros(shape) }
            else { b[name]=MLXArray.ones(shape) }
        }
        try self.init(configuration:c,parameters:p,buffers:b)
    }

    public init(contentsOf url: URL) throws {
        let (all,meta)=try loadArraysAndMetadata(url:url)
        guard meta["schema"]==Self.schema,let cfg=meta["configuration"] else { throw TrainingError("Expected Pix2Pix safetensors") }
        let c=try JSONDecoder().decode(Pix2PixConfiguration.self,from:Data(cfg.utf8))
        try c.validate()
        let plan=PixProgram(c)
        guard Set(all.keys)==Set(plan.parameters.keys).union(plan.buffers.keys).union(plan.aliases.keys) else {
            throw TrainingError("Unexpected Pix2Pix checkpoint keys")
        }
        for (alias,key) in plan.aliases {
            let a=all[alias]!,b=all[key]!
            guard a.dtype==b.dtype,a.shape==b.shape,a.arrayEqual(b).item(Bool.self) else {
                throw TrainingError("Inconsistent shared activation "+alias)
            }
        }
        try self.init(configuration:c,parameters:all.filter { plan.parameters[$0.key] != nil },buffers:all.filter { plan.buffers[$0.key] != nil })
    }

    public func save(to url: URL) throws {
        var state=parameters.merging(buffers) { a,_ in a }
        for (alias,key) in program.aliases { state[alias]=state[key] }
        let cfg=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:state,metadata:["schema":Self.schema,"configuration":cfg]).write(to:url,options:.atomic)
    }

    private func prepare(_ x: MLXArray,training: Bool,masks: [String:MLXArray]) throws -> [Int] {
        let c=configuration
        guard x.ndim==c.dimension+2,x.dtype == .float32,x.dim(1)==c.inputChannels,
              x.shape.dropFirst(2).allSatisfy({ $0>0 }) else { throw TrainingError("Expected channel-first FP32 image or volume") }
        var maskShapes=[String:[Int]]()
        func shape(_ layers: [PixLayer], _ start: [Int]) throws -> [Int] {
            var s=start
            for op in layers {
                switch op {
                case let .pad(n,kind):
                    for j in 2..<s.count {
                        guard kind != .reflect || s[j]>n else { throw TrainingError("Reflection padding exceeds input extent") }
                        s[j]+=2*n
                    }
                case .conv(let v):
                    for j in 2..<s.count {
                        let length=s[j]
                        if v.transpose { s[j]=(length-1)*v.stride-2*v.padding+v.kernel+v.outputPadding }
                        else {
                            guard length+2*v.padding>=v.kernel else { throw TrainingError("Input smaller than convolution kernel") }
                            s[j]=(length+2*v.padding-v.kernel)/v.stride+1
                        }
                        guard s[j]>0,s[j]<=Int(Int32.max) else { throw TrainingError("Invalid convolution output extent") }
                    }
                    s[1]=v.output
                case .norm(let key):
                    let n=c.normalization
                    if n.kind != .none && (training || !n.trackRunning) && s.dropFirst(2).allSatisfy({ $0==1 }) &&
                        (n.kind == .instance || s[0]==1) { throw TrainingError("Normalization needs multiple observations") }
                    if n.kind == .batch && training && n.trackRunning && buffers[key+".num_batches_tracked"]!.item(Int64.self)==Int64.max {
                        throw TrainingError("Batch normalization counter overflow")
                    }
                case .activation(let a):
                    if a == .stan && s.last != 1 { throw TrainingError("Stan requires a trailing spatial extent of one") }
                case .residual(let body):
                    guard try shape(body,s)==s else { throw TrainingError("Residual shapes differ") }
                case .skip(let body):
                    let out=try shape(body,s)
                    guard out.dropFirst(2).elementsEqual(s.dropFirst(2)) else { throw TrainingError("U-Net skip spatial dimensions differ") }
                    s[1]+=out[1]
                case .dropout(let key): if training { maskShapes[key]=s }
                }
            }
            return s
        }
        let output=try shape(program.layers,x.shape)
        if !masks.isEmpty {
            guard Set(masks.keys)==Set(maskShapes.keys) else { throw TrainingError("Unexpected dropout masks") }
            for (key,mask) in masks {
                guard mask.shape==maskShapes[key],mask.dtype == .float32,
                      logicalOr(mask .== 0,mask .== 1).all().item(Bool.self) else { throw TrainingError("Invalid dropout mask "+key) }
            }
        }
        return output
    }

    private func forward(_ input: MLXArray,_ weights: [String:MLXArray],outputShape: [Int],
                         training: Bool,collect: Bool,seed: UInt64,masks: [String:MLXArray]) -> (MLXArray,[String:MLXArray]) {
        let c=configuration,rank=input.ndim
        let toLast=[0]+Array(2..<rank)+[1], toFirst=[0,rank-1]+Array(1..<(rank-1))
        var next=buffers,rng=MLXRandom.key(seed)
        let shared=program.shared.flatMap { weights[$0] ?? buffers[$0] }
        if input.dim(0)==0 {
            if training && collect && c.normalization.kind == .batch {
                for (k,v) in buffers where k.hasSuffix(".num_batches_tracked") { next[k]=MLXArray(v.item(Int64.self)+1) }
            }
            return (MLXArray.zeros(outputShape),next)
        }
        func execute(_ layers: [PixLayer],_ input: MLXArray) -> MLXArray {
            var x=input
            for op in layers {
                switch op {
                case let .pad(n,kind):
                    for axis in 1..<(rank-1) {
                        let size=x.dim(axis)
                        let ids=(-n..<(size+n)).map { i -> Int32 in
                            if kind == .replicate { return Int32(min(max(i,0),size-1)) }
                            return Int32(i<0 ? -i : (i>=size ? 2*size-2-i : i))
                        }
                        x=x.take(MLXArray(ids),axis:axis)
                    }
                case .conv(let layer): x=layer.apply(x,weights:weights)
                case .norm(let key):
                    x=c.normalization.apply(x,key:key,parameters:weights,buffers:buffers,training:training,collect:collect,next:&next)
                case .activation(let a): x=a.apply(x,shared:shared)
                case .residual(let body): x=x+execute(body,x)
                case .skip(let body):
                    // PyTorch's in-place down LeakyReLU also changes the tensor concatenated at this skip.
                    let skip=which(x .> 0,x,0.2*x)
                    x=concatenated([skip,execute(body,skip)],axis:rank-1)
                case .dropout(let key):
                    if training {
                        let (nextKey,k)=MLXRandom.split(key:rng);rng=nextKey
                        let mask=masks[key]?.transposed(axes:toLast) ?? MLXRandom.bernoulli(x.shape,key:k)
                        x=x*mask.asType(.float32)*2
                    }
                }
            }
            return x
        }
        let y=execute(program.layers,input.transposed(axes:toLast))
        return (y.transposed(axes:toFirst),next)
    }

    public func callAsFunction(_ input: MLXArray,replacing overrides: [String:MLXArray] = [:]) throws -> MLXArray {
        let shape=try prepare(input,training:false,masks:[:])
        for (k,v) in overrides {
            guard parameters[k]?.shape==v.shape,v.dtype == .float32 else { throw TrainingError("Invalid replacement for "+k) }
        }
        return forward(input,parameters.merging(overrides) { _,v in v },outputShape:shape,training:false,collect:false,seed:0,masks:[:]).0
    }

    public mutating func trainingForward(_ input: MLXArray,dropoutSeed: UInt64? = nil,
                                         dropoutMasks: [String:MLXArray] = [:]) throws -> MLXArray {
        let shape=try prepare(input,training:true,masks:dropoutMasks)
        let seed=dropoutSeed ?? UInt64.random(in:.min ... .max)
        let (y,next)=forward(input,parameters,outputShape:shape,training:true,collect:true,seed:seed,masks:dropoutMasks)
        eval(Array(next.values));buffers=next
        return y
    }

    public mutating func pullback(_ input: FloatTensor,cotangent: FloatTensor,training: Bool = false,
                                  dropoutSeed: UInt64? = nil,dropoutMasks: [String:MLXArray] = [:]) throws -> Pix2PixPullback {
        func checked(_ value: FloatTensor,_ name: String) throws -> MLXArray {
            if value.shape.count==configuration.dimension+2,value.shape[0]==0,value.shape.dropFirst().allSatisfy({ $0>0 && $0<=Int(Int32.max) }),
               value.values.isEmpty,value.dtype=="float32" { return MLXArray.zeros(value.shape) }
            return try value.checked(name)
        }
        let x=try checked(input,"input"),q=try checked(cotangent,"cotangent")
        let shape=try prepare(x,training:training,masks:dropoutMasks)
        guard shape==q.shape else { throw TrainingError("Invalid Pix2Pix cotangent shape") }
        let seed=dropoutSeed ?? UInt64.random(in:.min ... .max)
        let (y,next)=forward(x,parameters,outputShape:shape,training:training,collect:training,seed:seed,masks:dropoutMasks)
        if x.dim(0)==0 {
            if training { buffers=next }
            return Pix2PixPullback(prediction:FloatTensor(y),loss:FloatTensor(shape:[],values:[0]),inputGradient:input,
                                   parameterGradients:parameters.mapValues { FloatTensor(MLXArray.zeros(like:$0)) })
        }
        let model=self,names=parameters.keys.sorted()
        let args=[x]+names.map { parameters[$0]! }
        let loss: ([MLXArray])->[MLXArray] = { values in
            let p=Dictionary(uniqueKeysWithValues:zip(names,values.dropFirst()))
            return [(model.forward(values[0],p,outputShape:shape,training:training,collect:false,seed:seed,masks:dropoutMasks).0*q).sum()]
        }
        let (v,grads)=valueAndGrad(loss,argumentNumbers:Array(args.indices))(args)
        let result=Pix2PixPullback(prediction:FloatTensor(y),loss:FloatTensor(v[0]),inputGradient:FloatTensor(grads[0]),
                    parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,grads.dropFirst().map(FloatTensor.init))))
        if training { eval(Array(next.values));buffers=next }
        return result
    }
}
