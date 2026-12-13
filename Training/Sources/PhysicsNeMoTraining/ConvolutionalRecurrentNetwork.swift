import Foundation
import MLX

public struct ConvRNNConfiguration: Codable, Equatable {
    public enum Family: String, Codable { case oneToMany = "One2ManyRNN", sequenceToSequence = "Seq2SeqRNN" }
    public let family: Family
    public let inputChannels, dimension, latentChannels, residualBlocks, downsamples, timeSteps: Int
    public let activation: SRResNetConfiguration.Activation

    public init(family: Family, inputChannels: Int, dimension: Int = 2, latentChannels: Int = 512,
                residualBlocks: Int = 2, activation: SRResNetConfiguration.Activation = .relu,
                downsamples: Int = 2, timeSteps: Int = 32) {
        self.family=family; self.inputChannels=inputChannels; self.dimension=dimension
        self.latentChannels=latentChannels; self.residualBlocks=residualBlocks; self.activation=activation
        self.downsamples=downsamples; self.timeSteps=timeSteps
    }

    fileprivate func validate() throws {
        guard (2...3).contains(dimension), inputChannels>0, latentChannels>=2, residualBlocks>0,
              (1..<30).contains(downsamples), timeSteps>0, latentChannels<=Int(Int32.max)/(1<<downsamples) else {
            throw TrainingError("Invalid convolutional RNN configuration")
        }
    }
}

private func samePadding(_ n: Int,_ kernel: Int,_ stride: Int) -> Int {
    max(((n+stride-1)/stride-1)*stride-n+kernel,0)
}

private func sameConvolution(_ x: MLXArray,_ convolution: SpatialConvolution,_ p: [String:MLXArray]) -> MLXArray {
    if convolution.stride == 1 { return convolution.apply(x,weights:p) }
    let space=x.shape.dropFirst().dropLast()
    let widths=space.map { n in
        let total=samePadding(n,convolution.kernel,convolution.stride)
        return IntOrPair((total/2,total-total/2))
    }
    return convolution.apply(padded(x,widths:[IntOrPair(0)]+widths+[IntOrPair(0)]),weights:p)
}

private func pooledSkip(_ x: MLXArray) -> MLXArray {
    let spatial=Array(x.shape.dropFirst().dropLast()), channels=x.dim(-1)
    var slices: [any MLXArrayIndex]=[0..<x.dim(0)]
    var shape=[x.dim(0)],axes=[Int]()
    for n in spatial {
        slices.append(0..<(n/2*2))
        shape.append(contentsOf:[n/2,2])
        axes.append(shape.count-1)
    }
    shape.append(channels);slices.append(0..<channels)
    return x[slices].reshaped(shape).mean(axes:axes)
}

private struct RecurrentResidual {
    let first,second: SpatialConvolution
    let beginActivation: Bool

    func apply(_ original: MLXArray,_ p: [String:MLXArray],_ activation: SRResNetConfiguration.Activation,
               _ shared: MLXArray?) -> MLXArray {
        let x=beginActivation ? activation.apply(original,shared:shared) : original
        let h=sameConvolution(x,first,p)
        let joined=second.apply(activation.apply(h,shared:shared),weights:p)
        let gates=split(joined,parts:2,axis:-1)
        let result=gates[0]*sigmoid(gates[1])
        var skip=original
        if original.dim(-2)>result.dim(-2) { skip=pooledSkip(original) }
        let extra=first.output-original.dim(-1)
        if extra>0 {
            var widths=Array(repeating:IntOrPair(0),count:original.ndim)
            widths[original.ndim-1]=IntOrPair((extra,0))
            skip=padded(skip,widths:widths)
        }
        return skip+result
    }
}

private struct RecurrentDecoder {
    let up,readout: SpatialConvolution
    let blocks: [RecurrentResidual]

    func expand(_ x: MLXArray,_ p: [String:MLXArray]) -> MLXArray {
        let raw=up.apply(x,weights:p)
        var slices: [any MLXArrayIndex]=[0..<x.dim(0)]
        for axis in 1..<(x.ndim-1) {
            let count=samePadding(x.dim(axis),up.kernel,up.stride),end=raw.dim(axis)-(count-count/2)
            slices.append((count/2)..<end)
        }
        slices.append(0..<raw.dim(-1))
        return raw[slices]
    }
}

private struct RecurrentPlan {
    let encoder: [RecurrentResidual], decoder: [RecurrentDecoder]
    let gate,candidate,final: SpatialConvolution
    let shapes,buffers: [String:[Int]]
    let aliases: [String:String]
    let inactive: Set<String>
    let shared: String?

    init(_ c: ConvRNNConfiguration) {
        var params=[String:[Int]](),states=[String:[Int]](),aliases=[String:String](),inactive=Set<String>()
        var shared: String?
        func conv(_ key: String,_ n: Int,_ m: Int,_ k: Int,_ stride: Int = 1,_ transpose: Bool = false,
                  active: Bool = true) -> SpatialConvolution {
            params[key+".weight"]=(transpose ? [n,m] : [m,n])+Array(repeating:k,count:c.dimension)
            params[key+".bias"]=[m]
            if !active { inactive.formUnion([key+".weight",key+".bias"]) }
            return SpatialConvolution(key:key,kernel:k,stride:stride,padding:stride==1 ? k/2 : 0,
                                      outputPadding:0,input:n,output:m,transpose:transpose,bias:true)
        }
        func block(_ key: String,_ n: Int,_ m: Int,_ stride: Int,begin: Bool,active: Bool = true) -> RecurrentResidual {
            if let suffix=c.activation.sharedTensor {
                let name=key+".activation_fn."+suffix
                if let first=shared { aliases[name]=first }
                else {
                    shared=name
                    if suffix=="cap" { states[name]=[] } else { params[name]=[1] }
                }
            }
            return RecurrentResidual(first:conv(key+".conv_1.conv",n,m,stride==1 ? 3 : 4,stride,active:active),
                                      second:conv(key+".conv_2.conv",m,m*2,3,active:active),beginActivation:begin)
        }
        var enc=[RecurrentResidual](),dec=[RecurrentDecoder](),width=c.latentChannels
        for i in 0..<c.downsamples {
            for j in 0..<c.residualBlocks {
                let n=enc.isEmpty ? c.inputChannels : width
                let down=j==c.residualBlocks-1 && i<c.downsamples-1
                if down { width*=2 }
                enc.append(block("encoder_layers.\(enc.count)",n,width,down ? 2 : 1,begin:!enc.isEmpty))
            }
        }
        let gate=conv("rnn_layer.conv_1.conv",2*width,2*width,3)
        let candidate=conv("rnn_layer.conv_2.conv",2*width,width,3)
        for i in 0..<c.downsamples {
            let key="decoder_layers.\(i).",pre=width,last=i==c.downsamples-1
            let readout=conv("conv_layers.\(i).conv",pre,c.latentChannels,1,active:last)
            width/=2
            let up=conv(key+"0.trans_conv",pre,width,4,2,true,active:!last)
            var blocks=[RecurrentResidual]()
            for j in 0..<c.residualBlocks {
                blocks.append(block(key+"\(j+1)",width,width,1,begin:i != 0 || j != 0,active:!last))
            }
            dec.append(RecurrentDecoder(up:up,readout:readout,blocks:blocks))
            if last {
                // The Python object registers its last ModuleList a second time.
                for name in Array(params.keys)+Array(states.keys)+Array(aliases.keys) where name.hasPrefix(key) {
                    aliases["upsampling_layers."+String(name.dropFirst(key.count))]=aliases[name] ?? name
                }
            }
        }
        let final=conv("final_conv",c.latentChannels,c.inputChannels,1)
        encoder=enc;decoder=dec;self.gate=gate;self.candidate=candidate;self.final=final
        shapes=params;buffers=states;self.aliases=aliases;self.inactive=inactive;self.shared=shared
    }
}

public struct ConvRNNPullback: Encodable {
    public let prediction,loss,inputGradient: FloatTensor
    public let parameterGradients: [String:FloatTensor]
    /// PyTorch leaves these parameters disconnected from the final readout.
    public let unusedParameters: [String]
}

public struct ConvolutionalRecurrentNetwork {
    public let configuration: ConvRNNConfiguration
    public let parameters,buffers: [String:MLXArray]
    private let plan: RecurrentPlan
    private static let schema="PhysicsNeMo.ConvRNN.1"

    public init(configuration c: ConvRNNConfiguration, parameters p: [String:MLXArray],buffers b: [String:MLXArray] = [:]) throws {
        try c.validate()
        let plan=RecurrentPlan(c)
        guard Set(p.keys)==Set(plan.shapes.keys),Set(b.keys)==Set(plan.buffers.keys) else { throw TrainingError("Incorrect ConvRNN tensor names") }
        for (k,s) in plan.shapes.merging(plan.buffers,uniquingKeysWith:{ a,_ in a }) {
            guard let x=p[k] ?? b[k],x.shape==s,x.dtype == .float32,isFinite(x).all().item(Bool.self) else {
                throw TrainingError("Invalid ConvRNN tensor "+k)
            }
        }
        self.plan=plan;configuration=c;parameters=p;buffers=b
    }

    public init(configuration c: ConvRNNConfiguration,seed: UInt64) throws {
        try c.validate()
        let layout=RecurrentPlan(c)
        var p=[String:MLXArray](),rng=MLXRandom.key(seed)
        for k in layout.shapes.keys.sorted() {
            let shape=layout.shapes[k]!
            let (next,sub)=MLXRandom.split(key:rng);rng=next
            if k==layout.shared { p[k]=MLXArray([c.activation == .prelu ? Float(0.25) : Float(1)]) }
            else if k.hasPrefix("final_conv.") {
                let bound=1/sqrt(Float(c.latentChannels));p[k]=MLXRandom.uniform(-bound..<bound,shape,key:sub)
            } else if k.hasSuffix(".bias") { p[k]=MLXArray.zeros(shape) }
            else {
                let kernel=shape.dropFirst(2).reduce(Float(1)) { $0*Float($1) }
                let bound=sqrt(6 / ((Float(shape[0])+Float(shape[1]))*kernel))
                p[k]=MLXRandom.uniform(-bound..<bound,shape,key:sub)
            }
        }
        try self.init(configuration:c,parameters:p,buffers:layout.buffers.mapValues { MLXArray.ones($0) })
    }

    public init(contentsOf url: URL) throws {
        let (state,m)=try loadArraysAndMetadata(url:url)
        guard m["schema"]==Self.schema,let raw=m["configuration"] else { throw TrainingError("Expected a ConvRNN safetensors checkpoint") }
        let c=try JSONDecoder().decode(ConvRNNConfiguration.self,from:Data(raw.utf8));try c.validate()
        let plan=RecurrentPlan(c)
        guard Set(state.keys)==Set(plan.shapes.keys).union(plan.buffers.keys).union(plan.aliases.keys) else { throw TrainingError("Incorrect ConvRNN state dictionary") }
        for (alias,key) in plan.aliases {
            let a=state[alias]!,b=state[key]!
            guard a.dtype==b.dtype,a.shape==b.shape,a.arrayEqual(b).item(Bool.self) else { throw TrainingError("Conflicting ConvRNN alias "+alias) }
        }
        try self.init(configuration:c,parameters:state.filter { plan.shapes[$0.key] != nil },buffers:state.filter { plan.buffers[$0.key] != nil })
    }

    public func save(to url: URL) throws {
        var state=parameters.merging(buffers) { a,_ in a }
        for (alias,key) in plan.aliases { state[alias]=state[key] }
        let cfg=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:state,metadata:["schema":Self.schema,"configuration":cfg]).write(to:url,options:.atomic)
    }

    private func outputSpatial(_ x: MLXArray) throws -> [Int] {
        let c=configuration
        guard x.dtype == .float32,x.ndim==c.dimension+3,x.dim(1)==c.inputChannels,
              x.dim(2)==(c.family == .oneToMany ? 1 : c.timeSteps),x.shape.dropFirst(3).allSatisfy({ $0>0 }) else {
            throw TrainingError("Unexpected channel-first ConvRNN sequence dimensions")
        }
        var spatial=Array(x.shape.dropFirst(3)),channels=c.inputChannels
        func residual(_ b: RecurrentResidual) throws {
            guard channels==b.first.input else { throw TrainingError("Residual input channel mismatch") }
            let out=spatial.map { ($0+b.first.stride-1)/b.first.stride }
            if c.activation == .stan && ((b.beginActivation && spatial.last != 1) || out.last != 1) {
                throw TrainingError("Stan requires a trailing spatial width of one")
            }
            let skip=spatial.last!>out.last! ? spatial.map { $0/2 } : spatial
            guard zip(skip,out).allSatisfy({ $0>0 && ($0==$1 || $0==1 || $1==1) }),
                  channels<=b.first.output || b.first.output==1 else { throw TrainingError("Incompatible recurrent residual shapes") }
            spatial=zip(skip,out).map(max);channels=max(channels,b.first.output)
        }
        for b in plan.encoder { try residual(b) }
        var readout=spatial
        for stage in plan.decoder {
            guard channels==stage.up.input else { throw TrainingError("Unexpected recurrent decoder channels") }
            readout=spatial
            spatial=spatial.map { ($0-1)*2+4-samePadding($0,4,2) }
            channels=stage.up.output
            for b in stage.blocks { try residual(b) }
        }
        return readout
    }

    private func forward(_ input: MLXArray,_ p: [String:MLXArray],spatial: [Int]) -> MLXArray {
        let c=configuration
        if input.dim(0)==0 { return MLXArray.zeros([0,c.inputChannels,c.timeSteps]+spatial) }
        let original=[0,1]+Array(3..<input.ndim)+[2]
        let frames=input.transposed(axes:original)
        let toLast=[0]+Array(2..<(input.ndim-1))+[1]
        let toFirst=[0,input.ndim-2]+Array(1..<(input.ndim-2))
        let shared=plan.shared.flatMap { p[$0] ?? buffers[$0] }
        func encode(_ t: Int) -> MLXArray {
            var x=frames[.ellipsis,t].transposed(axes:toLast)
            for b in plan.encoder { x=b.apply(x,p,c.activation,shared) }
            return x
        }
        func cell(_ x: MLXArray,_ hidden: MLXArray) -> MLXArray {
            let gates=split(plan.gate.apply(concatenated([x,hidden],axis:-1),weights:p),parts:2,axis:-1)
            let reset=sigmoid(gates[0]),update=sigmoid(gates[1])
            let val=plan.candidate.apply(concatenated([x,hidden*reset],axis:-1),weights:p)
            return (1-update)*which(val .> 0,val,MLXArray(Float(0)))+update*hidden
        }
        var encoded=encode(0),hidden=MLXArray.zeros(like:encoded)
        if c.family == .sequenceToSequence {
            hidden=cell(encoded,hidden)
            for t in 1..<c.timeSteps { encoded=encode(t);hidden=cell(encoded,hidden) }
        }
        var predictions=[MLXArray]()
        for _ in 0..<c.timeSteps {
            hidden=cell(encoded,hidden);encoded=hidden
            var y=hidden
            // Only the last context projection is returned by PhysicsNeMo 2.1.1.
            for stage in plan.decoder.dropLast() {
                y=stage.expand(y,p)
                for b in stage.blocks { y=b.apply(y,p,c.activation,shared) }
            }
            y=plan.decoder.last!.readout.apply(y,weights:p)
            predictions.append(plan.final.apply(y,weights:p).transposed(axes:toFirst))
        }
        return stacked(predictions,axis:2)
    }

    public func callAsFunction(_ x: MLXArray,replacing overrides: [String:MLXArray] = [:]) throws -> MLXArray {
        let spatial=try outputSpatial(x)
        for (k,v) in overrides {
            guard v.dtype == .float32,parameters[k]?.shape==v.shape else { throw TrainingError("Invalid replacement for "+k) }
        }
        return forward(x,parameters.merging(overrides) { _,v in v },spatial:spatial)
    }

    public func pullback(_ input: FloatTensor,cotangent: FloatTensor) throws -> ConvRNNPullback {
        func checkedSequence(_ value: FloatTensor,_ name: String) throws -> MLXArray {
            if value.shape.count==configuration.dimension+3,value.shape[0]==0,
               value.shape.dropFirst().allSatisfy({ $0>0 && $0<=Int(Int32.max) }),
               value.values.isEmpty,value.dtype=="float32" { return MLXArray.zeros(value.shape) }
            return try value.checked(name)
        }
        let x=try checkedSequence(input,"input"),q=try checkedSequence(cotangent,"cotangent")
        let spatial=try outputSpatial(x), y=forward(x,parameters,spatial:spatial)
        guard y.shape==q.shape else { throw TrainingError("Invalid ConvRNN cotangent shape") }
        let names=parameters.keys.filter { !plan.inactive.contains($0) }.sorted()
        if x.dim(0)==0 {
            let zeros=Dictionary(uniqueKeysWithValues:names.map { ($0,FloatTensor(MLXArray.zeros(like:parameters[$0]!))) })
            return ConvRNNPullback(prediction:FloatTensor(y),loss:FloatTensor(shape:[],values:[0]),inputGradient:input,
                                   parameterGradients:zeros,unusedParameters:plan.inactive.sorted())
        }
        let xs=[x]+names.map { parameters[$0]! }
        let loss: ([MLXArray])->[MLXArray] = { args in
            let p=Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst()))
            return [(forward(args[0],p,spatial:spatial)*q).sum()]
        }
        let (values,grads)=valueAndGrad(loss,argumentNumbers:Array(xs.indices))(xs)
        return ConvRNNPullback(prediction:FloatTensor(y),loss:FloatTensor(values[0]),inputGradient:FloatTensor(grads[0]),
            parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,grads.dropFirst().map(FloatTensor.init))),
            unusedParameters:plan.inactive.sorted())
    }
}
