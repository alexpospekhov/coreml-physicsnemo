import Foundation
import MLX

/// The 3-D subpixel channel order used by PhysicsNeMo. The public layout is NCDHW.
public struct PixelShuffle3D {
    public let scale: Int

    public init(scale: Int) throws {
        let (square, o1) = scale.multipliedReportingOverflow(by: scale)
        let (_, o2) = square.multipliedReportingOverflow(by: scale)
        guard scale > 0, !o1, !o2 else { throw TrainingError("Invalid 3-D shuffle scale") }
        self.scale = scale
    }

    public func callAsFunction(_ input: MLXArray) throws -> MLXArray {
        let s = scale, q = s*s*s
        guard input.ndim == 5, input.dim(1) > 0, input.dim(1).isMultiple(of:q),
              input.shape.suffix(3).allSatisfy({ $0 > 0 && $0 <= Int(Int32.max)/s }) else {
            throw TrainingError("Expected NCDHW with channels divisible by scale cubed")
        }
        let n=input.dim(0), c=input.dim(1)/q, d=input.dim(2), h=input.dim(3), w=input.dim(4)
        return input.reshaped([n,c,s,s,s,d,h,w]).transposed(0,1,5,2,6,3,7,4).reshaped([n,c,d*s,h*s,w*s])
    }

    static func doubleSpatial(_ x: MLXArray) -> MLXArray {
        let n=x.dim(0), d=x.dim(1), h=x.dim(2), w=x.dim(3), c=x.dim(4)/8
        return x.reshaped([n,d,h,w,c,2,2,2]).transposed(0,1,5,2,6,3,7,4).reshaped([n,d*2,h*2,w*2,c])
    }
}

public struct SRResNetConfiguration: Codable, Equatable {
    public enum Activation: String, Codable {
        case prelu, relu, relu6, elu, celu, selu, silu, gelu, sigmoid, logsigmoid, softplus, softshrink
        case softsign, tanh, tanhshrink, threshold, hardtanh, identity, stan, squareplus
        case leakyReLU = "leaky_relu", cappedLeakyReLU = "cappek_leaky_relu", cappedGELU = "capped_gelu"

        var sharedTensor: String? {
            switch self {
            case .prelu: return "weight"
            case .stan: return "beta"
            case .cappedLeakyReLU, .cappedGELU: return "cap"
            default: return nil
            }
        }

        func apply(_ x: MLXArray, shared: MLXArray?) -> MLXArray {
            func gelu() -> MLXArray { 0.5*x*(1+erf(x*Float(1/sqrt(2.0)))) }
            let zero = MLXArray(Float.zero)
            switch self {
            case .prelu: return which(x .> 0,x,x*shared!)
            case .relu: return which(x .> 0,x,zero)
            case .leakyReLU: return which(x .> 0,x,x*0.1)
            case .relu6: return which(x .<= 0,zero,which(x .>= 6,MLXArray(Float(6)),x))
            case .elu, .celu: return which(x .> 0,x,expm1(which(x .<= 0,x,zero)))
            case .selu: return Float(1.0507009873554805)*which(x .> 0,x,Float(1.6732632423543772)*expm1(which(x .<= 0,x,zero)))
            case .silu: return x*MLX.sigmoid(x)
            case .gelu: return gelu()
            case .sigmoid: return MLX.sigmoid(x)
            case .logsigmoid: return -logAddExp(-x,zero)
            case .softplus: return which(x .> 20,x,logAddExp(x,zero))
            case .softshrink: return which(x .> 0.5,x-0.5,which(x .< -0.5,x+0.5,zero))
            case .softsign: return x/(1+abs(x))
            case .tanh: return MLX.tanh(x)
            case .tanhshrink: return x-MLX.tanh(x)
            case .threshold: return which(x .> 1,x,MLXArray(Float(1)))
            case .hardtanh: return which(x .<= -1,MLXArray(Float(-1)),which(x .>= 1,MLXArray(Float(1)),x))
            case .identity: return x
            case .stan: return MLX.tanh(x)*(1+shared!*x)
            case .squareplus: return 0.5*(x+sqrt(x*x+4))
            case .cappedLeakyReLU:
                let value=which(x .> 0,x,x*0.01)
                return which(value .<= shared!,value,shared!)
            case .cappedGELU:
                let value=gelu()
                return which(value .<= shared!,value,shared!)
            }
        }
    }

    public let inputChannels, outputChannels, largeKernel, smallKernel, width, residualBlocks, scale: Int
    public let activation: Activation

    public init(inputChannels: Int, outputChannels: Int, largeKernel: Int = 7, smallKernel: Int = 3,
                width: Int = 32, residualBlocks: Int = 8, scale: Int = 8, activation: Activation = .prelu) {
        self.inputChannels=inputChannels; self.outputChannels=outputChannels
        self.largeKernel=largeKernel; self.smallKernel=smallKernel; self.width=width
        self.residualBlocks=residualBlocks; self.scale=scale; self.activation=activation
    }

    fileprivate var stages: Int { scale.trailingZeroBitCount }

    fileprivate func validate() throws {
        guard min(inputChannels,outputChannels,largeKernel,smallKernel,width)>0,
              width<=Int(Int32.max)/8, residualBlocks>=0, [2,4,8].contains(scale) else {
            throw TrainingError("Invalid SRResNet configuration")
        }
    }
}

private struct SRLayout {
    var parameters=[String:[Int]](), buffers=[String:[Int]](), aliases=[String:String]()
    init(_ c: SRResNetConfiguration) {
        func conv(_ key: String,_ n: Int,_ m: Int,_ k: Int) {
            parameters[key+".weight"]=[m,n,k,k,k]; parameters[key+".bias"]=[m]
        }
        func bn(_ key: String) {
            for suffix in [".weight",".bias"] { parameters[key+suffix]=[c.width] }
            for suffix in [".running_mean",".running_var"] { buffers[key+suffix]=[c.width] }
            buffers[key+".num_batches_tracked"]=[]
        }
        if let suffix=c.activation.sharedTensor {
            let key="conv_block1.activation_fn."+suffix
            if suffix=="cap" { buffers[key]=[] } else { parameters[key]=[1] }
            for i in 0..<c.residualBlocks { aliases["residual_blocks.\(i).conv_layers.0.activation_fn."+suffix]=key }
        }
        conv("conv_block1.conv_block.0",c.inputChannels,c.width,c.largeKernel)
        for i in 0..<c.residualBlocks {
            for j in 0..<2 {
                let base="residual_blocks.\(i).conv_layers.\(j).conv_block."
                conv(base+"0",c.width,c.width,c.smallKernel);bn(base+"1")
            }
        }
        conv("conv_block2.conv_block.0",c.width,c.width,c.smallKernel);bn("conv_block2.conv_block.1")
        for i in 0..<c.stages {
            let key="subpixel_convolutional_blocks.\(i)"
            conv(key+".conv",c.width,c.width*8,c.smallKernel); parameters[key+".prelu.weight"]=[1]
        }
        conv("conv_block3.conv_block.0",c.width,c.outputChannels,c.largeKernel)
    }
}

public struct SRResNetPullback: Encodable {
    public let prediction, loss, inputGradient: FloatTensor
    public let parameterGradients: [String:FloatTensor]
}

/// Trainable 3-D SRResNet with canonical PyTorch filter order and persistent BatchNorm3d state.
public struct SRResNet3D {
    public let configuration: SRResNetConfiguration
    public let parameters: [String:MLXArray]
    public private(set) var buffers: [String:MLXArray]
    private static let schema="PhysicsNeMo.SRResNet3D.1"

    public init(configuration c: SRResNetConfiguration, parameters p: [String:MLXArray], buffers b: [String:MLXArray]) throws {
        try c.validate()
        let layout=SRLayout(c)
        guard Set(p.keys)==Set(layout.parameters.keys),Set(b.keys)==Set(layout.buffers.keys) else {
            throw TrainingError("Incorrect SRResNet checkpoint keys")
        }
        for (name,shape) in layout.parameters.merging(layout.buffers,uniquingKeysWith:{ x,_ in x }) {
            guard let v=p[name] ?? b[name],v.shape==shape else { throw TrainingError("Incorrect SRResNet shape for "+name) }
            if name.hasSuffix(".num_batches_tracked") {
                guard v.dtype == .int64, v.item(Int64.self)>=0 else { throw TrainingError("Invalid BatchNorm counter") }
            } else {
                guard v.dtype == .float32,isFinite(v).all().item(Bool.self) else { throw TrainingError("Invalid SRResNet tensor "+name) }
                if name.hasSuffix(".running_var"),v.min().item(Float.self)<0 { throw TrainingError("Negative BatchNorm variance") }
            }
        }
        configuration=c; parameters=p; buffers=b
    }

    public init(configuration c: SRResNetConfiguration, seed: UInt64) throws {
        try c.validate()
        let layout=SRLayout(c);var p=[String:MLXArray](),b=[String:MLXArray](),key=MLXRandom.key(seed)
        for name in layout.parameters.keys.sorted() {
            let shape=layout.parameters[name]!,prefix=String(name.dropLast(name.hasSuffix(".bias") ? 5 : 7))
            let w=layout.parameters[prefix+".weight"]
            if let filter=w,filter.count==5 {
                let fan=filter.dropFirst().reduce(Float(1)) { $0*Float($1) },bound=1/sqrt(fan)
                let (next,k)=MLXRandom.split(key:key);key=next
                p[name]=MLXRandom.uniform(-bound..<bound,shape,key:k)
            } else if name.hasSuffix("prelu.weight") || name=="conv_block1.activation_fn.weight" {
                p[name]=MLXArray([Float(0.25)])
            } else {
                p[name]=name.hasSuffix(".bias") ? MLXArray.zeros(shape) : MLXArray.ones(shape)
            }
        }
        for (name,shape) in layout.buffers {
            if name.hasSuffix(".num_batches_tracked") { b[name]=MLXArray(Int64(0)) }
            else if name.hasSuffix(".running_mean") { b[name]=MLXArray.zeros(shape) }
            else { b[name]=MLXArray.ones(shape) }
        }
        try self.init(configuration:c,parameters:p,buffers:b)
    }

    public init(contentsOf url: URL) throws {
        let (state,meta)=try loadArraysAndMetadata(url:url)
        guard meta["schema"]==Self.schema, let text=meta["configuration"] else { throw TrainingError("Expected SRResNet safetensors") }
        let c=try JSONDecoder().decode(SRResNetConfiguration.self,from:Data(text.utf8));try c.validate()
        let layout=SRLayout(c)
        let expected=Set(layout.parameters.keys).union(layout.buffers.keys).union(layout.aliases.keys)
        guard Set(state.keys)==expected else { throw TrainingError("Incomplete SRResNet state dictionary") }
        for (alias,canonical) in layout.aliases {
            let a=state[alias]!, b=state[canonical]!
            guard a.dtype==b.dtype,a.shape==b.shape,a.arrayEqual(b).item(Bool.self) else {
                throw TrainingError("Inconsistent shared activation state "+alias)
            }
        }
        try self.init(configuration:c,parameters:state.filter { layout.parameters[$0.key] != nil },
                      buffers:state.filter { layout.buffers[$0.key] != nil })
    }

    public func save(to url: URL) throws {
        var state=parameters.merging(buffers) { p,_ in p }
        for (alias,key) in SRLayout(configuration).aliases { state[alias]=state[key] }
        let text=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:state,metadata:["schema":Self.schema,"configuration":text]).write(to:url,options:.atomic)
    }

    private func validateInput(_ x: MLXArray, training: Bool) throws {
        let c=configuration
        guard x.ndim==5,x.dtype == .float32,x.dim(1)==c.inputChannels,x.shape.suffix(3).allSatisfy({ $0>0 }) else {
            throw TrainingError("Expected an FP32 NCDHW input for SRResNet")
        }
        let first=x.shape.suffix(3).map { $0+(c.largeKernel.isMultiple(of:2) ? 1 : 0) }
        if c.activation == .stan && first[2] != 1 { throw TrainingError("Stan expects a trailing spatial width of one") }
        if c.smallKernel.isMultiple(of:2) && !first.allSatisfy({ $0==1 }) {
            throw TrainingError("Even internal convolution kernels produce incompatible residual extents")
        }
        if c.smallKernel.isMultiple(of:2) && (c.residualBlocks>1 || (c.residualBlocks>0 && c.activation == .stan)) {
            throw TrainingError("Incompatible spatial extents in residual block")
        }
        if training {
            if x.dim(0)==1 && first.allSatisfy({ $0==1 }) && !c.smallKernel.isMultiple(of:2) {
                throw TrainingError("BatchNorm training needs more than one value per channel")
            }
            for (k,v) in buffers where k.hasSuffix(".num_batches_tracked") && v.item(Int64.self)==Int64.max {
                throw TrainingError("BatchNorm counter overflow")
            }
        }
    }

    private func forward(_ input: MLXArray, _ p: [String:MLXArray], training: Bool, collect: Bool) -> (MLXArray,[String:MLXArray]) {
        let c=configuration
        var next=buffers
        let shared=c.activation.sharedTensor.flatMap { p["conv_block1.activation_fn."+$0] ?? buffers["conv_block1.activation_fn."+$0] }
        func conv(_ x: MLXArray,_ name: String) -> MLXArray {
            let w=p[name+".weight"]!, k=w.dim(2)
            return conv3d(x,w.transposed(0,2,3,4,1),padding:IntOrTriple(k/2))+p[name+".bias"]!
        }
        func norm(_ x: MLXArray,_ name: String) -> MLXArray {
            SpatialNormalization(.batch).apply(x,key:name,parameters:p,buffers:buffers,
                                               training:training,collect:collect,next:&next)
        }
        if input.dim(0)==0 {
            var dims=Array(input.shape.suffix(3))
            for axis in dims.indices {
                let start=dims[axis]+(c.largeKernel.isMultiple(of:2) ? 1 : 0),inc=c.smallKernel.isMultiple(of:2) ? 1 : 0
                var n=start+2*inc*c.residualBlocks+inc
                for _ in 0..<c.stages { n=(n+inc)*2 }
                dims[axis]=n+(c.largeKernel.isMultiple(of:2) ? 1 : 0)
            }
            if training && collect {
                for (k,v) in buffers where k.hasSuffix(".num_batches_tracked") { next[k]=MLXArray(v.item(Int64.self)+1) }
            }
            return (MLXArray.zeros([0,c.outputChannels]+dims),next)
        }
        var x=input.transposed(0,2,3,4,1)
        x=c.activation.apply(conv(x,"conv_block1.conv_block.0"),shared:shared)
        let skip=x
        for i in 0..<c.residualBlocks {
            let key="residual_blocks.\(i).conv_layers."
            var h=norm(conv(x,key+"0.conv_block.0"),key+"0.conv_block.1")
            h=c.activation.apply(h,shared:shared)
            h=norm(conv(h,key+"1.conv_block.0"),key+"1.conv_block.1")
            x=x+h
        }
        x=skip+norm(conv(x,"conv_block2.conv_block.0"),"conv_block2.conv_block.1")
        for i in 0..<c.stages {
            let key="subpixel_convolutional_blocks.\(i)"
            x=PixelShuffle3D.doubleSpatial(conv(x,key+".conv"))
            x=which(x .> 0,x,x*p[key+".prelu.weight"]!)
        }
        return (conv(x,"conv_block3.conv_block.0").transposed(0,4,1,2,3),next)
    }

    public func callAsFunction(_ input: MLXArray, replacing overrides: [String:MLXArray] = [:]) throws -> MLXArray {
        try validateInput(input,training:false)
        for (name,v) in overrides {
            guard parameters[name]?.shape==v.shape,v.dtype == .float32 else { throw TrainingError("Invalid parameter "+name) }
        }
        return forward(input,parameters.merging(overrides) { _,new in new },training:false,collect:false).0
    }

    public mutating func trainingForward(_ input: MLXArray) throws -> MLXArray {
        try validateInput(input,training:true)
        let (out,next)=forward(input,parameters,training:true,collect:true)
        eval(Array(next.values));buffers=next
        return out
    }

    public mutating func pullback(_ input: FloatTensor,cotangent: FloatTensor,training: Bool = false) throws -> SRResNetPullback {
        func checkedVolume(_ value: FloatTensor,_ name: String) throws -> MLXArray {
            if value.shape.count==5,value.shape[0]==0,value.shape.dropFirst().allSatisfy({ $0>0 && $0<=Int(Int32.max) }),
               value.values.isEmpty,value.dtype=="float32" { return MLXArray.zeros(value.shape) }
            return try value.checked(name)
        }
        let x=try checkedVolume(input,"grid"),q=try checkedVolume(cotangent,"cotangent")
        try validateInput(x,training:training)
        let (y,next)=forward(x,parameters,training:training,collect:training)
        guard y.shape==q.shape else { throw TrainingError("Incorrect SRResNet cotangent shape") }
        if x.dim(0)==0 {
            if training { buffers=next }
            return SRResNetPullback(prediction:FloatTensor(y),loss:FloatTensor(shape:[],values:[0]),inputGradient:input,
                parameterGradients:parameters.mapValues { FloatTensor(MLXArray.zeros(like:$0)) })
        }
        let names=parameters.keys.sorted(), model=self
        let arguments=[x]+names.map { parameters[$0]! }
        let loss: ([MLXArray])->[MLXArray] = { args in
            let weights=Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst()))
            return [(model.forward(args[0],weights,training:training,collect:false).0*q).sum()]
        }
        let (values,grads)=valueAndGrad(loss,argumentNumbers:Array(arguments.indices))(arguments)
        let result=SRResNetPullback(prediction:FloatTensor(y),loss:FloatTensor(values[0]),inputGradient:FloatTensor(grads[0]),
                         parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,grads.dropFirst().map(FloatTensor.init))))
        if training { eval(Array(next.values));buffers=next }
        return result
    }
}
