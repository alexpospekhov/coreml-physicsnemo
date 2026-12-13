import Foundation
import MLX

/// Source pixel addresses for the six padded DLWP faces, before the north-pole convolution flip.
public struct DLWPHalo {
    public let side, radius: Int
    public let indices: [Int32]

    public init(side n: Int, radius p: Int) throws {
        guard n>0, p>=0, p<=n, n<=Int(Int32.max)/6/n else { throw TrainingError("Invalid cube face dimensions") }
        let width=n+2*p
        guard width<=Int(Int32.max)/6/width else { throw TrainingError("Padded cube exceeds Int32 indexing") }
        self.side=n;self.radius=p
        func id(_ f: Int,_ y: Int,_ x: Int,_ turns: Int = 0) -> Int32 {
            let a,b: Int
            switch (turns+4)%4 {
            case 1: (a,b)=(x,n-1-y)
            case 2: (a,b)=(n-1-y,n-1-x)
            case 3: (a,b)=(n-1-x,y)
            default: (a,b)=(y,x)
            }
            return Int32((f*n+a)*n+b)
        }
        func extended(_ v: Int) -> Int { v<0 ? v+p : (v>=n ? v-p : v) }
        var ids=[Int32]();ids.reserveCapacity(6*width*width)
        for f in 0..<6 {
            for y in -p..<(n+p) {
                for x in -p..<(n+p) {
                    let index: Int32
                    if f<4 {
                        if y<0 { index=id(4,n+y,extended(x),-f) }
                        else if y>=n { index=id(5,y-n,extended(x),f) }
                        else if x<0 { index=id((f+3)%4,y,n+x) }
                        else if x>=n { index=id((f+1)%4,y,x-n) }
                        else { index=id(f,y,x) }
                    } else {
                        let turn=f==4 ? -1 : 1
                        if x<0 { index=id(3,extended(y),n+x,turn) }
                        else if x>=n { index=id(1,extended(y),x-n,-turn) }
                        else if y<0 { index=id(f==4 ? 5 : 0,n+y,x) }
                        else if y>=n { index=id(f==4 ? 0 : 4,y-n,x) }
                        else { index=id(f,y,x) }
                    }
                    ids.append(index)
                }
            }
        }
        indices=ids
    }
}

public struct DLWPConfiguration: Codable, Equatable {
    public let inputChannels,outputChannels,width,depth: Int
    public let activation: SRResNetConfiguration.Activation
    public let lower,upper: Float?
    public init(inputChannels: Int,outputChannels: Int,width: Int = 64,depth: Int = 2,
                activation: SRResNetConfiguration.Activation = .leakyReLU,lower: Float? = nil,upper: Float? = 10) {
        self.inputChannels=inputChannels;self.outputChannels=outputChannels;self.width=width;self.depth=depth
        self.activation=activation;self.lower=lower;self.upper=upper
    }

    func validate() throws {
        guard min(inputChannels,outputChannels,width)>0,(1..<30).contains(depth),width<=Int(Int32.max)/(1<<depth),
              lower?.isFinite != false,upper?.isFinite != false else { throw TrainingError("Invalid DLWP configuration") }
    }

    fileprivate func shapes() -> [String:[Int]] {
        var result=[String:[Int]]()
        func pair(_ path: String,_ n: Int,_ m: Int,_ k: Int) {
            for hemisphere in ["equatorial","polar"] {
                result[hemisphere+"_"+path+".weight"]=[m,n,k,k]
                result[hemisphere+"_"+path+".bias"]=[m]
            }
        }
        for i in 0..<depth {
            let m=width<<i
            pair("downsample.\(2*i)",i==0 ? inputChannels : m/2,m,3)
            pair("downsample.\(2*i+1)",m,m,3)
        }
        let m=width<<(depth-1)
        pair("mid_layers.0",m,2*m,3);pair("mid_layers.1",2*m,m,3)
        for i in 0..<depth {
            let n=width<<(depth-i-1)
            pair("upsample.\(2*i)",2*n,n,3);pair("upsample.\(2*i+1)",n,i==depth-1 ? n : n/2,3)
        }
        pair("last",width,outputChannels,1)
        if let suffix=activation.sharedTensor { result["activation_fn."+suffix]=suffix=="cap" ? [] : [1] }
        return result
    }
}

public struct DLWPPullback: Encodable {
    public let prediction,loss,inputGradient: FloatTensor
    public let parameterGradients: [String:FloatTensor]
}

public struct DLWPNetwork {
    public let configuration: DLWPConfiguration
    public let parameters,buffers: [String:MLXArray]
    private static let schema="PhysicsNeMo.DLWP.1"

    public init(configuration c: DLWPConfiguration,state: [String:MLXArray]) throws {
        try c.validate()
        try GraphMLP.validate(state,layout:c.shapes())
        configuration=c;parameters=state.filter { $0.key != "activation_fn.cap" };buffers=state.filter { $0.key=="activation_fn.cap" }
    }

    public init(configuration c: DLWPConfiguration,seed: UInt64) throws {
        try c.validate()
        let layout=c.shapes();var rng=MLXRandom.key(seed),state=[String:MLXArray]()
        for k in layout.keys.sorted() {
            let shape=layout[k]!
            if k.hasPrefix("activation_fn.") { state[k]=MLXArray.ones(shape)*(c.activation == .prelu ? Float(0.25) : Float(1));continue }
            let weight=layout[k.split(separator:".").dropLast().joined(separator:".")+".weight"]!
            let bound=1/sqrt(weight.dropFirst().reduce(Float(1)) { $0*Float($1) })
            let (next,key)=MLXRandom.split(key:rng);rng=next;state[k]=MLXRandom.uniform(-bound..<bound,shape,key:key)
        }
        try self.init(configuration:c,state:state)
    }

    public init(contentsOf url: URL) throws {
        let (state,m)=try loadArraysAndMetadata(url:url)
        guard m["schema"]==Self.schema,let cfg=m["configuration"] else { throw TrainingError("Expected DLWP safetensors") }
        try self.init(configuration:JSONDecoder().decode(DLWPConfiguration.self,from:Data(cfg.utf8)),state:state)
    }

    public func save(to url: URL) throws {
        let cfg=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:parameters.merging(buffers){a,_ in a},metadata:["schema":Self.schema,"configuration":cfg]).write(to:url,options:.atomic)
    }

    private func halos(_ x:MLXArray) throws -> [Int:MLXArray] {
        let c=configuration
        guard x.ndim==5,x.dtype == .float32,x.dim(1)==c.inputChannels,x.dim(2)==6,
              x.dim(3)==x.dim(4),x.dim(3)>0,x.dim(3).isMultiple(of:1<<c.depth) else {throw TrainingError("Expected FP32 N,C,6,S,S divisible by pooling factor")}
        if c.activation == .stan {throw TrainingError("Stan requires unit width at every encoder and decoder activation")}
        var table=[Int:MLXArray]()
        for i in 0...c.depth {
            let n=x.dim(3)>>i
            table[n]=MLXArray(try DLWPHalo(side:n,radius:1).indices)
        }
        return table
    }

    private func forward(_ input: MLXArray,_ p: [String:MLXArray],_ halos: [Int:MLXArray]) -> MLXArray {
        let c=configuration,b=input.dim(0)
        if b==0 {return MLXArray.zeros([0,c.outputChannels,6,input.dim(3),input.dim(4)])}
        let shared=c.activation.sharedTensor.flatMap { p["activation_fn."+$0] ?? buffers["activation_fn."+$0] }
        func conv(_ x:MLXArray,_ key:String,last:Bool = false)->MLXArray {
            let n=x.dim(2),ch=x.dim(4),w=last ? n : n+2
            let a=last ? x : x.reshaped([b,6*n*n,ch]).take(halos[n]!,axis:1).reshaped([b,6,w,w,ch])
            func region(_ x:MLXArray,_ name:String)->MLXArray {
                let k=name+"_"+key
                return conv2d(x,p[k+".weight"]!.transposed(0,2,3,1))+p[k+".bias"]!
            }
            let equator=region(a[0...,0..<4].reshaped([4*b,w,w,ch]),"equatorial")
            let north=a[0...,5].take(MLXArray(Array((0..<w).reversed()).map(Int32.init)),axis:2)
            let polar=region(concatenated([a[0...,4],north],axis:0),"polar")
            let right=polar[b..<(2*b)].take(MLXArray(Array((0..<n).reversed()).map(Int32.init)),axis:2)
            var y=concatenated([equator.reshaped([b,4,n,n,-1]),stacked([polar[0..<b],right],axis:1)],axis:1)
            if !last {
                y=c.activation.apply(y,shared:shared)
                if let lo=c.lower {y=which(y .< lo,MLXArray(lo),y)}
                if let hi=c.upper {y=which(y .> hi,MLXArray(hi),y)}
            }
            return y
        }
        var x=input.transposed(0,2,3,4,1),skips=[MLXArray]()
        for i in 0..<c.depth {
            x=conv(conv(x,"downsample.\(2*i)"),"downsample.\(2*i+1)")
            skips.append(x)
            let n=x.dim(2)/2
            x=x.reshaped([b,6,n,2,n,2,-1]).mean(axes:[3,5])
        }
        x=conv(conv(x,"mid_layers.0"),"mid_layers.1")
        for i in 0..<c.depth {
            let idx=MLXArray((0..<(2*x.dim(2))).map { Int32($0/2) })
            x=concatenated([x.take(idx,axis:2).take(idx,axis:3),skips[c.depth-1-i]],axis:4)
            x=conv(conv(x,"upsample.\(2*i)"),"upsample.\(2*i+1)")
        }
        return conv(x,"last",last:true).transposed(0,4,1,2,3)
    }

    public func callAsFunction(_ x:MLXArray,replacing overrides:[String:MLXArray] = [:]) throws -> MLXArray {
        let h=try halos(x)
        for (k,v) in overrides {guard parameters[k]?.shape==v.shape,v.dtype == .float32 else {throw TrainingError("Invalid DLWP parameter "+k)}}
        return forward(x,parameters.merging(overrides){_,v in v},h)
    }

    public func pullback(_ input:FloatTensor,cotangent:FloatTensor) throws -> DLWPPullback {
        func checkedCube(_ value: FloatTensor,_ name: String) throws -> MLXArray {
            if value.shape.count==5,value.shape[0]==0,value.shape.dropFirst().allSatisfy({ $0>0 && $0<=Int(Int32.max) }),
               value.values.isEmpty,value.dtype=="float32" { return MLXArray.zeros(value.shape) }
            return try value.checked(name)
        }
        let x=try checkedCube(input,"input"),q=try checkedCube(cotangent,"cotangent"),h=try halos(x)
        let y=forward(x,parameters,h)
        guard y.shape==q.shape else {throw TrainingError("Invalid DLWP cotangent shape")}
        if x.dim(0)==0 {
            return DLWPPullback(prediction:FloatTensor(y),loss:FloatTensor(shape:[],values:[0]),inputGradient:input,
                parameterGradients:parameters.mapValues { FloatTensor(MLXArray.zeros(like:$0)) })
        }
        let names=parameters.keys.sorted()
        let args=[x]+names.map { parameters[$0]! }
        let loss:([MLXArray])->[MLXArray]={ a in
            let weights=Dictionary(uniqueKeysWithValues:zip(names,a.dropFirst()))
            return [(forward(a[0],weights,h)*q).sum()]
        }
        let (values,g)=valueAndGrad(loss,argumentNumbers:Array(args.indices))(args)
        return DLWPPullback(prediction:FloatTensor(y),loss:FloatTensor(values[0]),inputGradient:FloatTensor(g[0]),
                  parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,g.dropFirst().map(FloatTensor.init))))
    }
}
