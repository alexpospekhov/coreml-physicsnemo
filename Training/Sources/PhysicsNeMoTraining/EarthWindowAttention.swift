import Foundation
import MLX

/// Windowed earth-specific self-attention used in the Pangu and Fengwu backbones.
public struct EarthWindowAttention {
    public let windows: EarthWindows
    public let channels,heads: Int
    public let parameters: [String:MLXArray]
    public let scale,attentionDropout,projectionDropout: Float

    public init(windows: EarthWindows,channels: Int,heads: Int,qkvBias: Bool = true,qkScale: Float? = nil,
                attentionDropout: Float = 0,projectionDropout: Float = 0,parameters: [String:MLXArray]) throws {
        guard channels>0,channels<=Int(Int32.max)/3,heads>0,channels.isMultiple(of:heads),
              (0...1).contains(attentionDropout),(0...1).contains(projectionDropout),qkScale?.isFinite != false else {
            throw TrainingError("Invalid earth-attention configuration")
        }
        var layout=["earth_position_bias_table":[windows.biasRows,windows.windowTypes,heads],
                    "qkv.weight":[3*channels,channels],"proj.weight":[channels,channels],"proj.bias":[channels]]
        if qkvBias {layout["qkv.bias"]=[3*channels]}
        try GraphMLP.validate(parameters,layout:layout)
        self.windows=windows;self.channels=channels;self.heads=heads;self.parameters=parameters
        self.attentionDropout=attentionDropout;self.projectionDropout=projectionDropout
        if let qkScale,qkScale != 0 {self.scale=qkScale} else {self.scale=1/sqrt(Float(channels/heads))}
    }

    public func callAsFunction(_ x: MLXArray,mask: MLXArray? = nil,training: Bool = false,seed: UInt64? = nil,
                               replacing overrides: [String:MLXArray] = [:]) throws -> MLXArray {
        let t=windows.tokenCount,types=windows.windowTypes,l=windows.longitudeWindows
        guard x.ndim==4,x.dtype == .float32,x.dim(1)==types,x.dim(2)==t,x.dim(3)==channels else {
            throw TrainingError("Expected [batch-longitude,window-type,tokens,channels] features")
        }
        if let mask {
            guard mask.shape==[l,types,t,t],mask.dtype == .float32,x.dim(0).isMultiple(of:l) else {
                throw TrainingError("Earth-attention window mask differs from the input")
            }
        }
        for (k,v) in overrides {
            guard parameters[k]?.shape==v.shape,v.dtype == .float32 else {throw TrainingError("Invalid replacement for "+k)}
        }
        return compute(x,mask:mask,training:training,seed:seed ?? (training ? UInt64.random(in:.min ... .max) : 0),
                       parameters:parameters.merging(overrides){_,v in v})
    }

    private func compute(_ x:MLXArray,mask:MLXArray?,training:Bool,seed:UInt64,parameters p:[String:MLXArray]) -> MLXArray {
        let t=windows.tokenCount,types=windows.windowTypes,l=windows.longitudeWindows,headWidth=channels/heads
        let b=x.dim(0)
        var joined=x.matmul(p["qkv.weight"]!.transposed())
        if let bias=p["qkv.bias"] {joined=joined+bias}
        let qkv=joined.reshaped([b,types,t,3,heads,headWidth]).transposed(3,0,4,1,2,5)
        let indices=windows.positionIndex.reshaped([-1])
        let bias=p["earth_position_bias_table"]!.take(indices,axis:0).reshaped([t,t,types,heads]).transposed(3,2,0,1)
        var logits=(qkv[0]*scale).matmul(qkv[1].transposed(0,1,2,4,3))+bias
        if let mask {
            logits=(logits.reshaped([b/l,l,heads,types,t,t])+mask.reshaped([1,l,1,types,t,t])).reshaped([b,heads,types,t,t])
        }
        var rng=MLXRandom.key(seed)
        func dropout(_ v: MLXArray,_ probability: Float) -> MLXArray {
            guard training,probability>0 else {return v}
            if probability==1 {return MLXArray.zeros(like:v)}
            let (next,key)=MLXRandom.split(key:rng);rng=next
            let keep=1-probability
            return v*MLXRandom.bernoulli(MLXArray(keep),v.shape,key:key).asType(.float32)/keep
        }
        let attention=dropout(softmax(logits,axis:-1),attentionDropout)
        let mixed=attention.matmul(qkv[2]).transposed(0,2,3,1,4).reshaped([b,types,t,channels])
        return dropout(mixed.matmul(p["proj.weight"]!.transposed())+p["proj.bias"]!,projectionDropout)
    }

    public func gridPullback(_ input:FloatTensor,cotangent:FloatTensor,training:Bool = false,seed:UInt64 = 0) throws -> EarthAttentionPullback {
        let x=try input.checked("earth grid"),q=try cotangent.checked("cotangent")
        guard x.shape==q.shape,x.dim(-1)==channels else {throw TrainingError("Earth-attention cotangent/feature shape mismatch")}
        let partition=try windows.partition(x),shape=partition.shape
        let flat=[shape[0],shape[1],windows.tokenCount,channels]
        let win=partition.reshaped(flat),probe=try windows.partition(q).reshaped(flat),mask=try windows.attentionMask()
        let output=compute(win,mask:mask,training:training,seed:seed,parameters:parameters)
        let names=parameters.keys.sorted(),inputs=[win]+parameters.keys.sorted().map { parameters[$0]! }
        let loss:([MLXArray])->[MLXArray]={ args in
            let weights=Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst()))
            return [(compute(args[0],mask:mask,training:training,seed:seed,parameters:weights)*probe).sum()]
        }
        let (values,grads)=valueAndGrad(loss,argumentNumbers:Array(inputs.indices))(inputs)
        return EarthAttentionPullback(prediction:FloatTensor(try windows.reverse(output.reshaped(shape))),loss:FloatTensor(values[0]),
            inputGradient:FloatTensor(try windows.reverse(grads[0].reshaped(shape))),
            parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,grads.dropFirst().map(FloatTensor.init))))
    }
}

public struct EarthAttentionPullback: Encodable {
    public let prediction,loss,inputGradient:FloatTensor
    public let parameterGradients:[String:FloatTensor]
}
