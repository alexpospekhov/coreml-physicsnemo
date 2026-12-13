import Foundation
import MLX

/// Earth-specific transformer block on flattened [batch, spatial tokens, channels] features.
public struct EarthTransformerBlock {
    public let resolution: [Int]
    public let channels: Int
    public let parameters: [String:MLXArray]
    private let windows: EarthWindows
    private let attention: EarthWindowAttention
    private let mask: MLXArray?
    private let rollEnabled: Bool
    private let drop,dropPath: Float

    public init(resolution: [Int],window: [Int],shift: [Int],channels: Int,heads: Int,mlpRatio: Double = 4,
                qkvBias: Bool = true,qkScale: Float? = nil,drop: Float = 0,attentionDrop: Float = 0,
                dropPath: Float = 0,state: [String:MLXArray]) throws {
        guard (2...3).contains(resolution.count),resolution.count==window.count,window.count==shift.count,
              channels>0,mlpRatio.isFinite,mlpRatio>0,mlpRatio*Double(channels)<=Double(Int32.max),
              (0...1).contains(drop),(0..<1).contains(dropPath) else { throw TrainingError("Invalid earth transformer configuration") }
        let hidden=Int(mlpRatio*Double(channels))
        guard hidden>0 else { throw TrainingError("Empty earth transformer MLP") }
        var paddedShape=[Int]()
        for (n,w) in zip(resolution,window) {
            guard n>0,w>0,n<=Int(Int32.max),w<=Int(Int32.max) else {throw TrainingError("Invalid earth transformer spatial extent")}
            paddedShape.append(((n+w-1)/w)*w)
        }
        let layout=try EarthWindows(resolution:paddedShape,window:window,shift:shift)
        rollEnabled=shift.allSatisfy { $0 != 0 }
        let geometricMask=rollEnabled ? try layout.attentionMask() : nil
        guard let index=state["attn.earth_position_index"],index.shape==layout.positionIndex.shape,
              index.dtype == .int64 || index.dtype == .int32,
              index.arrayEqual(layout.positionIndex.asType(index.dtype)).item(Bool.self) else {
            throw TrainingError("Checkpoint earth-position indices differ")
        }
        if let geometricMask {
            guard let saved=state["attn_mask"],saved.dtype == .float32,saved.shape==geometricMask.shape,
                  saved.arrayEqual(geometricMask).item(Bool.self) else {throw TrainingError("Checkpoint shifted mask differs")}
        } else if state["attn_mask"] != nil { throw TrainingError("Unexpected shifted mask") }
        let p=state.filter { $0.key != "attn.earth_position_index" && $0.key != "attn_mask" }
        var a=[String:MLXArray]()
        for (name,v) in p where name.hasPrefix("attn.") { a[String(name.dropFirst(5))]=v }
        attention=try EarthWindowAttention(windows:layout,channels:channels,heads:heads,qkvBias:qkvBias,qkScale:qkScale,
                                           attentionDropout:attentionDrop,projectionDropout:drop,parameters:a)
        let last=drop>0 ? "mlp.layers.3" : "mlp.layers.2"
        let mlp=["mlp.layers.0.weight":[hidden,channels],"mlp.layers.0.bias":[hidden],
                 last+".weight":[channels,hidden],last+".bias":[channels],
                 "norm1.weight":[channels],"norm1.bias":[channels],"norm2.weight":[channels],"norm2.bias":[channels]]
        try GraphMLP.validate(p.filter { !$0.key.hasPrefix("attn.") },layout:mlp)
        self.windows=layout;self.resolution=resolution;self.channels=channels;parameters=p
        mask=geometricMask;self.drop=drop;self.dropPath=dropPath
    }

    public func callAsFunction(_ input: MLXArray,training: Bool = false,seed: UInt64? = nil,
                               replacing overrides:[String:MLXArray] = [:]) throws -> MLXArray {
        guard input.dtype == .float32,input.ndim==3,input.dim(1)==resolution.reduce(1,*),input.dim(2)==channels else {
            throw TrainingError("Expected flattened earth transformer input")
        }
        for (k,v) in overrides {guard parameters[k]?.shape==v.shape,v.dtype == .float32 else {throw TrainingError("Invalid earth block weight "+k)}}
        let p=parameters.merging(overrides){_,v in v}, b=input.dim(0)
        let tokenShape=[b]+resolution+[channels]
        let pads=zip(windows.resolution,resolution).map { $0-$1 }
        let widths=[IntOrPair(0)]+pads.map { IntOrPair(($0/2,$0-$0/2)) }+[IntOrPair(0)]
        var x=MLXFast.layerNorm(input,weight:p["norm1.weight"],bias:p["norm1.bias"],eps:1e-5).reshaped(tokenShape)
        x=padded(x,widths:widths)
        let axes=Array(1...resolution.count)
        if rollEnabled { for (axis,s) in zip(axes,windows.shift) {x=roll(x,shift:-s,axis:axis)} }
        let w=try windows.partition(x),wshape=w.shape
        let baseSeed=seed ?? (training ? UInt64.random(in:.min ... .max) : 0)
        let replacements=Dictionary(uniqueKeysWithValues:overrides.compactMap { (key,value) -> (String,MLXArray)? in
            key.hasPrefix("attn.") ? (String(key.dropFirst(5)),value) : nil
        })
        let y=try attention(w.reshaped([wshape[0],wshape[1],windows.tokenCount,channels]),mask:mask,
                            training:training,seed:baseSeed,replacing:replacements)
        x=try windows.reverse(y.reshaped(wshape))
        if rollEnabled { for (axis,s) in zip(axes,windows.shift) {x=roll(x,shift:s,axis:axis)} }
        var slices:[any MLXArrayIndex]=[0..<b]
        for (n,pad) in zip(resolution,pads) {slices.append((pad/2)..<(pad/2+n))}
        slices.append(0..<channels)
        func dropped(_ v:MLXArray,_ rate:Float,_ offset:UInt64,perSample:Bool=false)->MLXArray {
            guard training,rate>0 else {return v}
            guard rate<1 else {return MLXArray.zeros(like:v)}
            let shape=perSample ? [b,1,1] : v.shape
            return v*MLXRandom.bernoulli(MLXArray(1-rate),shape,key:MLXRandom.key(baseSeed &+ offset)).asType(.float32)/(1-rate)
        }
        let residual=input+dropped(x[slices].reshaped(input.shape),dropPath,1,perSample:true)
        let normalized=MLXFast.layerNorm(residual,weight:p["norm2.weight"],bias:p["norm2.bias"],eps:1e-5)
        let mid=normalized.matmul(p["mlp.layers.0.weight"]!.transposed())+p["mlp.layers.0.bias"]!
        let activated=0.5*mid*(1+erf(mid*Float(1/sqrt(2.0))))
        let last=drop>0 ? "mlp.layers.3" : "mlp.layers.2"
        let result=dropped(activated,drop,2).matmul(p[last+".weight"]!.transposed())+p[last+".bias"]!
        return residual+dropped(dropped(result,drop,3),dropPath,4,perSample:true)
    }
}
