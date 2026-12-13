import Foundation
import MLX

public struct FengwuConfiguration: Codable {
    public let img_size,patch_size,num_heads,window_size:[Int]
    public let pressure_level,embed_dim:Int
    public init(imageSize:[Int],pressureLevels:Int=37,channels:Int=192,patchSize:[Int]=[4,4],
                heads:[Int]=[6,12,12,6],window:[Int]=[2,6,12]) {
        img_size=imageSize;pressure_level=pressureLevels;embed_dim=channels;patch_size=patchSize
        num_heads=heads;window_size=window
    }
}

public struct FengwuNetwork {
    public static let fields=["surface","z","r","u","v","t"]
    public let configuration:FengwuConfiguration
    public let parameters:[String:MLXArray]
    private let buffers:[String:MLXArray]
    private let stages:[String:[EarthTransformerBlock]]
    private let ny,nx:Int

    public init(configuration c:FengwuConfiguration,state:[String:MLXArray]) throws {
        guard c.img_size.count==2,c.patch_size.count==2,c.window_size.count==3,c.num_heads.count==4,
              c.pressure_level>0,c.pressure_level<=Int(Int32.max)/6,c.embed_dim>0,c.embed_dim<=Int(Int32.max)/8,
              (c.img_size+c.patch_size+c.window_size+c.num_heads).allSatisfy({$0>0 && $0<=Int(Int32.max)}) else {
            throw TrainingError("Invalid Fengwu configuration")
        }
        let h=c.embed_dim,win=Array(c.window_size.suffix(2)),py=c.patch_size[0],px=c.patch_size[1]
        let y=(c.img_size[0]+py-1)/py,x=(c.img_size[1]+px-1)/px
        guard y<=Int(Int32.max)/6/x else {throw TrainingError("Fengwu token count exceeds Int32 indexing")}
        let outer=[y,x],inner=[(y+1)/2,(x+1)/2]
        var shapes=[String:[Int]](),p=[String:MLXArray](),blocks=[String:[EarthTransformerBlock]](),available=state
        func register(_ name:String,_ resolution:[Int],_ window:[Int],_ count:Int,_ dim:Int,_ heads:Int,_ rates:[Float]) throws {
            var items=[EarthTransformerBlock]()
            for i in 0..<count {
                let key=name+".\(i)."
                let entries=available.filter { $0.key.hasPrefix(key) }
                let local=Dictionary(uniqueKeysWithValues:entries.map { (String($0.key.dropFirst(key.count)),$0.value) })
                let shifts=window.count==3 ? [1,3,6] : [3,6]
                let block=try EarthTransformerBlock(resolution:resolution,window:window,
                          shift:i.isMultiple(of:2) ? Array(repeating:0,count:window.count) : shifts,
                          channels:dim,heads:heads,dropPath:rates[i],state:local)
                items.append(block)
                for k in entries.keys {available.removeValue(forKey:k)}
                for (k,v) in block.parameters {p[key+k]=v}
            }
            blocks[name]=items
        }
        let rates=(0..<8).map { Float($0)*0.2/7 }
        for (j,field) in Self.fields.enumerated() {
            let n=j==0 ? 4 : c.pressure_level,e="encoder_"+field+".",d="decoder_"+field+"."
            shapes[e+"patchembed2d.proj.weight"]=[h,n,py,px];shapes[e+"patchembed2d.proj.bias"]=[h]
            shapes[e+"downsample.linear.weight"]=[2*h,4*h]
            shapes[d+"upsample.linear1.weight"]=[4*h,2*h];shapes[d+"upsample.linear2.weight"]=[h,h]
            for (k,size) in [(e+"downsample.norm",4*h),(d+"upsample.norm",h)] {
                shapes[k+".weight"]=[size];shapes[k+".bias"]=[size]
            }
            shapes[d+"patchrecovery2d.conv.weight"]=[2*h,n,py,px];shapes[d+"patchrecovery2d.conv.bias"]=[n]
            for prefix in [e,d] {
                try register(prefix+"blocks",outer,win,2,h,c.num_heads[0],Array(rates.prefix(2)))
                try register(prefix+"blocks_middle",inner,win,6,2*h,c.num_heads[1],Array(rates.suffix(6)))
            }
        }
        try register("fuser.blocks",[6]+inner,c.window_size,6,2*h,c.num_heads[1],Array(repeating:0.2,count:6))
        try GraphMLP.validate(available,layout:shapes)
        p.merge(available){_,new in new}
        configuration=c;parameters=p;buffers=state.filter {p[$0.key]==nil};stages=blocks;ny=y;nx=x
    }

    public init(contentsOf url:URL) throws {
        let (state,m)=try loadArraysAndMetadata(url:url)
        guard m["schema"]=="PhysicsNeMo.Fengwu.1",let cfg=m["configuration"] else {throw TrainingError("Expected Fengwu safetensors")}
        try self.init(configuration:JSONDecoder().decode(FengwuConfiguration.self,from:Data(cfg.utf8)),state:state)
    }

    public func save(to url:URL) throws {
        let cfg=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:parameters.merging(buffers){a,_ in a},metadata:["schema":"PhysicsNeMo.Fengwu.1","configuration":cfg])
            .write(to:url,options:.atomic)
    }

    public func prepareInput(_ fields:[MLXArray]) throws -> MLXArray {
        guard fields.count==6,fields[0].ndim==4 else {throw TrainingError("Expected six Fengwu fields")}
        let b=fields[0].dim(0)
        for (i,x) in fields.enumerated() {
            guard x.dtype == .float32,x.shape==[b,i==0 ? 4 : configuration.pressure_level]+configuration.img_size else {
                throw TrainingError("Invalid "+Self.fields[i]+" field")
            }
        }
        return concatenated(fields,axis:1)
    }

    public func callAsFunction(_ input:MLXArray,training:Bool=false,seed:UInt64?=nil,replacing overrides:[String:MLXArray]=[:]) throws -> [MLXArray] {
        let c=configuration
        guard input.ndim==4,input.dtype == .float32,input.shape==[input.dim(0),4+5*c.pressure_level]+c.img_size else {throw TrainingError("Invalid packed Fengwu input")}
        for (k,v) in overrides {guard parameters[k]?.shape==v.shape,v.dtype == .float32 else {throw TrainingError("Invalid Fengwu weight "+k)}}
        let p=parameters.merging(overrides){_,v in v},b=input.dim(0),h=c.embed_dim,dy=(ny+1)/2,dx=(nx+1)/2
        let base=seed ?? (training ? UInt64.random(in:.min ... .max) : 0)
        var ordinal:UInt64=0
        func stage(_ key:String,_ initial:MLXArray) throws -> MLXArray {
            var x=initial
            for (i,block) in stages[key]!.enumerated() {
                let prefix=key+".\(i)."
                let updates=Dictionary(uniqueKeysWithValues:overrides.filter { $0.key.hasPrefix(prefix) }.map {(String($0.key.dropFirst(prefix.count)),$0.value)})
                x=try block(x,training:training,seed:base &+ 16*ordinal,replacing:updates)
                ordinal+=1
            }
            return x
        }
        func norm(_ x:MLXArray,_ key:String)->MLXArray { MLXFast.layerNorm(x,weight:p[key+".weight"],bias:p[key+".bias"],eps:1e-5) }
        func pad(_ n:Int)->IntOrPair { IntOrPair((n/2,n-n/2)) }
        let hy=c.img_size[0],wx=c.img_size[1],ph=ny*c.patch_size[0]-hy,pw=nx*c.patch_size[1]-wx
        let zero=IntOrPair(0),stride=IntOrPair(c.patch_size)
        var skip=[MLXArray](),streams=[MLXArray](),start=0
        for (i,name) in Self.fields.enumerated() {
            let e="encoder_"+name+".",count=i==0 ? 4 : c.pressure_level
            let raw=input[0...,start..<(start+count)].transposed(0,2,3,1)
            start+=count
            let z=padded(raw,widths:[zero,pad(ph),pad(pw),zero])
            let patch=conv2d(z,p[e+"patchembed2d.proj.weight"]!.transposed(0,2,3,1),stride:stride)+p[e+"patchembed2d.proj.bias"]!
            let top=try stage(e+"blocks",patch.reshaped([b,ny*nx,h]))
            skip.append(top)
            let merge=padded(top.reshaped([b,ny,nx,h]),widths:[zero,pad(dy*2-ny),pad(dx*2-nx),zero])
                .reshaped([b,dy,2,dx,2,h]).transposed(0,1,3,2,4,5).reshaped([b,dy*dx,4*h])
            let down=norm(merge,e+"downsample.norm").matmul(p[e+"downsample.linear.weight"]!.transposed())
            streams.append(try stage(e+"blocks_middle",down))
        }
        let mixed=try stage("fuser.blocks",concatenated(streams,axis:1)).reshaped([b,6,dy*dx,2*h])
        var outputs=[MLXArray]()
        for (i,name) in Self.fields.enumerated() {
            let d="decoder_"+name+"."
            let mid=try stage(d+"blocks_middle",mixed[0...,i])
            let up=mid.matmul(p[d+"upsample.linear1.weight"]!.transposed()).reshaped([b,dy,dx,2,2,h])
                .transposed(0,1,3,2,4,5).reshaped([b,dy*2,dx*2,h])
            let top=norm(up[0...,0..<ny,0..<nx].reshaped([b,ny*nx,h]),d+"upsample.norm").matmul(p[d+"upsample.linear2.weight"]!.transposed())
            let decoded=try stage(d+"blocks",top)
            let cat=concatenated([decoded,skip[i]],axis:2).reshaped([b,ny,nx,2*h])
            let out=convTransposed2d(cat,p[d+"patchrecovery2d.conv.weight"]!.transposed(1,2,3,0),stride:stride)+p[d+"patchrecovery2d.conv.bias"]!
            outputs.append(out[0...,(ph/2)..<(ph/2+hy),(pw/2)..<(pw/2+wx)].transposed(0,3,1,2))
        }
        return outputs
    }
}
