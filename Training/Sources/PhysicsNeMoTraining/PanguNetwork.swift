import Foundation
import MLX

public struct PanguConfiguration: Codable {
    public let img_size, patch_size, num_heads, window_size: [Int]
    public let embed_dim: Int
    public init(imageSize:[Int],patchSize:[Int] = [2,4,4],channels:Int = 192,
                heads:[Int] = [6,12,12,6],window:[Int] = [2,6,12]) {
        img_size=imageSize;patch_size=patchSize;embed_dim=channels;num_heads=heads;window_size=window
    }
}

public struct PanguNetwork {
    public let configuration:PanguConfiguration
    public let parameters:[String:MLXArray]
    private let buffers:[String:MLXArray]
    private let stages:[[EarthTransformerBlock]]
    private let ny,nx:Int

    public init(configuration c:PanguConfiguration,state:[String:MLXArray]) throws {
        guard c.img_size.count==2,c.patch_size.count==3,c.patch_size[0]==2,c.num_heads.count==4,
              c.window_size.count==3,c.embed_dim>0,c.embed_dim<=Int(Int32.max)/8,
              (c.img_size+c.patch_size+c.window_size+c.num_heads).allSatisfy({$0>0 && $0<=Int(Int32.max)}) else {
            throw TrainingError("Invalid Pangu configuration")
        }
        let y=(c.img_size[0]+c.patch_size[1]-1)/c.patch_size[1],x=(c.img_size[1]+c.patch_size[2]-1)/c.patch_size[2]
        guard y<=Int(Int32.max)/8/x else {throw TrainingError("Pangu token count exceeds Int32")}
        let h=c.embed_dim,patch=c.patch_size
        var shapes=["patchembed2d.proj.weight":[h,7]+Array(patch.suffix(2)),"patchembed3d.proj.weight":[h,5]+patch,
                    "patchrecovery2d.conv.weight":[2*h,4]+Array(patch.suffix(2)),"patchrecovery3d.conv.weight":[2*h,5]+patch,
                    "downsample.linear.weight":[2*h,4*h],"upsample.linear1.weight":[4*h,2*h],"upsample.linear2.weight":[h,h]]
        for (name,n) in [("patchembed2d.proj",h),("patchembed3d.proj",h),("patchrecovery2d.conv",4),("patchrecovery3d.conv",5)] {
            shapes[name+".bias"]=[n]
        }
        for (name,n) in [("downsample.norm",4*h),("upsample.norm",h)] {
            shapes[name+".weight"]=[n];shapes[name+".bias"]=[n]
        }
        var pending=state,layers=[[EarthTransformerBlock]](),trainable=[String:MLXArray]()
        for (i,count) in [2,6,6,2].enumerated() {
            let inner=i==1 || i==2,res=inner ? [8,(y+1)/2,(x+1)/2] : [8,y,x]
            var blocks=[EarthTransformerBlock]()
            for j in 0..<count {
                let prefix="layer\(i+1).blocks.\(j)."
                let entries=pending.filter { $0.key.hasPrefix(prefix) }
                let local=Dictionary(uniqueKeysWithValues:entries.map { (String($0.key.dropFirst(prefix.count)),$0.value) })
                let block=try EarthTransformerBlock(resolution:res,window:c.window_size,shift:j.isMultiple(of:2) ? [0,0,0] : [1,3,6],
                    channels:inner ? 2*h : h,heads:c.num_heads[i],dropPath:0.2*Float(j+(inner ? 2 : 0))/7,state:local)
                blocks.append(block)
                for key in entries.keys {pending.removeValue(forKey:key)}
                for (key,v) in block.parameters {trainable[prefix+key]=v}
            }
            layers.append(blocks)
        }
        try GraphMLP.validate(pending,layout:shapes)
        trainable.merge(pending){_,v in v}
        configuration=c;parameters=trainable;buffers=state.filter { trainable[$0.key]==nil }
        stages=layers;ny=y;nx=x
    }

    public init(contentsOf url: URL) throws {
        let (state,meta)=try loadArraysAndMetadata(url:url)
        guard meta["schema"]=="PhysicsNeMo.Pangu.1",let value=meta["configuration"] else {throw TrainingError("Expected Pangu safetensors")}
        try self.init(configuration:JSONDecoder().decode(PanguConfiguration.self,from:Data(value.utf8)),state:state)
    }

    public func save(to url:URL) throws {
        let cfg=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:parameters.merging(buffers){a,_ in a},metadata:["schema":"PhysicsNeMo.Pangu.1","configuration":cfg])
            .write(to:url,options:.atomic)
    }

    public func prepareInput(surface:MLXArray,mask:MLXArray,upperAir:MLXArray) throws -> MLXArray {
        let c=configuration
        guard surface.ndim==4,surface.shape==[surface.dim(0),4]+c.img_size else {throw TrainingError("Invalid Pangu surface field")}
        let b=surface.dim(0)
        guard upperAir.shape==[b,5,13]+c.img_size,[surface,mask,upperAir].allSatisfy({$0.dtype == .float32}),
              mask.shape==[3]+c.img_size || mask.shape==[b,3]+c.img_size else {throw TrainingError("Invalid Pangu pressure field or static mask")}
        let staticField=mask.ndim==3 ? broadcast(mask,to:[b,3]+c.img_size) : mask
        return concatenated([surface,staticField,upperAir.reshaped([b,65]+c.img_size)],axis:1)
    }

    public func callAsFunction(_ input:MLXArray,training:Bool = false,seed:UInt64? = nil,replacing overrides:[String:MLXArray] = [:]) throws -> (surface:MLXArray,upperAir:MLXArray) {
        let c=configuration,h=c.embed_dim
        guard input.ndim==4,input.dtype == .float32,input.shape==[input.dim(0),72]+c.img_size else {throw TrainingError("Expected Pangu packed surface and upper air")}
        for (k,v) in overrides {guard parameters[k]?.shape==v.shape,v.dtype == .float32 else {throw TrainingError("Invalid Pangu weight "+k)}}
        let p=parameters.merging(overrides){_,v in v},b=input.dim(0),y=c.img_size[0],x=c.img_size[1],ps=c.patch_size
        let baseSeed=seed ?? (training ? UInt64.random(in:.min ... .max) : 0)
        func pad(_ n:Int)->IntOrPair {IntOrPair((n/2,n-n/2))}
        let py=pad(ny*ps[1]-y),px=pad(nx*ps[2]-x),zero=IntOrPair(0)
        let surface=padded(input[0...,0..<7].transposed(0,2,3,1),widths:[zero,py,px,zero])
        let air=padded(input[0...,7...].reshaped([b,5,13,y,x]).transposed(0,2,3,4,1),widths:[zero,pad(1),py,px,zero])
        let surfacePatch=conv2d(surface,p["patchembed2d.proj.weight"]!.transposed(0,2,3,1),stride:IntOrPair(Array(ps.suffix(2))))+p["patchembed2d.proj.bias"]!
        let airPatch=conv3d(air,p["patchembed3d.proj.weight"]!.transposed(0,2,3,4,1),stride:IntOrTriple(ps))+p["patchembed3d.proj.bias"]!
        func stage(_ idx:Int,_ input:MLXArray) throws -> MLXArray {
            var v=input
            for (j,block) in stages[idx].enumerated() {
                let prefix="layer\(idx+1).blocks.\(j)."
                let changes=Dictionary(uniqueKeysWithValues:overrides.filter { $0.key.hasPrefix(prefix) }.map { (String($0.key.dropFirst(prefix.count)),$0.value) })
                v=try block(v,training:training,seed:baseSeed &+ UInt64(128*idx+16*j),replacing:changes)
            }
            return v
        }
        func norm(_ x:MLXArray,_ k:String)->MLXArray {MLXFast.layerNorm(x,weight:p[k+".weight"],bias:p[k+".bias"],eps:1e-5)}
        let tokenCount=8*ny*nx,dy=(ny+1)/2,dx=(nx+1)/2
        let embed=concatenated([surfacePatch.expandedDimensions(axis:1),airPatch],axis:1).reshaped([b,tokenCount,h])
        let skip=try stage(0,embed)
        let merge=padded(skip.reshaped([b,8,ny,nx,h]),widths:[zero,zero,pad(2*dy-ny),pad(2*dx-nx),zero])
            .reshaped([b,8,dy,2,dx,2,h]).transposed(0,1,2,4,3,5,6).reshaped([b,8*dy*dx,4*h])
        let down=norm(merge,"downsample.norm").matmul(p["downsample.linear.weight"]!.transposed())
        let latent=try stage(2,stage(1,down))
        let expanded=latent.matmul(p["upsample.linear1.weight"]!.transposed()).reshaped([b,8,dy,dx,2,2,h])
            .transposed(0,1,2,4,3,5,6).reshaped([b,8,2*dy,2*dx,h])
        let cropped=expanded[0...,0...,0..<ny,0..<nx].reshaped([b,tokenCount,h])
        let up=norm(cropped,"upsample.norm").matmul(p["upsample.linear2.weight"]!.transposed())
        let output=try concatenated([stage(3,up),skip],axis:2).reshaped([b,8,ny,nx,2*h])
        let s=convTransposed2d(output[0...,0],p["patchrecovery2d.conv.weight"]!.transposed(1,2,3,0),stride:IntOrPair(Array(ps.suffix(2))))+p["patchrecovery2d.conv.bias"]!
        let a=convTransposed3d(output[0...,1...],p["patchrecovery3d.conv.weight"]!.transposed(1,2,3,4,0),stride:IntOrTriple(ps))+p["patchrecovery3d.conv.bias"]!
        let top=(ny*ps[1]-y)/2,left=(nx*ps[2]-x)/2
        return (s[0...,top..<(top+y),left..<(left+x)].transposed(0,3,1,2),
                a[0...,0..<13,top..<(top+y),left..<(left+x)].transposed(0,4,1,2,3))
    }
}
