import Foundation
import MLX

/// AFNO's upstream checkpoint constructor arguments, including the positional grid.
public struct AFNOConfiguration: Codable, Equatable {
    public let image, patch: [Int]
    public let inputChannels, outputChannels, width, depth, blocks: Int
    public let mlpRatio, dropRate, threshold, modeFraction: Double

    enum CodingKeys: String, CodingKey {
        case image = "inp_shape", patch = "patch_size", inputChannels = "in_channels", outputChannels = "out_channels"
        case width = "embed_dim", depth, blocks = "num_blocks", mlpRatio = "mlp_ratio", dropRate = "drop_rate"
        case threshold = "sparsity_threshold", modeFraction = "hard_thresholding_fraction"
    }
    public init(image: [Int], inputChannels: Int, outputChannels: Int, patch: [Int] = [16,16],
                width: Int = 256, depth: Int = 4, blocks: Int = 16, mlpRatio: Double = 4,
                dropRate: Double = 0, threshold: Double = 0.01, modeFraction: Double = 1) {
        self.image = image; self.inputChannels = inputChannels; self.outputChannels = outputChannels
        self.patch = patch; self.width = width; self.depth = depth; self.blocks = blocks
        self.mlpRatio = mlpRatio; self.dropRate = dropRate; self.threshold = threshold; self.modeFraction = modeFraction
    }
    func validate() throws {
        guard image.count == 2, patch.count == 2, min(inputChannels,outputChannels,width,blocks) > 0,
              depth >= 0, width.isMultiple(of:blocks), (0...1).contains(dropRate),
              threshold.isFinite, threshold >= 0, (0...1).contains(modeFraction),
              (1...Double(Int32.max)).contains(Double(width)*mlpRatio),
              zip(image,patch).allSatisfy({ n,p in p > 0 && n > 0 && n.isMultiple(of:p) }),
              image[0] <= Int(Int32.max)/image[1],
              patch[0] <= Int(Int32.max)/patch[1]/outputChannels else {
            throw TrainingError("Invalid AFNO constructor arguments")
        }
    }
    var layout: [String:[Int]] {
        let n = image[0]/patch[0] * (image[1]/patch[1])
        let k = width/blocks, hidden = Int(Double(width)*mlpRatio)
        var shapes = ["pos_embed":[1,n,width], "patch_embed.proj.weight":[width,inputChannels]+patch,
                      "patch_embed.proj.bias":[width],"head.weight":[outputChannels*patch[0]*patch[1],width]]
        for i in 0..<depth {
            let b = "blocks.\(i)."
            for norm in ["norm1","norm2"] {
                shapes[b+norm+".weight"]=[width]; shapes[b+norm+".bias"]=[width]
            }
            for j in 1...2 {
                shapes[b+"filter.w\(j)"]=[2,blocks,k,k]; shapes[b+"filter.b\(j)"]=[2,blocks,k]
            }
            shapes[b+"mlp.fc1.weight"]=[hidden,width]; shapes[b+"mlp.fc1.bias"]=[hidden]
            shapes[b+"mlp.fc2.weight"]=[width,hidden]; shapes[b+"mlp.fc2.bias"]=[width]
        }
        return shapes
    }
}

/// The original AFNO layout in FP32, with a deterministic eval path and explicit training dropout keys.
public struct AdaptiveFourierOperator {
    public let configuration: AFNOConfiguration
    public let parameters: [String:MLXArray]

    public init(configuration c: AFNOConfiguration, parameters: [String:MLXArray]) throws {
        try c.validate()
        let layout=c.layout
        guard Set(layout.keys)==Set(parameters.keys) else { throw TrainingError("Incorrect AFNO parameter names") }
        for (name,shape) in layout {
            guard let w=parameters[name], w.shape==shape, w.dtype == .float32, isFinite(w).all().item(Bool.self) else {
                throw TrainingError("Invalid AFNO weights for "+name)
            }
        }
        configuration=c; self.parameters=parameters
    }
    public init(configuration c: AFNOConfiguration, seed: UInt64) throws {
        try c.validate()
        var weights=[String:MLXArray](), key=MLXRandom.key(seed)
        let layout=c.layout
        for name in layout.keys.sorted() {
            let shape=layout[name]!
            let (next,k)=MLXRandom.split(key:key); key=next
            if name.hasPrefix("patch_embed.proj.") {
                let scale = 1/sqrt(Float(c.inputChannels)*Float(c.patch[0])*Float(c.patch[1]))
                weights[name]=MLXRandom.uniform(-scale..<scale,shape,key:k)
            } else if name.contains(".filter.") {
                weights[name]=MLXRandom.normal(shape,scale:0.02,key:k)
            } else if name.hasSuffix(".bias") { weights[name]=MLXArray.zeros(shape) }
            else if name.contains(".norm") { weights[name]=MLXArray.ones(shape) }
            else { weights[name]=0.02*MLXRandom.truncatedNormal(Float(-100)..<Float(100),shape,key:k) }
        }
        try self.init(configuration:c,parameters:weights)
    }
    public init(contentsOf url: URL) throws {
        let (weights,metadata)=try loadArraysAndMetadata(url:url)
        guard metadata["schema"]=="PhysicsNeMo.AFNO.1", let cfg=metadata["configuration"] else {
            throw TrainingError("Expected an AFNO safetensors checkpoint")
        }
        try self.init(configuration:JSONDecoder().decode(AFNOConfiguration.self,from:Data(cfg.utf8)),parameters:weights)
    }
    public func save(to file: URL) throws {
        let cfg=String(decoding:try JSONEncoder().encode(configuration),as:UTF8.self)
        try saveToData(arrays:parameters,metadata:["schema":"PhysicsNeMo.AFNO.1","configuration":cfg])
            .write(to:file,options:.atomic)
    }

    public func callAsFunction(_ input: MLXArray, replacing overrides: [String:MLXArray] = [:],
                               dropoutSeed: UInt64? = nil) throws -> MLXArray {
        let c=configuration
        guard input.ndim==4, input.dim(0)>0, Array(input.shape.dropFirst())==[c.inputChannels]+c.image,
              input.dtype == .float32 else { throw TrainingError("Invalid AFNO input grid or channels") }
        for (name,array) in overrides {
            guard let expected=parameters[name], array.dtype == .float32, array.shape==expected.shape else {
                throw TrainingError("Invalid replacement for "+name)
            }
        }
        return configuration.graph(input,weights:parameters.merging(overrides) { _,replacement in replacement },dropoutSeed:dropoutSeed)
    }

    public func pullback(_ input: FloatTensor, cotangent: FloatTensor, dropoutSeed: UInt64? = nil) throws -> FNOPullback {
        let x=try input.checked("input"), c=configuration
        let y=try self(x,dropoutSeed:dropoutSeed)
        guard cotangent.shape==[x.dim(0),c.outputChannels]+c.image else { throw TrainingError("Invalid AFNO cotangent") }
        let seed=try cotangent.checked("cotangent"), names=parameters.keys.sorted()
        let xs=[x]+names.map { parameters[$0]! }
        let f: ([MLXArray]) -> [MLXArray] = { args in
            let p=Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst()))
            return [(configuration.graph(args[0],weights:p,dropoutSeed:dropoutSeed)*seed).sum()]
        }
        let (value,g)=valueAndGrad(f,argumentNumbers:Array(xs.indices))(xs)
        return FNOPullback(prediction:FloatTensor(y),loss:FloatTensor(value[0]),inputGradient:FloatTensor(g[0]),
                           parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,g.dropFirst().map(FloatTensor.init))))
    }
}

extension AFNOConfiguration {
    private func filter(_ x: MLXArray, prefix: String, weights p: [String:MLXArray], condition: ModAFNOFeatures?) -> MLXArray {
        let c=self, h=x.dim(1), w=x.dim(2), b=x.dim(0)
        let total=(condition?.config.modulateFilter == true ? min(h,w) : h)/2+1, keep=Int(Double(total)*c.modeFraction)
        if keep==0 { return x }
        let lo=total-keep, hi=min(h,total+keep), right=min(w/2+1,keep)
        let z=MLXFFT.rfftn(x,s:[h,w],axes:[1,2],norm:.ortho)
        let band=z[0..<b,lo..<hi,0..<right,0..<c.width].reshaped([b,hi-lo,right,c.blocks,c.width/c.blocks])
        func mix(_ r: MLXArray,_ i: MLXArray,_ layer: Int) -> (MLXArray,MLXArray) {
            let weight=p[prefix+"w\(layer)"]!, bias=p[prefix+"b\(layer)"]!
            func mat(_ a: MLXArray,_ w: MLXArray) -> MLXArray { einsum("nhwbi,bio->nhwbo",a,w) }
            return (mat(r,weight[0])-mat(i,weight[1])+bias[0],mat(i,weight[0])+mat(r,weight[1])+bias[1])
        }
        var (r1,i1)=mix(band.realPart(),band.imaginaryPart(),1)
        if let condition, condition.config.modulateFilter {
            (r1,i1)=condition.spectral(real:r1,imag:i1,prefix:prefix,weights:p)
        }
        let (r2,i2)=mix(maximum(r1,0),maximum(i1,0),2)
        func shrink(_ a: MLXArray) -> MLXArray {
            sign(a)*maximum(abs(a)-Float(c.threshold),0)
        }
        let mixed=(shrink(r2).asType(.complex64)+shrink(i2).asImaginary()).reshaped([b,hi-lo,right,c.width])
        let filled=padded(mixed,widths:[IntOrPair(0),IntOrPair((lo,h-hi)),IntOrPair((0,w/2+1-right)),IntOrPair(0)])
        return x + MLXFFT.irfftn(filled,s:[h,w],axes:[1,2],norm:.ortho)
    }

    func graph(_ x: MLXArray, weights p: [String:MLXArray], dropoutSeed: UInt64?, condition: ModAFNOFeatures? = nil) -> MLXArray {
        let c=self, b=x.dim(0), ph=c.patch[0], pw=c.patch[1]
        let h=c.image[0]/ph, w=c.image[1]/pw
        var key=MLXRandom.key(dropoutSeed ?? 0)
        func dropout(_ a: MLXArray) -> MLXArray {
            guard dropoutSeed != nil, c.dropRate>0 else { return a }
            if c.dropRate==1 { return MLXArray.zeros(like:a) }
            let (next,draw)=MLXRandom.split(key:key); key=next
            let keep=Float(1-c.dropRate)
            return a * MLXRandom.bernoulli(keep,a.shape,key:draw).asType(.float32) / keep
        }
        let input=x.reshaped([b,c.inputChannels,h,ph,w,pw]).transposed(0,2,4,1,3,5)
            .reshaped([b,h*w,c.inputChannels*ph*pw])
        let projector=p["patch_embed.proj.weight"]!.reshaped([c.width,-1])
        var field=dropout(input.matmul(projector.transposed())+p["patch_embed.proj.bias"]!+p["pos_embed"]!)
            .reshaped([b,h,w,c.width])
        if let condition { field = field + condition.additive.reshaped([b,1,1,c.width]) }
        for i in 0..<c.depth {
            let name="blocks.\(i)."
            func norm(_ value: MLXArray,_ key: String) -> MLXArray {
                MLXFast.layerNorm(value,weight:p[name+key+".weight"]!,bias:p[name+key+".bias"]!,eps:1e-6)
            }
            let skip=field + filter(norm(field,"norm1"),prefix:name+"filter.",weights:p,condition:condition)
            var first=norm(skip,"norm2").matmul(p[name+"mlp.fc1.weight"]!.transposed())+p[name+"mlp.fc1.bias"]!
            if let condition, condition.config.modulateMLP {
                first=condition.mlp(first,prefix:name+"mlp.",weights:p)
            }
            let activated=dropout(0.5*first*(1+erf(first*Float(1/sqrt(2.0)))))
            field=skip + dropout(activated.matmul(p[name+"mlp.fc2.weight"]!.transposed())+p[name+"mlp.fc2.bias"]!)
        }
        return field.matmul(p["head.weight"]!.transposed()).reshaped([b,h,w,ph,pw,c.outputChannels])
            .transposed(0,5,1,3,2,4).reshaped([b,c.outputChannels,c.image[0],c.image[1]])
    }
}
