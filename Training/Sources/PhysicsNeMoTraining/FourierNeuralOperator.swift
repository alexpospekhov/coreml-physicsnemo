import Foundation
import MLX

/// NVIDIA FNO model configuration; axes always follow the upstream [batch, channel, grid...] order.
public struct FNOConfiguration: Codable, Equatable {
    public enum Activation: String, Codable {
        case gelu, silu, relu, tanh, identity
        fileprivate func apply(_ x: MLXArray) -> MLXArray {
            switch self {
            case .gelu: return 0.5*x*(1+erf(x*Float(1/sqrt(2.0))))
            case .silu: return x*sigmoid(x)
            case .relu: return maximum(x,0)
            case .tanh: return MLX.tanh(x)
            case .identity: return x
            }
        }
    }
    public enum Padding: String, Codable { case constant, reflect, replicate, circular }

    public let dimension, inputChannels, outputChannels, width, layers, decoderWidth, decoderLayers: Int
    public let modes, padding: [Int]
    public let paddingMode: Padding
    public let activation, decoderActivation: Activation
    public let coordinates: Bool

    public init(dimension: Int = 2, inputChannels: Int, outputChannels: Int, width: Int = 32,
                layers: Int = 4, decoderWidth: Int = 32, decoderLayers: Int = 1,
                modes: [Int]? = nil, padding: [Int]? = nil, paddingMode: Padding = .constant,
                activation: Activation = .gelu, decoderActivation: Activation = .silu,
                coordinates: Bool = true) {
        self.dimension = dimension; self.inputChannels = inputChannels; self.outputChannels = outputChannels
        self.width = width; self.layers = layers; self.decoderWidth = decoderWidth; self.decoderLayers = decoderLayers
        self.modes = modes ?? Array(repeating:16,count:(1...4).contains(dimension) ? dimension : 0)
        self.padding = padding ?? Array(repeating:8,count:(1...4).contains(dimension) ? dimension : 0)
        self.paddingMode = paddingMode; self.activation = activation; self.decoderActivation = decoderActivation
        self.coordinates = coordinates
    }

    fileprivate func validate() throws {
        guard (1...4).contains(dimension), width >= 2, layers > 0, decoderLayers > 0,
              min(inputChannels,outputChannels,decoderWidth) > 0, inputChannels <= Int(Int32.max)-dimension,
              modes.count == dimension, padding.count == dimension,
              modes.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }),
              padding.allSatisfy({ $0 >= 0 && $0 <= Int(Int32.max) }) else {
            throw TrainingError("Invalid FNO configuration")
        }
    }
    fileprivate func validateGrid(_ shape: [Int]) throws {
        guard shape.count == dimension+2, shape[0] > 0, shape[1] == inputChannels else {
            throw TrainingError("Expected FNO input [B, \(inputChannels), grid...]")
        }
        for j in 0..<dimension {
            let n = shape[j+2], p = padding[j]
            guard n > 0, n <= Int(Int32.max)-p else { throw TrainingError("Invalid padded grid extent") }
            let frequencies = j == dimension-1 ? (n+p)/2+1 : n+p
            guard frequencies >= modes[j] else { throw TrainingError("Fourier mode count exceeds available grid") }
            if paddingMode == .reflect && p >= n { throw TrainingError("Reflection pad exceeds grid") }
            if paddingMode == .circular && p > n { throw TrainingError("Circular pad wraps more than once") }
        }
    }

    fileprivate func lift(_ i: Int) -> String { "spec_encoder.lift_network.\(i).conv"+(dimension==4 ? ".conv" : "") }
    fileprivate func skip(_ i: Int) -> String { "spec_encoder.conv_layers.\(i)"+(dimension==4 ? ".conv" : "") }
    fileprivate func spectrum(_ i: Int, _ band: Int) -> String { "spec_encoder.spconv_layers.\(i).weights\(band+1)" }

    fileprivate var layout: [String:[Int]] {
        var shapes = [String:[Int]]()
        let singleton = Array(repeating:1,count:dimension==4 ? 1 : dimension)
        func affine(_ name: String, _ input: Int, _ output: Int, _ tail: [Int]) {
            shapes[name+".weight"] = [output,input]+tail
            shapes[name+".bias"] = [output]
        }
        affine(lift(0),inputChannels+(coordinates ? dimension : 0),width/2,singleton)
        affine(lift(2),width/2,width,singleton)
        for i in 0..<layers {
            affine(skip(i),width,width,singleton)
            for b in 0..<(1 << (dimension-1)) { shapes[spectrum(i,b)] = [width,width]+modes+[2] }
        }
        for i in 0..<decoderLayers {
            affine("decoder_net.layers.\(i).linear",i==0 ? width : decoderWidth,decoderWidth,[])
        }
        affine("decoder_net.final_layer.linear",decoderWidth,outputChannels,[])
        return shapes
    }
}

public struct FNOCheckpoint: Codable, Equatable {
    public let schemaVersion: Int
    public let architecture: FNOConfiguration
    public let parameters: [String:FloatTensor]
    public let frozenParameters: [String]

    public init(architecture: FNOConfiguration, parameters: [String:FloatTensor], frozenParameters: [String]) {
        self.schemaVersion = 1; self.architecture = architecture
        self.parameters = parameters; self.frozenParameters = frozenParameters
    }
    public func save(to url: URL) throws {
        try FourierNeuralOperator(checkpoint:self).save(to:url)
    }
}

public struct FNOPullback: Codable {
    public let prediction, loss, inputGradient: FloatTensor
    public let parameterGradients: [String:FloatTensor]
}

/// The state keeps NVIDIA names and trained weight layout. Callers can supply their own checkpoint.
public struct FourierNeuralOperator {
    public let configuration: FNOConfiguration
    private let weights: [String:MLXArray]
    public let trainableNames: [String]
    public let frozenNames: [String]

    /// Materialize a portable FP32 snapshot; binary loading and native forward skip this copy.
    public var checkpoint: FNOCheckpoint {
        FNOCheckpoint(architecture:configuration, parameters:weights.mapValues(FloatTensor.init),
                      frozenParameters:frozenNames)
    }

    public init(checkpoint: FNOCheckpoint) throws {
        guard checkpoint.schemaVersion == 1 else { throw TrainingError("Unsupported FNO schema") }
        var tensors = [String:MLXArray]()
        for (name,t) in checkpoint.parameters { tensors[name] = try t.checked(name) }
        try self.init(configuration:checkpoint.architecture, tensors:tensors, frozen:checkpoint.frozenParameters)
    }

    private init(configuration cfg: FNOConfiguration, tensors: [String:MLXArray], frozen: [String]) throws {
        try cfg.validate()
        let layout = cfg.layout
        guard Set(layout.keys)==Set(tensors.keys), Set(frozen).count==frozen.count,
              Set(frozen).isSubset(of:Set(layout.keys)) else { throw TrainingError("Incorrect FNO state keys") }
        for (name,shape) in layout {
            guard let t = tensors[name], t.dtype == .float32, t.shape == shape, isFinite(t).all().item(Bool.self) else {
                throw TrainingError("Incorrect FNO weight shape, dtype or values for "+name)
            }
        }
        self.configuration = cfg
        self.weights = tensors
        self.frozenNames = frozen.sorted()
        self.trainableNames = Set(layout.keys).subtracting(frozen).sorted()
    }

    /// Construct an untrained FNO with seeded Xavier lifts/decoder, PyTorch-style
    /// pointwise skips and positive uniform spectral weights. PRNG is backend-specific.
    public init(configuration c: FNOConfiguration, seed: UInt64) throws {
        try c.validate()
        var key = MLXRandom.key(seed), tensors = [String:FloatTensor]()
        let layout = c.layout
        for name in layout.keys.sorted() {
            let shape = layout[name]!
            let isSkip = name.hasPrefix("spec_encoder.conv_layers.")
            let isSpectral = name.hasPrefix("spec_encoder.spconv_layers.")
            if !isSkip && name.hasSuffix(".bias") {
                tensors[name] = FloatTensor(MLXArray.zeros(shape))
                continue
            }
            let (next, draw) = MLXRandom.split(key: key)
            key = next
            let bound: Float
            if isSpectral { bound = 1/(Float(c.width)*Float(c.width)) }
            else if isSkip { bound = 1/sqrt(Float(c.width)) }
            else { bound = sqrt(6/(Float(shape[0])+Float(shape[1]))) }
            let low: Float = isSpectral ? 0 : -bound
            tensors[name] = FloatTensor(MLXRandom.uniform(low..<bound,shape,key:draw))
        }
        let frozen = c.dimension == 2 ? [c.lift(0)+".bias",c.lift(2)+".bias"] : []
        try self.init(checkpoint:FNOCheckpoint(architecture:c,parameters:tensors,frozenParameters:frozen))
    }

    public init(contentsOf url: URL) throws {
        if url.pathExtension == "safetensors" {
            let (state,metadata) = try loadArraysAndMetadata(url:url)
            guard metadata["schema"] == "PhysicsNeMo.FNO.1", let config = metadata["configuration"],
                  let frozen = metadata["frozen"] else { throw TrainingError("Missing FNO safetensors metadata") }
            let decoder = JSONDecoder()
            try self.init(configuration:decoder.decode(FNOConfiguration.self, from:Data(config.utf8)),
                          tensors:state, frozen:decoder.decode([String].self,from:Data(frozen.utf8)))
        } else {
            try self.init(checkpoint:JSONDecoder().decode(FNOCheckpoint.self,from:Data(contentsOf:url)))
        }
    }

    public func save(to url: URL) throws {
        let encoder = JSONEncoder()
        if url.pathExtension == "safetensors" {
            let metadata = ["schema":"PhysicsNeMo.FNO.1",
                            "configuration":String(decoding:try encoder.encode(configuration),as:UTF8.self),
                            "frozen":String(decoding:try encoder.encode(frozenNames),as:UTF8.self)]
            try saveToData(arrays:weights,metadata:metadata).write(to:url,options:.atomic)
        } else {
            try encoder.encode(checkpoint).write(to:url,options:.atomic)
        }
    }

    /// Named parameters for composing a native optimizer or a downstream MLX loss.
    public var trainableParameters: [String:MLXArray] {
        Dictionary(uniqueKeysWithValues: trainableNames.map { ($0,weights[$0]!) })
    }

    public func callAsFunction(_ input: MLXArray, replacing parameters: [String:MLXArray] = [:]) throws -> MLXArray {
        try configuration.validateGrid(input.shape)
        guard input.dtype == .float32 else { throw TrainingError("Expected FP32 FNO input") }
        var state = weights
        for (name,t) in parameters {
            guard trainableNames.contains(name), t.shape == state[name]?.shape, t.dtype == .float32 else {
                throw TrainingError("Invalid trainable FNO replacement: "+name)
            }
            state[name] = t
        }
        return graph(input,state)
    }

    // NVIDIA numbers 4D sign bands by the number of negative axes before advancing to pairs.
    private static let bands = [[0],[0,1],[0,1,2,3],[0,1,2,4,3,5,6,7]]

    private func spectral(_ x: MLXArray, layer: Int, state: [String:MLXArray]) -> MLXArray {
        let cfg = configuration
        let axes = Array(2..<x.ndim), grid = Array(x.shape.dropFirst(2))
        let spectrum = MLXFFT.rfftn(x,s:grid,axes:axes)
        let extents = Array(spectrum.shape.dropFirst(2))
        var result = MLXArray.zeros(spectrum.shape,dtype:.complex64)
        let labels = String("xyzt".prefix(cfg.dimension))
        let contraction = "bi"+labels+",io"+labels+"->bo"+labels
        for (band,mask) in Self.bands[cfg.dimension-1].enumerated() {
            var index: [any MLXArrayIndex] = [0..<x.shape[0],0..<cfg.width]
            var pad = [IntOrPair(0),IntOrPair(0)]
            for j in cfg.modes.indices {
                let size = cfg.modes[j], remainder = extents[j]-size
                let start = mask & (1 << j) == 0 ? 0 : remainder
                index.append(start..<(start+size))
                pad.append(IntOrPair((start,remainder-start)))
            }
            let block = spectrum[index], w = state[cfg.spectrum(layer,band)]!
            let wr = w[.ellipsis,0], wi = w[.ellipsis,1]
            let xr = block.realPart(), xi = block.imaginaryPart()
            let real = einsum(contraction,xr,wr)-einsum(contraction,xi,wi)
            let imag = einsum(contraction,xr,wi)+einsum(contraction,xi,wr)
            result = result + padded(real.asType(.complex64)+imag.asImaginary(),widths:pad)
        }
        return MLXFFT.irfftn(result,s:grid,axes:axes)
    }

    private func graph(_ input: MLXArray, _ state: [String:MLXArray]) -> MLXArray {
        let c = configuration, grid = Array(input.shape.dropFirst(2))
        func affine(_ x: MLXArray, _ name: String) -> MLXArray {
            let w = state[name+".weight"]!
            let y = x.movedAxis(source:1,destination:-1).matmul(w.reshaped([w.shape[0],w.shape[1]]).transposed())
            return (y+state[name+".bias"]!).movedAxis(source:-1,destination:1)
        }
        var x = input
        if c.coordinates {
            var features = [x]
            for j in grid.indices {
                var dims = Array(repeating:1,count:x.ndim)
                dims[j+2] = grid[j]
                let coord = MLXArray.linspace(Float(0),Float(1),count:grid[j]).reshaped(dims)
                features.append(broadcast(coord,to:[x.shape[0],1]+grid))
            }
            x = concatenated(features,axis:1)
        }
        x = affine(c.activation.apply(affine(x,c.lift(0))),c.lift(2))
        if c.paddingMode == .constant {
            x = padded(x,widths:[IntOrPair(0),IntOrPair(0)]+c.padding.map { IntOrPair((0,$0)) })
        } else {
            for (j,p) in c.padding.enumerated() where p > 0 {
                let n = grid[j]
                let ids: [Int32] = (0..<p).map { k in
                    switch c.paddingMode {
                    case .reflect: return Int32(n-2-k)
                    case .replicate: return Int32(n-1)
                    case .circular: return Int32(k)
                    case .constant: preconditionFailure("Constant padding handled above")
                    }
                }
                x = concatenated([x,x.take(MLXArray(ids),axis:j+2)],axis:j+2)
            }
        }
        for i in 0..<c.layers {
            x = affine(x,c.skip(i)) + spectral(x,layer:i,state:state)
            if i+1 < c.layers { x = c.activation.apply(x) }
        }
        var crop: [any MLXArrayIndex] = [0..<x.shape[0],0..<c.width]
        for size in grid { crop.append(0..<size) }
        x = x[crop]
        for i in 0..<c.decoderLayers { x = c.decoderActivation.apply(affine(x,"decoder_net.layers.\(i).linear")) }
        return affine(x,"decoder_net.final_layer.linear")
    }

    public func predict(_ input: FloatTensor) throws -> FloatTensor {
        let result = FloatTensor(try self(input.checked("input")))
        guard result.values.allSatisfy(\.isFinite) else { throw TrainingError("Nonfinite FNO prediction") }
        return result
    }

    /// Vector-Jacobian product with the supplied output cotangent.
    public func pullback(_ input: FloatTensor, cotangent: FloatTensor) throws -> FNOPullback {
        let c = configuration
        try c.validateGrid(input.shape)
        guard cotangent.shape == [input.shape[0],c.outputChannels]+Array(input.shape.dropFirst(2)) else {
            throw TrainingError("Invalid FNO cotangent shape")
        }
        let x = try input.checked("input"), seed = try cotangent.checked("cotangent")
        let xs = [x]+trainableNames.map { weights[$0]! }
        let loss: ([MLXArray]) -> [MLXArray] = { args in
            var state = weights
            for (name,param) in zip(trainableNames,args.dropFirst()) { state[name] = param }
            return [(graph(args[0],state)*seed).sum()]
        }
        let (y,g) = valueAndGrad(loss,argumentNumbers:Array(xs.indices))(xs)
        return FNOPullback(prediction:FloatTensor(graph(x,weights)),loss:FloatTensor(y[0]),
                           inputGradient:FloatTensor(g[0]),
                           parameterGradients:Dictionary(uniqueKeysWithValues: zip(trainableNames,g.dropFirst().map(FloatTensor.init))))
    }
}
