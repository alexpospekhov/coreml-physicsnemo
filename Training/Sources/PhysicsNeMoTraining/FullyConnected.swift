import Foundation
import MLX

public struct TrainingError: LocalizedError {
    public let errorDescription: String?
    init(_ description: String) { errorDescription = description }
}

/// Portable FP32 storage. Validation precedes construction of any native tensor.
public struct FloatTensor: Codable, Equatable {
    public let shape: [Int]
    public let values: [Float]
    public let dtype: String

    public init(shape: [Int], values: [Float]) {
        self.shape = shape
        self.values = values
        self.dtype = "float32"
    }

    init(_ array: MLXArray) {
        self.init(shape: array.shape, values: array.size == 0 ? [] : array.asArray(Float.self))
    }

    func checked(_ name: String) throws -> MLXArray {
        var count = 1
        for size in shape {
            let (product, overflow) = count.multipliedReportingOverflow(by: size)
            guard size > 0, !overflow else { throw TrainingError("Invalid shape for \(name)") }
            count = product
        }
        guard dtype == "float32", count == values.count, values.allSatisfy(\.isFinite) else {
            throw TrainingError("Invalid FP32 values for \(name)")
        }
        return MLXArray(values, shape)
    }
}

public struct FullyConnected: Codable, Equatable {
    public enum Activation: String, Codable {
        case silu, relu, tanh, identity
    }

    public let inputFeatures, outputFeatures, width, hiddenLayers: Int
    public let activation: Activation
    public let skipConnections: Bool

    public init(inputFeatures: Int, outputFeatures: Int, width: Int, hiddenLayers: Int,
                activation: Activation = .silu, skipConnections: Bool = false) {
        self.inputFeatures = inputFeatures
        self.outputFeatures = outputFeatures
        self.width = width
        self.hiddenLayers = hiddenLayers
        self.activation = activation
        self.skipConnections = skipConnections
    }

    func validate() throws {
        guard min(inputFeatures, outputFeatures, width, hiddenLayers) > 0 else {
            throw TrainingError("FullyConnected dimensions must be positive")
        }
    }

    // The upstream base Module registers empty, nonpersistent FP32 device buffers.
    var deviceBuffers: [String: FloatTensor] {
        let names = ["device_buffer", "final_layer.device_buffer"]
            + (0..<hiddenLayers).map { "layers.\($0).device_buffer" }
        return Dictionary(uniqueKeysWithValues: names.map { ($0, FloatTensor(shape: [0], values: [])) })
    }

    var layout: [(name: String, shape: [Int])] {
        (0...hiddenLayers).flatMap { i -> [(String, [Int])] in
            let last = i == hiddenLayers
            let prefix = last ? "final_layer.linear" : "layers.\(i).linear"
            let size = last ? outputFeatures : width
            return [(prefix + ".weight", [size, i == 0 ? inputFeatures : width]),
                    (prefix + ".bias", [size])]
        }
    }

    func forward(_ x: MLXArray, parameters: [MLXArray]) -> MLXArray {
        var h = x
        var skip: MLXArray?
        for i in 0...hiddenLayers {
            h = h.matmul(parameters[2*i].transposed()) + parameters[2*i+1]
            if i == hiddenLayers { break }
            switch activation {
            case .silu: h = h * sigmoid(h)
            case .relu: h = maximum(h, 0)
            case .tanh: h = tanh(h)
            case .identity: break
            }
            if skipConnections && i.isMultiple(of: 2) {
                let current = h
                if let skip { h = h + skip }
                skip = current
            }
        }
        return h
    }
}
