import Foundation

/// Scalar element types supported by Apple Core AI `.aimodel` inputs and outputs.
public enum CoreAIScalarKind: String, Codable, Sendable {
    case float32
    case float16
    case int32
    case int64
}

/// Typed, contiguous raw tensor buffer used for Core AI inference I/O.
public struct CoreAITensorData: Sendable {
    public let shape: [Int]
    public let scalarType: CoreAIScalarKind
    public let data: Data

    public init(shape: [Int], scalarType: CoreAIScalarKind, data: Data) {
        self.shape = shape
        self.scalarType = scalarType
        self.data = data
    }

    public static func float32(_ values: [Float], shape: [Int]) -> CoreAITensorData {
        let bytes = values.withUnsafeBufferPointer { Data(buffer: $0) }
        return CoreAITensorData(shape: shape, scalarType: .float32, data: bytes)
    }

    public static func float16(_ values: [Float16], shape: [Int]) -> CoreAITensorData {
        let bytes = values.withUnsafeBufferPointer { Data(buffer: $0) }
        return CoreAITensorData(shape: shape, scalarType: .float16, data: bytes)
    }

    public static func int32(_ values: [Int32], shape: [Int]) -> CoreAITensorData {
        let bytes = values.withUnsafeBufferPointer { Data(buffer: $0) }
        return CoreAITensorData(shape: shape, scalarType: .int32, data: bytes)
    }

    public func toFloat32Array() throws -> [Float] {
        guard scalarType == .float32 else {
            throw PhysicsReleaseError("Expected float32 tensor, got \(scalarType.rawValue)")
        }
        let count = shape.reduce(1, *)
        guard data.count == count * MemoryLayout<Float>.size else {
            throw PhysicsReleaseError("Float32 byte count mismatch")
        }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    public func toFloat16Array() throws -> [Float16] {
        guard scalarType == .float16 else {
            throw PhysicsReleaseError("Expected float16 tensor, got \(scalarType.rawValue)")
        }
        let count = shape.reduce(1, *)
        guard data.count == count * MemoryLayout<Float16>.size else {
            throw PhysicsReleaseError("Float16 byte count mismatch")
        }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
    }
}

/// Output dictionary and wall-clock timing returned by a Core AI inference pass.
public struct CoreAIRunResult: Sendable {
    public let functionName: String
    public let outputs: [String: CoreAITensorData]
    public let loadMilliseconds: Double
    public let runMilliseconds: Double
}

/// Static shape and scalar type metadata for a Core AI model tensor input or output.
public struct CoreAITensorSpec: Sendable, Codable {
    public let name: String
    public let shape: [Int]
    public let scalarType: CoreAIScalarKind
}

#if canImport(CoreAI)
import CoreAI

/// Native Swift session for loading and executing PhysicsNeMo `.aimodel` assets via Apple Core AI.
@available(macOS 27.0, iOS 27.0, *)
public final class CoreAISession {
    public let modelURL: URL
    public let functionName: String
    public let loadMilliseconds: Double
    private let model: AIModel
    private let function: InferenceFunction

    public var inputNames: [String] { Array(function.descriptor.inputNames) }
    public var outputNames: [String] { Array(function.descriptor.outputNames) }

    public var inputSpecs: [CoreAITensorSpec] {
        function.descriptor.inputNames.compactMap { name in
            guard case let .ndArray(desc)? = function.descriptor.inputDescriptor(of: name) else { return nil }
            let kind: CoreAIScalarKind
            switch desc.scalarType {
            case .float32: kind = .float32
            case .float16: kind = .float16
            case .int32: kind = .int32
            case .int64: kind = .int64
            default: return nil
            }
            return CoreAITensorSpec(name: name, shape: desc.shape, scalarType: kind)
        }
    }

    public var outputSpecs: [CoreAITensorSpec] {
        function.descriptor.outputNames.compactMap { name in
            guard case let .ndArray(desc)? = function.descriptor.outputDescriptor(of: name) else { return nil }
            let kind: CoreAIScalarKind
            switch desc.scalarType {
            case .float32: kind = .float32
            case .float16: kind = .float16
            case .int32: kind = .int32
            case .int64: kind = .int64
            default: return nil
            }
            return CoreAITensorSpec(name: name, shape: desc.shape, scalarType: kind)
        }
    }

    public init(modelURL: URL, functionName: String = "main") async throws {
        let start = ContinuousClock.now
        let loadedModel = try await AIModel(contentsOf: modelURL)
        guard let fn = try loadedModel.loadFunction(named: functionName) else {
            throw PhysicsReleaseError("Missing Core AI function '\(functionName)' in \(modelURL.lastPathComponent)")
        }
        let elapsed = ContinuousClock.now - start
        self.modelURL = modelURL
        self.functionName = functionName
        self.model = loadedModel
        self.function = fn
        self.loadMilliseconds = Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) * 1e-15
    }

    public convenience init(
        catalog: PhysicsModelCatalog,
        selector: PhysicsModelSelector,
        functionName: String = "main"
    ) async throws {
        let verifiedURL = try catalog.verifiedCoreAIURL(selector)
        try await self.init(modelURL: verifiedURL, functionName: functionName)
    }

    public func run(inputs: [String: CoreAITensorData]) async throws -> CoreAIRunResult {
        var ndInputs: [String: NDArray] = [:]
        for name in function.descriptor.inputNames {
            guard let tensor = inputs[name] else {
                throw PhysicsReleaseError("Missing required Core AI input '\(name)'")
            }
            guard case let .ndArray(desc)? = function.descriptor.inputDescriptor(of: name) else {
                throw PhysicsReleaseError("Unsupported Core AI descriptor for '\(name)'")
            }
            guard tensor.shape == desc.shape else {
                throw PhysicsReleaseError("Input '\(name)' shape \(tensor.shape) does not match model \(desc.shape)")
            }
            ndInputs[name] = try Self.makeNDArray(from: tensor, descriptor: desc, name: name)
        }

        let start = ContinuousClock.now
        var rawOutputs = try await function.run(inputs: ndInputs)
        let elapsed = ContinuousClock.now - start
        let runMs = Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) * 1e-15

        var resultOutputs: [String: CoreAITensorData] = [:]
        for name in function.descriptor.outputNames {
            guard let nd = rawOutputs.remove(name)?.ndArray else {
                throw PhysicsReleaseError("Missing Core AI output '\(name)'")
            }
            resultOutputs[name] = try Self.extractTensorData(nd, name: name)
        }
        return CoreAIRunResult(
            functionName: functionName,
            outputs: resultOutputs,
            loadMilliseconds: loadMilliseconds,
            runMilliseconds: runMs
        )
    }

    private static func makeNDArray(
        from tensor: CoreAITensorData,
        descriptor: NDArrayDescriptor,
        name: String
    ) throws -> NDArray {
        let count = descriptor.shape.reduce(1, *)
        switch descriptor.scalarType {
        case .float32:
            guard tensor.data.count == count * MemoryLayout<Float>.size else {
                throw PhysicsReleaseError("Float32 byte count mismatch for '\(name)'")
            }
            return tensor.data.withUnsafeBytes {
                NDArray(scalars: $0.bindMemory(to: Float.self), shape: descriptor.shape)
            }
        case .float16:
            guard tensor.data.count == count * MemoryLayout<Float16>.size else {
                throw PhysicsReleaseError("Float16 byte count mismatch for '\(name)'")
            }
            return tensor.data.withUnsafeBytes {
                NDArray(scalars: $0.bindMemory(to: Float16.self), shape: descriptor.shape)
            }
        case .int32:
            guard tensor.data.count == count * MemoryLayout<Int32>.size else {
                throw PhysicsReleaseError("Int32 byte count mismatch for '\(name)'")
            }
            return tensor.data.withUnsafeBytes {
                NDArray(scalars: $0.bindMemory(to: Int32.self), shape: descriptor.shape)
            }
        case .int64:
            guard tensor.data.count == count * MemoryLayout<Int64>.size else {
                throw PhysicsReleaseError("Int64 byte count mismatch for '\(name)'")
            }
            return tensor.data.withUnsafeBytes {
                NDArray(scalars: $0.bindMemory(to: Int64.self), shape: descriptor.shape)
            }
        default:
            throw PhysicsReleaseError("Unsupported Core AI scalar type for '\(name)'")
        }
    }

    private static func copyTyped<T: BitwiseCopyable>(_ array: borrowing NDArray, as type: T.Type) throws -> Data {
        let view = array.view(as: type)
        let count = array.shape.reduce(1, *)
        var buffer = [T]()
        buffer.reserveCapacity(count)
        if let contiguous = view.contiguousElements {
            for i in 0..<contiguous.count { buffer.append(contiguous[i]) }
        } else {
            let s = array.shape
            switch s.count {
            case 1:
                for i0 in 0..<s[0] { buffer.append(view[scalarAt: [i0]]) }
            case 2:
                for i0 in 0..<s[0] { for i1 in 0..<s[1] { buffer.append(view[scalarAt: [i0, i1]]) } }
            case 3:
                for i0 in 0..<s[0] { for i1 in 0..<s[1] { for i2 in 0..<s[2] { buffer.append(view[scalarAt: [i0, i1, i2]]) } } }
            case 4:
                for i0 in 0..<s[0] { for i1 in 0..<s[1] { for i2 in 0..<s[2] { for i3 in 0..<s[3] { buffer.append(view[scalarAt: [i0, i1, i2, i3]]) } } } }
            case 5:
                for i0 in 0..<s[0] { for i1 in 0..<s[1] { for i2 in 0..<s[2] { for i3 in 0..<s[3] { for i4 in 0..<s[4] { buffer.append(view[scalarAt: [i0, i1, i2, i3, i4]]) } } } } }
            default:
                throw PhysicsReleaseError("Unsupported non-contiguous NDArray rank \(s.count)")
            }
        }
        return buffer.withUnsafeBytes { Data($0) }
    }

    private static func extractTensorData(_ array: borrowing NDArray, name: String) throws -> CoreAITensorData {
        switch array.scalarType {
        case .float32:
            return CoreAITensorData(shape: array.shape, scalarType: .float32, data: try copyTyped(array, as: Float.self))
        case .float16:
            return CoreAITensorData(shape: array.shape, scalarType: .float16, data: try copyTyped(array, as: Float16.self))
        case .int32:
            return CoreAITensorData(shape: array.shape, scalarType: .int32, data: try copyTyped(array, as: Int32.self))
        case .int64:
            return CoreAITensorData(shape: array.shape, scalarType: .int64, data: try copyTyped(array, as: Int64.self))
        default:
            throw PhysicsReleaseError("Unsupported Core AI output scalar type for '\(name)'")
        }
    }
}
#endif
