import CoreAI
import Foundation

enum RunnerError: Error {
    case arguments
    case missingFunction(String)
    case unsupportedDescriptor(String)
    case byteCountMismatch(String, expected: Int, actual: Int)
    case missingOutput(String)
}

func loadNDArray(from url: URL, descriptor: NDArrayDescriptor, name: String) throws -> NDArray {
    let data = try Data(contentsOf: url, options: .mappedIfSafe)
    let count = descriptor.shape.reduce(1, *)
    switch descriptor.scalarType {
    case .float32:
        let expected = count * MemoryLayout<Float>.size
        guard data.count == expected else { throw RunnerError.byteCountMismatch(name, expected: expected, actual: data.count) }
        return data.withUnsafeBytes { NDArray(scalars: $0.bindMemory(to: Float.self), shape: descriptor.shape) }
    case .float16:
        let expected = count * MemoryLayout<Float16>.size
        guard data.count == expected else { throw RunnerError.byteCountMismatch(name, expected: expected, actual: data.count) }
        return data.withUnsafeBytes { NDArray(scalars: $0.bindMemory(to: Float16.self), shape: descriptor.shape) }
    case .int32:
        let expected = count * MemoryLayout<Int32>.size
        guard data.count == expected else { throw RunnerError.byteCountMismatch(name, expected: expected, actual: data.count) }
        return data.withUnsafeBytes { NDArray(scalars: $0.bindMemory(to: Int32.self), shape: descriptor.shape) }
    case .int64:
        let expected = count * MemoryLayout<Int64>.size
        guard data.count == expected else { throw RunnerError.byteCountMismatch(name, expected: expected, actual: data.count) }
        return data.withUnsafeBytes { NDArray(scalars: $0.bindMemory(to: Int64.self), shape: descriptor.shape) }
    default:
        throw RunnerError.unsupportedDescriptor("\(name): \(descriptor.scalarType)")
    }
}

func writeTyped<T: BitwiseCopyable>(_ array: borrowing NDArray, as type: T.Type, to url: URL) throws {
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
            throw RunnerError.unsupportedDescriptor("non-contiguous rank \(s.count)")
        }
    }
    try buffer.withUnsafeBytes { try Data($0).write(to: url, options: .atomic) }
}

func saveNDArray(_ array: borrowing NDArray, to url: URL, name: String) throws {
    switch array.scalarType {
    case .float32: try writeTyped(array, as: Float.self, to: url)
    case .float16: try writeTyped(array, as: Float16.self, to: url)
    case .int32: try writeTyped(array, as: Int32.self, to: url)
    case .int64: try writeTyped(array, as: Int64.self, to: url)
    default: throw RunnerError.unsupportedDescriptor("\(name): \(array.scalarType)")
    }
}

let args = CommandLine.arguments
guard args.count == 4 || args.count == 5 else { throw RunnerError.arguments }
let modelURL = URL(fileURLWithPath: args[1])
let inputDir = URL(fileURLWithPath: args[2], isDirectory: true)
let outputDir = URL(fileURLWithPath: args[3], isDirectory: true)
let fnName = args.count == 5 ? args[4] : "main"

try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

let tLoadStart = ContinuousClock.now
let model = try await AIModel(contentsOf: modelURL)
guard let fn = try model.loadFunction(named: fnName) else { throw RunnerError.missingFunction(fnName) }
let loadDuration = ContinuousClock.now - tLoadStart

var inputs: [String: NDArray] = [:]
for name in fn.descriptor.inputNames {
    guard case let .ndArray(desc)? = fn.descriptor.inputDescriptor(of: name) else {
        throw RunnerError.unsupportedDescriptor(name)
    }
    inputs[name] = try loadNDArray(from: inputDir.appendingPathComponent("\(name).bin"), descriptor: desc, name: name)
}

let tRunStart = ContinuousClock.now
var outputs = try await fn.run(inputs: inputs)
let runDuration = ContinuousClock.now - tRunStart

var outMeta: [[String: Any]] = []
for name in fn.descriptor.outputNames {
    guard let arr = outputs.remove(name)?.ndArray else { throw RunnerError.missingOutput(name) }
    try saveNDArray(arr, to: outputDir.appendingPathComponent("\(name).bin"), name: name)
    outMeta.append(["name": name, "shape": arr.shape, "scalarType": "\(arr.scalarType)"])
}

let loadMs = Double(loadDuration.components.seconds) * 1e3 + Double(loadDuration.components.attoseconds) * 1e-15
let runMs = Double(runDuration.components.seconds) * 1e3 + Double(runDuration.components.attoseconds) * 1e-15
let summary: [String: Any] = ["function": fnName, "load_ms": loadMs, "run_ms": runMs, "outputs": outMeta]
let json = try JSONSerialization.data(withJSONObject: summary, options: [.sortedKeys])
print(String(decoding: json, as: UTF8.self))
