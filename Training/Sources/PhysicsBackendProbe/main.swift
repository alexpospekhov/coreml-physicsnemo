import Darwin
import Foundation
import MLX

struct ProbeError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

struct Tensor: Decodable {
    let shape: [Int]
    let values: [Float]
    var array: MLXArray { MLXArray(values, shape) }
}

struct Reference: Decodable {
    struct Case: Decodable {
        let output, loss, inputGradient: Tensor
    }
    let input, weights: Tensor
    let destinations, edgeSources, edgeDestinations: [Int32]
    let atol, rtol: Float
    let cases: [String: Case]
}

struct Result: Encodable {
    let operation, device: String
    let outputShape: [Int]
    let maxOutputError, lossError, maxGradientError: Float
    let peakProcessBytes, serializedBytes: Int
}

func compare(_ actual: MLXArray, _ expected: Tensor, _ reference: Reference) throws -> Float {
    guard actual.shape == expected.shape else { throw ProbeError("Unexpected shape \(actual.shape)") }
    let data = actual.asArray(Float.self)
    guard data.count == expected.values.count else { throw ProbeError("Wrong element count") }
    var maximum: Float = 0
    for (value, target) in zip(data, expected.values) {
        let error = abs(value - target)
        guard error.isFinite, error <= reference.atol + reference.rtol * abs(target) else {
            throw ProbeError("Numerical mismatch: \(value) versus \(target)")
        }
        maximum = max(maximum, error)
    }
    return maximum
}

func run(_ reference: Reference, operation: String, device: String) throws -> Result {
    guard let expected = reference.cases[operation] else { throw ProbeError("Missing case") }
    let x = reference.input.array
    let forward: (MLXArray) -> MLXArray
    switch operation {
    case "dense":
        let weight = reference.weights.array
        let bias = MLXArray([Float(0.25), -0.5])
        forward = { $0.reshaped([2, 2]).matmul(weight) + bias }
    case "rfft":
        forward = {
            let spectrum = MLXFFT.rfft($0)
            return stacked([spectrum.realPart(), spectrum.imaginaryPart()], axis: -1)
        }
    case "repeated_index_sum":
        let dst = MLXArray(reference.destinations)
        forward = { MLXArray.zeros(like: $0).at[dst].add($0) }
    case "neighbor_aggregation":
        let src = MLXArray(reference.edgeSources)
        let dst = MLXArray(reference.edgeDestinations)
        forward = { MLXArray.zeros(like: $0).at[dst].add($0[src] - $0[dst]) }
    case "first_derivative":
        forward = grad { (a: MLXArray) in (a * a * a).sum() }
    default:
        throw ProbeError("Unsupported case \(operation)")
    }
    let loss: (MLXArray) -> MLXArray = {
        let y = forward($0)
        return operation == "first_derivative" ? y.sum() : (y * y).sum()
    }
    let y = forward(x)
    let outputError = try compare(y, expected.output, reference)
    let lossError = try compare(loss(x), expected.loss, reference)
    let dx = grad(loss)(x)
    let gradientError = try compare(dx, expected.inputGradient, reference)
    let encoded = try saveToData(arrays: ["output": y, "inputGradient": dx])
    let restored = try loadArrays(data: encoded)
    for (name, source) in [("output", y), ("inputGradient", dx)] {
        guard let value = restored[name], value.dtype == source.dtype, value.shape == source.shape,
              value.asArray(Float.self) == source.asArray(Float.self) else {
            throw ProbeError("Serialization mismatch for "+name)
        }
    }
    var usage = rusage()
    guard getrusage(RUSAGE_SELF, &usage) == 0 else { throw ProbeError("RSS unavailable") }
    return Result(operation: operation, device: device, outputShape: y.shape,
                  maxOutputError: outputError, lossError: lossError,
                  maxGradientError: gradientError, peakProcessBytes: usage.ru_maxrss, serializedBytes: encoded.count)
}

do {
    let args = CommandLine.arguments
    guard args.count == 4, ["cpu", "gpu"].contains(args[2]) else {
        throw ProbeError("Usage: physics-backend-probe REFERENCE.json cpu|gpu CASE")
    }
    let ref = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
    let result = try Device.withDefaultDevice(args[2] == "cpu" ? .cpu : .gpu) {
        try run(ref, operation: args[3], device: args[2])
    }
    FileHandle.standardOutput.write(try JSONEncoder().encode(result))
    print()
} catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}
