import Foundation
import CoreML

struct Sample: Decodable {
    let caseID: String
    let pointsMetres, normals, stlCentreMetres, referenceStandardized: [Float]
    let airDensity, inletSpeed: Float
}
struct Window: Encodable {
    let policy: String
    let start, end: Double
    let milliseconds: [Double]
    let completionTimes: [Double]?
    let referenceMaxAbs: Float
}
let args = CommandLine.arguments
let sample = try JSONDecoder().decode(Sample.self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
let config = MLModelConfiguration()
switch args[3] {
case "ane": config.computeUnits = .cpuAndNeuralEngine
case "gpu": config.computeUnits = .cpuAndGPU
case "all": config.computeUnits = .all
default: fatalError("Expected ane, gpu or all")
}
let model = try MLModel(contentsOf: URL(fileURLWithPath: args[1]), configuration: config)
let n = 1024
precondition(sample.pointsMetres.count == n*3 && sample.referenceStandardized.count == n*4)
var fx = [Float16](), embedding = [Float16]()
let scales: [Float] = [12,4.5,3.25]
for i in 0..<n {
    for j in 0..<3 {
        fx.append(Float16(sample.normals[i*3+j]))
        embedding.append(Float16((sample.pointsMetres[i*3+j]-sample.stlCentreMetres[j])/scales[j]))
    }
    fx.append(Float16(sample.airDensity))
    fx.append(Float16(sample.inletSpeed))
}
if let folder = ProcessInfo.processInfo.environment["TRANSOLVER_PACKED_DIRECTORY"] {
    let root = URL(fileURLWithPath: folder, isDirectory: true)
    for (name, values) in [("fx",fx),("embedding",embedding)] {
        try values.withUnsafeBytes { try Data($0).write(to: root.appendingPathComponent(name + ".f16"), options: .atomic) }
    }
}
let features = try MLDictionaryFeatureProvider(dictionary: [
    "fx": MLMultiArray(MLShapedArray(scalars: fx, shape: [1,n,5])),
    "embedding": MLMultiArray(MLShapedArray(scalars: embedding, shape: [1,n,3]))])
func predict() throws -> MLMultiArray {
    let result = try model.prediction(from: features)
    return result.featureValue(for: "surface_fields")!.multiArrayValue!
}
let warm = try predict()
if let path = ProcessInfo.processInfo.environment["TRANSOLVER_OUTPUT_F32"] {
    let values = (0..<warm.count).map { warm[$0].floatValue }
    try values.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path), options: .atomic) }
}
var error: Float = 0
for i in sample.referenceStandardized.indices {
    let delta = abs(warm[i].floatValue - sample.referenceStandardized[i])
    precondition(delta.isFinite)
    error = max(error, delta)
}
for _ in 0..<3 { _ = try predict() }
// An optional coordinator starts all warmed workers on the same wall-clock epoch.
let coordinated = args.count == 7
if coordinated {
    let gate = URL(fileURLWithPath: args[6])
    try Data().write(to: URL(fileURLWithPath: args[5]+".ready"), options: .atomic)
    let deadline = Date().addingTimeInterval(60)
    while !FileManager.default.fileExists(atPath: gate.path) {
        guard Date() < deadline else { throw CocoaError(.fileReadUnknown) }
        Thread.sleep(forTimeInterval: 0.005)
    }
    let target = try JSONDecoder().decode(Double.self, from: Data(contentsOf: gate))
    Thread.sleep(until: Date(timeIntervalSince1970: target))
}
var completions = [Double]()
var times = [Double]()
let start = Date().timeIntervalSince1970
let clock = ProcessInfo.processInfo
let begin = clock.systemUptime
while clock.systemUptime - begin < Double(args[4])! {
    let t = clock.systemUptime
    try autoreleasepool { _ = try predict() }
    if coordinated { completions.append(Date().timeIntervalSince1970) }
    times.append((clock.systemUptime-t)*1000)
}
let window = Window(policy: args[3], start: start, end: Date().timeIntervalSince1970, milliseconds: times, completionTimes: coordinated ? completions : nil, referenceMaxAbs: error)
try JSONEncoder().encode(window).write(to: URL(fileURLWithPath: args[5]), options: .atomic)
