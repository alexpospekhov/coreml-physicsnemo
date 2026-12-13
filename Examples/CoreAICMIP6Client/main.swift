import CoreAI
import Foundation

enum CMIPError: Error { case arguments, invalidShape, missingFunction }

func load(_ url: URL, shape: [Int]) throws -> NDArray {
    let data = try Data(contentsOf: url, options: .mappedIfSafe)
    guard data.count == shape.reduce(1,*)*4 else { throw CMIPError.invalidShape }
    return data.withUnsafeBytes { NDArray(scalars:$0.bindMemory(to:Float.self),shape:shape) }
}
func write(_ field: borrowing NDArray, to url: URL) throws {
    guard field.shape == [1,75,768,1536], field.scalarType == .float32 else { throw CMIPError.invalidShape }
    let view = field.view(as: Float.self)
    guard FileManager.default.createFile(atPath:url.path,contents:nil) else { throw CMIPError.arguments }
    let file = try FileHandle(forWritingTo:url)
    defer { try? file.close() }
    for c in 0..<75 {
        var plane = [Float]()
        plane.reserveCapacity(768*1536)
        for y in 0..<768 {
            for x in 0..<1536 { plane.append(view[scalarAt:[0,c,y,x]]) }
        }
        try plane.withUnsafeBytes { try file.write(contentsOf:Data($0)) }
    }
}
let args = CommandLine.arguments
guard args.count == 4 || args.count == 5 else { throw CMIPError.arguments }
let options: SpecializationOptions
switch ProcessInfo.processInfo.environment["CMIP6_COMPUTE_PREFERENCE"] ?? "default" {
case "default": options = .default
case "gpu": options = SpecializationOptions(preferredComputeUnitKind:.gpu)
case "ane": options = SpecializationOptions(preferredComputeUnitKind:.neuralEngine)
default: throw CMIPError.arguments
}
let model = try await AIModel(contentsOf:URL(fileURLWithPath:args[1]),options:options)
guard let fn = try model.loadFunction(named:"main") else { throw CMIPError.missingFunction }
let diffusion = args.count == 5
let name = diffusion ? "condition" : "weather"
guard case let .ndArray(descriptor)? = fn.descriptor.inputDescriptor(of:name),
      descriptor.shape.count == 4, descriptor.scalarType == .float32 else { throw CMIPError.invalidShape }
let weather = try load(URL(fileURLWithPath:args[2]),shape:descriptor.shape)
if diffusion {
    let state = try load(URL(fileURLWithPath:args[4]),shape:[1,75,768,1536])
    var outputs = try await fn.run(inputs:["condition":weather,"state":state,"sigma":NDArray(scalars:[Float(0.5)],shape:[1])])
    guard let result = outputs.remove("estimate")?.ndArray else { throw CMIPError.missingFunction }
    try write(result,to:URL(fileURLWithPath:args[3]))
} else {
    var outputs = try await fn.run(inputs:["weather":weather])
    guard let result = outputs.remove("estimate")?.ndArray else { throw CMIPError.missingFunction }
    try write(result,to:URL(fileURLWithPath:args[3]))
}
