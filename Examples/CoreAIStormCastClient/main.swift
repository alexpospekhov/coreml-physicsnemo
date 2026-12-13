import CoreAI
import Foundation

enum StormError: Error { case arguments, invalidShape, missingFunction }
func input(_ path: String, channels: Int) throws -> NDArray {
    let d = try Data(contentsOf:URL(fileURLWithPath:path),options:.mappedIfSafe)
    guard d.count == 4*channels*1024*1792 else { throw StormError.invalidShape }
    return d.withUnsafeBytes { NDArray(scalars:$0.bindMemory(to:Float.self),shape:[1,channels,1024,1792]) }
}
func save(_ a: borrowing NDArray, to url: URL) throws {
    guard a.shape == [1,99,1024,1792], a.scalarType == .float32 else { throw StormError.invalidShape }
    let view = a.view(as:Float.self)
    guard FileManager.default.createFile(atPath:url.path,contents:nil) else { throw StormError.arguments }
    let file = try FileHandle(forWritingTo:url)
    defer { try? file.close() }
    for c in 0..<99 {
        var plane = [Float]()
        plane.reserveCapacity(1024*1792)
        for y in 0..<1024 {
            for x in 0..<1792 { plane.append(view[scalarAt:[0,c,y,x]]) }
        }
        try plane.withUnsafeBytes { try file.write(contentsOf:Data($0)) }
    }
}
let args = CommandLine.arguments
guard args.count == 5 || (args.count == 6 && ["--probes","--high-sigma-probes","--high-sigma-control","--low-sigma-control"].contains(args[5])) else { throw StormError.arguments }
let model = try await AIModel(contentsOf: URL(fileURLWithPath:args[1]))
guard let fn = try model.loadFunction(named:"main") else { throw StormError.missingFunction }
let highNoise = args.last == "--high-sigma-control" || args.last == "--high-sigma-probes"
let sigma: Float = highNoise ? 8 : 0.5
let phase: [Float] = (highNoise || args.last == "--low-sigma-control") ? [0,1] : [0.625,-0.375]
var outputs = try await fn.run(inputs:["state":try input(args[2],channels:99),"weather":try input(args[3],channels:129),
    "sigma":NDArray(scalars:[sigma],shape:[1]),"clock":NDArray(scalars:phase,shape:[1,2])])
func saveProbes(_ value: borrowing NDArray, to url: URL) throws {
    guard value.scalarType == .float32, value.shape.count == 1 else { throw StormError.invalidShape }
    let view = value.view(as:Float.self)
    var scalars = [Float]()
    for i in 0..<value.shape[0] { scalars.append(view[scalarAt:[i]]) }
    try scalars.withUnsafeBytes { try Data($0).write(to:url,options:.atomic) }
}
if args.last == "--probes" || args.last == "--high-sigma-probes" {
    guard let result = outputs.remove("probes")?.ndArray else { throw StormError.missingFunction }
    try saveProbes(result,to:URL(fileURLWithPath:args[4]))
} else {
    guard let result = outputs.remove("denoised")?.ndArray else { throw StormError.missingFunction }
    try save(result,to:URL(fileURLWithPath:args[4]))
}
