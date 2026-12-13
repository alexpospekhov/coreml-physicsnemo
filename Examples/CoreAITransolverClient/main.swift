import CoreAI
import Foundation

enum ClientError: Error { case arguments, invalidInput, invalidModel }
let args = CommandLine.arguments
guard args.count == 6, ["surface","volume"].contains(args[2]) else { throw ClientError.arguments }
let surface = args[2] == "surface"
func loadInput(_ path: String, width: Int) throws -> NDArray {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    guard data.count == 1024 * width * 2 else { throw ClientError.invalidInput }
    let scalars = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
    return NDArray(scalars: scalars, shape: [1,1024,width])
}
let model = try await AIModel(contentsOf: URL(fileURLWithPath: args[1]))
guard let fn = try model.loadFunction(named: "main") else { throw ClientError.invalidModel }
var outputs = try await fn.run(inputs: ["fx":try loadInput(args[3],width:surface ? 5 : 2),
                                        "embedding":try loadInput(args[4],width:surface ? 3 : 7)])
guard let result = outputs.remove(args[2]+"_fields")?.ndArray else { throw ClientError.invalidModel }
let channels = surface ? 4 : 5
guard result.shape == [1,1024,channels], result.scalarType == .float16 else { throw ClientError.invalidModel }
func decode(_ result: borrowing NDArray, channels: Int) -> [Float] {
    var values = [Float]()
    let view = result.view(as: Float16.self)
    for i in 0..<1024 {
        for j in 0..<channels { values.append(Float(view[scalarAt: [0,i,j]])) }
    }
    return values
}
let values = decode(result, channels: channels)
try values.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath:args[5]),options:.atomic) }
