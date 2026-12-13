import CoreAI
import Foundation

enum ClientError: Error { case arguments, invalidShape, invalidModel }

func pixels(_ output: borrowing NDArray, shape: [Int]) throws -> [Float] {
    guard output.scalarType == .float16, output.shape == shape else { throw ClientError.invalidShape }
    let view = output.view(as: Float16.self)
    var result = [Float]()
    result.reserveCapacity(shape.reduce(1,*))
    for c in 0..<shape[1] {
        for y in 0..<shape[2] {
            for x in 0..<shape[3] { result.append(Float(view[scalarAt: [0,c,y,x]])) }
        }
    }
    return result
}
let args = CommandLine.arguments
guard args.count == 4 else { throw ClientError.arguments }
let shape = [1,3,256,256]
let bytes = try Data(contentsOf: URL(fileURLWithPath:args[2]))
guard bytes.count == shape.reduce(1,*) * 2 else { throw ClientError.invalidShape }
let input = NDArray(scalars: bytes.withUnsafeBytes { Array($0.bindMemory(to:Float16.self)) }, shape: shape)
let model = try await AIModel(contentsOf: URL(fileURLWithPath:args[1]))
guard let fn = try model.loadFunction(named:"main") else { throw ClientError.invalidModel }
var outputs = try await fn.run(inputs:["labels":input])
guard let output = outputs.remove("facade")?.ndArray else { throw ClientError.invalidModel }
try pixels(output,shape:shape).withUnsafeBytes { try Data($0).write(to:URL(fileURLWithPath:args[3]),options:.atomic) }
