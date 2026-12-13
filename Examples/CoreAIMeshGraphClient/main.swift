import CoreAI
import Foundation

enum GraphError: Error { case arguments, shape, model }
func tensor<T: BitwiseCopyable>(_ path: URL, shape: [Int], as: T.Type) throws -> NDArray {
    let bytes = try Data(contentsOf:path)
    guard bytes.count == shape.reduce(1,*) * MemoryLayout<T>.stride else { throw GraphError.shape }
    return NDArray(scalars: bytes.withUnsafeBytes { Array($0.bindMemory(to:T.self)) }, shape:shape)
}
func decode(_ output: borrowing NDArray) throws -> [Float] {
    guard output.shape == [1923,3], output.scalarType == .float32 else { throw GraphError.shape }
    let view = output.view(as:Float.self)
    var result = [Float]()
    result.reserveCapacity(1923*3)
    for i in 0..<1923 {
        for c in 0..<3 { result.append(view[scalarAt:[i,c]]) }
    }
    return result
}
let args = CommandLine.arguments
guard args.count == 4 else { throw GraphError.arguments }
let dir = URL(fileURLWithPath:args[2])
let model = try await AIModel(contentsOf:URL(fileURLWithPath:args[1]))
guard let fn = try model.loadFunction(named:"main") else { throw GraphError.model }
var result = try await fn.run(inputs:[
    "nodes":try tensor(dir.appendingPathComponent("nodes.f32"),shape:[1923,6],as:Float.self),
    "edges":try tensor(dir.appendingPathComponent("edges.f32"),shape:[11070,3],as:Float.self),
    "senders":try tensor(dir.appendingPathComponent("senders.i32"),shape:[11070],as:Int32.self),
    "receivers":try tensor(dir.appendingPathComponent("receivers.i32"),shape:[11070],as:Int32.self),
    "incoming":try tensor(dir.appendingPathComponent("incoming.i32"),shape:[1923,8],as:Int32.self)])
guard let y = result.remove("prediction")?.ndArray else { throw GraphError.model }
try decode(y).withUnsafeBytes { try Data($0).write(to:URL(fileURLWithPath:args[3]),options:.atomic) }
