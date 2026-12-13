import CoreAI
import Foundation

enum ForecastError: Error { case arguments, invalidShape, missingFunction }
func unpack(_ array: borrowing NDArray) throws -> [Float] {
    guard array.shape == [1,14,6,64,64], array.scalarType == .float16 else { throw ForecastError.invalidShape }
    let view = array.view(as: Float16.self)
    var values = [Float]()
    values.reserveCapacity(14*6*64*64)
    if let flat = view.contiguousElements {
        for i in 0..<flat.count { values.append(Float(flat[i])) }
    } else {
        for c in 0..<14 {
            for face in 0..<6 {
                for y in 0..<64 {
                    for x in 0..<64 { values.append(Float(view[scalarAt: [0,c,face,y,x]])) }
                }
            }
        }
    }
    return values
}
let args = CommandLine.arguments
guard args.count == 4 else { throw ForecastError.arguments }
let data = try Data(contentsOf: URL(fileURLWithPath:args[2]))
guard data.count == 2*18*6*64*64 else { throw ForecastError.invalidShape }
let input = NDArray(scalars: data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }, shape:[1,18,6,64,64])
let model = try await AIModel(contentsOf: URL(fileURLWithPath:args[1]))
guard let fn = try model.loadFunction(named:"main") else { throw ForecastError.missingFunction }
var result = try await fn.run(inputs:["weather":input])
guard let field = result.remove("forecast")?.ndArray else { throw ForecastError.invalidShape }
try unpack(field).withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath:args[3]), options:.atomic) }
