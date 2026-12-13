import CoreAI
import Foundation

enum CorrDiffError: Error { case arguments, shape, model }
func unpack(_ field: borrowing NDArray, shape: [Int]) throws -> [Float] {
    guard field.shape == shape, field.scalarType == .float32 else { throw CorrDiffError.shape }
    let view = field.view(as:Float.self)
    var result = [Float]()
    result.reserveCapacity(shape.reduce(1,*))
    if let v = view.contiguousElements {
        for i in 0..<v.count { result.append(v[i]) }
    } else {
        for c in 0..<shape[1] {
            for y in 0..<256 {
                for x in 0..<256 { result.append(view[scalarAt:[0,c,y,x]]) }
            }
        }
    }
    return result
}
let args = CommandLine.arguments
guard args.count == 4 || args.count == 5 else { throw CorrDiffError.arguments }
let model = try await AIModel(contentsOf:URL(fileURLWithPath:args[1]))
guard let fn = try model.loadFunction(named:"main") else { throw CorrDiffError.model }
let regression = args.count == 4
func gridShape(_ descriptor: InferenceValue.Descriptor?) throws -> [Int] {
    guard case let .ndArray(array)? = descriptor, array.scalarType == .float32,
          array.shape.count == 4, array.shape[0] == 1, array.shape[1] > 0,
          array.shape[2] == 256, array.shape[3] == 256 else { throw CorrDiffError.shape }
    return array.shape
}
let inShape = try gridShape(fn.descriptor.inputDescriptor(of: regression ? "weather" : "condition"))
let outShape = try gridShape(fn.descriptor.outputDescriptor(of: regression ? "estimate" : "denoised"))
let data = try Data(contentsOf: URL(fileURLWithPath:args[2]))
guard data.count == inShape.reduce(1,*)*4 else { throw CorrDiffError.shape }
let weather = NDArray(scalars:data.withUnsafeBytes { Array($0.bindMemory(to:Float.self)) },shape:inShape)
if args.count == 4 {
    var outputs = try await fn.run(inputs:["weather":weather,"time":NDArray(scalars:[Float.zero],shape:[1])])
    guard let field = outputs.remove("estimate")?.ndArray else { throw CorrDiffError.model }
    try unpack(field,shape:outShape).withUnsafeBytes { try Data($0).write(to:URL(fileURLWithPath:args[3]),options:.atomic) }
} else {
    let initial = try Data(contentsOf:URL(fileURLWithPath:args[3]))
    guard initial.count == outShape.reduce(1,*)*4 else { throw CorrDiffError.shape }
    var state = initial.withUnsafeBytes { Array($0.bindMemory(to:Float.self)) }
    let folder = URL(fileURLWithPath:args[4],isDirectory:true)
    let times: [Float] = [1, 0.5, 0.25, 0]
    for i in 0..<times.count-1 {
        let t = times[i]
        let latent = NDArray(scalars:state,shape:outShape)
        var outputs = try await fn.run(inputs:["condition":weather,"state":latent,"sigma":NDArray(scalars:[t],shape:[1])])
        guard let prediction = outputs.remove("denoised")?.ndArray else { throw CorrDiffError.model }
        let clean = try unpack(prediction,shape:outShape)
        for j in state.indices {
            state[j] += (times[i+1]-t) * ((state[j]-clean[j])/t)
        }
        let dest = folder.appendingPathComponent("step-\(i).f32")
        try state.withUnsafeBytes { try Data($0).write(to:dest,options:.atomic) }
    }
}
