import CoreAI
import Foundation

enum AttentionError: Error { case shape, model }
func read(_ path: URL) throws -> NDArray {
    let d = try Data(contentsOf:path)
    guard d.count == 8*9*2*64*4 else { throw AttentionError.shape }
    return d.withUnsafeBytes { NDArray(scalars:$0.bindMemory(to:Float.self),shape:[1,8,9,2,64]) }
}
func unpack(_ x: borrowing NDArray) -> [Float] {
    let v=x.view(as:Float.self)
    var values=[Float]()
    for y in 0..<8 { for c in 0..<9 { for h in 0..<2 { for i in 0..<64 { values.append(v[scalarAt:[0,y,c,h,i]]) } } } }
    return values
}
let dir=URL(fileURLWithPath:CommandLine.arguments[1],isDirectory:true)
let model=try await AIModel(contentsOf:dir.appendingPathComponent("LocalAttention.aimodel"),options:.init(preferredComputeUnitKind:.gpu))
guard let fn=try model.loadFunction(named:"main") else {throw AttentionError.model}
var out=try await fn.run(inputs:["q":try read(dir.appendingPathComponent("q.f32")),"k":try read(dir.appendingPathComponent("k.f32")),"v":try read(dir.appendingPathComponent("v.f32"))])
guard let result=out.remove("out")?.ndArray else {throw AttentionError.model}
try unpack(result).withUnsafeBytes {try Data($0).write(to:dir.appendingPathComponent("out.f32"))}
