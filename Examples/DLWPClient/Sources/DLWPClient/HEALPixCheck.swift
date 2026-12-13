import Foundation
import MLX
import PhysicsNeMoTraining

private struct HaloShape:Decodable { let side,padding:Int }

func checkHEALPixHalo(_ cfg:URL,_ input:URL,_ output:URL) throws {
    let shape=try JSONDecoder().decode(HaloShape.self,from:Data(contentsOf:cfg))
    let halo=try HEALPixHalo(side:shape.side,padding:shape.padding)
    let tensors=try loadArrays(url:input)
    guard let x=tensors["input"],let q=tensors["cotangent"] else {throw CocoaError(.fileReadCorruptFile)}
    let y=try halo(x)
    guard y.shape==q.shape,q.dtype == .float32 else {throw CocoaError(.fileReadCorruptFile)}
    var failure:Error?
    let loss:([MLXArray])->[MLXArray]={ args in
        do {return [(try halo(args[0])*q).sum()]}
        catch {failure=error;return [MLXArray(Float.zero)]}
    }
    let (_,g)=valueAndGrad(loss,argumentNumbers:[0])([x])
    if let failure {throw failure}
    try save(arrays:["output":y.contiguous(),"inputGradient":g[0].contiguous(),
                    "low":minimum(halo.sourceA,halo.sourceB),"high":maximum(halo.sourceA,halo.sourceB)],url:output)
}
