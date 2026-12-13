import Foundation
import MLX
import PhysicsNeMoTraining

func checkPangu(_ cfg:URL,_ folder:URL,_ result:URL) throws {
    let configuration=try JSONDecoder().decode(PanguConfiguration.self,from:Data(contentsOf:cfg))
    let state=try loadArrays(url:folder.appendingPathComponent("state.safetensors"))
    let m=try PanguNetwork(configuration:configuration,state:state)
    let q=try loadArrays(url:folder.appendingPathComponent("input.safetensors"))
    guard let sf=q["surface"],let mask=q["mask"],let upper=q["upper"],let sProbe=q["surfaceProbe"],let uProbe=q["upperProbe"],
          let packed=q["packed"] else {throw CocoaError(.fileReadCorruptFile)}
    let input=try m.prepareInput(surface:sf,mask:mask,upperAir:upper)
    guard input.arrayEqual(packed).item(Bool.self) else {throw CocoaError(.fileReadCorruptFile)}
    let rt=result.deletingPathExtension().appendingPathExtension("state.safetensors")
    try m.save(to:rt)
    let model=try PanguNetwork(contentsOf:rt)
    let out=try model(input)
    let names=model.parameters.keys.sorted(),inputs=[input]+model.parameters.keys.sorted().map { model.parameters[$0]! }
    var failure:Error?
    let f:([MLXArray])->[MLXArray]={ args in
        do {
            let p=Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst()))
            let y=try model(args[0],replacing:p)
            return [(y.surface*sProbe).sum()+(y.upperAir*uProbe).sum()]
        } catch { failure=error;return [MLXArray(Float.zero)] }
    }
    let (v,g)=valueAndGrad(f,argumentNumbers:Array(inputs.indices))(inputs)
    if let failure {throw failure}
    let dx=g[0],dm=dx[0...,4..<7]
    var arrays=["surface":out.surface,"upper":out.upperAir,"loss":v[0],"packedGradient":dx,
                "surfaceGradient":dx[0...,0..<4],"maskGradient":mask.ndim==3 ? dm.sum(axis:0) : dm,
                "upperGradient":dx[0...,7...].reshaped(upper.shape)]
    for (k,a) in zip(names,g.dropFirst()) {arrays["gradient."+k]=a}
    try save(arrays:arrays.mapValues { $0.contiguous() },url:result)
}
