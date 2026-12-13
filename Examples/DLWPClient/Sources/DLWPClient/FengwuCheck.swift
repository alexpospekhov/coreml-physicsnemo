import Foundation
import MLX
import PhysicsNeMoTraining

func checkFengwu(_ cfg:URL,_ folder:URL,_ output:URL) throws {
    let configuration=try JSONDecoder().decode(FengwuConfiguration.self,from:Data(contentsOf:cfg))
    let model=try FengwuNetwork(configuration:configuration,state:loadArrays(url:folder.appendingPathComponent("state.safetensors")))
    let rt=output.deletingPathExtension().appendingPathExtension("state.safetensors")
    try model.save(to:rt)
    let restored=try FengwuNetwork(contentsOf:rt),names=FengwuNetwork.fields
    let req=try loadArrays(url:folder.appendingPathComponent("input.safetensors"))
    func read(_ key:String) throws -> MLXArray {
        guard let value=req[key] else {throw CocoaError(.fileReadCorruptFile)}
        return value
    }
    let fields=try names.map(read),probes=try names.map {try read($0+"Probe")}
    let x=try restored.prepareInput(fields)
    guard try x.arrayEqual(read("packed")).item(Bool.self) else {throw CocoaError(.fileReadCorruptFile)}
    let ys=try restored(x)
    let keys=restored.parameters.keys.sorted(),inputs=[x]+restored.parameters.keys.sorted().map {restored.parameters[$0]!}
    var errorInGradient:Error?
    let loss:([MLXArray])->[MLXArray]={args in
        do {
            let p=Dictionary(uniqueKeysWithValues:zip(keys,args.dropFirst()))
            let out=try restored(args[0],replacing:p)
            return [zip(out,probes).reduce(MLXArray(Float.zero)) { $0+($1.0*$1.1).sum() }]
        } catch {errorInGradient=error;return [MLXArray(Float.zero)]}
    }
    let (v,g)=valueAndGrad(loss,argumentNumbers:Array(inputs.indices))(inputs)
    if let errorInGradient {throw errorInGradient}
    var tensors=["loss":v[0],"packedGradient":g[0]],start=0
    for (i,k) in names.enumerated() {
        let end=start+fields[i].dim(1)
        tensors[k]=ys[i];tensors[k+"Gradient"]=g[0][0...,start..<end];start=end
    }
    for (k,t) in zip(keys,g.dropFirst()) {tensors["gradient."+k]=t}
    try save(arrays:tensors.mapValues { $0.contiguous() },url:output)
}
