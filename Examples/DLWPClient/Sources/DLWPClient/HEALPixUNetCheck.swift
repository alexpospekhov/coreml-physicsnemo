import Foundation
import MLX
import PhysicsNeMoTraining

func checkHEALPixUNet(_ config:URL,_ folder:URL,_ output:URL) throws {
    let c=try JSONDecoder().decode(HEALPixUNetConfiguration.self,from:Data(contentsOf:config))
    let model=try HEALPixUNetNetwork(configuration:c,state:loadArrays(url:folder.appendingPathComponent("state.safetensors")))
    let req=try loadArrays(url:folder.appendingPathComponent("input.safetensors"))
    guard let field=req["prognostic"],let q=req["cotangent"] else {throw CocoaError(.fileReadCorruptFile)}
    var hidden=[String:MLXArray](),counts=[Int:Int]()
    let y=try model(field,forcing:req["forcing"],constants:req["constants"],coupled:req["coupled"],observeHidden:{level,value in
        let index=counts[level,default:0]
        hidden["hidden.decoder.decoder.\(level).recurrent.\(index)"]=value
        counts[level]=index+1
    })
    let final=try model(field,forcing:req["forcing"],constants:req["constants"],coupled:req["coupled"],outputOnlyLast:true)
    guard y.shape==q.shape else {throw CocoaError(.fileReadCorruptFile)}
    let fields=["prognostic","forcing","constants","coupled"].filter { req[$0] != nil },keys=model.parameters.keys.sorted()
    let args=fields.map {req[$0]!}+keys.map {model.parameters[$0]!}
    var failure:Error?
    let loss:([MLXArray])->[MLXArray]={values in
        let inputs=Dictionary(uniqueKeysWithValues:zip(fields,values.prefix(fields.count)))
        let weights=Dictionary(uniqueKeysWithValues:zip(keys,values.dropFirst(fields.count)))
        do {return [(try model(inputs["prognostic"]!,forcing:inputs["forcing"],constants:inputs["constants"],coupled:inputs["coupled"],replacing:weights)*q).sum()]}
        catch {failure=error;return [MLXArray(Float.zero)]}
    }
    let (value,grads)=valueAndGrad(loss,argumentNumbers:Array(args.indices))(args)
    if let failure {throw failure}
    var result=["output":y,"loss":value[0],"last":final]
    result.merge(hidden){_,v in v}
    for (k,v) in zip(fields,grads){result["inputGradient."+k]=v}
    for (k,v) in zip(keys,grads.dropFirst(fields.count)){result["gradient."+k]=v}
    try save(arrays:result.mapValues {$0.contiguous()},url:output)
}
