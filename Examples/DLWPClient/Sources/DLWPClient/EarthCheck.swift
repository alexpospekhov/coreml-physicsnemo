import Foundation
import MLX
import PhysicsNeMoTraining

private struct EarthConfig: Decodable {
    let resolution,window,shift:[Int]
    let heads,channels:Int
    let batch:Int?
    let mlpRatio:Double?
    let qkvBias:Bool
}
private struct EarthRequest: Decodable { let input,cotangent:FloatTensor }

func checkEarth(_ cfg:URL,_ folder:URL,_ output:URL) throws {
    let c=try JSONDecoder().decode(EarthConfig.self,from:Data(contentsOf:cfg))
    let grid=try EarthWindows(resolution:c.resolution,window:c.window,shift:c.shift)
    let q=try JSONDecoder().decode(EarthRequest.self,from:Data(contentsOf:folder.appendingPathComponent("input.json")))
    let weights=try loadArrays(url:folder.appendingPathComponent("state.safetensors"))
    let model=try EarthWindowAttention(windows:grid,channels:c.channels,heads:c.heads,qkvBias:c.qkvBias,parameters:weights)
    let shape=[q.input.shape[0]]+c.resolution+[c.channels]
    let ids=MLXArray(0..<shape.reduce(1,*)).reshaped(shape)
    let partition=try grid.partition(ids)
    guard try grid.reverse(partition).arrayEqual(ids).item(Bool.self) else {throw CocoaError(.fileReadCorruptFile)}
    var geometry=["partition":partition.asType(.int32),"earth_position_index":grid.positionIndex]
    if let mask=try grid.attentionMask(){geometry["attention_mask"]=mask}
    try save(arrays:geometry,url:output)
    let result=try model.gridPullback(q.input,cotangent:q.cotangent)
    FileHandle.standardOutput.write(try JSONEncoder().encode(result))
}

func checkEarthBlock(_ cfg:URL,_ folder:URL,_ output:URL) throws {
    let c=try JSONDecoder().decode(EarthConfig.self,from:Data(contentsOf:cfg))
    let req=try JSONDecoder().decode(EarthRequest.self,from:Data(contentsOf:folder.appendingPathComponent("input.json")))
    let state=try loadArrays(url:folder.appendingPathComponent("state.safetensors"))
    let block=try EarthTransformerBlock(resolution:c.resolution,window:c.window,shift:c.shift,channels:c.channels,heads:c.heads,
        mlpRatio:c.mlpRatio ?? 4,qkvBias:c.qkvBias,state:state)
    guard req.input.shape==req.cotangent.shape,req.input.shape.count==3,req.input.values.count==req.cotangent.values.count,
          req.input.dtype=="float32",req.cotangent.dtype=="float32" else {throw CocoaError(.fileReadCorruptFile)}
    var count=1
    for extent in req.input.shape {
        let (n,overflow)=count.multipliedReportingOverflow(by:extent)
        guard extent>0,!overflow else {throw CocoaError(.fileReadCorruptFile)}
        count=n
    }
    guard count==req.input.values.count else {throw CocoaError(.fileReadCorruptFile)}
    let x=MLXArray(req.input.values,req.input.shape),q=MLXArray(req.cotangent.values,req.cotangent.shape)
    let y=try block(x),names=block.parameters.keys.sorted()
    let inputs=[x]+names.map { block.parameters[$0]! }
    var failure:Error?
    let loss:([MLXArray])->[MLXArray]={ args in
        let p=Dictionary(uniqueKeysWithValues:zip(names,args.dropFirst()))
        do { return [(try block(args[0],replacing:p)*q).sum()] }
        catch { failure=error;return [MLXArray(Float.zero)] }
    }
    let (vals,grads)=valueAndGrad(loss,argumentNumbers:Array(inputs.indices))(inputs)
    if let failure { throw failure }
    func tensor(_ z:MLXArray)->FloatTensor {FloatTensor(shape:z.shape,values:z.asArray(Float.self))}
    let result=BlockResult(prediction:tensor(y),loss:tensor(vals[0]),inputGradient:tensor(grads[0]),
                      parameterGradients:Dictionary(uniqueKeysWithValues:zip(names,grads.dropFirst().map(tensor))))
    try save(array:y.contiguous(),url:output)
    FileHandle.standardOutput.write(try JSONEncoder().encode(result))
}

private struct BlockResult:Encodable {
    let prediction,loss,inputGradient:FloatTensor
    let parameterGradients:[String:FloatTensor]
}
