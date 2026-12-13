import Foundation
import MLX
import PhysicsNeMoTraining

private enum ClientError: Error { case invalidInput, nonfinite }
private struct Request: Decodable {
    let input,cotangent: FloatTensor
    let learningRate: Float?
}

private func run() throws {
    let a=Array(CommandLine.arguments.dropFirst())
    guard a.count==5,["cpu","gpu"].contains(a[4]) else { throw ClientError.invalidInput }
    func file(_ i:Int)->URL { URL(fileURLWithPath:a[i]) }
    try Device.withDefaultDevice(a[4]=="cpu" ? .cpu : .gpu) {
        switch a[0] {
        case "init":
            let c=try JSONDecoder().decode(ConvRNNConfiguration.self,from:Data(contentsOf:file(1)))
            guard let seed=UInt64(a[2]) else { throw ClientError.invalidInput }
            try ConvolutionalRecurrentNetwork(configuration:c,seed:seed).save(to:file(3))
        case "predict":
            let m=try ConvolutionalRecurrentNetwork(contentsOf:file(1)),y=try m(loadArray(url:file(2)))
            guard isFinite(y).all().item(Bool.self) else { throw ClientError.nonfinite }
            try save(array:y.contiguous(),url:file(3))
        case "gradient","sgd-step":
            var m=try ConvolutionalRecurrentNetwork(contentsOf:file(1))
            let q=try JSONDecoder().decode(Request.self,from:Data(contentsOf:file(2)))
            let result=try m.pullback(q.input,cotangent:q.cotangent)
            if a[0]=="sgd-step" {
                guard let rate=q.learningRate,rate.isFinite,rate>0 else { throw ClientError.invalidInput }
                var p=m.parameters
                for (k,g) in result.parameterGradients { p[k]=m.parameters[k]! - rate*MLXArray(g.values,g.shape) }
                m=try ConvolutionalRecurrentNetwork(configuration:m.configuration,parameters:p,buffers:m.buffers)
            }
            try m.save(to:file(3));FileHandle.standardOutput.write(try JSONEncoder().encode(result))
        default: throw ClientError.invalidInput
        }
    }
}
do { try run() } catch {
    FileHandle.standardError.write(Data((String(describing:error)+"\n").utf8));exit(1)
}
