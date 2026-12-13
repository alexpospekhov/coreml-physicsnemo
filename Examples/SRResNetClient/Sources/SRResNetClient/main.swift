import Foundation
import MLX
import PhysicsNeMoTraining

private enum ClientError: Error { case invalidArguments, nonfinite }
private struct VJPRequest: Decodable {
    let input, cotangent: FloatTensor
    let learningRate: Float?
}

private func run() throws {
    let args=Array(CommandLine.arguments.dropFirst())
    guard args.count==5, ["cpu","gpu"].contains(args[4]) else { throw ClientError.invalidArguments }
    let state=URL(fileURLWithPath:args[1]),input=URL(fileURLWithPath:args[2]),dest=URL(fileURLWithPath:args[3])
    try Device.withDefaultDevice(args[4]=="cpu" ? .cpu : .gpu) {
        switch args[0] {
        case "init":
            guard let seed=UInt64(args[2]) else { throw ClientError.invalidArguments }
            let c=try JSONDecoder().decode(SRResNetConfiguration.self,from:Data(contentsOf:state))
            try SRResNet3D(configuration:c,seed:seed).save(to:dest)
        case "shuffle":
            guard let factor=Int(args[1]) else { throw ClientError.invalidArguments }
            let y=try PixelShuffle3D(scale:factor)(loadArray(url:input))
            try save(array:y.contiguous(),url:dest)
        case "predict":
            let m=try SRResNet3D(contentsOf:state)
            let y=try m(loadArray(url:input))
            guard isFinite(y).all().item(Bool.self) else { throw ClientError.nonfinite }
            try save(array:y.contiguous(),url:dest)
        case "gradient","train-gradient","sgd-step":
            var m=try SRResNet3D(contentsOf:state)
            let q=try JSONDecoder().decode(VJPRequest.self,from:Data(contentsOf:input))
            let result = try m.pullback(q.input, cotangent: q.cotangent, training: args[0] != "gradient")
            if args[0]=="sgd-step" {
                guard let lr=q.learningRate,lr.isFinite,lr>0 else { throw ClientError.invalidArguments }
                var updated=m.parameters
                for (name,gradient) in result.parameterGradients {
                    updated[name]=m.parameters[name]! - lr*MLXArray(gradient.values,gradient.shape)
                }
                m=try SRResNet3D(configuration:m.configuration,parameters:updated,buffers:m.buffers)
            }
            try m.save(to:dest)
            FileHandle.standardOutput.write(try JSONEncoder().encode(result))
        case "train-forward":
            var m=try SRResNet3D(contentsOf:state)
            let y=try m.trainingForward(loadArray(url:input))
            guard isFinite(y).all().item(Bool.self) else { throw ClientError.nonfinite }
            try m.save(to:dest)
        default: throw ClientError.invalidArguments
        }
    }
}

do { try run() } catch {
    FileHandle.standardError.write(Data((String(describing:error)+"\n").utf8)); exit(1)
}
