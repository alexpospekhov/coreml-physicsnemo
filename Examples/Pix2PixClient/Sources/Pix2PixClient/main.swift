import Foundation
import MLX
import PhysicsNeMoTraining

private enum ClientError: Error { case invalidRequest, nonfinite }
private struct Request: Decodable {
    let input, cotangent: FloatTensor
    let masks: [String:FloatTensor]?
    let seed: UInt64?
    let learningRate: Float?

    func dropoutMasks() throws -> [String:MLXArray] {
        try (masks ?? [:]).mapValues { t in
            var count=1
            for n in t.shape {
                let (next,overflow)=count.multipliedReportingOverflow(by:n)
                guard n>=0,!overflow else { throw ClientError.invalidRequest };count=next
            }
            guard t.dtype=="float32",count==t.values.count else { throw ClientError.invalidRequest }
            return MLXArray(t.values,t.shape)
        }
    }
}

private func run() throws {
    let args=Array(CommandLine.arguments.dropFirst())
    guard args.count==5,["cpu","gpu"].contains(args[4]) else { throw ClientError.invalidRequest }
    func file(_ i:Int)->URL { URL(fileURLWithPath:args[i]) }
    try Device.withDefaultDevice(args[4]=="cpu" ? .cpu : .gpu) {
        switch args[0] {
        case "init":
            let c=try JSONDecoder().decode(Pix2PixConfiguration.self,from:Data(contentsOf:file(1)))
            guard let seed=UInt64(args[2]) else { throw ClientError.invalidRequest }
            try Pix2PixNetwork(configuration:c,seed:seed).save(to:file(3))
        case "predict":
            let m=try Pix2PixNetwork(contentsOf:file(1)),y=try m(loadArray(url:file(2)))
            guard isFinite(y).all().item(Bool.self) else { throw ClientError.nonfinite }
            try save(array:y.contiguous(),url:file(3))
        case "gradient","train-gradient","sgd-step":
            var m=try Pix2PixNetwork(contentsOf:file(1))
            let q=try JSONDecoder().decode(Request.self,from:Data(contentsOf:file(2)))
            let result=try m.pullback(q.input,cotangent:q.cotangent,training:args[0] != "gradient",
                                      dropoutSeed:q.seed,dropoutMasks:q.dropoutMasks())
            if args[0]=="sgd-step" {
                guard let rate=q.learningRate,rate.isFinite,rate>0 else { throw ClientError.invalidRequest }
                var p=m.parameters
                for (k,g) in result.parameterGradients { p[k]=m.parameters[k]! - rate*MLXArray(g.values,g.shape) }
                m=try Pix2PixNetwork(configuration:m.configuration,parameters:p,buffers:m.buffers)
            }
            try m.save(to:file(3));FileHandle.standardOutput.write(try JSONEncoder().encode(result))
        default:throw ClientError.invalidRequest
        }
    }
}
do { try run() } catch {
    FileHandle.standardError.write(Data((String(describing:error)+"\n").utf8));exit(1)
}
