import Foundation
import MLX
import PhysicsNeMoTraining

struct Request: Decodable { let input, cotangent: FloatTensor }
struct ClientError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription=message }
}

func main() throws {
    let args=Array(CommandLine.arguments.dropFirst())
    guard (args.count==5 || (args.count==6 && args[0]=="gradient" && UInt64(args[5]) != nil)), ["cpu","gpu"].contains(args[4]) else {
        throw ClientError("Usage: AFNOClient predict|gradient|init CHECKPOINT_OR_CONFIG INPUT_OR_SEED OUTPUT cpu|gpu [gradient-dropout-seed]")
    }
    func file(_ i: Int) -> URL { URL(fileURLWithPath:args[i]) }
    try Device.withDefaultDevice(args[4]=="cpu" ? .cpu : .gpu) {
        switch args[0] {
        case "predict":
            let model=try AdaptiveFourierOperator(contentsOf:file(1))
            let x=try loadArray(url:file(2))
            let y=try model(x)
            guard isFinite(y).all().item(Bool.self) else { throw ClientError("Nonfinite prediction") }
            try save(array:y,url:file(3))
        case "gradient":
            let model=try AdaptiveFourierOperator(contentsOf:file(1))
            try model.save(to:file(3))
            let restored=try AdaptiveFourierOperator(contentsOf:file(3))
            let req=try JSONDecoder().decode(Request.self,from:Data(contentsOf:file(2)))
            let out=try restored.pullback(req.input,cotangent:req.cotangent,dropoutSeed:args.count==6 ? UInt64(args[5]) : nil)
            FileHandle.standardOutput.write(try JSONEncoder().encode(out))
        case "init":
            guard let seed=UInt64(args[2]) else { throw ClientError("Invalid seed") }
            let cfg=try JSONDecoder().decode(AFNOConfiguration.self,from:Data(contentsOf:file(1)))
            try AdaptiveFourierOperator(configuration:cfg,seed:seed).save(to:file(3))
        default: throw ClientError("Unknown AFNOClient operation")
        }
    }
}
do { try main() } catch {
    FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8))
    exit(1)
}
