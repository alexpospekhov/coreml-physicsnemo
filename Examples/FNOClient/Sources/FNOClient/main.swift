import Foundation
import MLX
import PhysicsNeMoTraining

struct Request: Decodable { let input, cotangent: FloatTensor }
struct ClientError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

func run() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.count == 4, args[0] == "init", let seed = UInt64(args[2]) {
        let cfg = try JSONDecoder().decode(FNOConfiguration.self,from:Data(contentsOf:URL(fileURLWithPath:args[1])))
        try FourierNeuralOperator(configuration:cfg,seed:seed).save(to:URL(fileURLWithPath:args[3]))
        return
    }
    guard args.count == 4, ["cpu","gpu"].contains(args[3]) else {
        throw ClientError("Usage: FNOClient CHECKPOINT.json INPUT.json ROUNDTRIP.json cpu|gpu")
    }
    try Device.withDefaultDevice(args[3] == "cpu" ? .cpu : .gpu) {
        let model = try FourierNeuralOperator(contentsOf:URL(fileURLWithPath:args[0]))
        let request = try JSONDecoder().decode(Request.self,from:Data(contentsOf:URL(fileURLWithPath:args[1])))
        let dest = URL(fileURLWithPath:args[2])
        try model.save(to:dest)
        let resumed = try FourierNeuralOperator(contentsOf:dest)
        guard model.checkpoint == resumed.checkpoint else { throw ClientError("FNO checkpoint changed on reload") }
        let receipt = try resumed.pullback(request.input,cotangent:request.cotangent)
        let x = MLXArray(request.input.values,request.input.shape)
        let key = "decoder_net.final_layer.linear.bias"
        guard let bias = resumed.trainableParameters[key] else { throw ClientError("Missing decoder bias") }
        let shifted = try resumed(x,replacing:[key:bias+1])
        let ordinary = MLXArray(receipt.prediction.values,receipt.prediction.shape)
        let difference = abs(shifted-ordinary-1).max().item(Float.self)
        guard difference.isFinite, difference < 2e-6 else { throw ClientError("External parameter override disagrees") }
        FileHandle.standardOutput.write(try JSONEncoder().encode(receipt))
        print()
    }
}
do { try run() } catch {
    FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8))
    exit(1)
}
