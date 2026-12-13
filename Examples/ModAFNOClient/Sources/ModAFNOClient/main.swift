import Foundation
import MLX
import PhysicsNeMoTraining

struct Request: Decodable { let input, modulation, cotangent: FloatTensor }
enum CLIError: Error { case arguments, nonfinite }
func run() throws {
    let a=Array(CommandLine.arguments.dropFirst())
    guard a.count==5, ["gpu","cpu"].contains(a[4]) else { throw CLIError.arguments }
    func url(_ i: Int) -> URL { URL(fileURLWithPath:a[i]) }
    try Device.withDefaultDevice(a[4]=="gpu" ? .gpu : .cpu) {
        switch a[0] {
        case "init":
            let cfg=try JSONDecoder().decode(ModAFNOConfiguration.self,from:Data(contentsOf:url(1)))
            guard let seed=UInt64(a[2]) else { throw CLIError.arguments }
            try ModulatedFourierOperator(configuration:cfg,seed:seed).save(to:url(3))
        case "gradient":
            let model=try ModulatedFourierOperator(contentsOf:url(1))
            try model.save(to:url(3))
            let restored=try ModulatedFourierOperator(contentsOf:url(3))
            let data=try JSONDecoder().decode(Request.self,from:Data(contentsOf:url(2)))
            let out=try restored.pullback(data.input,modulation:data.modulation,cotangent:data.cotangent)
            FileHandle.standardOutput.write(try JSONEncoder().encode(out))
        case "predict":
            let model=try ModulatedFourierOperator(contentsOf:url(1))
            let folder=url(2)
            let y=try model(loadArray(url:folder.appendingPathComponent("input.npy")),
                            modulation:loadArray(url:folder.appendingPathComponent("modulation.npy")))
            guard isFinite(y).all().item(Bool.self) else { throw CLIError.nonfinite }
            try save(array:y,url:url(3))
        default: throw CLIError.arguments
        }
    }
}
do { try run() } catch {
    FileHandle.standardError.write(Data((String(describing:error)+"\n").utf8))
    exit(1)
}
