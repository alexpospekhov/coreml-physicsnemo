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
        case "earth-check":
            try checkEarth(file(1),file(2),file(3))
        case "earth-block":
            try checkEarthBlock(file(1),file(2),file(3))
        case "pangu-check":
            try checkPangu(file(1),file(2),file(3))
        case "fengwu-check":
            try checkFengwu(file(1),file(2),file(3))
        case "healpix-halo":
            try checkHEALPixHalo(file(1),file(2),file(3))
        case "healpix-unet":
            try checkHEALPixUNet(file(1),file(2),file(3))
        case "dpot-check":
            try checkDPOT(file(1),file(2),file(3))
        case "diffusion-unet-check":
            try checkDiffusionUNet(file(1),file(2),file(3))
        case "dist-afno-check":
            try checkDistributedAFNO(file(1),file(2),file(3))
        case "swinrnn-check":
            try checkSwinRNN(file(1),file(2),file(3))
        case "vfgn-check":
            try checkVFGN(file(1),file(2),file(3))
        case "transolver-check":
            try checkTransolver(file(1),file(2),file(3))
        case "figconvunet-check":
            try checkFIGConvUNet(file(1),file(2),file(3))
        case "halo":
            guard let side=Int(a[1]),let radius=Int(a[2]) else {throw ClientError.invalidInput}
            let h=try DLWPHalo(side:side,radius:radius)
            let extent=side+2*radius
            try save(array:MLXArray(h.indices,[6,extent,extent]),url:file(3))
        case "init":
            let c=try JSONDecoder().decode(DLWPConfiguration.self,from:Data(contentsOf:file(1)))
            guard let seed=UInt64(a[2]) else { throw ClientError.invalidInput }
            try DLWPNetwork(configuration:c,seed:seed).save(to:file(3))
        case "predict":
            let m=try DLWPNetwork(contentsOf:file(1)),y=try m(loadArray(url:file(2)))
            guard isFinite(y).all().item(Bool.self) else { throw ClientError.nonfinite }
            try save(array:y.contiguous(),url:file(3))
        case "gradient","sgd-step":
            var m=try DLWPNetwork(contentsOf:file(1))
            let q=try JSONDecoder().decode(Request.self,from:Data(contentsOf:file(2)))
            let result=try m.pullback(q.input,cotangent:q.cotangent)
            if a[0]=="sgd-step" {
                guard let rate=q.learningRate,rate.isFinite,rate>0 else { throw ClientError.invalidInput }
                var p=m.parameters
                for (k,g) in result.parameterGradients { p[k]=m.parameters[k]! - rate*MLXArray(g.values,g.shape) }
                m=try DLWPNetwork(configuration:m.configuration,state:p.merging(m.buffers){x,_ in x})
            }
            try m.save(to:file(3));FileHandle.standardOutput.write(try JSONEncoder().encode(result))
        default: throw ClientError.invalidInput
        }
    }
}
do { try run() } catch {
    FileHandle.standardError.write(Data((String(describing:error)+"\n").utf8));exit(1)
}
