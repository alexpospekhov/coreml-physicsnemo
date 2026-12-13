import Foundation
import MLX
import PhysicsNeMoTraining

func checkDPOT(_ cfg: URL, _ folder: URL, _ result: URL) throws {
    let configuration = try JSONDecoder().decode(DPOTConfiguration.self, from: Data(contentsOf: cfg))
    let state = try loadArrays(url: folder.appendingPathComponent("state.safetensors"))
    let m = try DPOTNetwork(configuration: configuration, state: state)
    let q = try loadArrays(url: folder.appendingPathComponent("input.safetensors"))
    guard let x = q["x"], let probe = q["probe"] else {
        throw CocoaError(.fileReadCorruptFile)
    }
    let rt = result.deletingPathExtension().appendingPathExtension("state.safetensors")
    try m.save(to: rt)
    let model = try DPOTNetwork(contentsOf: rt)
    let out = try model(x)
    let names = model.parameters.keys.sorted()
    let inputs = [x] + names.map { model.parameters[$0]! }
    var failure: Error?
    let f: ([MLXArray]) -> [MLXArray] = { args in
        do {
            let p = Dictionary(uniqueKeysWithValues: zip(names, args.dropFirst()))
            let y = try model(args[0], replacing: p)
            return [(y * probe).sum()]
        } catch {
            failure = error
            return [MLXArray(Float.zero)]
        }
    }
    let (_, g) = valueAndGrad(f, argumentNumbers: Array(inputs.indices))(inputs)
    if let failure { throw failure }
    var arrays: [String: MLXArray] = [
        "output": out,
        "inputGradient": g[0],
    ]
    for (k, a) in zip(names, g.dropFirst()) {
        arrays["gradient." + k] = a
    }
    try save(arrays: arrays.mapValues { $0.contiguous() }, url: result)
}
