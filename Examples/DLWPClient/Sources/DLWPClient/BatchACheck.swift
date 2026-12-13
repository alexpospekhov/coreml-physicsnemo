import Foundation
import MLX
import PhysicsNeMoTraining

func checkDistributedAFNO(_ cfg: URL, _ folder: URL, _ result: URL) throws {
    let configuration = try JSONDecoder().decode(DistributedAFNOConfiguration.self, from: Data(contentsOf: cfg))
    let state = try loadArrays(url: folder.appendingPathComponent("state.safetensors"))
    let m = try DistributedAFNONetwork(configuration: configuration, state: state)
    let q = try loadArrays(url: folder.appendingPathComponent("input.safetensors"))
    guard let x = q["x"], let probe = q["probe"] else { throw CocoaError(.fileReadCorruptFile) }
    let rt = result.deletingPathExtension().appendingPathExtension("state.safetensors")
    try m.save(to: rt)
    let model = try DistributedAFNONetwork(contentsOf: rt)
    let out = try model(x)
    let names = try JSONDecoder().decode([String].self, from: Data(contentsOf: folder.appendingPathComponent("trainable_keys.json"))).sorted()
    let inputs = [x] + names.map { model.state[$0]! }
    var failure: Error?
    let f: ([MLXArray]) -> [MLXArray] = { args in
        do {
            let p = Dictionary(uniqueKeysWithValues: zip(names, args.dropFirst()))
            let y = try model(args[0], replacing: p)
            return [(y * probe).sum()]
        } catch { failure = error; return [MLXArray(Float.zero)] }
    }
    let (_, g) = valueAndGrad(f, argumentNumbers: Array(inputs.indices))(inputs)
    if let failure { throw failure }
    var arrays: [String: MLXArray] = ["output": out, "inputGradient": g[0]]
    for (k, a) in zip(names, g.dropFirst()) { arrays["gradient." + k] = a }
    try save(arrays: arrays.mapValues { $0.contiguous() }, url: result)
}

func checkSwinRNN(_ cfg: URL, _ folder: URL, _ result: URL) throws {
    let configuration = try JSONDecoder().decode(SwinRNNConfiguration.self, from: Data(contentsOf: cfg))
    let state = try loadArrays(url: folder.appendingPathComponent("state.safetensors"))
    let m = try SwinRNNNetwork(configuration: configuration, state: state)
    let q = try loadArrays(url: folder.appendingPathComponent("input.safetensors"))
    guard let x = q["x"], let probe = q["probe"] else { throw CocoaError(.fileReadCorruptFile) }
    let rt = result.deletingPathExtension().appendingPathExtension("state.safetensors")
    try m.save(to: rt)
    let model = try SwinRNNNetwork(contentsOf: rt)
    let out = try model(x)
    let names = try JSONDecoder().decode([String].self, from: Data(contentsOf: folder.appendingPathComponent("trainable_keys.json"))).sorted()
    let inputs = [x] + names.map { model.state[$0]! }
    var failure: Error?
    let f: ([MLXArray]) -> [MLXArray] = { args in
        do {
            let p = Dictionary(uniqueKeysWithValues: zip(names, args.dropFirst()))
            let y = try model(args[0], replacing: p)
            return [(y * probe).sum()]
        } catch { failure = error; return [MLXArray(Float.zero)] }
    }
    let (_, g) = valueAndGrad(f, argumentNumbers: Array(inputs.indices))(inputs)
    if let failure { throw failure }
    var arrays: [String: MLXArray] = ["output": out, "inputGradient": g[0]]
    for (k, a) in zip(names, g.dropFirst()) { arrays["gradient." + k] = a }
    try save(arrays: arrays.mapValues { $0.contiguous() }, url: result)
}

func checkVFGN(_ cfg: URL, _ folder: URL, _ result: URL) throws {
    let configuration = try JSONDecoder().decode(VFGNConfiguration.self, from: Data(contentsOf: cfg))
    let state = try loadArrays(url: folder.appendingPathComponent("state.safetensors"))
    let m = try VFGNNetwork(configuration: configuration, state: state)
    let q = try loadArrays(url: folder.appendingPathComponent("input.safetensors"))
    guard let nextPos = q["next_positions"],
          let noise = q["position_sequence_noise"],
          let posSeq = q["position_sequence"],
          let senders = q["senders"],
          let receivers = q["receivers"],
          let probe = q["probe"] else { throw CocoaError(.fileReadCorruptFile) }
    let pTypes = q["particle_types"]

    let rt = result.deletingPathExtension().appendingPathExtension("state.safetensors")
    try m.save(to: rt)
    let model = try VFGNNetwork(contentsOf: rt)
    let (pred, target) = try model(
        nextPositions: nextPos,
        positionSequenceNoise: noise,
        positionSequence: posSeq,
        senders: senders,
        receivers: receivers,
        particleTypes: pTypes
    )
    let names = try JSONDecoder().decode([String].self, from: Data(contentsOf: folder.appendingPathComponent("trainable_keys.json"))).sorted()
    let inputs = [posSeq] + names.map { model.state[$0]! }
    var failure: Error?
    let f: ([MLXArray]) -> [MLXArray] = { args in
        do {
            let p = Dictionary(uniqueKeysWithValues: zip(names, args.dropFirst()))
            let (y, _) = try model(
                nextPositions: nextPos,
                positionSequenceNoise: noise,
                positionSequence: args[0],
                senders: senders,
                receivers: receivers,
                particleTypes: pTypes,
                replacing: p
            )
            return [(y * probe).sum()]
        } catch { failure = error; return [MLXArray(Float.zero)] }
    }
    let (_, g) = valueAndGrad(f, argumentNumbers: Array(inputs.indices))(inputs)
    if let failure { throw failure }
    var arrays: [String: MLXArray] = [
        "output": pred,
        "target": target,
        "inputGradient": g[0],
    ]
    for (k, a) in zip(names, g.dropFirst()) { arrays["gradient." + k] = a }
    try save(arrays: arrays.mapValues { $0.contiguous() }, url: result)
}
