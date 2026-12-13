import Foundation
import MLX
import PhysicsNeMoTraining

func checkTransolver(_ cfg: URL, _ folder: URL, _ result: URL) throws {
    let configuration = try JSONDecoder().decode(TransolverConfiguration.self, from: Data(contentsOf: cfg))
    let state = try loadArrays(url: folder.appendingPathComponent("state.safetensors"))
    let m = try TransolverNetwork(configuration: configuration, state: state)
    let q = try loadArrays(url: folder.appendingPathComponent("input.safetensors"))
    guard let fx = q["fx"], let probe = q["probe"] else { throw CocoaError(.fileReadCorruptFile) }
    let emb = q["embedding"]
    let time = q["time"]

    let rt = result.deletingPathExtension().appendingPathExtension("state.safetensors")
    try m.save(to: rt)
    let model = try TransolverNetwork(contentsOf: rt)
    let out = try model(fx: fx, embedding: emb, time: time)

    let names = try JSONDecoder().decode([String].self, from: Data(contentsOf: folder.appendingPathComponent("trainable_keys.json"))).sorted()
    var inputs: [MLXArray] = [fx]
    let hasEmb = emb != nil
    if let emb { inputs.append(emb) }
    let paramOffset = inputs.count
    inputs.append(contentsOf: names.map { model.state[$0]! })

    var failure: Error?
    let f: ([MLXArray]) -> [MLXArray] = { args in
        do {
            let p = Dictionary(uniqueKeysWithValues: zip(names, args.dropFirst(paramOffset)))
            let y = try model(fx: args[0], embedding: hasEmb ? args[1] : nil, time: time, replacing: p)
            return [(y * probe).sum()]
        } catch { failure = error; return [MLXArray(Float.zero)] }
    }
    let (_, g) = valueAndGrad(f, argumentNumbers: Array(inputs.indices))(inputs)
    if let failure { throw failure }
    var arrays: [String: MLXArray] = [
        "output": out,
        "inputGradient": g[0],
    ]
    if hasEmb { arrays["embeddingGradient"] = g[1] }
    for (k, a) in zip(names, g.dropFirst(paramOffset)) { arrays["gradient." + k] = a }
    try save(arrays: arrays.mapValues { $0.contiguous() }, url: result)
}

func checkFIGConvUNet(_ cfg: URL, _ folder: URL, _ result: URL) throws {
    let configuration = try JSONDecoder().decode(FIGConvUNetConfiguration.self, from: Data(contentsOf: cfg))
    let state = try loadArrays(url: folder.appendingPathComponent("state.safetensors"))
    let m = try FIGConvUNetNetwork(configuration: configuration, state: state)
    let q = try loadArrays(url: folder.appendingPathComponent("input.safetensors"))
    guard let vertices = q["vertices"],
          let probeFields = q["probe_fields"],
          let probeScalar = q["probe_scalar"] else { throw CocoaError(.fileReadCorruptFile) }
    let p2g = (0..<3).map { q["p2g_\($0)"]! }
    let g2p = (0..<3).map { q["g2p_\($0)"]! }
    let gVerts = (0..<3).map { q["grid_verts_\($0)"]! }
    let gInit = (0..<3).map { q["grid_init_\($0)"]! }

    let rt = result.deletingPathExtension().appendingPathExtension("state.safetensors")
    try m.save(to: rt)
    let model = try FIGConvUNetNetwork(contentsOf: rt)
    let (fields, scalar) = try model(
        vertices: vertices,
        p2gTables: p2g,
        g2pTables: g2p,
        gridVertices: gVerts,
        gridInitFeatures: gInit
    )

    let names = try JSONDecoder().decode([String].self, from: Data(contentsOf: folder.appendingPathComponent("trainable_keys.json"))).sorted()
    let inputs = [vertices] + names.map { model.state[$0]! }
    var failure: Error?
    let f: ([MLXArray]) -> [MLXArray] = { args in
        do {
            let p = Dictionary(uniqueKeysWithValues: zip(names, args.dropFirst()))
            let (yf, ys) = try model(
                vertices: args[0],
                p2gTables: p2g,
                g2pTables: g2p,
                gridVertices: gVerts,
                gridInitFeatures: gInit,
                replacing: p
            )
            var loss = (yf * probeFields).sum()
            if let ys { loss = loss + (ys * probeScalar).sum() }
            return [loss]
        } catch { failure = error; return [MLXArray(Float.zero)] }
    }
    let (_, g) = valueAndGrad(f, argumentNumbers: Array(inputs.indices))(inputs)
    if let failure { throw failure }
    var arrays: [String: MLXArray] = [
        "output": fields,
        "inputGradient": g[0],
    ]
    if let scalar { arrays["scalar"] = scalar }
    for (k, a) in zip(names, g.dropFirst()) { arrays["gradient." + k] = a }
    try save(arrays: arrays.mapValues { $0.contiguous() }, url: result)
}
