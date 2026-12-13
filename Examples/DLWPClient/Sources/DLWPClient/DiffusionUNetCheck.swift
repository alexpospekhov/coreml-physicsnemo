import Foundation
import MLX
import PhysicsNeMoTraining

func checkDiffusionUNet(_ cfg: URL, _ folder: URL, _ result: URL) throws {
    let configuration = try JSONDecoder().decode(DiffusionUNetConfiguration.self, from: Data(contentsOf: cfg))
    let state = try loadArrays(url: folder.appendingPathComponent("state.safetensors"))
    let m = try DiffusionUNetNetwork(configuration: configuration, state: state)
    let q = try loadArrays(url: folder.appendingPathComponent("input.safetensors"))
    guard let x = q["x"], let probe = q["probe"] else {
        throw CocoaError(.fileReadCorruptFile)
    }
    let noiseLabels = q["noise_labels"]
    let classLabels = q["class_labels"]
    let augmentLabels = q["augment_labels"]
    let imgLR = q["img_lr"]
    let leadTimeLabel = q["lead_time_label"]

    let rt = result.deletingPathExtension().appendingPathExtension("state.safetensors")
    try m.save(to: rt)
    let model = try DiffusionUNetNetwork(contentsOf: rt)

    let out = try model(
        x,
        noiseLabels: noiseLabels,
        classLabels: classLabels,
        augmentLabels: augmentLabels,
        imgLR: imgLR,
        leadTimeLabel: leadTimeLabel,
        training: false
    )

    // Differentiate with respect to x (and img_lr if present) and all trainable parameters
    let paramMeta = try JSONDecoder().decode([String].self, from: Data(contentsOf: folder.appendingPathComponent("trainable_keys.json")))
    let names = paramMeta.sorted()
    var inputs: [MLXArray] = [x]
    if let lr = imgLR {
        inputs.append(lr)
    }
    let hasLR = imgLR != nil
    let paramOffset = inputs.count
    inputs.append(contentsOf: names.map { model.state[$0]! })

    var failure: Error?
    let f: ([MLXArray]) -> [MLXArray] = { args in
        do {
            let p = Dictionary(uniqueKeysWithValues: zip(names, args.dropFirst(paramOffset)))
            let y = try model(
                args[0],
                noiseLabels: noiseLabels,
                classLabels: classLabels,
                augmentLabels: augmentLabels,
                imgLR: hasLR ? args[1] : nil,
                leadTimeLabel: leadTimeLabel,
                training: false,
                replacing: p
            )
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
    if hasLR {
        arrays["imgLRGradient"] = g[1]
    }
    for (k, a) in zip(names, g.dropFirst(paramOffset)) {
        arrays["gradient." + k] = a
    }
    try save(arrays: arrays.mapValues { $0.contiguous() }, url: result)
}
