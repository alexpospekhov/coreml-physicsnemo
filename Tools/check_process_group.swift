import Foundation

struct DiffusionUpdate: Codable {
    var step = 0
    var coefficient: Float = 0.25
    var momentum: Float = 0
    var prediction: [Float] = []
    var inputGradient: [Float] = []
}
try ProcessGroup.withWorld { group in
    let path = URL(fileURLWithPath: CommandLine.arguments[1])
    let mode = CommandLine.arguments[2]
    let supplied = group.rank == 0 ? path : path.appendingPathExtension("missing")
    var update = try mode == "resume" || mode == "lose-rank"
        ? group.loadCheckpoint(DiffusionUpdate.self, from: supplied) : DiffusionUpdate()
    let total = 11
    let sizes = try group.splitCounts(total)
    let start = sizes.prefix(group.rank).reduce(0, +)
    let ids = start..<(start + sizes[group.rank])
    let x = ids.map { Float(($0 * 7) % 13 - 6) / 8 }
    let target = ids.map { Float(($0 * 3) % 7 - 3) / 16 }

    func laplacian(_ field: [Float]) throws -> [Float] {
        guard let halo = try group.periodicHalo(field) else { return [] }
        return field.indices.map { i in
            let left = i == 0 ? halo.left : field[i - 1]
            let right = i == field.count - 1 ? halo.right : field[i + 1]
            return left - 2 * field[i] + right
        }
    }

    // A collective shape mismatch must fail on every rank before the numeric reduction.
    do {
        _ = try group.sum(Array(repeating: 0, count: group.rank + 1))
        preconditionFailure("Expected collective mismatch")
    } catch ProcessGroup.Failure.invalidShape {}
    let sparse = group.rank == group.size - 1 ? [Float(7)] : []
    let halo = try group.periodicHalo(sparse)
    precondition(sparse.isEmpty ? halo == nil : halo?.left == 7 && halo?.right == 7)
    let recovered = try group.gather(sparse)
    precondition(recovered == [7])

    do {
        _ = try group.loadCheckpoint(DiffusionUpdate.self, from: path.appendingPathExtension("missing"))
        preconditionFailure("Expected a collective read failure")
    } catch ProcessGroup.Failure.checkpoint {}
    while update.step < Int(CommandLine.arguments[3])! {
        let lap = try laplacian(x)
        let predicted = zip(x, lap).map { $0 + update.coefficient * $1 }
        let dy = zip(predicted, target).map { 2 * ($0 - $1) / Float(total) }
        if mode == "lose-rank" && group.rank == 1 && update.step == 1 {
            // Controlled loss of this worker during the second update.
            _exit(73)
        }
        let adjoint = try laplacian(dy)
        update.prediction = try group.gather(predicted)
        update.inputGradient = try group.gather(zip(dy, adjoint).map { $0 + update.coefficient * $1 })
        let gradient = try group.sum([zip(dy, lap).reduce(Float.zero) { $0 + $1.0 * $1.1 }])[0]
        update.momentum = 0.8 * update.momentum + gradient
        update.coefficient -= 0.1 * update.momentum
        update.step += 1
        try group.saveCheckpoint(update, to: path)
    }
}
