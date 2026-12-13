import Foundation

/// Ordered training pool and acquisition queue for an indexed dataset.
/// The caller owns examples and learner weights; datasetID identifies that immutable dataset.
public struct ActiveLearningPool: Codable {
    public enum Failure: Error { case invalidPool, wrongDataset, invalidSelection, unfinishedRound }
    private struct State: Codable {
        let datasetID: String
        let count: Int
        var training: [Int]
        var pending: [Int]?
        var round: Int
    }
    private var state: State
    public var datasetID: String { state.datasetID }
    public var trainingIDs: [Int] { state.training }
    public var pendingIDs: [Int]? { state.pending }
    public var completedRounds: Int { state.round }
    public var availableIDs: [Int] {
        let reserved = Set(state.training + (state.pending ?? []))
        return (0..<state.count).filter { !reserved.contains($0) }
    }

    public init(datasetID: String, count: Int, trainingIDs: [Int]) throws {
        state = State(datasetID: datasetID, count: count, training: trainingIDs, pending: nil, round: 0)
        try validate()
    }

    public init(checkpoint: URL, datasetID: String) throws {
        self = try JSONDecoder().decode(Self.self, from: Data(contentsOf: checkpoint))
        guard datasetID == state.datasetID else { throw Failure.wrongDataset }
    }

    public init(from decoder: Decoder) throws {
        state = try State(from: decoder)
        try validate()
    }

    public func encode(to encoder: Encoder) throws {
        try state.encode(to: encoder)
    }

    private func validate() throws {
        let ids = state.training + (state.pending ?? [])
        guard state.count >= 0, state.round >= 0, !state.datasetID.isEmpty,
              Set(ids).count == ids.count, ids.allSatisfy({ (0..<state.count).contains($0) })
        else { throw Failure.invalidPool }
    }

    public func save(to checkpoint: URL) throws {
        try JSONEncoder().encode(state).write(to: checkpoint, options: .atomic)
    }

    /// Start a round with a custom query strategy; the returned order is the labeling order.
    public mutating func acquire(using select: ([Int]) throws -> [Int]) throws {
        guard state.pending == nil else { throw Failure.unfinishedRound }
        let available = availableIDs
        let chosen = try select(available)
        guard Set(chosen).count == chosen.count, Set(chosen).isSubset(of: Set(available))
        else { throw Failure.invalidSelection }
        state.pending = chosen
    }

    /// Select by distance of sigmoid(logit) from 0.5 as in the PhysicsNeMo Moons example.
    /// Equal computed scores retain input order.
    public mutating func acquireUncertain(limit: Int, logits: ([Int]) throws -> [Float]) throws {
        try acquire { ids in try Self.uncertainIDs(ids, limit: limit, logits: logits(ids)) }
    }

    public static func uncertainIDs(_ ids: [Int], limit: Int, logits values: [Float]) throws -> [Int] {
        guard limit >= 0 else { throw Failure.invalidSelection }
        guard values.count == ids.count, values.allSatisfy(\.isFinite) else { throw Failure.invalidSelection }
        let scores = values.map { abs(1 / (1 + exp(-$0)) - 0.5) }
        return ids.indices.sorted {
            scores[$0] == scores[$1] ? $0 < $1 : scores[$0] < scores[$1]
        }.prefix(limit).map { ids[$0] }
    }

    /// Record a successfully labeled queue prefix. A zero-length acquisition completes an empty round.
    public mutating func appendLabeled(_ ids: [Int]) throws {
        guard let pending = state.pending, pending.starts(with: ids) else { throw Failure.invalidSelection }
        state.training.append(contentsOf: ids)
        let remaining = Array(pending.dropFirst(ids.count))
        state.pending = remaining.isEmpty ? nil : remaining
        if remaining.isEmpty { state.round += 1 }
    }
}
