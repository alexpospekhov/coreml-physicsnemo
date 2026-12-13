import Foundation

/// Restartable single-device rounds. Payload carries the learner, optimizer and any strategy state.
public struct ActiveLearningDriver<Payload: Codable> {
    public enum Phase: String, Codable { case training, metrology, query, labeling }
    private struct Snapshot: Codable {
        var pool: ActiveLearningPool
        var payload: Payload
        var phase: Phase
    }
    private var snapshot: Snapshot
    public var pool: ActiveLearningPool { snapshot.pool }
    public var payload: Payload { snapshot.payload }
    public var phase: Phase { snapshot.phase }

    public init(pool: ActiveLearningPool, payload: Payload) {
        snapshot = Snapshot(pool: pool, payload: payload, phase: pool.pendingIDs == nil ? .training : .labeling)
    }

    public init(checkpoint: URL, datasetID: String) throws {
        snapshot = try JSONDecoder().decode(Snapshot.self, from: Data(contentsOf: checkpoint))
        guard pool.datasetID == datasetID else { throw ActiveLearningPool.Failure.wrongDataset }
        guard (phase == .labeling) == (pool.pendingIDs != nil) else { throw ActiveLearningPool.Failure.invalidPool }
    }

    public func save(to url: URL) throws {
        try JSONEncoder().encode(snapshot).write(to: url, options: .atomic)
    }

    /// Advance one phase, or one chunk of training/labeling. Return true from train when the
    /// round's training is complete. Callbacks should use value-semantic payloads.
    public mutating func advance(
        train: (inout Payload, [Int]) throws -> Bool,
        measure: (inout Payload, [Int]) throws -> Void,
        query: (Payload, [Int]) throws -> [Int],
        label: (inout Payload, [Int]) throws -> [Int]
    ) throws {
        var next = snapshot
        switch next.phase {
        case .training:
            if try train(&next.payload, next.pool.trainingIDs) { next.phase = .metrology }
        case .metrology:
            try measure(&next.payload, next.pool.trainingIDs)
            next.phase = .query
        case .query:
            try next.pool.acquire { try query(next.payload, $0) }
            next.phase = .labeling
        case .labeling:
            guard let pending = next.pool.pendingIDs else { throw ActiveLearningPool.Failure.invalidPool }
            try next.pool.appendLabeled(label(&next.payload, pending))
            if next.pool.pendingIDs == nil { next.phase = .training }
        }
        snapshot = next
    }
}
