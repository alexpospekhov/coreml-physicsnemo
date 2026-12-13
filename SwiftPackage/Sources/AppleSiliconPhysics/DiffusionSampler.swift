import Foundation

public enum DiffusionSampler {
    public enum Timeline {
        case grid(DiffusionTimeGrid, steps: Int)
        case explicit([Float])

        fileprivate func times() throws -> [Float] {
            switch self {
            case let .grid(grid, steps): return try grid.times(steps: steps)
            case let .explicit(values): return values
            }
        }
    }

    public enum Output {
        case final([Float])
        case snapshots([[Float]])
    }

    public enum Failure: Error { case invalidShape, snapshotOutOfRange }

    /// A custom step receives the transition index, previous state and both batched times.
    public static func sample(
        initial: [Float], batch: Int, timeline: Timeline, timeEval: [Int]? = nil,
        step: (Int, [Float], [Float], [Float]) throws -> [Float]
    ) throws -> Output {
        guard batch > 0, initial.count.isMultiple(of: batch) else { throw Failure.invalidShape }
        let times = try timeline.times()
        let count = max(0, times.count - 1)
        let selected = Set(timeEval ?? [])
        guard selected.allSatisfy({ (0..<count).contains($0) }) else { throw Failure.snapshotOutOfRange }
        var snapshots = [[Float]]()
        var state = initial
        for i in 0..<count {
            state = try step(i, state, Array(repeating: times[i], count: batch),
                             Array(repeating: times[i + 1], count: batch))
            guard state.count == initial.count else { throw Failure.invalidShape }
            if selected.contains(i) { snapshots.append(state) }
        }
        return timeEval == nil ? .final(state) : .snapshots(snapshots)
    }

    /// Supply a noise closure to replay a stochastic trajectory across runtimes.
    public static func sample(
        initial: [Float], batch: Int, timeline: Timeline, timeEval: [Int]? = nil,
        solver: DiffusionSolver = .heun, options: DiffusionSolver.Options = .init(),
        noise: ((_ step: Int, _ count: Int) throws -> [Float])? = nil,
        sigma: (Float) -> Float = { $0 }, inverseSigma: (Float) -> Float = { $0 },
        diffusionSquared: (([Float], [Float]) throws -> [Float])? = nil,
        derivative: ([Float], [Float]) throws -> [Float]
    ) throws -> Output {
        try sample(initial: initial, batch: batch, timeline: timeline, timeEval: timeEval) { i, state, t, next in
            let draw: [Float]
            switch solver {
            case .stochasticEuler, .stochasticHeun:
                draw = try noise?(i, state.count) ?? standardNormal(count: state.count)
            case .euler, .heun:
                draw = []
            }
            return try solver.step(state: state, current: t, next: next, options: options,
                                   noise: draw, sigma: sigma, inverseSigma: inverseSigma,
                                   diffusionSquared: diffusionSquared, derivative: derivative)
        }
    }

    static func standardNormal(count: Int) -> [Float] {
        var generator = SystemRandomNumberGenerator()
        var values = [Float]()
        values.reserveCapacity(count)
        while values.count < count {
            let radius = sqrt(-2 * log(1 - Double.random(in: 0..<1, using: &generator)))
            let angle = 2 * Double.pi * Double.random(in: 0..<1, using: &generator)
            values.append(Float(radius * cos(angle)))
            if values.count < count { values.append(Float(radius * sin(angle))) }
        }
        return values
    }
}
