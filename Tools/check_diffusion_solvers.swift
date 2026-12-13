// Run alongside DiffusionSolvers.swift using the command in Fixtures/DiffusionSamplers/README.md.
import Foundation

typealias Field = [[[Float]]]
struct SamplerFixture: Decodable {
    struct Case: Decodable {
        let options: [String: Float]
        let states: [Field]
        let final_mean, final_population_variance: [[Float]]
    }
    let cases: [String: Case]
    let initial: Field
    let noise: [Field]
    let times: [Float]
}
func flatten(_ field: Field) -> [Float] { field.flatMap { $0.flatMap { $0 } } }
func error(_ x: [Float], _ reference: [Float]) -> Float {
    precondition(x.count == reference.count && x.allSatisfy(\.isFinite))
    return zip(x, reference).map { abs($0 - $1) }.max() ?? 0
}
let fixture = try JSONDecoder().decode(SamplerFixture.self, from: Data(contentsOf:
    URL(fileURLWithPath: CommandLine.arguments[1])))
let batch = fixture.initial.count
let width = flatten(fixture.initial).count / batch
for solver in DiffusionSolver.allCases {
    let reference = fixture.cases[solver.rawValue]!
    var options = DiffusionSolver.Options()
    options.alpha = reference.options["alpha"] ?? 1
    options.steps = Int(reference.options["num_steps"] ?? 18)
    options.churn = reference.options["S_churn"] ?? 0
    options.minimumSigma = reference.options["S_min"] ?? 0
    options.maximumSigma = reference.options["S_max"] ?? .infinity
    options.noiseMultiplier = reference.options["S_noise"] ?? 1
    var state = flatten(fixture.initial)
    var trajectoryError: Float = 0
    precondition(reference.states.count == fixture.times.count - 1)
    for s in reference.states.indices {
        state = try solver.step(state: state, current: Array(repeating: fixture.times[s], count: batch),
            next: Array(repeating: fixture.times[s+1], count: batch), options: options,
            noise: flatten(fixture.noise[s])) { x, t in
                x.indices.map { tanh(x[$0]) * 0.25 + t[$0 / width] * 0.125 }
            }
        trajectoryError = max(trajectoryError, error(state, flatten(reference.states[s])))
    }
    var samplerError: Float = 0
    let timelines: [DiffusionSampler.Timeline] = [
        .explicit(fixture.times), .grid(.edm(minimum: 0.1, maximum: 2, rho: 3), steps: 5)
    ]
    let selections: [[Int]?] = [nil, [], [4, 0, 2, 2], Array(reference.states.indices)]
    for timeline in timelines {
        for selection in selections {
            var draws = [Int]()
            let output = try DiffusionSampler.sample(
                initial: flatten(fixture.initial), batch: batch, timeline: timeline, timeEval: selection,
                solver: solver, options: options, noise: { index, count in
                    draws.append(index)
                    let values = flatten(fixture.noise[index])
                    precondition(values.count == count)
                    return values
                }) { x, t in
                    x.indices.map { tanh(x[$0]) * 0.25 + t[$0 / width] * 0.125 }
                }
            let stochastic = solver == .stochasticEuler || solver == .stochasticHeun
            precondition(draws == (stochastic ? Array(reference.states.indices) : []))
            switch (selection, output) {
            case (nil, .final(let final)):
                samplerError = max(samplerError, error(final, flatten(reference.states.last!)))
            case let (.some(indices), .snapshots(snapshots)):
                let ordered = Set(indices).sorted()
                precondition(snapshots.count == ordered.count)
                for (index, snapshot) in zip(ordered, snapshots) {
                    samplerError = max(samplerError, error(snapshot, flatten(reference.states[index])))
                }
            default: preconditionFailure("Unexpected sampler return type")
            }
        }
    }
    precondition(samplerError <= 1e-6)
    print("sample", solver.rawValue, samplerError)
    let mean = (0..<width).map { j in (0..<batch).reduce(Float.zero) { $0 + state[$1 * width + j] } / Float(batch) }
    let variance = (0..<width).map { j in
        (0..<batch).reduce(Float.zero) { sum, b in
            let deviation = state[b * width + j] - mean[j]
            return sum + deviation * deviation
        } / Float(batch)
    }
    let meanError = error(mean, reference.final_mean.flatMap { $0 })
    let varianceError = error(variance, reference.final_population_variance.flatMap { $0 })
    print(solver.rawValue, trajectoryError, meanError, varianceError)
    precondition(max(trajectoryError, meanError, varianceError) <= 1e-6)
}


// NVIDIA validates all indices before performing the first solver step.
for invalid in [-1, fixture.times.count - 1] {
    do {
        _ = try DiffusionSampler.sample(initial: [1], batch: 1, timeline: .explicit(fixture.times),
                                        timeEval: [invalid]) { _, _, _, _ in
            preconditionFailure("Unexpected solver step")
        }
        preconditionFailure("Expected invalid snapshot index")
    } catch DiffusionSampler.Failure.snapshotOutOfRange {}
}
