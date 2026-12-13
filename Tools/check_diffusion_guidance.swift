import Foundation

let x: [Float] = (0..<12).map { Float($0 - 5) / 8 }
let t: [Float] = [0.25, 0.75]
let target = x.indices.map { Float($0 % 4 - 2) / 8 }
let mask = x.indices.map { $0 % 3 != 1 }
func predict(_ state: [Float], _ times: [Float]) -> DiffusionGuidance.Prediction {
    let clean = state.indices.map { tanh(state[$0]) + 0.25 * times[$0 / 6] }
    return .init(clean) { g in state.indices.map { g[$0] * (1 - pow(tanh(state[$0]), 2)) } }
}
func prior(_ clean: [Float], _ state: [Float], _ times: [Float]) -> [Float] {
    state.indices.map { (clean[$0] - state[$0]) / pow(times[$0 / 6], 2) }
}
let data = try DiffusionGuidance.Observation.masked(mask: mask, target: target, power: 1, std: 0.8)
let model = try DiffusionGuidance.Observation(std: 0.6, gamma: 0.4, sigma: { $0 }, alpha: { 1 / (1 + $0) },
    project: { clean in
        let y = (0..<6).map { clean[2*$0] + 0.5 * clean[2*$0+1] }
        return .init(y) { g in g.flatMap { [$0, 0.5 * $0] } }
    }, loss: { y in y.map { 2 * ($0 - 0.125) } })
func score(_ x: [Float], _ t: [Float], _ terms: [DiffusionGuidance.Observation]) throws -> [Float] {
    try DiffusionGuidance.score(state: x, times: t, observations: terms, predict: predict, toScore: prior)
}
var results: [String: [Float]] = [:]
for (name, terms) in [("prior", []), ("mask", [data]), ("operator", [model]), ("combined", [data, model])] {
    results[name] = try score(x, t, terms)
}
let trajectory = try DiffusionSampler.sample(initial: x, batch: 2, timeline: .explicit([1, 0.6, 0.2, 0]),
                                             timeEval: [0, 1, 2]) { state, times in
    let guided = try score(state, times, [data, model])
    return guided.indices.map { -times[$0 / 6] * guided[$0] }
}
if case let .snapshots(values) = trajectory {
    for (i, value) in values.enumerated() { results["step_\(i)"] = value }
}
print(String(decoding: try JSONEncoder().encode(results), as: UTF8.self))
