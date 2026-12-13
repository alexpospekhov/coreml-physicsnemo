import Foundation

/// FP32 diffusion integrators. Rows of the flattened state are consecutive batch members.
public enum DiffusionSolver: String, CaseIterable {
    case euler, heun
    case stochasticEuler = "edm_stochastic_euler"
    case stochasticHeun = "edm_stochastic_heun"

    public struct Options {
        public var alpha: Float = 1
        public var churn: Float = 0
        public var minimumSigma: Float = 0
        public var maximumSigma: Float = .infinity
        public var noiseMultiplier: Float = 1
        public var steps = 18
        public init() {}
    }

    public enum Failure: Error { case invalidShape, invalidOptions }

    /// Each callback receives the entire batch. Supply one standard-normal draw per state
    /// element for a stochastic step. The default coefficients implement the EDM schedule.
    public func step(
        state: [Float], current: [Float], next: [Float], options: Options = .init(),
        noise: [Float] = [], sigma: (Float) -> Float = { $0 },
        inverseSigma: (Float) -> Float = { $0 },
        diffusionSquared: (([Float], [Float]) throws -> [Float])? = nil,
        derivative: ([Float], [Float]) throws -> [Float]
    ) throws -> [Float] {
        let batch = current.count
        guard batch > 0, next.count == batch, state.count % batch == 0 else {
            throw Failure.invalidShape
        }
        let width = state.count / batch
        let correct = self == .heun || self == .stochasticHeun
        let stochastic = self == .stochasticEuler || self == .stochasticHeun
        guard !correct || (options.alpha > 0 && options.alpha <= 1),
              !stochastic || options.steps > 0 else { throw Failure.invalidOptions }
        var start = current
        var latent = state
        if stochastic {
            guard noise.count == state.count else { throw Failure.invalidShape }
            let coefficient = try diffusionSquared?(state, current)
            guard coefficient == nil || coefficient?.count == state.count else { throw Failure.invalidShape }
            let gamma = min(options.churn / Float(options.steps), Float(Double(2).squareRoot() - 1))
            for b in current.indices {
                let time = current[b]
                let level = sigma(time)
                let active = options.minimumSigma <= level && level <= options.maximumSigma
                let raised = level + (active ? gamma : 0) * level
                start[b] = inverseSigma(raised)
                let before = correct ? level : time
                let after = correct ? raised : start[b]
                let amplitude = max(0, after * after - before * before).squareRoot() * options.noiseMultiplier
                for j in 0..<width {
                    let i = b * width + j
                    let g2 = coefficient?[i] ?? (2 * time)
                    let scale = time == 0 ? 0 : amplitude * (g2 / (2 * time)).squareRoot()
                    latent[i] += scale * noise[i]
                }
            }
        }
        let first = try derivative(latent, start)
        guard first.count == state.count else { throw Failure.invalidShape }
        let h = zip(next, start).map(-)
        var result = latent.indices.map { latent[$0] + h[$0 / width] * first[$0] }
        if correct {
            let alphaH = h.map { options.alpha * $0 }
            let prime = latent.indices.map { latent[$0] + alphaH[$0 / width] * first[$0] }
            let times = start.indices.map { b in
                let t = start[b] + alphaH[b]
                return t == 0 ? start[b] : t
            }
            let second = try derivative(prime, times)
            guard second.count == state.count else { throw Failure.invalidShape }
            let weight = 1 / (2 * options.alpha)
            for i in result.indices where next[i / width] != 0 {
                result[i] = latent[i] + h[i / width] * ((1 - weight) * first[i] + weight * second[i])
            }
        }
        return result
    }
}
