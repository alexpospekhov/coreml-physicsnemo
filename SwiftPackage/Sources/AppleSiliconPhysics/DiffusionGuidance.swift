import Foundation

/// First-order diffusion posterior sampling on batch-major FP32 state.
public enum DiffusionGuidance {
    public enum Failure: Error { case invalidShape, missingSigma }

    /// A model output with its reverse-mode vector-Jacobian product at this input.
    public struct Prediction {
        public let value: [Float]
        public let pullback: ([Float]) throws -> [Float]
        public init(_ value: [Float], pullback: @escaping ([Float]) throws -> [Float]) {
            self.value = value
            self.pullback = pullback
        }
    }

    public struct Observation {
        private let lossGradient: ([Float]) throws -> [Float]
        private let scale: (Float) -> Float

        /// The loss callback returns the gradient of the summed observation loss in projected coordinates.
        public init(std: Float, gamma: Float = 0, sigma: ((Float) -> Float)? = nil,
                    alpha: @escaping (Float) -> Float = { _ in 1 },
                    project: @escaping ([Float]) throws -> Prediction,
                    loss: @escaping ([Float]) throws -> [Float]) throws {
            guard gamma <= 0 || sigma != nil else { throw Failure.missingSigma }
            self.lossGradient = { clean in
                let projected = try project(clean)
                let gradient = try loss(projected.value)
                guard gradient.count == projected.value.count else { throw Failure.invalidShape }
                return try projected.pullback(gradient)
            }
            self.scale = { t in
                let s = sigma?(t) ?? 0
                let a = alpha(t)
                return -1 / (2 * (std * std + gamma * (s * s) / (a * a)))
            }
        }

        public static func masked(mask: [Bool], target: [Float], power: Int = 2,
                                  std: Float, gamma: Float = 0, sigma: ((Float) -> Float)? = nil,
                                  alpha: @escaping (Float) -> Float = { _ in 1 }) throws -> Observation {
            guard mask.count == target.count, power > 0 else { throw Failure.invalidShape }
            return try Observation(std: std, gamma: gamma, sigma: sigma, alpha: alpha,
                                   project: { Prediction($0, pullback: { $0 }) }, loss: { x in
                guard x.count == mask.count else { throw Failure.invalidShape }
                return x.indices.map { i in
                    let residual = x[i] - target[i]
                    guard mask[i], residual != 0 else { return 0 }
                    let sign: Float = residual > 0 ? 1 : -1
                    return Float(power) * sign * pow(abs(residual), Float(power - 1))
                }
            })
        }

        fileprivate func contribution(_ prediction: Prediction, times: [Float]) throws -> [Float] {
            let gradient = try lossGradient(prediction.value)
            guard gradient.count == prediction.value.count else { throw Failure.invalidShape }
            let result = try prediction.pullback(gradient)
            guard result.count == prediction.value.count else { throw Failure.invalidShape }
            let width = result.count / times.count
            let scales = times.map(scale)
            return result.indices.map { result[$0] * scales[$0 / width] }
        }
    }

    public static func score(state: [Float], times: [Float], observations: [Observation],
                             predict: ([Float], [Float]) throws -> Prediction,
                             toScore: ([Float], [Float], [Float]) throws -> [Float]) throws -> [Float] {
        guard !times.isEmpty, state.count.isMultiple(of: times.count) else { throw Failure.invalidShape }
        let prediction = try predict(state, times)
        guard prediction.value.count == state.count else { throw Failure.invalidShape }
        var total = Array(repeating: Float.zero, count: state.count)
        for observation in observations {
            let term = try observation.contribution(prediction, times: times)
            for i in total.indices { total[i] += term[i] }
        }
        let prior = try toScore(prediction.value, state, times)
        guard prior.count == state.count else { throw Failure.invalidShape }
        return zip(prior, total).map(+)
    }
}
