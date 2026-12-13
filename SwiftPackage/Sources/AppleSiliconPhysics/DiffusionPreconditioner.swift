import Foundation

/// Single-device affine wrappers for batch-major, channel-first FP32 model inputs.
public struct DiffusionPreconditioner {
    public enum Family {
        case edm(sigmaData: [Float] = [0.5])
        case vp(betaD: Float = 19.9, betaMin: Float = 0.1, levels: Int = 1000)
        case ve
        case iddpm(c1: Double = 0.001, c2: Double = 0.008, levels: Int = 1000)
    }

    public enum Failure: Error { case invalidParameters, invalidShape }
    private let family: Family
    private let levels: [Float]

    public init(_ family: Family) throws {
        self.family = family
        if case let .iddpm(c1, c2, count) = family {
            guard c1 > 0, c1 <= 1, c2 >= 0, count > 0 else { throw Failure.invalidParameters }
            levels = DiffusionTimeGrid.discreteLevels(c1: c1, c2: c2, levels: count)
        } else {
            levels = []
        }
    }

    /// The caller can capture conditioning fields and keyword arguments in the model closure.
    public func predict(state: [Float], channels: Int, times: [Float],
                        model: ([Float], [Float]) throws -> [Float]) throws -> [Float] {
        guard !times.isEmpty, channels > 0, state.count % times.count == 0,
              (state.count / times.count).isMultiple(of: channels) else { throw Failure.invalidShape }
        if case let .edm(sd) = family, sd.count != 1 && sd.count != channels {
            throw Failure.invalidShape
        }
        let spatial = state.count / times.count / channels
        var input = state
        var labels = [Float]()
        var outputScales = [Float]()
        var skips = [Float]()
        for (b, t) in times.enumerated() {
            var sigma = t
            let label: Float
            switch family {
            case .edm: label = log(t) / 4
            case .ve: label = log(0.5 * t)
            case let .vp(betaD, betaMin, count):
                sigma = sqrt(exp(0.5 * betaD * (t * t) + betaMin * t) - 1)
                let recovered = (sqrt(betaMin * betaMin + 2 * betaD * log(1 + sigma * sigma)) - betaMin) / betaD
                label = Float(count - 1) * recovered
            case .iddpm:
                var nearest = 0
                for i in levels.indices.dropFirst() where abs(levels[i] - t) < abs(levels[nearest] - t) {
                    nearest = i
                }
                label = Float(levels.count - 2 - nearest)
            }
            labels.append(label)
            for c in 0..<channels {
                let inputScale, outputScale, skip: Float
                switch family {
                case let .edm(sd):
                    let data = sd[sd.count == 1 ? 0 : c]
                    let sum = data * data + sigma * sigma
                    inputScale = 1 / sqrt(sum)
                    outputScale = sigma * data / sqrt(sum)
                    skip = data * data / sum
                case .ve:
                    (inputScale, outputScale, skip) = (1, sigma, 1)
                case .vp, .iddpm:
                    (inputScale, outputScale, skip) = (1 / sqrt(sigma * sigma + 1), -sigma, 1)
                }
                let offset = (b * channels + c) * spatial
                for i in offset..<(offset + spatial) { input[i] *= inputScale }
                skips.append(skip)
                outputScales.append(outputScale)
            }
        }
        let output = try model(input, labels)
        guard output.count == state.count else { throw Failure.invalidShape }
        return state.indices.map { skips[$0 / spatial] * state[$0] + outputScales[$0 / spatial] * output[$0] }
    }
}
