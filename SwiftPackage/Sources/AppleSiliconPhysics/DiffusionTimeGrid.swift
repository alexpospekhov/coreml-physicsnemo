import Foundation

/// Inference time grids for the single-device FP32 diffusion samplers.
public enum DiffusionTimeGrid {
    case edm(minimum: Double = 0.002, maximum: Double = 80, rho: Double = 7)
    case ve(minimum: Double = 0.02, maximum: Double = 100)
    case vp(epsilon: Double = 0.001, maximumTime: Double = 1)
    case iddpm(minimum: Double = 0.002, maximum: Double = 81,
               c1: Double = 0.001, c2: Double = 0.008, levels: Int = 1000)

    public enum Failure: Error { case invalidSteps, invalidParameters, noLevelsInRange }

    /// Includes the final transition to zero. The length of the returned array is steps + 1.
    public func times(steps: Int) throws -> [Float] {
        guard steps >= 2 else { throw Failure.invalidSteps }
        let fractions = (0..<steps).map { Float($0) / Float(steps - 1) }
        switch self {
        case let .edm(minimum, maximum, rho):
            guard minimum >= 0, maximum >= minimum, rho > 0 else { throw Failure.invalidParameters }
            let start = pow(maximum, 1 / rho)
            let delta = Float(pow(minimum, 1 / rho) - start)
            return fractions.map { pow(Float(start) + $0 * delta, Float(rho)) } + [0]
        case let .ve(minimum, maximum):
            guard minimum > 0, maximum >= minimum else { throw Failure.invalidParameters }
            let start = maximum * maximum
            let ratio = Float(minimum * minimum / start)
            return fractions.map { Float(start) * pow(ratio, $0) } + [0]
        case let .vp(epsilon, maximumTime):
            guard epsilon >= 0, maximumTime >= epsilon else { throw Failure.invalidParameters }
            return fractions.map { Float(maximumTime) + $0 * Float(epsilon - maximumTime) } + [0]
        case let .iddpm(minimum, maximum, c1, c2, levels):
            guard levels > 0, minimum >= 0, maximum >= minimum, c1 > 0, c1 <= 1, c2 >= 0 else {
                throw Failure.invalidParameters
            }
            let levelsByIndex = Self.discreteLevels(c1: c1, c2: c2, levels: levels)
            let filtered = levelsByIndex.filter { $0 >= Float(minimum) && $0 <= Float(maximum) }
            guard !filtered.isEmpty else { throw Failure.noLevelsInRange }
            let scale = Float(Double(filtered.count - 1) / Double(steps - 1))
            return (0..<steps).map { filtered[Int((Float($0) * scale).rounded(.toNearestOrEven))] } + [0]
        }
    }

    static func discreteLevels(c1: Double, c2: Double, levels: Int) -> [Float] {
        func alphaBar(_ index: Int) -> Double {
            let angle = 0.5 * Double.pi * Double(index) / Double(levels) / (c2 + 1)
            let value = sin(angle)
            return value * value
        }
        var levelsByIndex = Array(repeating: Float.zero, count: levels + 1)
        for index in (1...levels).reversed() {
            let divisor = Float(max(c1, alphaBar(index - 1) / alphaBar(index)))
            let u = levelsByIndex[index]
            levelsByIndex[index - 1] = ((u * u + 1) / divisor - 1).squareRoot()
        }
        return levelsByIndex
    }
}
