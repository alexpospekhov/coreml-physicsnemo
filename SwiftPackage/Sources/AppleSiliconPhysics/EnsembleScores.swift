import Foundation

public enum EnsembleScores {
    public enum Failure: Error { case invalidEnsemble }

    /// Kernel CRPS for equally weighted members, stored consecutively in member-major order.
    public static func crps(members: [Float], count: Int, observations: [Float],
                            biased: Bool = true) throws -> [Float] {
        guard count > 0, members.count.isMultiple(of: count),
              members.count / count == observations.count else { throw Failure.invalidEnsemble }
        let m = Float(count)
        let denominator = biased ? m*m : m*(m-1)
        return observations.indices.map { i in
            let values = (0..<count).map { members[$0*observations.count+i] }.sorted()
            var skill: Float = 0, spread: Float = 0
            for (j, value) in values.enumerated() {
                skill += abs(value - observations[i])
                spread += ((2*Float(j)+1-m)/denominator) * value
            }
            return skill/m - spread
        }
    }
}
