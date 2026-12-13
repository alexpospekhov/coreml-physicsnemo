import Foundation

/// DPOT projects a [sites, timesteps, channels] embedding to [sites, channels].
/// Leading axes (batch and spatial axes) can be flattened together.
public struct DPOTTimeAggregator {
    public enum Failure: Error { case invalidShape }
    public let timesteps, channels: Int
    public let weights: [Float]
    public let gamma: [Float]?
    private let modulation, gammaDerivative: [Float]

    /// Supply the original [T,C,C] weight tensor. Gamma [C] enables exp_mlp.
    public init(timesteps: Int, channels: Int, weights: [Float], gamma: [Float]? = nil) throws {
        guard timesteps > 0, channels > 0, weights.count.isMultiple(of: channels),
              weights.count/channels/channels == timesteps, (weights.count/channels).isMultiple(of: channels),
              gamma == nil || gamma?.count == channels else { throw Failure.invalidShape }
        self.timesteps = timesteps
        self.channels = channels
        self.weights = weights
        self.gamma = gamma
        var m = [Float](), dm = [Float]()
        for t in 0..<timesteps {
            let time = Float(t) / Float(max(timesteps-1,1))
            for i in 0..<channels {
                let phase = time * (gamma?[i] ?? 0)
                m.append(cos(phase))
                dm.append(-time * sin(phase))
            }
        }
        modulation = m
        gammaDerivative = dm
    }

    public func forward(_ x: [Float]) throws -> [Float] {
        let width = timesteps*channels
        guard x.count.isMultiple(of: width) else { throw Failure.invalidShape }
        let sites = x.count/width
        var y = Array(repeating: Float.zero, count: sites*channels)
        for s in 0..<sites {
            for ti in 0..<width {
                let v = x[s*width+ti] * modulation[ti]
                for j in 0..<channels { y[s*channels+j] += v * weights[ti*channels+j] }
            }
        }
        return y
    }

    public func backward(_ x: [Float], cotangent: [Float]) throws -> (input: [Float], weights: [Float], gamma: [Float]?) {
        let width = timesteps*channels
        guard x.count.isMultiple(of: width), cotangent.count == x.count/timesteps else { throw Failure.invalidShape }
        var dx = Array(repeating: Float.zero, count: x.count)
        var dw = Array(repeating: Float.zero, count: weights.count)
        var dg = Array(repeating: Float.zero, count: channels)
        for s in 0..<(x.count/width) {
            for ti in 0..<width {
                let v = x[s*width+ti]
                let modulated = v * modulation[ti]
                var gradient: Float = 0
                for j in 0..<channels {
                    let g = cotangent[s*channels+j]
                    gradient += weights[ti*channels+j] * g
                    dw[ti*channels+j] += modulated * g
                }
                dx[s*width+ti] = gradient * modulation[ti]
                dg[ti % channels] += gradient * v * gammaDerivative[ti]
            }
        }
        return (dx,dw,gamma == nil ? nil : dg)
    }
}
