import Foundation
import MLX

public struct SpatialNormalization: Codable, Equatable {
    public enum Kind: String, Codable { case none, batch, instance }
    public let kind: Kind
    public let affine, trackRunning: Bool
    public let epsilon: Float
    public let momentum: Float?

    public init(_ kind: Kind, affine: Bool? = nil, trackRunning: Bool? = nil,
                epsilon: Float = 1e-5, momentum: Float? = 0.1) {
        self.kind=kind
        self.affine=affine ?? (kind == .batch)
        self.trackRunning=trackRunning ?? (kind == .batch)
        self.epsilon=epsilon; self.momentum=momentum
    }

    func apply(_ x: MLXArray, key: String, parameters: [String:MLXArray], buffers: [String:MLXArray],
               training: Bool, collect: Bool, next: inout [String:MLXArray]) -> MLXArray {
        if kind == .none { return x }
        let mk=key+".running_mean", vk=key+".running_var", nk=key+".num_batches_tracked"
        let mean, variance: MLXArray
        if training || !trackRunning {
            let perInstance=kind == .instance
            let axes=Array((perInstance ? 1 : 0)..<(x.ndim-1))
            mean=x.mean(axes:axes,keepDims:perInstance)
            let centered=x-mean
            variance=(centered*centered).mean(axes:axes,keepDims:perInstance)
            if training && collect && trackRunning {
                let population=axes.reduce(1) { $0*x.dim($1) }
                let old=buffers[nk]!.item(Int64.self)
                let m=momentum ?? (perInstance ? 0 : 1/Float(old+1))
                let channels=x.dim(x.ndim-1)
                let batchMean=perInstance ? mean.mean(axis:0).reshaped([channels]) : mean
                let batchVariance=perInstance ? variance.mean(axis:0).reshaped([channels]) : variance
                next[mk]=stopGradient((1-m)*buffers[mk]! + m*batchMean)
                next[vk]=stopGradient((1-m)*buffers[vk]! + (m*Float(population)/Float(population-1))*batchVariance)
                if !perInstance { next[nk]=MLXArray(old+1) }
            }
        } else {
            mean=buffers[mk]!; variance=buffers[vk]!
        }
        let z=(x-mean)*rsqrt(variance+epsilon)
        return affine ? z*parameters[key+".weight"]!+parameters[key+".bias"]! : z
    }
}
