import Foundation
import MLX

public struct AdamConfiguration: Codable, Equatable {
    public let learningRate, beta1, beta2, epsilon: Double
    public init(learningRate: Double = 0.001, beta1: Double = 0.9, beta2: Double = 0.999,
                epsilon: Double = 1e-8) {
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
    }

    func validate() throws {
        guard learningRate.isFinite, learningRate >= 0, (0..<1).contains(beta1),
              (0..<1).contains(beta2), epsilon.isFinite, epsilon > 0 else {
            throw TrainingError("Invalid Adam hyperparameters")
        }
    }
}

public struct AdamMoments: Codable {
    public let first, second: FloatTensor
}

public struct DenseCheckpoint: Codable {
    public let schemaVersion: Int
    public let model: FullyConnected
    public let optimizer: AdamConfiguration
    public var training: Bool
    public fileprivate(set) var step: Int
    public fileprivate(set) var parameters: [String: FloatTensor]
    public let buffers: [String: FloatTensor]
    public fileprivate(set) var moments: [String: AdamMoments]
    public let mlxRandomKey: [UInt32]
    /// Opaque source state for interchange. Dense FP32 steps consume no random numbers.
    public let sourceRandomState: Data?

    func validate() throws {
        try model.validate()
        try optimizer.validate()
        guard schemaVersion == 1, step >= 0, mlxRandomKey.count == 2, buffers == model.deviceBuffers else {
            throw TrainingError("Unsupported dense checkpoint state")
        }
        let names = Set(model.layout.map(\.name))
        guard Set(parameters.keys) == names, Set(moments.keys) == (step == 0 ? [] : names) else {
            throw TrainingError("Parameter or optimizer names differ from the model")
        }
        for (name, shape) in model.layout {
            guard let p = parameters[name], p.shape == shape else { throw TrainingError("Wrong shape for \(name)") }
            _ = try p.checked(name)
            if let m = moments[name] {
                guard m.first.shape == shape, m.second.shape == shape,
                      m.second.values.allSatisfy({ $0 >= 0 }) else { throw TrainingError("Invalid moments for \(name)") }
                _ = try m.first.checked(name)
                _ = try m.second.checked(name)
            }
        }
    }

    public func save(to url: URL) throws {
        try validate()
        try JSONEncoder().encode(self).write(to: url, options: .atomic)
    }

    public static func load(from url: URL) throws -> Self {
        let decoded = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        try decoded.validate()
        return decoded
    }
}

public struct TrainingStep: Codable {
    public let prediction, loss, inputGradient: FloatTensor
    public let parameterGradients: [String: FloatTensor]
}

/// A value-type session. Updates replace state only after names, shapes and numerical results validate.
public struct DenseTraining {
    public private(set) var checkpoint: DenseCheckpoint

    public init(checkpoint: DenseCheckpoint) throws {
        try checkpoint.validate()
        self.checkpoint = checkpoint
    }

    public init(model: FullyConnected, optimizer: AdamConfiguration = .init(),
                seed: UInt64, parameters: [String: FloatTensor]? = nil, buffers: [String: FloatTensor]? = nil,
                sourceRandomState: Data? = nil) throws {
        try model.validate()
        var key = MLXRandom.key(seed)
        var values = parameters ?? [:]
        if parameters == nil {
            for (name, shape) in model.layout {
                if shape.count == 2 {
                    let (next, draw) = MLXRandom.split(key: key)
                    key = next
                    let bound = sqrt(6 / (Float(shape[0]) + Float(shape[1])))
                    values[name] = FloatTensor(MLXRandom.uniform(-bound..<bound, shape, key: draw))
                } else {
                    values[name] = FloatTensor(shape: shape, values: Array(repeating: 0, count: shape[0]))
                }
            }
        }
        try self.init(checkpoint: DenseCheckpoint(schemaVersion: 1, model: model, optimizer: optimizer,
            training: true, step: 0, parameters: values, buffers: buffers ?? model.deviceBuffers, moments: [:],
            mlxRandomKey: key.asArray(UInt32.self), sourceRandomState: sourceRandomState))
    }

    public mutating func train(_ enabled: Bool = true) { checkpoint.training = enabled }

    private func inputs(_ input: FloatTensor) throws -> [MLXArray] {
        guard input.shape.count >= 2, input.shape.last == checkpoint.model.inputFeatures else {
            throw TrainingError("Input has incompatible feature dimension")
        }
        return try [input.checked("input")] + checkpoint.model.layout.map { field in
            try checkpoint.parameters[field.name]!.checked(field.name)
        }
    }

    public func predict(_ input: FloatTensor) throws -> FloatTensor {
        let tensors = try inputs(input)
        let y = FloatTensor(checkpoint.model.forward(tensors[0], parameters: Array(tensors.dropFirst())))
        _ = try y.checked("prediction")
        return y
    }

    public mutating func step(input: FloatTensor, target: FloatTensor) throws -> TrainingStep {
        guard checkpoint.training, checkpoint.step < Int.max else { throw TrainingError("Training step unavailable") }
        let model = checkpoint.model
        let xs = try inputs(input)
        guard target.shape == Array(input.shape.dropLast()) + [model.outputFeatures] else {
            throw TrainingError("MSE target shape must match prediction")
        }
        let y = try target.checked("target")
        let f: ([MLXArray]) -> MLXArray = { args in model.forward(args[0], parameters: Array(args.dropFirst())) }
        let loss: ([MLXArray]) -> [MLXArray] = { args in [square(f(args) - y).mean()] }
        let (losses, gradients) = valueAndGrad(loss, argumentNumbers: Array(xs.indices))(xs)
        let prediction = FloatTensor(f(xs))
        let inputGradient = FloatTensor(gradients[0])
        let resultLoss = FloatTensor(losses[0])
        _ = try prediction.checked("prediction")
        _ = try inputGradient.checked("input gradient")
        _ = try resultLoss.checked("loss")
        var next = checkpoint
        next.step += 1
        let adam = next.optimizer
        let t = Double(next.step)
        let rate = Float(adam.learningRate / (1 - pow(adam.beta1, t)))
        let secondCorrection = Float(sqrt(1 - pow(adam.beta2, t)))
        var namedGradients: [String: FloatTensor] = [:]
        for (i, field) in model.layout.enumerated() {
            let g = gradients[i+1], p = xs[i+1]
            let name = field.name
            let previous = checkpoint.moments[name]
            let m0 = try previous?.first.checked(name) ?? MLXArray.zeros(like: p)
            let v0 = try previous?.second.checked(name) ?? MLXArray.zeros(like: p)
            let m = Float(adam.beta1) * m0 + Float(1-adam.beta1) * g
            let v = Float(adam.beta2) * v0 + Float(1-adam.beta2) * square(g)
            let updated = p - rate * m / (sqrt(v) / secondCorrection + Float(adam.epsilon))
            namedGradients[name] = FloatTensor(g)
            next.parameters[name] = FloatTensor(updated)
            next.moments[name] = AdamMoments(first: FloatTensor(m), second: FloatTensor(v))
        }
        try next.validate()
        checkpoint = next
        return TrainingStep(prediction: prediction, loss: resultLoss, inputGradient: inputGradient,
                            parameterGradients: namedGradients)
    }
}
