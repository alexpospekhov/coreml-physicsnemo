import Foundation

/// Full-domain or patchwise t-EDM denoising loss, in batch/channel/spatial order.
public struct StudentTResidualLoss {
    public enum Failure: Error { case invalidShape, invalidDraws, invalidParameters }
    public struct Draws {
        public let logSigmaNormal, fieldNormal, chiSquare: [Float]
        public init(logSigmaNormal: [Float], fieldNormal: [Float], chiSquare: [Float]) {
            self.logSigmaNormal = logSigmaNormal
            self.fieldNormal = fieldNormal
            self.chiSquare = chiSquare
        }
    }
    public let degreesOfFreedom: Int
    public let logMean, logStandardDeviation, sigmaData: Float
    public let includeRegressionMean: Bool

    public init(degreesOfFreedom: Int = 10, logMean: Float = 0, logStandardDeviation: Float = 1.2,
                sigmaData: Float = 0.5, includeRegressionMean: Bool = false) throws {
        guard degreesOfFreedom > 2, sigmaData > 0 else { throw Failure.invalidParameters }
        self.degreesOfFreedom = degreesOfFreedom
        self.logMean = logMean
        self.logStandardDeviation = logStandardDeviation
        self.sigmaData = sigmaData
        self.includeRegressionMean = includeRegressionMean
    }

    public func noise(batch: Int, count: Int, draws: Draws? = nil) throws -> (field: [Float], sigma: [Float], weight: [Float]) {
        guard batch > 0, count >= 0, count.isMultiple(of: batch) else { throw Failure.invalidShape }
        let input = draws ?? Draws(logSigmaNormal: DiffusionSampler.standardNormal(count: batch),
            fieldNormal: DiffusionSampler.standardNormal(count: count), chiSquare: (0..<batch).map { _ in
                DiffusionSampler.standardNormal(count: degreesOfFreedom).reduce(0) { $0 + $1 * $1 }
            })
        guard input.logSigmaNormal.count == batch, input.chiSquare.count == batch, input.fieldNormal.count == count,
              input.chiSquare.allSatisfy({ $0 > 0 && $0.isFinite }) else { throw Failure.invalidDraws }
        let nu = Float(degreesOfFreedom)
        let sigma = input.logSigmaNormal.map { exp($0 * logStandardDeviation + logMean) }
        let weight = sigma.map { level -> Float in
            let s = level * sqrt(nu / (nu - 2))
            let denominator = s * sigmaData
            return (s*s + sigmaData*sigmaData) / (denominator*denominator)
        }
        let width = count / batch
        let rootKappa = input.chiSquare.map { sqrt($0 / nu) }
        let field = input.fieldNormal.indices.map { i in input.fieldNormal[i] / rootKappa[i / width] * sigma[i / width] }
        return (field, sigma, weight)
    }

    public func evaluate(clean: [Float], lowResolution: [Float], batch: Int, sites: Int, patching: RandomPatching2D? = nil, draws: Draws? = nil,
                         regression: ([Float], [Float]) throws -> [Float],
                         denoise: ([Float], [Float], [Float]) throws -> [Float]) throws -> [Float] {
        try validate(clean: clean, lowResolution: lowResolution, batch: batch, sites: sites)
        let mean = try regression(Array(repeating: 0, count: clean.count), lowResolution)
        let input = try prepare(clean: clean, coarse: lowResolution, mean: mean, batch: batch, sites: sites,
                                patching: patching, draws: draws)
        let output = try denoise(input.noisy, input.condition, input.sigma)
        return try input.loss(output)
    }

    private func validate(clean: [Float], lowResolution: [Float], batch: Int, sites: Int) throws {
        guard batch > 0, sites > 0, clean.count.isMultiple(of: batch), lowResolution.count.isMultiple(of: batch),
              (clean.count / batch).isMultiple(of: sites), (lowResolution.count / batch).isMultiple(of: sites)
        else { throw Failure.invalidShape }
    }

    private struct Inputs {
        let residual, noisy, condition, sigma, weight: [Float]
        let memberWidth: Int
        func loss(_ predicted: [Float]) throws -> [Float] {
            guard predicted.count == residual.count else { throw Failure.invalidShape }
            return residual.indices.map { i in
                let error = predicted[i] - residual[i]
                return weight[i / memberWidth] * (error * error)
            }
        }
    }

    private func prepare(clean: [Float], coarse lowResolution: [Float], mean: [Float], batch: Int,
                         sites: Int, patching: RandomPatching2D?, draws: Draws?) throws -> Inputs {
        guard mean.count == clean.count else { throw Failure.invalidShape }
        let width = clean.count / batch, coarseWidth = lowResolution.count / batch
        var condition: [Float]
        if includeRegressionMean {
            condition = (0..<batch).flatMap { b in
                Array(mean[b*width..<(b+1)*width]) + lowResolution[b*coarseWidth..<(b+1)*coarseWidth]
            }
        } else { condition = lowResolution }
        var residual = zip(clean, mean).map(-)
        var members = batch
        if let patching {
            let (count, overflow) = batch.multipliedReportingOverflow(by: patching.origins.count)
            guard !overflow, count > 0, patching.height * patching.width == sites else { throw Failure.invalidShape }
            residual = try patching.apply(residual, batch: batch)
            condition = try patching.apply(condition, batch: batch,
                additional: .init(lowResolution, height: patching.height, width: patching.width))
            members = count
        }
        let memberWidth = residual.count / members
        let parameters = try noise(batch: members, count: residual.count, draws: draws)
        return Inputs(residual: residual, noisy: zip(residual, parameters.field).map(+), condition: condition,
                      sigma: parameters.sigma, weight: parameters.weight, memberWidth: memberWidth)
    }

    /// Propagate the supplied per-site loss cotangent through both model callbacks.
    /// Each callback can record gradients for its own trainable parameters in its pullback.
    public func gradients(clean: [Float], lowResolution: [Float], batch: Int, sites: Int,
                          patching: RandomPatching2D? = nil, draws: Draws? = nil, cotangent: [Float],
                          regression: ([Float]) throws -> (mean: [Float], back: ([Float]) throws -> [Float]),
                          denoise: ([Float], [Float], [Float]) throws ->
                              (value: [Float], back: ([Float]) throws -> (noisy: [Float], condition: [Float])))
        throws -> (loss: [Float], clean: [Float], lowResolution: [Float]) {
        try validate(clean: clean, lowResolution: lowResolution, batch: batch, sites: sites)
        let reg = try regression(lowResolution)
        let input = try prepare(clean: clean, coarse: lowResolution, mean: reg.mean, batch: batch, sites: sites,
                                patching: patching, draws: draws)
        let pred = try denoise(input.noisy, input.condition, input.sigma)
        let loss = try input.loss(pred.value)
        guard cotangent.count == loss.count else { throw Failure.invalidShape }
        let gradient = loss.indices.map { i in
            (cotangent[i] * input.weight[i / input.memberWidth]) * (2 * (pred.value[i] - input.residual[i]))
        }
        let model = try pred.back(gradient)
        guard model.noisy.count == gradient.count, model.condition.count == input.condition.count else {
            throw Failure.invalidShape
        }
        var residualGrad = zip(model.noisy, gradient).map(-)
        var local = model.condition
        var coarse = Array(repeating: Float.zero, count: lowResolution.count)
        let width = clean.count/batch, coarseWidth = lowResolution.count/batch
        if let patching {
            residualGrad = try patching.applyBackward(residualGrad, batch: batch, channels: width/sites).field
            let back = try patching.applyBackward(local, batch: batch,
                channels: (coarseWidth + (includeRegressionMean ? width : 0))/sites,
                additional: .init(lowResolution, height: patching.height, width: patching.width))
            local = back.field
            coarse = back.additional
        }
        var meanGrad = residualGrad.map { -$0 }
        let meanWidth = includeRegressionMean ? width : 0
        for b in 0..<batch {
            let offset = b * (meanWidth + coarseWidth)
            for j in 0..<meanWidth { meanGrad[b*width+j] += local[offset+j] }
            for j in 0..<coarseWidth { coarse[b*coarseWidth+j] += local[offset+meanWidth+j] }
        }
        let fromRegression = try reg.back(meanGrad)
        guard fromRegression.count == coarse.count else { throw Failure.invalidShape }
        return (loss, residualGrad, zip(coarse, fromRegression).map(+))
    }
}
