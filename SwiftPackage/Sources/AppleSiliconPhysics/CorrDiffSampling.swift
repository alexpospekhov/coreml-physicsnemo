import CoreML

@available(macOS 15.0, iOS 18.0, tvOS 18.0, watchOS 11.0, visionOS 2.0, *)
extension NVIDIA_CorrDiff_174M_Diffusion {
    /// Integrate the checkpoint's preconditioned residual prediction in EDM noise coordinates.
    public func sampleResidual(initial: [Float], conditioning: MLShapedArray<Float>,
                               timeline: DiffusionSampler.Timeline, timeEval: [Int]? = nil,
                               solver: DiffusionSolver = .heun, options: DiffusionSolver.Options = .init(),
                               noise: ((Int, Int) throws -> [Float])? = nil) throws -> DiffusionSampler.Output {
        let shape = [1, 45, 256, 256]
        guard initial.count == 45 * 256 * 256, conditioning.shape == [1, 59, 256, 256] else {
            throw DiffusionSampler.Failure.invalidShape
        }
        let condition = MLMultiArray(conditioning)
        return try DiffusionSampler.sample(initial: initial, batch: 1, timeline: timeline,
                                            timeEval: timeEval, solver: solver, options: options, noise: noise) { state, times in
            guard times[0] > 0 else { throw DiffusionSolver.Failure.invalidOptions }
            let input = NVIDIA_CorrDiff_174M_DiffusionInput(
                noisy_latent_fields: MLMultiArray(MLShapedArray(scalars: state, shape: shape)),
                sigma_noise_level: MLMultiArray(MLShapedArray(scalars: times, shape: [1])),
                atmospheric_condition_inputs: condition)
            let output = try self.prediction(input: input).denoised_physical_fieldsShapedArray.scalars
            return state.indices.map { (state[$0] - Float(output[$0])) / times[0] }
        }
    }
}
