import Foundation
import CoreML

let config = MLModelConfiguration()
config.computeUnits = .cpuAndGPU
let model = try NVIDIA_CorrDiff_174M_Diffusion(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]),
                                                configuration: config)
let folder = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
let latent = (0..<(45 * 256 * 256)).map { Float($0 % 257 - 128) / 256 }
let context = (0..<(59 * 256 * 256)).map { Float($0 % 127 - 63) / 128 }
let result = try model.sampleResidual(initial: latent,
    conditioning: MLShapedArray(scalars: context, shape: [1, 59, 256, 256]),
    timeline: .explicit([1, 0.5, 0.25, 0]), timeEval: [0, 1, 2], solver: .euler)
guard case let .snapshots(states) = result, states.count == 3 else { fatalError("Expected three states") }
for (i, state) in states.enumerated() {
    precondition(state.allSatisfy(\.isFinite))
    try state.withUnsafeBytes { try Data($0).write(to: folder.appendingPathComponent("step-\(i).f32"), options: .atomic) }
}
