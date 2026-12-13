import CoreML
import Foundation

@available(macOS 15, iOS 18, tvOS 18, watchOS 11, visionOS 2, *)
public struct FourCastNetForecast {
    private struct Channel: Decodable {
        let name, unit: String
        let mean, standardDeviation: Float
    }
    private let channels: [Channel]
    private let model: NVIDIA_FourCastNet_75M_AFNO
    public var variableOrder: [String] { channels.map(\.name) }
    public static let selector = PhysicsModelSelector(model: "FourCastNet-v1", task: "six-hour-forecast",
        checkpointSHA256: "995cdfdc3b64330caade5518aff09e0ce8f941b4262f3f8eb792b6fea8b6423a",
        signature: "global-26x720x1440-fullband-fp16", backend: "coreml")

    public init(catalog: PhysicsModelCatalog, cache: URL, configuration: MLModelConfiguration = .init()) throws {
        channels = try catalog.resource([Channel].self, named: "normalization", for: Self.selector)
        guard channels.count == 26, Set(channels.map(\.name)).count == 26,
              channels.allSatisfy({ !$0.name.isEmpty && !$0.unit.isEmpty && $0.mean.isFinite &&
                                    $0.standardDeviation > 0 && $0.standardDeviation.isFinite }) else {
            throw PhysicsReleaseError("Invalid FourCastNet channel metadata.")
        }
        model = try NVIDIA_FourCastNet_75M_AFNO(model: catalog.loadCoreML(Self.selector, cache: cache, configuration: configuration))
    }

    /// Input is channel-major physical data, in variableOrder, north-to-south then longitude.
    public func forecast(_ physical: [Float], variable: String) throws -> (values: [Float], unit: String) {
        let sites = 720 * 1440
        guard physical.count == sites * channels.count, let selected = variableOrder.firstIndex(of: variable) else {
            throw PhysicsReleaseError("Invalid FourCastNet grid or requested variable.")
        }
        var normalized = [Float16]()
        normalized.reserveCapacity(physical.count)
        for (i, ch) in channels.enumerated() {
            for value in physical[(i*sites)..<((i+1)*sites)] {
                let scaled = Float16((value - ch.mean) / ch.standardDeviation)
                guard scaled.isFinite else { throw PhysicsReleaseError("Nonfinite normalized input in \(ch.name).") }
                normalized.append(scaled)
            }
        }
        let grid = MLShapedArray(scalars: normalized, shape: [1,26,720,1440])
        let prediction = try model.prediction(global_atmospheric_state: grid).forecast_atmospheric_stateShapedArray
        guard prediction.shape == grid.shape else { throw PhysicsReleaseError("Unexpected forecast shape.") }
        let ch = channels[selected]
        let decoded = prediction[0][selected].scalars.map { Float($0) * ch.standardDeviation + ch.mean }
        guard decoded.allSatisfy(\.isFinite) else { throw PhysicsReleaseError("Nonfinite forecast in \(variable).") }
        return (decoded, ch.unit)
    }
}
