import Foundation

private struct BenchmarkReport: Codable {
    let model: String
    let load_ms: Double
    let first_run_ms: Double
    let warmup_runs: Int
    let timed_runs: Int
    let warm_min_ms: Double
    let warm_p50_ms: Double
    let warm_mean_ms: Double
    let warm_p95_ms: Double
    let inputs: [CoreAITensorSpec]
    let outputs: [CoreAITensorSpec]
}

private func makeDummyTensor(_ spec: CoreAITensorSpec) -> CoreAITensorData {
    let count = spec.shape.reduce(1, *)
    switch spec.scalarType {
    case .float32:
        var vals = [Float](repeating: 0, count: count)
        for i in 0..<count { vals[i] = Float((i % 97) - 48) * 0.01 }
        return .float32(vals, shape: spec.shape)
    case .float16:
        var vals = [Float16](repeating: 0, count: count)
        for i in 0..<count { vals[i] = Float16(Float((i % 97) - 48) * 0.01) }
        return .float16(vals, shape: spec.shape)
    case .int32:
        var vals = [Int32](repeating: 0, count: count)
        for i in 0..<count { vals[i] = Int32(i % 16) }
        return .int32(vals, shape: spec.shape)
    case .int64:
        var vals = [Int64](repeating: 0, count: count)
        for i in 0..<count { vals[i] = Int64(i % 16) }
        let bytes = vals.withUnsafeBufferPointer { Data(buffer: $0) }
        return CoreAITensorData(shape: spec.shape, scalarType: .int64, data: bytes)
    }
}

@main
struct CoreAIBenchmarkRunner {
    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        var catalogPath: String?
        var catalogSHA: String?
        var modelName: String?
        var modelURLPath: String?
        var warmup = 2
        var runs = 8

        var i = 0
        while i < args.count {
            switch args[i] {
            case "--catalog": catalogPath = args[i + 1]; i += 2
            case "--sha256": catalogSHA = args[i + 1]; i += 2
            case "--model": modelName = args[i + 1]; i += 2
            case "--model-url": modelURLPath = args[i + 1]; i += 2
            case "--warmup": warmup = Int(args[i + 1]) ?? 2; i += 2
            case "--runs": runs = Int(args[i + 1]) ?? 8; i += 2
            default: i += 1
            }
        }

        guard #available(macOS 27.0, *) else {
            fatalError("macOS 27.0+ required")
        }

        let session: CoreAISession
        let resolvedName: String
        if let urlPath = modelURLPath {
            let url = URL(fileURLWithPath: urlPath)
            session = try await CoreAISession(modelURL: url)
            resolvedName = modelName ?? url.deletingPathExtension().lastPathComponent
        } else if let cPath = catalogPath, let cSHA = catalogSHA, let mName = modelName {
            let catalog = try PhysicsModelCatalog(manifest: URL(fileURLWithPath: cPath), expectedSHA256: cSHA)
            guard let selector = catalog.selectors.first(where: { $0.model == mName }) else {
                fatalError("Model '\(mName)' not found in catalog")
            }
            session = try await CoreAISession(catalog: catalog, selector: selector)
            resolvedName = mName
        } else {
            fatalError("Usage: CoreAIBenchmarkRunner --catalog <path> --sha256 <sha> --model <name> [--warmup 2] [--runs 8]")
        }

        var inputs: [String: CoreAITensorData] = [:]
        for spec in session.inputSpecs {
            inputs[spec.name] = makeDummyTensor(spec)
        }

        let firstRes = try await session.run(inputs: inputs)
        let firstRunMs = firstRes.runMilliseconds

        for _ in 0..<warmup {
            _ = try await session.run(inputs: inputs)
        }

        var samples: [Double] = []
        samples.reserveCapacity(runs)
        for _ in 0..<runs {
            let r = try await session.run(inputs: inputs)
            samples.append(r.runMilliseconds)
        }
        samples.sort()
        let mean = samples.reduce(0, +) / Double(max(samples.count, 1))
        let p50 = samples[samples.count / 2]
        let p95 = samples[min(samples.count - 1, Int(Double(samples.count - 1) * 0.95))]

        let report = BenchmarkReport(
            model: resolvedName,
            load_ms: session.loadMilliseconds,
            first_run_ms: firstRunMs,
            warmup_runs: warmup,
            timed_runs: runs,
            warm_min_ms: samples.first ?? 0,
            warm_p50_ms: p50,
            warm_mean_ms: mean,
            warm_p95_ms: p95,
            inputs: session.inputSpecs,
            outputs: session.outputSpecs
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try enc.encode(report)
        print(String(data: data, encoding: .utf8)!)
    }
}
