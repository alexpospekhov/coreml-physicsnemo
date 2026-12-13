import AppleSiliconPhysics
import CoreML
import Foundation

private let usage = """
  Usage: physicsnemo-run --manifest PATH --case ID --domain surface|volume
         [--variant fp16|lut8] [--compute all|cpu] [--cache DIR] [--vtk PATH]
         [--warm-runs N] [--manifest-sha256 HEX]
  Runs the local case; JSON is written to stdout. Timings are seconds.
  """

private struct CLIError: LocalizedError {
  let message: String
  var errorDescription: String? { message }
}

private struct Summary: Encodable {
  let release, manifestSHA256, caseID, sourceID, evidence, domain, variant, compute: String
  let points: Int
  let channels: [String]
  let blocks: [Int]
  let cfdErrors, upstreamErrors, upstreamCFDErrors, physicalParityErrors: [FieldError]?
  let firstModelLoadSeconds, firstPredictionSeconds, firstCaseSeconds: Double
  let additionalWarmRuns: Int
  let warmCaseP50Seconds, warmCaseP95Seconds: Double?
}

private func run() throws {
  let args = Array(CommandLine.arguments.dropFirst())
  if args == ["--help"] || args == ["-h"] {
    print(usage)
    return
  }
  let known = [
    "--manifest", "--manifest-sha256", "--case", "--domain", "--variant", "--compute", "--cache",
    "--vtk", "--warm-runs",
  ]
  guard args.count.isMultiple(of: 2) else { throw CLIError(message: usage) }
  var options: [String: String] = [:]
  for i in stride(from: 0, to: args.count, by: 2) {
    guard known.contains(args[i]), options[args[i]] == nil else {
      throw CLIError(message: "Unknown or repeated option \(args[i]).\n\(usage)")
    }
    options[args[i]] = args[i + 1]
  }
  guard let path = options["--manifest"], let id = options["--case"],
    let domain = PhysicsDomain(rawValue: options["--domain"] ?? ""),
    let count = Int(options["--warm-runs"] ?? "0"), count >= 0
  else { throw CLIError(message: usage) }
  let compute = options["--compute"] ?? "all"
  let variant = options["--variant"] ?? "fp16"
  guard ["all", "cpu"].contains(compute) else {
    throw CLIError(message: "Unknown compute policy \(compute).")
  }
  let release = try PhysicsRelease(
    manifest: URL(fileURLWithPath: path), expectedSHA256: options["--manifest-sha256"])
  let session = try PhysicsSession(
    release: release, cache: options["--cache"].map { URL(fileURLWithPath: $0) },
    computeUnits: compute == "cpu" ? .cpuOnly : .all)
  let first = try session.run(caseID: id, domain: domain, variant: variant)
  var times: [Double] = []
  for _ in 0..<count {
    times.append(try session.run(caseID: id, domain: domain, variant: variant).totalSeconds)
  }
  times.sort()
  func percentile(_ q: Double) -> Double? {
    times.isEmpty ? nil : times[Int(ceil(q * Double(times.count))) - 1]
  }
  if let dest = options["--vtk"] { try first.writeVTK(to: URL(fileURLWithPath: dest)) }
  let summary = Summary(
    release: release.version, manifestSHA256: release.manifestSHA256, caseID: id,
    sourceID: first.record.sourceID,
    evidence: first.record.evidence.rawValue, domain: domain.rawValue, variant: variant,
    compute: compute, points: first.samples.pointIDs.count, channels: domain.channelNames,
    blocks: first.blockSizes, cfdErrors: first.cfdErrors, upstreamErrors: first.parityErrors,
    upstreamCFDErrors: first.upstreamCFDErrors, physicalParityErrors: first.physicalParityErrors,
    firstModelLoadSeconds: first.modelLoadSeconds, firstPredictionSeconds: first.predictionSeconds,
    firstCaseSeconds: first.totalSeconds, additionalWarmRuns: times.count,
    warmCaseP50Seconds: percentile(0.5), warmCaseP95Seconds: percentile(0.95))
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
  FileHandle.standardOutput.write(try encoder.encode(summary))
  FileHandle.standardOutput.write(Data("\n".utf8))
}

do { try run() } catch {
  FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
  exit(1)
}
