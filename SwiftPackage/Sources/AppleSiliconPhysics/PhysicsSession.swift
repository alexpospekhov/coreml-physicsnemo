import Accelerate
import CoreML
import Foundation

/// A serial inference session. Reuse it for runs against the same immutable manifest.
public final class PhysicsSession {
  public let release: PhysicsRelease
  private let cache: URL
  private let configuration = MLModelConfiguration()
  private var loaded: [String: MLModel] = [:]

  public init(release: PhysicsRelease, cache: URL? = nil, computeUnits: MLComputeUnits = .all)
    throws
  {
    self.release = release
    let caches =
      try cache
      ?? FileManager.default.url(
        for: .cachesDirectory, in: .userDomainMask,
        appropriateFor: nil, create: true)
    self.cache = caches.appendingPathComponent("AppleSiliconPhysics/compiled-v1", isDirectory: true)
    configuration.computeUnits = computeUnits
  }

  public func run(caseID: String, domain: PhysicsDomain, variant: String = "fp16") throws
    -> PhysicsPrediction
  {
    let start = ProcessInfo.processInfo.systemUptime
    guard let record = release.cases.first(where: { $0.id == caseID }),
      let asset = record.asset(for: domain)
    else {
      throw PhysicsReleaseError("Case \(caseID) is unavailable for \(domain.rawValue).")
    }
    let samples = try verifiedJSON(DrivAerSamples.self, file: asset, under: release.root)
    try samples.validate(for: record, domain: domain)
    let artifacts = release.models.filter { $0.domain == domain && $0.variant == variant }
    let sizes = Dictionary(uniqueKeysWithValues: artifacts.map { ($0.blockSize, $0) })
    guard let first = sizes[samples.blockSizes[0]],
      samples.blockSizes.allSatisfy({ sizes[$0]?.statistics.sha256 == first.statistics.sha256 })
    else {
      throw PhysicsReleaseError(
        "No \(domain.rawValue)/\(variant) model with matching statistics for all recorded block sizes \(Set(samples.blockSizes).sorted())."
      )
    }
    let stats = try verifiedJSON(FieldStatistics.self, file: first.statistics, under: release.root)
    let decode = try stats.decoder(for: samples)
    let width = domain.channelNames.count
    var standardized: [Float] = []
    var physical: [Float] = []
    standardized.reserveCapacity(samples.pointIDs.count * width)
    physical.reserveCapacity(samples.pointIDs.count * width)
    var point = 0
    var predictionTime = 0.0
    var loadTime = 0.0
    let outputName = domain == .surface ? "surface_fields" : "volume_fields"
    for size in samples.blockSizes {
      try Task.checkCancellation()
      guard let artifact = sizes[size] else {
        throw PhysicsReleaseError("Missing exact-size model for \(size) points.")
      }
      let t0 = ProcessInfo.processInfo.systemUptime
      let key = "\(domain.rawValue)/\(variant)/\(size)"
      let model: MLModel
      if let pinned = loaded[key] {
        model = pinned
      } else {
        model = try CompiledPackage.load(
          artifact, releaseRoot: release.root, cache: cache, configuration: configuration)
        try Self.checkOutput(model, name: outputName, count: size, width: width)
        loaded[key] = model
      }
      loadTime += ProcessInfo.processInfo.systemUptime - t0
      let input = try Self.features(model: model, samples: samples, start: point, count: size)
      let t1 = ProcessInfo.processInfo.systemUptime
      let output = try model.prediction(from: input)
      predictionTime += ProcessInfo.processInfo.systemUptime - t1
      guard let array = output.featureValue(for: outputName)?.multiArrayValue,
        array.shape.map(\.intValue) == [1, size, width]
      else {
        throw PhysicsReleaseError("Invalid output shape for \(outputName).")
      }
      for i in 0..<array.count {
        let value = array[i].floatValue
        let c = i % width
        let decoded = value * decode.factor[c] + decode.offset[c]
        guard value.isFinite, decoded.isFinite else {
          throw PhysicsReleaseError("Non-finite predicted field at sample \(point+i/width).")
        }
        standardized.append(value)
        physical.append(decoded)
      }
      point += size
    }
    let upstreamPhysical = samples.referenceStandardized?.enumerated().map { i, value in
      value * decode.factor[i % width] + decode.offset[i % width]
    }
    if let upstreamPhysical, !upstreamPhysical.allSatisfy(\.isFinite) {
      throw PhysicsReleaseError("Non-finite upstream field after physical decoding.")
    }
    return PhysicsPrediction(
      release: release.version, record: record, variant: variant, samples: samples,
      standardized: standardized, physical: physical, upstreamPhysical: upstreamPhysical,
      blockSizes: samples.blockSizes,
      modelLoadSeconds: loadTime, predictionSeconds: predictionTime,
      totalSeconds: ProcessInfo.processInfo.systemUptime - start)
  }

  private static func checkOutput(_ model: MLModel, name: String, count: Int, width: Int) throws {
    guard let out = model.modelDescription.outputDescriptionsByName[name]?.multiArrayConstraint,
      out.shape.map(\.intValue) == [1, count, width], [.float16, .float32].contains(out.dataType)
    else {
      throw PhysicsReleaseError("The package does not implement \(name) [1, \(count), \(width)].")
    }
  }

  static func features(model: MLModel, samples s: DrivAerSamples, start: Int, count: Int) throws
    -> MLFeatureProvider
  {
    let surface = s.domain == .surface
    let embeddingWidth = surface ? 3 : 7
    let fxWidth = surface ? 5 : 2
    let descriptions = model.modelDescription.inputDescriptionsByName
    func tensor(_ name: String, _ channels: Int) throws -> MLMultiArray {
      guard let c = descriptions[name]?.multiArrayConstraint,
        c.shape.map(\.intValue) == [1, count, channels], [.float16, .float32].contains(c.dataType)
      else {
        throw PhysicsReleaseError(
          "Expected \(name) [1, \(count), \(channels)] in the Core ML package.")
      }
      return try MLMultiArray(shape: c.shape, dataType: c.dataType)
    }
    let fx = try tensor("fx", fxWidth)
    let embedding = try tensor("embedding", embeddingWidth)
    let scale = SIMD3<Float>(12, 4.5, 3.25)
    let centre = SIMD3(s.stlCentreMetres[0], s.stlCentreMetres[1], s.stlCentreMetres[2])
    var inputs = Array(repeating: Float.zero, count: count * fxWidth)
    var positions = Array(repeating: Float.zero, count: count * embeddingWidth)
    for i in 0..<count {
      let p = start+i
      let base = 3*p
      let xyz = SIMD3(s.pointsMetres[base],s.pointsMetres[base+1],s.pointsMetres[base+2])
      let normalized = (xyz-centre)/scale
      for c in 0..<3 {
        positions[i*embeddingWidth+c] = normalized[c]
        if surface { inputs[i*fxWidth+c] = s.normals[base+c] }
        else { positions[i*embeddingWidth+4+c] = s.normals[base+c] }
      }
      if let sdf = s.signedDistanceScaled, !surface { positions[i*embeddingWidth+3] = sdf[p] }
      inputs[i*fxWidth+fxWidth-2] = s.airDensity
      inputs[i*fxWidth+fxWidth-1] = s.inletSpeed
    }
    try fill(fx, from: inputs, rows: count, columns: fxWidth)
    try fill(embedding, from: positions, rows: count, columns: embeddingWidth)
    return try MLDictionaryFeatureProvider(dictionary: [
      "fx": MLFeatureValue(multiArray: fx),
      "embedding": MLFeatureValue(multiArray: embedding),
    ])
  }

  private static func fill(_ array: MLMultiArray, from values: [Float], rows: Int, columns: Int) throws {
    try array.withUnsafeMutableBytes { storage, strides in
      guard rows > 0 else { return }
      if strides[2] == 1 {
        try values.withUnsafeBufferPointer { source in
          let fp32 = array.dataType == .float32
          var src = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: source.baseAddress!),
                                  height: vImagePixelCount(rows), width: vImagePixelCount(columns),
                                  rowBytes: columns * MemoryLayout<Float>.stride)
          var dst = vImage_Buffer(data: storage.baseAddress!, height: src.height, width: src.width,
                                  rowBytes: strides[1] * (fp32 ? 4 : 2))
          let status = fp32 ? vImageCopyBuffer(&src, &dst, 4, vImage_Flags(kvImageNoFlags))
                            : vImageConvert_PlanarFtoPlanar16F(&src, &dst, vImage_Flags(kvImageNoFlags))
          guard status == kvImageNoError else { throw PhysicsReleaseError("Feature packing failed: \(status)") }
        }
      } else {
        for r in 0..<rows {
          for c in 0..<columns {
            let dst = r*strides[1]+c*strides[2], v = values[r*columns+c]
            if array.dataType == .float32 { storage.bindMemory(to: Float.self)[dst] = v }
            else { storage.bindMemory(to: Float16.self)[dst] = Float16(v) }
          }
        }
      }
    }
  }
}
