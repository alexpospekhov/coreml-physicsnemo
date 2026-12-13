import Foundation

/// One ordered set of sample locations. Distances for the volume embedding are computed
/// on the scaled reference mesh. Positions displayed and exported are always in metres.
public struct DrivAerSamples: Codable, Sendable {
  public let caseID: String
  public let sourceID: String
  public let domain: PhysicsDomain
  public let pointIDs: [Int]
  /// Each consecutive block is one attention context in the upstream reference.
  public let blockSizes: [Int]
  public let pointsMetres: [Float]
  public let normals: [Float]
  public let stlCentreMetres: [Float]
  public let airDensity: Float
  public let inletSpeed: Float
  public let volumeLengthMetres: Float?
  public let signedDistanceScaled: [Float]?
  /// Optional vertices (3 xyz triples per sampled surface cell) for rendering/export.
  public let trianglesMetres: [Float]?
  /// Row-major values in physical units in PhysicsDomain.channelNames order.
  public let referencePhysical: [Float]?
  /// Pinned upstream PyTorch outputs in standardized space on identical ordered blocks.
  public let referenceStandardized: [Float]?

  func validate(for record: PhysicsCase, domain selected: PhysicsDomain) throws {
    let n = pointIDs.count
    guard record.id == caseID, record.sourceID == sourceID, domain == selected,
      n > 0, Set(pointIDs).count == n, pointIDs.allSatisfy({ $0 >= 0 }),
      n <= Int.max / 9, pointsMetres.count == 3 * n, normals.count == 3 * n,
      stlCentreMetres.count == 3,
      [pointsMetres, normals, stlCentreMetres].allSatisfy({ $0.allSatisfy(\.isFinite) }),
      airDensity.isFinite, inletSpeed.isFinite, airDensity > 0, inletSpeed > 0
    else {
      throw PhysicsReleaseError(
        "Invalid geometry, flow conditions or case provenance for \(record.id).")
    }
    var remaining = n
    for size in blockSizes {
      guard size > 0, size <= remaining else {
        throw PhysicsReleaseError("Invalid recorded attention block.")
      }
      remaining -= size
    }
    guard remaining == 0 else {
      throw PhysicsReleaseError("Attention blocks do not cover every sample.")
    }
    if domain == .volume {
      guard let length = volumeLengthMetres, length.isFinite, length > 0,
        let sdf = signedDistanceScaled, sdf.count == n, sdf.allSatisfy(\.isFinite)
      else {
        throw PhysicsReleaseError(
          "Volume needs normalized-mesh signed distance and a physical length scale.")
      }
    }
    if let tris = trianglesMetres {
      guard domain == .surface, tris.count == 9 * n, tris.allSatisfy(\.isFinite) else {
        throw PhysicsReleaseError(
          "Surface triangles must contain three finite vertices per sample.")
      }
    }
    guard (record.evidence == .engineeringFixture) == (referencePhysical == nil) else {
      throw PhysicsReleaseError(
        "A CFD case must carry its CFD fields; an engineering fixture cannot supply CFD evidence.")
    }
    for field in [referencePhysical, referenceStandardized].compactMap({ $0 }) {
      guard field.count == n * domain.channelNames.count && field.allSatisfy(\.isFinite) else {
        throw PhysicsReleaseError("Reference field dimensions or values do not match the case.")
      }
    }
  }
}

struct FieldStatistics: Decodable {
  enum CodingKeys: String, CodingKey {
    case mean
    case standardDeviation = "std_dev"
  }
  let mean: [String: [Float]]
  let standardDeviation: [String: [Float]]

  func decoder(for samples: DrivAerSamples) throws -> (offset: [Float], factor: [Float]) {
    let pressureScale = samples.airDensity * samples.inletSpeed * samples.inletSpeed
    var layout: [(String, Int, Float)]
    switch samples.domain {
    case .surface: layout = [("pressure", 1, pressureScale), ("shear_stress", 3, pressureScale)]
    case .volume:
      guard let length = samples.volumeLengthMetres else {
        throw PhysicsReleaseError("Missing volume length scale.")
      }
      layout = [
        ("velocity", 3, samples.inletSpeed), ("pressure_volume", 1, pressureScale),
        ("turbulent_viscosity", 1, samples.inletSpeed * length),
      ]
    }
    var offset: [Float] = []
    var factor: [Float] = []
    for (name, count, scale) in layout {
      guard let mu = mean[name], let sd = standardDeviation[name], mu.count == count,
        sd.count == count,
        mu.allSatisfy(\.isFinite), sd.allSatisfy({ $0.isFinite && $0 > 0 }), scale.isFinite
      else {
        throw PhysicsReleaseError("Missing or incompatible normalization statistics for \(name).")
      }
      offset += mu.map { $0 * scale }
      factor += sd.map { $0 * scale }
    }
    return (offset, factor)
  }
}

public struct FieldError: Codable, Sendable {
  public let field: String
  public let mae: Double
  public let p95Absolute: Double
  public let signedBias: Double
}

func errors(_ output: [Float], reference: [Float]?, names: [String]) -> [FieldError]? {
  guard let reference else { return nil }
  return names.enumerated().map { c, name in
    let deltas = stride(from: c, to: output.count, by: names.count).map {
      Double(output[$0]) - Double(reference[$0])
    }
    let absolute = deltas.map(abs).sorted()
    let n = Double(absolute.count)
    return FieldError(
      field: name, mae: absolute.reduce(0, +) / n,
      p95Absolute: absolute[Int(ceil(0.95 * n)) - 1], signedBias: deltas.reduce(0, +) / n)
  }
}

public struct PhysicsPrediction: Sendable {
  public let release: String
  public let record: PhysicsCase
  public let variant: String
  public let samples: DrivAerSamples
  public let standardized: [Float]
  public let physical: [Float]
  public let upstreamPhysical: [Float]?
  public let blockSizes: [Int]
  public let modelLoadSeconds: Double
  public let predictionSeconds: Double
  public let totalSeconds: Double
  public var cfdErrors: [FieldError]? {
    errors(physical, reference: samples.referencePhysical, names: samples.domain.channelNames)
  }
  public var parityErrors: [FieldError]? {
    errors(
      standardized, reference: samples.referenceStandardized,
      names: samples.domain.channelNames.map { "standardized_" + $0 })
  }
  public var upstreamCFDErrors: [FieldError]? {
    guard let upstreamPhysical else { return nil }
    return errors(
      upstreamPhysical, reference: samples.referencePhysical, names: samples.domain.channelNames)
  }
  public var physicalParityErrors: [FieldError]? {
    errors(physical, reference: upstreamPhysical, names: samples.domain.channelNames)
  }
}
