import Foundation
import XCTest

@testable import AppleSiliconPhysics

final class PhysicsRuntimeTests: XCTestCase {
  func testPathsAndChangedBytes() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let url = root.appendingPathComponent("case.json")
    try Data("abc".utf8).write(to: url)
    let descriptor = PhysicsAsset(
      path: "case.json", sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    XCTAssertEqual(try verifiedAsset(descriptor, under: root).lastPathComponent, "case.json")
    try Data("changed".utf8).write(to: url)
    XCTAssertThrowsError(try verifiedAsset(descriptor, under: root))
    XCTAssertThrowsError(try resolvedAsset("../other.json", under: root))
    try FileManager.default.createSymbolicLink(
      at: root.appendingPathComponent("outside"),
      withDestinationURL: root.deletingLastPathComponent())
    XCTAssertThrowsError(try resolvedAsset("outside/file", under: root))
  }

  func testVolumeDecodingInPhysicalUnits() throws {
    let samples = DrivAerSamples(
      caseID: "v", sourceID: "test", domain: .volume, pointIDs: [9],
      blockSizes: [1], pointsMetres: [0, 0, 0], normals: [1, 0, 0],
      stlCentreMetres: [0, 0, 0], airDensity: 2, inletSpeed: 10,
      volumeLengthMetres: 3, signedDistanceScaled: [0.1],
      trianglesMetres: nil, referencePhysical: nil, referenceStandardized: nil)
    let values: [String: [Float]] = [
      "velocity": [1, 2, 3], "pressure_volume": [4], "turbulent_viscosity": [5],
    ]
    let weights: [String: [Float]] = [
      "velocity": [2, 2, 2], "pressure_volume": [2], "turbulent_viscosity": [2],
    ]
    let decode = try FieldStatistics(mean: values, standardDeviation: weights).decoder(for: samples)
    XCTAssertEqual(decode.offset, [10, 20, 30, 800, 150])
    XCTAssertEqual(decode.factor, [20, 20, 20, 400, 60])
    XCTAssertThrowsError(
      try FieldStatistics(mean: ["pressure": [0]], standardDeviation: [:]).decoder(for: samples))
  }

  func testValidationAndPerFieldError() throws {
    let record = PhysicsCase(
      id: "s", sourceID: "geometry", evidence: .cfdHeldOut, surface: nil, volume: nil)
    func samples(blocks: [Int], cfd: [Float]?) -> DrivAerSamples {
      DrivAerSamples(
        caseID: "s", sourceID: "geometry", domain: .surface, pointIDs: [0, 1],
        blockSizes: blocks, pointsMetres: [0, 0, 0, 1, 0, 0], normals: [1, 0, 0, 1, 0, 0],
        stlCentreMetres: [0, 0, 0], airDensity: 1, inletSpeed: 2,
        volumeLengthMetres: nil, signedDistanceScaled: nil, trianglesMetres: nil,
        referencePhysical: cfd, referenceStandardized: nil)
    }
    let cfd = Array(repeating: Float(0), count: 8)
    XCTAssertNoThrow(try samples(blocks: [2], cfd: cfd).validate(for: record, domain: .surface))
    XCTAssertThrowsError(try samples(blocks: [1], cfd: cfd).validate(for: record, domain: .surface))
    XCTAssertThrowsError(try samples(blocks: [2], cfd: nil).validate(for: record, domain: .surface))
    let result = try XCTUnwrap(
      errors([1, 0, 0, 0, -3, 0, 0, 0], reference: cfd, names: PhysicsDomain.surface.channelNames))
    XCTAssertEqual(result[0].mae, 2)
    XCTAssertEqual(result[0].p95Absolute, 3)
    XCTAssertEqual(result[0].signedBias, -1)
  }
}
