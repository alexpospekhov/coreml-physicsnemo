import CryptoKit
import Foundation

public struct PhysicsReleaseError: LocalizedError {
  public let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}

public enum PhysicsDomain: String, Codable, CaseIterable, Hashable, Sendable {
  case surface, volume
  public var channelNames: [String] {
    switch self {
    case .surface: return ["pressure_Pa", "wall_shear_x_Pa", "wall_shear_y_Pa", "wall_shear_z_Pa"]
    case .volume:
      return [
        "velocity_x_m_s", "velocity_y_m_s", "velocity_z_m_s", "pressure_Pa",
        "turbulent_viscosity_m2_s",
      ]
    }
  }
}

public struct PhysicsAsset: Codable, Sendable {
  public let path: String
  public let sha256: String
}

public struct PhysicsModelArtifact: Codable, Sendable {
  public let domain: PhysicsDomain
  public let variant: String
  public let blockSize: Int
  public let package: String
  public let files: [PhysicsAsset]
  public let statistics: PhysicsAsset
}

public struct PhysicsCase: Codable, Identifiable, Sendable {
  public let id: String
  public let sourceID: String
  public let evidence: Evidence
  public let surface: PhysicsAsset?
  public let volume: PhysicsAsset?

  public enum Evidence: String, Codable, Sendable {
    case engineeringFixture, cfdCalibration, cfdHeldOut
  }
  func asset(for domain: PhysicsDomain) -> PhysicsAsset? {
    domain == .surface ? surface : volume
  }
}

public struct PhysicsRelease: Sendable {
  public let root: URL
  public let version: String
  public let manifestSHA256: String
  public let cases: [PhysicsCase]
  public let models: [PhysicsModelArtifact]

  private struct Document: Decodable {
    let schemaVersion: Int
    let version: String
    let models: [PhysicsModelArtifact]
    let cases: [PhysicsCase]
  }

  public init(manifest: URL, expectedSHA256: String? = nil) throws {
    let url = manifest.standardizedFileURL
    let bytes = try Data(contentsOf: url)
    let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    if let expectedSHA256 {
      guard digest == expectedSHA256 else {
        throw PhysicsReleaseError("Release manifest checksum mismatch.")
      }
    }
    let document = try JSONDecoder().decode(Document.self, from: bytes)
    guard document.schemaVersion == 1, !document.version.isEmpty else {
      throw PhysicsReleaseError("Unsupported release manifest.")
    }
    guard !document.cases.isEmpty, !document.models.isEmpty,
      Set(document.cases.map(\.id)).count == document.cases.count,
      document.cases.allSatisfy({
        !$0.id.isEmpty && !$0.sourceID.isEmpty && ($0.surface != nil || $0.volume != nil)
      })
    else {
      throw PhysicsReleaseError("The manifest needs uniquely identified cases and model packages.")
    }
    var groups: [PhysicsDomain: [String: Set<Int>]] = [:]
    for model in document.models {
      guard model.blockSize > 0, !model.variant.isEmpty, !model.files.isEmpty,
        Set(model.files.map(\.path)).count == model.files.count,
        groups[model.domain, default: [:]][model.variant, default: []].insert(model.blockSize)
          .inserted
      else {
        throw PhysicsReleaseError("Invalid or repeated model block size or file list.")
      }
    }
    self.root = url.deletingLastPathComponent().resolvingSymlinksInPath()
    self.version = document.version
    self.manifestSHA256 = digest
    self.models = document.models
    self.cases = document.cases
  }
}

func resolvedAsset(_ path: String, under base: URL) throws -> URL {
  guard !path.isEmpty, !path.hasPrefix("/"),
    path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy({
      !$0.isEmpty && $0 != "." && $0 != ".."
    })
  else {
    throw PhysicsReleaseError("Invalid relative artifact path: \(path)")
  }
  let root = base.standardizedFileURL.resolvingSymlinksInPath()
  var url = root
  for part in path.split(separator: "/") {
    url.appendPathComponent(String(part))
    // Resolving only the full URL can leave an intermediate symlink intact
    // when the last component has not yet been downloaded.
    if (try? FileManager.default.destinationOfSymbolicLink(atPath: url.path)) != nil {
      throw PhysicsReleaseError("Symlink in release asset path: \(path)")
    }
  }
  guard url.path.hasPrefix(root.path + "/") else {
    throw PhysicsReleaseError("Artifact escapes release directory: \(path)")
  }
  return url
}

func fileDigest(_ url: URL) throws -> String {
  let handle = try FileHandle(forReadingFrom: url)
  defer { try? handle.close() }
  var hash = SHA256()
  while let data = try handle.read(upToCount: 1024 * 1024), !data.isEmpty {
    hash.update(data: data)
  }
  return hash.finalize().map { String(format: "%02x", $0) }.joined()
}

func verifiedAsset(_ file: PhysicsAsset, under root: URL) throws -> URL {
  let url = try resolvedAsset(file.path, under: root)
  guard FileManager.default.fileExists(atPath: url.path) else {
    throw PhysicsReleaseError(
      "Missing \(file.path). Download the corresponding release assets and retry.")
  }
  guard try fileDigest(url) == file.sha256 else {
    throw PhysicsReleaseError(
      "Checksum mismatch for \(file.path). Restore the pinned artifact and retry.")
  }
  return url
}

func verifiedJSON<T: Decodable>(_ type: T.Type, file: PhysicsAsset, under root: URL) throws -> T {
  let url = try resolvedAsset(file.path, under: root)
  guard FileManager.default.fileExists(atPath: url.path) else {
    throw PhysicsReleaseError(
      "Missing \(file.path). Download this domain's release files and retry.")
  }
  let data = try Data(contentsOf: url)
  let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  guard digest == file.sha256 else {
    throw PhysicsReleaseError("Checksum mismatch for \(file.path).")
  }
  return try JSONDecoder().decode(type, from: data)
}
