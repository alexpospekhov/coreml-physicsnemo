import CoreML
import CryptoKit
import Darwin
import Foundation

enum CompiledPackage {
  static func load(
    _ artifact: PhysicsModelArtifact, releaseRoot: URL, cache: URL,
    configuration: MLModelConfiguration
  ) throws -> MLModel {
    try load(packagePath: artifact.package, files: artifact.files, releaseRoot: releaseRoot,
             cache: cache, configuration: configuration)
  }

  static func load(packagePath: String, files: [PhysicsAsset], releaseRoot: URL, cache: URL,
                   configuration: MLModelConfiguration) throws -> MLModel {
    let package = try resolvedAsset(packagePath, under: releaseRoot)
    let fm = FileManager.default
    guard package.pathExtension == "mlpackage",
      let walk = fm.enumerator(atPath: package.path)
    else {
      throw PhysicsReleaseError(
        "Missing model package \(packagePath). Download this domain and retry.")
    }
    var actual = Set<String>()
    for case let relative as String in walk {
      let item = package.appendingPathComponent(relative)
      let flags = try item.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
      guard flags.isSymbolicLink != true else {
        throw PhysicsReleaseError("Unexpected symlink inside model package.")
      }
      if flags.isRegularFile == true && item.lastPathComponent != ".DS_Store" {
        actual.insert(relative)
      }
    }
    guard actual.contains("Manifest.json"), actual == Set(files.map(\.path)) else {
      throw PhysicsReleaseError(
        "Incomplete or unlisted files in \(packagePath). Restore the pinned model.")
    }
    var identity = SHA256()
    identity.update(data: Data(ProcessInfo.processInfo.operatingSystemVersionString.utf8))
    for asset in files.sorted(by: { $0.path < $1.path }) {
      _ = try verifiedAsset(asset, under: package)
      identity.update(data: Data(asset.path.utf8))
      identity.update(data: Data([0]))
      identity.update(data: Data(asset.sha256.utf8))
    }
    let key = identity.finalize().map { String(format: "%02x", $0) }.joined()
    try fm.createDirectory(at: cache, withIntermediateDirectories: true)
    let lockPath = cache.appendingPathComponent(key + ".lock")
    let fd = open(lockPath.path, O_CREAT | O_RDWR, 0o600)
    guard fd >= 0 else { throw PhysicsReleaseError("Cannot open the model-cache lock.") }
    defer { close(fd) }
    guard flock(fd, LOCK_EX) == 0 else { throw PhysicsReleaseError("Cannot lock model cache.") }
    defer { flock(fd, LOCK_UN) }

    let dest = cache.appendingPathComponent(key + ".mlmodelc", isDirectory: true)
    if fm.fileExists(atPath: dest.path) {
      do { return try MLModel(contentsOf: dest, configuration: configuration) } catch {
        try fm.removeItem(at: dest)
      }
    }
    let compiled = try MLModel.compileModel(at: package)
    defer { try? fm.removeItem(at: compiled) }
    let staging = cache.appendingPathComponent(
      ".\(key)-\(UUID().uuidString).mlmodelc", isDirectory: true)
    defer { try? fm.removeItem(at: staging) }
    try fm.copyItem(at: compiled, to: staging)
    try fm.moveItem(at: staging, to: dest)
    do { return try MLModel(contentsOf: dest, configuration: configuration) } catch {
      try? fm.removeItem(at: dest)
      throw error
    }
  }
}
