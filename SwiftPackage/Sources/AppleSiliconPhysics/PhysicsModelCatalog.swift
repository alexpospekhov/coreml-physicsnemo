import CoreML
import Foundation
import CryptoKit

/// Exact selection coordinates for a released artifact.
public struct PhysicsModelSelector: Codable, Hashable, Sendable {
    public let model, task, checkpointSHA256, signature, backend: String
    public init(model: String, task: String, checkpointSHA256: String, signature: String, backend: String) {
        self.model = model
        self.task = task
        self.checkpointSHA256 = checkpointSHA256
        self.signature = signature
        self.backend = backend
    }
}

public struct PhysicsModelCatalog {
    private struct Entry: Decodable {
        let selector: PhysicsModelSelector
        let package: String
        let files: [PhysicsAsset]
        let resources: [String: PhysicsAsset]
    }
    private struct Manifest: Decodable {
        let schemaVersion: Int
        let artifacts: [Entry]
    }
    private let root: URL
    private let entries: [PhysicsModelSelector: Entry]
    public var selectors: Set<PhysicsModelSelector> { Set(entries.keys) }

    public init(manifest: URL, expectedSHA256: String) throws {
        let bytes = try Data(contentsOf: manifest)
        let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        guard digest == expectedSHA256 else { throw PhysicsReleaseError("Model catalog checksum mismatch.") }
        let document = try JSONDecoder().decode(Manifest.self, from: bytes)
        guard document.schemaVersion == 1, !document.artifacts.isEmpty else {
            throw PhysicsReleaseError("Unsupported or empty model catalog.")
        }
        var index = [PhysicsModelSelector: Entry]()
        for entry in document.artifacts {
            let s = entry.selector
            guard [s.model, s.task, s.signature, s.backend].allSatisfy({ !$0.isEmpty }),
                  s.checkpointSHA256.utf8.count == 64, s.checkpointSHA256.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
                  !entry.files.isEmpty, Set(entry.files.map(\.path)).count == entry.files.count,
                  index.updateValue(entry, forKey: s) == nil
            else { throw PhysicsReleaseError("Invalid or repeated model catalog entry.") }
        }
        entries = index
        root = manifest.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath()
    }

    public func loadCoreML(_ selector: PhysicsModelSelector, cache: URL, configuration: MLModelConfiguration) throws -> MLModel {
        guard selector.backend == "coreml", let entry = entries[selector] else {
            throw PhysicsReleaseError("No Core ML package matches the requested selector.")
        }
        return try CompiledPackage.load(packagePath: entry.package, files: entry.files, releaseRoot: root,
                                        cache: cache, configuration: configuration)
    }

    /// Resolves and cryptographically verifies every file inside a Core AI `.aimodel` bundle
    /// before returning its directory URL for `CoreAISession`.
    public func verifiedCoreAIURL(_ selector: PhysicsModelSelector) throws -> URL {
        guard selector.backend == "coreai", let entry = entries[selector] else {
            throw PhysicsReleaseError("No Core AI asset matches the requested selector.")
        }
        for file in entry.files {
            _ = try verifiedAsset(file, under: root)
        }
        let packageURL = root.appendingPathComponent(entry.package, isDirectory: true)
            .standardizedFileURL.resolvingSymlinksInPath()
        guard packageURL.path.hasPrefix(root.path + "/") else {
            throw PhysicsReleaseError("Core AI asset path escapes release root: \(entry.package)")
        }
        return packageURL
    }

    public func resource<T: Decodable>(_ type: T.Type, named name: String, for selector: PhysicsModelSelector) throws -> T {
        guard let asset = entries[selector]?.resources[name] else { throw PhysicsReleaseError("Missing model resource: \(name)") }
        return try verifiedJSON(type, file: asset, under: root)
    }
}
