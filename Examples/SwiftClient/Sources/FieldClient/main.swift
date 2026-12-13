import AppleSiliconPhysics
import Foundation

let args = CommandLine.arguments
guard args.count == 5, let domain = PhysicsDomain(rawValue: args[3]) else {
    FileHandle.standardError.write(Data("Usage: FieldClient MANIFEST CASE surface|volume OUTPUT.vtk\n".utf8))
    exit(2)
}
do {
    let release = try PhysicsRelease(manifest: URL(fileURLWithPath: args[1]))
    let session = try PhysicsSession(release: release)
    let prediction = try session.run(caseID: args[2], domain: domain)
    try prediction.writeVTK(to: URL(fileURLWithPath: args[4]))
    print("\(prediction.record.id): \(prediction.samples.pointIDs.count) samples, \(prediction.record.evidence.rawValue)")
} catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}
