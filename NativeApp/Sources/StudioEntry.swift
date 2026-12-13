import AppKit
import AppleSiliconPhysics
import SwiftUI

extension Color {
  static let zPlum = Color(red: 22 / 255, green: 2 / 255, blue: 22 / 255)
}

@MainActor
private final class StudioDelegate: NSObject, NSApplicationDelegate {
  var window: NSWindow?
  let manifestPath: String?

  init(manifestPath: String?) { self.manifestPath = manifestPath }

  func applicationDidFinishLaunching(_ notification: Notification) {
    let win = NSWindow(
      contentRect: NSRect(x: 0, y: 0, width: 1240, height: 800),
      styleMask: [.titled, .closable, .miniaturizable, .resizable],
      backing: .buffered, defer: false)
    win.title = "PhysicalAIStudio — Transolver fields"
    win.contentView = NSHostingView(rootView: StudioWorkbench(initialPath: manifestPath))
    win.isReleasedWhenClosed = false
    win.center()
    win.makeKeyAndOrderFront(nil)
    NSApp.activate(ignoringOtherApps: true)
    window = win
  }

  func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
@MainActor
enum StudioEntry {
  private static func option(_ name: String, in args: [String]) -> String? {
    guard let i = args.firstIndex(of: name), args.indices.contains(i + 1) else { return nil }
    return args[i + 1]
  }

  static func main() {
    let args = CommandLine.arguments
    let local = ".physics-models/releases/0.2.0/manifest.json"
    let path =
      option("--manifest", in: args)
      ?? (FileManager.default.fileExists(atPath: local) ? local : nil)
    if args.contains("--export-snapshot") || args.contains("--export-frames") {
      do { try render(args, manifestPath: path) } catch {
        FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
        exit(1)
      }
      return
    }
    let app = NSApplication.shared
    let delegate = StudioDelegate(manifestPath: path)
    app.setActivationPolicy(.regular)
    app.delegate = delegate
    withExtendedLifetime(delegate) { app.run() }
  }

  private static func render(_ args: [String], manifestPath: String?) throws {
    func failure(_ message: String) -> NSError {
      NSError(domain: "PhysicalAIStudio", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
    }
    guard let manifestPath else { throw failure("Select a local release with --manifest PATH.") }
    let release = try PhysicsRelease(manifest: URL(fileURLWithPath: manifestPath))
    guard let domain = PhysicsDomain(rawValue: option("--domain", in: args) ?? "surface") else {
      throw failure("Unknown domain.")
    }
    let available = release.cases.filter {
      domain == .surface ? $0.surface != nil : $0.volume != nil
    }
    guard let id = option("--case", in: args) ?? available.first?.id else {
      throw failure("No case for this domain.")
    }
    let session = try PhysicsSession(release: release)
    let result = try session.run(
      caseID: id, domain: domain, variant: option("--variant", in: args) ?? "fp16")
    var results = [result]
    if let other = option("--compare", in: args), other != id {
      results.append(try session.run(caseID: other, domain: domain, variant: result.variant))
    }
    let quantity: FieldQuantity
    let title: String
    switch option("--field", in: args) ?? (domain == .surface ? "pressure" : "speed") {
    case "pressure":
      quantity = .pressure
      title = "Pressure"
    case "shear" where domain == .surface:
      quantity = .vector
      title = "Wall shear stress"
    case "speed" where domain == .volume:
      quantity = .vector
      title = "Flow speed"
    default: throw failure("Choose pressure, surface shear, or volume speed.")
    }
    let frames = args.firstIndex(of: "--export-frames")
    let count: Int
    let folder: URL
    if let frames {
      guard args.indices.contains(frames + 2), let n = Int(args[frames + 1]), n > 0 else {
        throw failure("--export-frames requires COUNT and DIRECTORY.")
      }
      count = n
      folder = URL(fileURLWithPath: args[frames + 2], isDirectory: true)
    } else {
      count = 1
      folder = URL(fileURLWithPath: "assets", isDirectory: true)
    }
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let xyz = result.samples.pointsMetres
    let xs = stride(from: 0, to: xyz.count, by: 3).map { xyz[$0] }
    let lo = xs.min() ?? 0
    let hi = xs.max() ?? 0
    for i in 0..<count {
      let t = count == 1 ? 0.5 : Double(i) / Double(count)
      let view = VStack(alignment: .leading, spacing: 14) {
        HStack {
          Text("PhysicalAIStudio").font(.system(size: 24, weight: .semibold, design: .rounded))
          Spacer()
          Text(
            "Transolver  /  " + domain.rawValue.capitalized + "  /  " + result.variant.uppercased()
          )
          .font(.system(size: 17, design: .monospaced)).foregroundStyle(.secondary)
        }
        Rectangle().fill(Color.white.opacity(0.2)).frame(height: 1)
        Text(title).font(.system(size: 48, weight: .medium, design: .rounded))
        FieldComparison(
          runs: results, quantity: quantity, mode: .prediction, sliceX: lo + Float(t) * (hi - lo),
          yaw: count == 1 ? 32 : 32 + 360 * t, lockCameraScale: true)
        Divider()
        HStack {
          Text(
            results.allSatisfy { $0.record.evidence == .engineeringFixture }
              ? "Procedural geometry  ·  engineering preview"
              : results.map { $0.record.sourceID }.joined(separator: "  /  "))
          Spacer()
          Text(
            "Inlet \(result.samples.inletSpeed, specifier: "%.1f") m/s   ·   \(result.samples.pointIDs.count) samples"
          )
        }.font(.system(size: 16, design: .monospaced)).foregroundStyle(.secondary)
      }.padding(32).frame(width: 1440, height: 820)
        .foregroundStyle(.white)
        .background(
          LinearGradient(
            colors: [Color(red: 0.08, green: 0.09, blue: 0.14), Color.zPlum],
            startPoint: .topLeading, endPoint: .bottomTrailing)
        )
        .environment(\.colorScheme, .dark)
      let renderer = ImageRenderer(content: view)
      renderer.scale = 1
      guard let tiff = renderer.nsImage?.tiffRepresentation,
        let image = NSBitmapImageRep(data: tiff),
        let png = image.representation(using: .png, properties: [:])
      else { throw failure("Rendering failed at frame \(i).") }
      let name =
        frames == nil ? "native_seaforth_snapshot.png" : String(format: "frame_%04d.png", i)
      try png.write(to: folder.appendingPathComponent(name), options: .atomic)
    }
    print("Exported \(count) field view(s) to \(folder.path)")
  }
}
