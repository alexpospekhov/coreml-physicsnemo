import AppKit
import AppleSiliconPhysics
import SwiftUI
import UniformTypeIdentifiers

private actor InferenceWorker {
  func compute(
    _ release: PhysicsRelease, ids: [String], domain: PhysicsDomain,
    variant: String
  ) throws -> [PhysicsPrediction] {
    let session = try PhysicsSession(release: release)
    return try ids.map { id in
      try Task.checkCancellation()
      return try session.run(caseID: id, domain: domain, variant: variant)
    }
  }
}

@MainActor
struct StudioWorkbench: View {
  let initialPath: String?
  @State private var worker = InferenceWorker()
  @State private var release: PhysicsRelease?
  @State private var caseID = ""
  @State private var compareID = ""
  @State private var domain = PhysicsDomain.surface
  @State private var variant = "fp16"
  @State private var field = FieldQuantity.pressure
  @State private var viewMode = FieldViewMode.prediction
  @State private var sliceX = 0.0
  @State private var angle = 18.0
  @State private var runs: [PhysicsPrediction] = []
  @State private var status = ""
  @State private var working = false
  @State private var ticket = UUID()
  @State private var task: Task<Void, Never>?

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      HStack {
        Text("PhysicalAIStudio").font(.largeTitle.bold())
        Spacer()
        if let release { Text(release.version).font(.body.monospaced()) }
        Button("Open manifest…", action: openManifest)
      }
      if let release {
        controls(release)
        Divider()
        if !runs.isEmpty {
          FieldComparison(
            runs: runs, quantity: field, mode: viewMode, sliceX: Float(sliceX), yaw: angle)
          if domain == .surface {
            HStack {
              Text("View angle")
              Slider(value: $angle, in: -180...180)
            }.frame(maxWidth: 420)
          } else if let bounds = xBounds, bounds.upperBound > bounds.lowerBound {
            HStack {
              Text("Slice x (m)")
              Slider(value: $sliceX, in: bounds)
              Text(sliceX.formatted(.number.precision(.fractionLength(2)))).monospacedDigit()
            }.frame(maxWidth: 480)
          }
          ForEach(runs, id: \.record.id) { result in
            HStack {
              Text(
                "\(result.record.id) · \(result.samples.pointIDs.count) samples · \(result.record.evidence.rawValue)"
              )
              Text(
                "Core ML \(result.predictionSeconds * 1000, specifier: "%.1f") ms · case \(result.totalSeconds * 1000, specifier: "%.1f") ms"
              )
              Spacer()
              Button("Export VTK…") { export(result) }
            }.font(.caption)
          }
        } else {
          Spacer()
          Text(working ? "Calculating fields…" : "Choose a case and run the model.")
            .foregroundStyle(.secondary)
          Spacer()
        }
      } else {
        Spacer()
        Text("Open the release manifest downloaded with the model and cases.").foregroundStyle(
          .secondary)
        Spacer()
      }
      if !status.isEmpty { Text(status).textSelection(.enabled).foregroundStyle(.orange) }
    }
    .padding(24).frame(minWidth: 780, minHeight: 550)
    .background(Color.zPlum).preferredColorScheme(.dark)
    .onAppear {
      if let initialPath, release == nil { load(URL(fileURLWithPath: initialPath)) }
    }
    .onDisappear { invalidate() }
  }

  private var xBounds: ClosedRange<Double>? {
    let xs = runs.flatMap { r in
      stride(from: 0, to: r.samples.pointsMetres.count, by: 3).map {
        Double(r.samples.pointsMetres[$0])
      }
    }
    guard let lo = xs.min(), let hi = xs.max() else { return nil }
    return lo...hi
  }

  private func caseIDs(_ release: PhysicsRelease) -> [String] {
    release.cases.filter { domain == .surface ? $0.surface != nil : $0.volume != nil }.map(\.id)
  }

  private func variants(_ release: PhysicsRelease) -> [String] {
    Array(Set(release.models.filter { $0.domain == domain }.map(\.variant))).sorted()
  }

  @ViewBuilder private func controls(_ release: PhysicsRelease) -> some View {
    let ids = caseIDs(release)
    HStack {
      Picker("Domain", selection: $domain) {
        ForEach(PhysicsDomain.allCases, id: \.self) { d in Text(d.rawValue.capitalized).tag(d) }
      }.onChange(of: domain) { _, _ in selectDefaults(release) }
      Picker("Case", selection: $caseID) {
        ForEach(ids, id: \.self) { Text($0).tag($0) }
      }.onChange(of: caseID) { _, value in
        if compareID == value { compareID = "" }
        invalidate()
      }
      Picker("Compare", selection: $compareID) {
        Text("None").tag("")
        ForEach(ids.filter { $0 != caseID }, id: \.self) { Text($0).tag($0) }
      }.onChange(of: compareID) { _, _ in invalidate() }
      Picker("Weights", selection: $variant) {
        ForEach(variants(release), id: \.self) { Text($0).tag($0) }
      }.onChange(of: variant) { _, _ in invalidate() }
      Button("Run") { run(release) }.keyboardShortcut(.return)
        .disabled(working || !ids.contains(caseID) || !variants(release).contains(variant))
    }
    if !runs.isEmpty {
      HStack {
        Picker("Field", selection: $field) {
          Text("Pressure (Pa)").tag(FieldQuantity.pressure)
          Text(domain == .surface ? "Wall shear (Pa)" : "Speed (m/s)").tag(FieldQuantity.vector)
        }
        Picker("View", selection: $viewMode) {
          Text("Prediction").tag(FieldViewMode.prediction)
          if runs.allSatisfy({ $0.samples.referencePhysical != nil }) {
            Text("CFD").tag(FieldViewMode.reference)
            Text("Absolute error").tag(FieldViewMode.error)
          }
        }
      }.frame(maxWidth: 640)
    }
  }

  private func invalidate() {
    task?.cancel()
    ticket = UUID()
    working = false
    runs = []
    viewMode = .prediction
    status = ""
  }

  private func selectDefaults(_ release: PhysicsRelease) {
    invalidate()
    caseID = caseIDs(release).first ?? ""
    compareID = ""
    let available = variants(release)
    variant = available.contains("fp16") ? "fp16" : available.first ?? ""
    field = .pressure
  }

  private func openManifest() {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = [.json]
    if panel.runModal() == .OK, let url = panel.url { load(url) }
  }

  private func load(_ url: URL) {
    invalidate()
    do {
      let new = try PhysicsRelease(manifest: url)
      release = new
      domain = new.models.first(where: { $0.domain == .surface })?.domain ?? new.models[0].domain
      selectDefaults(new)
    } catch {
      release = nil
      status = error.localizedDescription
    }
  }

  private func run(_ release: PhysicsRelease) {
    invalidate()
    let id = ticket
    let selected = compareID.isEmpty ? [caseID] : [caseID, compareID]
    let selectedDomain = domain
    let selectedVariant = variant
    working = true
    task = Task {
      defer { if ticket == id { working = false } }
      do {
        let outputs = try await worker.compute(
          release, ids: selected, domain: selectedDomain, variant: selectedVariant)
        guard ticket == id, !Task.isCancelled else { return }
        runs = outputs
        if let bounds = xBounds { sliceX = (bounds.lowerBound + bounds.upperBound) / 2 }
      } catch { if ticket == id { status = error.localizedDescription } }
    }
  }

  private func export(_ result: PhysicsPrediction) {
    let panel = NSSavePanel()
    panel.nameFieldStringValue = "\(result.record.id)-\(result.samples.domain.rawValue).vtk"
    if panel.runModal() == .OK, let url = panel.url {
      do { try result.writeVTK(to: url) } catch { status = error.localizedDescription }
    }
  }
}
