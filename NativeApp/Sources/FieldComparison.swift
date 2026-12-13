import AppleSiliconPhysics
import SwiftUI

enum FieldQuantity: Hashable { case pressure, vector }
enum FieldViewMode: Hashable { case prediction, reference, error }

private struct Mark {
  let x, y, depth, value: Double
  let corners: [CGPoint]
}

struct FieldComparison: View {
  let runs: [PhysicsPrediction]
  let quantity: FieldQuantity
  let mode: FieldViewMode
  let sliceX: Float
  let yaw: Double
  var lockCameraScale = false

  private func ramp(_ fraction: Double) -> Color {
    let colors: [(Double, Double, Double)] =
      quantity == .pressure
      ? [
        (0.16, 0.17, 0.47), (0.13, 0.45, 0.69), (0.18, 0.70, 0.71), (0.62, 0.85, 0.54),
        (1.0, 0.88, 0.38),
      ]
      : [
        (0.25, 0.16, 0.45), (0.49, 0.23, 0.56), (0.78, 0.30, 0.47), (0.96, 0.52, 0.32),
        (1.0, 0.88, 0.55),
      ]
    let f = min(1, max(0, fraction)) * Double(colors.count - 1)
    let i = min(colors.count - 2, Int(f))
    let a = colors[i]
    let b = colors[i + 1]
    let t = f - Double(i)
    return Color(
      red: a.0 + (b.0 - a.0) * t, green: a.1 + (b.1 - a.1) * t, blue: a.2 + (b.2 - a.2) * t)
  }

  private func marks(_ r: PhysicsPrediction, halfWidth: Float) -> [Mark] {
    let s = r.samples
    let width = s.domain.channelNames.count
    let radians = yaw * .pi / 180
    let co = cos(radians)
    let si = sin(radians)
    func project(_ xyz: [Float], at i: Int) -> (Double, Double, Double) {
      let x = Double(xyz[i])
      let y = Double(xyz[i + 1])
      let z = Double(xyz[i + 2])
      if s.domain == .volume { return (y, z, x) }
      let depth = si * x + co * y
      return (co * x - si * y, 0.97 * z - 0.24 * depth, depth)
    }
    return s.pointIDs.indices.compactMap { i in
      if s.domain == .volume && abs(s.pointsMetres[3 * i] - sliceX) > halfWidth { return nil }
      func channel(_ index: Int) -> Double {
        let j = i * width + index
        let v = Double(r.physical[j])
        switch mode {
        case .prediction: return v
        case .reference: return Double(s.referencePhysical?[j] ?? .nan)
        case .error: return v - Double(s.referencePhysical?[j] ?? .nan)
        }
      }
      let value: Double
      switch quantity {
      case .pressure:
        let p = channel(s.domain == .surface ? 0 : 3)
        value = mode == .error ? abs(p) : p
      case .vector:
        let j = s.domain == .surface ? 1 : 0
        value = hypot(hypot(channel(j), channel(j + 1)), channel(j + 2))
      }
      guard value.isFinite else { return nil }
      let (x, y, z) = project(s.pointsMetres, at: 3 * i)
      let vertices: [CGPoint] =
        s.trianglesMetres.map { triangles in
          (0..<3).map { c in
            let (a, b, _) = project(triangles, at: 9 * i + 3 * c)
            return CGPoint(x: a, y: b)
          }
        } ?? []
      return Mark(x: x, y: y, depth: z, value: value, corners: vertices)
    }.sorted { $0.depth < $1.depth }
  }

  var body: some View {
    let xs = runs.flatMap { r in
      stride(from: 0, to: r.samples.pointsMetres.count, by: 3).map { r.samples.pointsMetres[$0] }
    }
    let thickness = max(((xs.max() ?? 0) - (xs.min() ?? 0)) / 20, 1.0e-6)
    let sets = runs.map { marks($0, halfWidth: thickness / 2) }
    let all = sets.flatMap { $0 }
    let bounds = all.flatMap { $0.corners.isEmpty ? [CGPoint(x: $0.x, y: $0.y)] : $0.corners }
    let minX = bounds.map(\.x).min() ?? 0
    let maxX = bounds.map(\.x).max() ?? 1
    let minY = bounds.map(\.y).min() ?? 0
    let maxY = bounds.map(\.y).max() ?? 1
    let radius =
      lockCameraScale
      ? runs.flatMap { r -> [Double] in
        let a = r.samples.trianglesMetres ?? r.samples.pointsMetres
        return stride(from: 0, to: a.count, by: 3).map { i in
          hypot(
            Double(a[i] - r.samples.stlCentreMetres[0]),
            Double(a[i + 1] - r.samples.stlCentreMetres[1]))
        }
      }.max() ?? 0 : 0
    let lo = all.map(\.value).min() ?? 0
    let hi = all.map(\.value).max() ?? 0
    let units = quantity == .pressure || runs.first?.samples.domain == .surface ? "Pa" : "m/s"
    VStack(alignment: .leading) {
      HStack {
        ForEach(runs.indices, id: \.self) { k in
          VStack(alignment: .leading) {
            Text(runs[k].record.id).font(.system(size: 18, weight: .medium, design: .rounded))
              .foregroundStyle(.secondary)
            Canvas { context, size in
              let scale = min(
                max(1, size.width - 24) / max(max(maxX - minX, 2 * radius), 1e-9),
                max(1, size.height - 24) / max(maxY - minY, 1e-9))
              func screen(_ p: CGPoint) -> CGPoint {
                CGPoint(
                  x: size.width / 2 + (p.x - (minX + maxX) / 2) * scale,
                  y: size.height / 2 - (p.y - (minY + maxY) / 2) * scale)
              }
              for m in sets[k] {
                let t = hi == lo ? 0.5 : (m.value - lo) / (hi - lo)
                let color = ramp(t)
                let path: Path
                if m.corners.count == 3 {
                  path = Path { p in
                    p.move(to: screen(m.corners[0]))
                    p.addLine(to: screen(m.corners[1]))
                    p.addLine(to: screen(m.corners[2]))
                    p.closeSubpath()
                  }
                } else {
                  let p = screen(CGPoint(x: m.x, y: m.y))
                  path = Path(ellipseIn: CGRect(x: p.x - 2, y: p.y - 2, width: 4, height: 4))
                }
                context.fill(path, with: .color(color))
              }
            }
            .background(Color(red: 0.048, green: 0.054, blue: 0.084))
            .overlay { if sets[k].isEmpty { Text("No samples in this slice") } }
          }
        }
      }
      if !all.isEmpty {
        HStack {
          Text("\(lo, specifier: "%.3g") \(units)")
          LinearGradient(
            colors: (0...8).map { i in
              ramp(Double(i) / 8)
            },
            startPoint: .leading, endPoint: .trailing
          ).frame(width: 170, height: 8)
          Text("\(hi, specifier: "%.3g") \(units)")
          if runs.first?.samples.domain == .volume {
            Text("Slice thickness \(thickness, specifier: "%.3g") m")
          }
        }.font(.caption.monospacedDigit())
      }
    }
  }
}
