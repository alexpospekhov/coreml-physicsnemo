import Foundation

extension PhysicsPrediction {
  /// VTK PolyData with one tuple per measured cell (when triangles are supplied) or query point.
  public func writeVTK(to url: URL) throws {
    let n = samples.pointIDs.count
    let triangles = samples.trianglesMetres != nil
    let xyz = samples.trianglesMetres ?? samples.pointsMetres
    var text =
      "# vtk DataFile Version 3.0\nTransolver \(samples.domain.rawValue) fields in SI units\nASCII\nDATASET POLYDATA\n"
    text += "POINTS \(xyz.count / 3) float\n"
    for i in stride(from: 0, to: xyz.count, by: 3) { text += "\(xyz[i]) \(xyz[i+1]) \(xyz[i+2])\n" }
    if triangles {
      text += "POLYGONS \(n) \(4*n)\n"
      for i in 0..<n { text += "3 \(3*i) \(3*i+1) \(3*i+2)\n" }
      text += "CELL_DATA \(n)\n"
    } else {
      text += "VERTICES \(n) \(2*n)\n"
      for i in 0..<n { text += "1 \(i)\n" }
      text += "POINT_DATA \(n)\n"
    }
    text += "SCALARS source_id long 1\nLOOKUP_TABLE default\n"
    for id in samples.pointIDs { text += "\(id)\n" }
    let names = samples.domain.channelNames
    func appendFields(_ values: [Float], prefix: String) {
      for (c, name) in names.enumerated() {
        text += "SCALARS \(prefix)\(name) float 1\nLOOKUP_TABLE default\n"
        for i in 0..<n { text += "\(values[i*names.count+c])\n" }
      }
      let first = samples.domain == .surface ? 1 : 0
      let label = samples.domain == .surface ? "wall_shear_Pa" : "velocity_m_s"
      text += "VECTORS \(prefix)\(label) float\n"
      for i in 0..<n {
        let j = i * names.count + first
        text += "\(values[j]) \(values[j+1]) \(values[j+2])\n"
      }
    }
    appendFields(physical, prefix: "predicted_")
    if let reference = samples.referencePhysical {
      appendFields(reference, prefix: "cfd_")
      appendFields(zip(physical, reference).map { $0.0 - $0.1 }, prefix: "signed_error_")
    }
    try text.write(to: url, atomically: true, encoding: .utf8)
  }
}
