import Foundation

/// Reads the CPU TensorDict memmap directory produced by PhysicsNeMo Mesh.save.
public enum PMeshReader {
    private struct Description: Decodable {
        let shape: [Int]?
        let dtype: String?
        let type: String?
        let is_nested: Bool?
    }

    private static func directory(_ dir: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: dir.appendingPathComponent("meta.json"))
        guard let dict = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw MeshError("Invalid metadata in \(dir.lastPathComponent)")
        }
        return dict
    }

    private static func descriptor(_ value: Any?) throws -> Description {
        guard let value, JSONSerialization.isValidJSONObject(value) else {
            throw MeshError("Missing tensor description")
        }
        return try JSONDecoder().decode(Description.self, from: JSONSerialization.data(withJSONObject: value))
    }

    private static func field(_ desc: Description, file: URL) throws -> MeshField {
        guard let shape = desc.shape, let dtype = desc.dtype, desc.is_nested != true else {
            throw MeshError("Unsupported tensor entry \(file.lastPathComponent)")
        }
        let count = try MeshField.count(shape)
        let width: Int
        switch dtype {
        case "torch.float32", "torch.int32": width = 4
        case "torch.float64", "torch.int64": width = 8
        default: throw MeshError("Unsupported PMesh dtype \(dtype)")
        }
        let (expected, overflow) = count.multipliedReportingOverflow(by: width)
        guard !overflow else { throw MeshError("PMesh byte count overflow") }
        let raw = try Data(contentsOf: file, options: .mappedIfSafe)
        guard raw.count == expected else { throw MeshError("Size mismatch for \(file.lastPathComponent)") }
        return try raw.withUnsafeBytes { ptr in
            switch dtype {
            case "torch.float32":
                let v = (0..<count).map { Double(Float(bitPattern: UInt32(littleEndian: ptr.loadUnaligned(fromByteOffset: 4*$0, as: UInt32.self)))) }
                return try MeshField(shape: shape, values: v, dtype: dtype)
            case "torch.float64":
                let v = (0..<count).map { Double(bitPattern: UInt64(littleEndian: ptr.loadUnaligned(fromByteOffset: 8*$0, as: UInt64.self))) }
                return try MeshField(shape: shape, values: v, dtype: dtype)
            case "torch.int32":
                let v = (0..<count).map { Int64(Int32(littleEndian: ptr.loadUnaligned(fromByteOffset: 4*$0, as: Int32.self))) }
                return try MeshField(shape: shape, integers: v, dtype: dtype)
            default:
                let v = (0..<count).map { Int64(littleEndian: ptr.loadUnaligned(fromByteOffset: 8*$0, as: Int64.self)) }
                return try MeshField(shape: shape, integers: v, dtype: dtype)
            }
        }
    }

    private static func fields(_ dir: URL, prefix: String = "") throws -> [String: MeshField] {
        var result: [String: MeshField] = [:]
        for (name, item) in try directory(dir) {
            if ["shape", "device", "_type"].contains(name) { continue }
            guard !name.isEmpty, name != ".", name != "..", !name.contains("/") else {
                throw MeshError("Invalid TensorDict field name")
            }
            let meta = try descriptor(item)
            if meta.type == "TensorDict" {
                let child = dir.appendingPathComponent(name)
                guard !(try child.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink ?? false) else {
                    throw MeshError("Unexpected linked TensorDict")
                }
                result.merge(try fields(child, prefix: prefix+name+"/")) { a, _ in a }
            } else {
                result[prefix+name] = try field(meta, file: dir.appendingPathComponent(name+".memmap"))
            }
        }
        return result
    }

    public static func load(_ url: URL) throws -> SimplexMesh {
        guard try directory(url)["_type"] as? String == "<class 'physicsnemo.mesh.mesh.Mesh'>" else {
            throw MeshError("Expected a PhysicsNeMo Mesh directory")
        }
        let dir = url.appendingPathComponent("_tensordict")
        let meta = try directory(dir)
        let p = try field(descriptor(meta["points"]), file: dir.appendingPathComponent("points.memmap"))
        let c = try field(descriptor(meta["cells"]), file: dir.appendingPathComponent("cells.memmap"))
        guard p.shape.count == 2, c.shape.count == 2, p.shape[1] > 0, c.shape[1] > 0,
              let coordinates = p.real, let ids = c.integers else { throw MeshError("Invalid mesh topology tensors") }
        let d = p.shape[1], v = c.shape[1]
        let points = (0..<p.shape[0]).map { Array(coordinates[$0*d..<($0+1)*d]) }
        let cells = (0..<c.shape[0]).map { ids[$0*v..<($0+1)*v].map(Int.init) }
        return try SimplexMesh(spatialDimension: d, verticesPerCell: v, points: points, cells: cells,
                               pointData: fields(dir.appendingPathComponent("point_data")),
                               cellData: fields(dir.appendingPathComponent("cell_data")),
                               globalData: fields(dir.appendingPathComponent("global_data")), coordinateDtype: p.dtype)
    }
}
