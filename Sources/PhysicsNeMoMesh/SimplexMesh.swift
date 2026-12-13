import Foundation

public struct MeshError: LocalizedError {
    public let errorDescription: String?
    public init(_ message: String) { errorDescription = message }
}

/// Dense, row-major point/cell/global data. Integer fields retain exact source IDs.
public struct MeshField: Codable {
    public let dtype: String
    public let shape: [Int]
    public let real: [Double]?
    public let integers: [Int64]?

    static func count(_ shape: [Int]) throws -> Int {
        var count = 1
        for extent in shape {
            let (next, overflow) = count.multipliedReportingOverflow(by: extent)
            guard extent >= 0, !overflow else { throw MeshError("Invalid tensor dimensions") }
            count = next
        }
        return count
    }

    public init(shape: [Int], values: [Double], dtype: String = "torch.float64") throws {
        guard ["torch.float32", "torch.float64"].contains(dtype),
              try Self.count(shape) == values.count else { throw MeshError("Invalid real tensor") }
        self.shape = shape
        self.dtype = dtype
        self.real = dtype == "torch.float32" ? values.map { Double(Float($0)) } : values
        self.integers = nil
    }

    public init(shape: [Int], integers: [Int64], dtype: String = "torch.int64") throws {
        guard ["torch.int32", "torch.int64"].contains(dtype),
              try Self.count(shape) == integers.count else { throw MeshError("Invalid integer tensor") }
        self.shape = shape
        self.dtype = dtype
        self.integers = integers
        self.real = nil
    }

    enum CodingKeys: String, CodingKey { case dtype, shape, values }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let dtype = try c.decode(String.self, forKey: .dtype)
        let shape = try c.decode([Int].self, forKey: .shape)
        if ["torch.int32", "torch.int64"].contains(dtype) {
            try self.init(shape: shape, integers: c.decode([Int64].self, forKey: .values), dtype: dtype)
        } else {
            try self.init(shape: shape, values: c.decode([Double].self, forKey: .values), dtype: dtype)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(dtype, forKey: .dtype)
        try c.encode(shape, forKey: .shape)
        if let real { try c.encode(real, forKey: .values) }
        else { try c.encode(integers, forKey: .values) }
    }
}

public struct SimplexMesh {
    public let spatialDimension, verticesPerCell: Int
    public let coordinateDtype: String
    public let points: [[Double]]
    public let cells: [[Int]]
    public let pointData, cellData, globalData: [String: MeshField]

    public init(spatialDimension: Int, verticesPerCell: Int, points: [[Double]], cells: [[Int]],
                pointData: [String: MeshField] = [:], cellData: [String: MeshField] = [:],
                globalData: [String: MeshField] = [:], coordinateDtype: String = "torch.float64") throws {
        guard spatialDimension >= 1, verticesPerCell >= 1, verticesPerCell - 1 <= spatialDimension,
              points.allSatisfy({ $0.count == spatialDimension && $0.allSatisfy(\.isFinite) }),
              cells.allSatisfy({ $0.count == verticesPerCell && $0.allSatisfy(points.indices.contains) }),
              pointData.values.allSatisfy({ $0.shape.first == points.count }),
              cellData.values.allSatisfy({ $0.shape.first == cells.count }) else {
            throw MeshError("Incompatible point dimensions, connectivity or associated fields")
        }
        guard ["torch.float32","torch.float64"].contains(coordinateDtype) else { throw MeshError("Invalid coordinate dtype") }
        self.coordinateDtype = coordinateDtype
        self.spatialDimension = spatialDimension
        self.verticesPerCell = verticesPerCell
        self.points = points
        self.cells = cells
        self.pointData = pointData
        self.cellData = cellData
        self.globalData = globalData
    }

    public var pointCells: [[Int]] {
        var result = Array(repeating: [Int](), count: points.count)
        for (i, cell) in cells.enumerated() {
            for p in Set(cell) { result[p].append(i) }
        }
        return result
    }

    public var pointNeighbors: [[Int]] {
        var result = Array(repeating: Set<Int>(), count: points.count)
        for cell in cells {
            for p in cell { for q in cell where p != q { result[p].insert(q) } }
        }
        return result.map { $0.sorted() }
    }

    private var facetParents: [[Int]: [Int]] {
        var facets: [[Int]: [Int]] = [:]
        for (i, cell) in cells.enumerated() {
            for j in cell.indices {
                var face = cell
                face.remove(at: j)
                facets[face.sorted(), default: []].append(i)
            }
        }
        return facets
    }

    /// Codimension-one adjacency. Nonmanifold shared facets can join more than two cells.
    public var facetNeighbors: [[Int]] {
        guard verticesPerCell > 1 else { return cells.map { _ in [] } }
        var result = Array(repeating: Set<Int>(), count: cells.count)
        for group in facetParents.values where group.count > 1 {
            for i in group { for j in group where j != i { result[i].insert(j) } }
        }
        return result.map { $0.sorted() }
    }

    /// Preserve parent point numbering and inherit fields from the unique incident cell.
    public func boundary() throws -> SimplexMesh {
        guard verticesPerCell > 1 else { throw MeshError("A vertex has no codimension-one boundary mesh") }
        let faces = facetParents.filter { $0.value.count == 1 }.sorted { $0.key.lexicographicallyPrecedes($1.key) }
        let parents = faces.map { $0.value[0] }
        return try SimplexMesh(spatialDimension: spatialDimension, verticesPerCell: verticesPerCell-1,
                              points: points, cells: faces.map { $0.key }, pointData: pointData,
                              cellData: cellData.mapValues { try $0.selecting(rows: parents) },
                              globalData: globalData, coordinateDtype: coordinateDtype)
    }

    /// Apply a geometry-only affine map; physical fields keep their source components.
    public func transformed(by matrix: [[Double]], offset: [Double]) throws -> SimplexMesh {
        let n = matrix.count
        guard n >= verticesPerCell-1, n > 0, offset.count == n, offset.allSatisfy(\.isFinite),
              matrix.allSatisfy({ $0.count == spatialDimension && $0.allSatisfy(\.isFinite) }) else {
            throw MeshError("Invalid affine transformation")
        }
        let mapped = points.map { p in
            zip(matrix,offset).map { row, translation in
                let x = zip(row,p).reduce(translation) { $0 + $1.0*$1.1 }
                return coordinateDtype == "torch.float32" ? Double(Float(x)) : x
            }
        }
        return try SimplexMesh(spatialDimension: n, verticesPerCell: verticesPerCell,
                              points: mapped, cells: cells, pointData: pointData, cellData: cellData,
                              globalData: globalData, coordinateDtype: coordinateDtype)
    }

    public var centroids: [[Double]] {
        cells.map { cell in
            (0..<spatialDimension).map { j in cell.reduce(0) { $0 + points[$1][j] } / Double(verticesPerCell) }
        }
    }

    public func pointMeanOnCells(_ field: MeshField) throws -> MeshField {
        try means(field, sourceCount: points.count, incidence: cells)
    }

    public func cellMeanOnPoints(_ field: MeshField) throws -> MeshField {
        try means(field, sourceCount: cells.count, incidence: pointCells)
    }

    private func means(_ field: MeshField, sourceCount: Int, incidence: [[Int]]) throws -> MeshField {
        guard field.shape.first == sourceCount, let values = field.real else {
            throw MeshError("A continuous field on the source sites is required")
        }
        let tail = Array(field.shape.dropFirst())
        let width = try MeshField.count(tail)
        let shape = [incidence.count] + tail
        var output = Array(repeating: 0.0, count: try MeshField.count(shape))
        for (i, source) in incidence.enumerated() where !source.isEmpty {
            for j in 0..<width {
                output[i*width+j] = source.reduce(0) { $0 + values[$1*width+j] } / Double(source.count)
            }
        }
        return try MeshField(shape: shape, values: output, dtype: field.dtype)
    }

    public func integrate(_ field: MeshField, atPoints: Bool) throws -> MeshField {
        let f = try atPoints ? pointMeanOnCells(field) : field
        guard !cells.isEmpty, f.shape.first == cells.count, let values = f.real else {
            throw MeshError("Integration requires a nonempty mesh and a real field")
        }
        let width = try MeshField.count(Array(f.shape.dropFirst()))
        var out = Array(repeating: 0.0, count: width)
        for (i, measure) in measures.enumerated() {
            for k in 0..<width { out[k] += measure * values[i*width+k] }
        }
        return try MeshField(shape: Array(f.shape.dropFirst()), values: out, dtype: field.dtype)
    }
}
