import Foundation

public enum MeshAssociation { case points, cells }
public enum SharedCellPolicy { case mean, nan }

private struct Bounds {
    var low, high: [Double]

    func contains(_ q: [Double], tolerance: Double) -> Bool {
        q.indices.allSatisfy { q[$0] >= low[$0] - tolerance && q[$0] <= high[$0] + tolerance }
    }

    func squaredDistance(_ q: [Double]) -> Double {
        q.indices.reduce(0) {
            let gap = max(low[$1] - q[$1], q[$1] - high[$1], 0)
            return $0 + gap*gap
        }
    }
}

/// Reusable hierarchy over simplices. Nearest queries use centroid distances, as in PhysicsNeMo.
public struct MeshSpatialIndex {
    private indirect enum Node {
        case leaf(Bounds, [Int])
        case branch(Bounds, Node, Node)
        var bounds: Bounds {
            switch self { case .leaf(let b, _), .branch(let b, _, _): return b }
        }
    }
    private let mesh: SimplexMesh
    private let centers: [[Double]]
    private let cellBounds: [Bounds]
    private let root: Node?

    public init(mesh: SimplexMesh, leafSize: Int = 8) throws {
        guard leafSize >= 1 else { throw MeshError("Leaf size must be positive") }
        self.mesh = mesh
        let centers = mesh.centroids
        self.centers = centers
        let bounds = mesh.cells.map { cell in
            var b = Bounds(low: mesh.points[cell[0]], high: mesh.points[cell[0]])
            for p in cell.dropFirst() {
                for d in b.low.indices {
                    b.low[d] = min(b.low[d], mesh.points[p][d])
                    b.high[d] = max(b.high[d], mesh.points[p][d])
                }
            }
            return b
        }
        self.cellBounds = bounds
        func build(_ ids: [Int]) -> Node {
            var box = bounds[ids[0]]
            for id in ids.dropFirst() {
                for d in box.low.indices {
                    box.low[d] = min(box.low[d], bounds[id].low[d])
                    box.high[d] = max(box.high[d], bounds[id].high[d])
                }
            }
            if ids.count <= leafSize { return .leaf(box,ids) }
            let axis = box.low.indices.max { box.high[$0]-box.low[$0] < box.high[$1]-box.low[$1] }!
            let order = ids.sorted {
                centers[$0][axis] == centers[$1][axis] ? $0 < $1 : centers[$0][axis] < centers[$1][axis]
            }
            let half = order.count/2
            return .branch(box,build(Array(order[..<half])),build(Array(order[half...])))
        }
        self.root = mesh.cells.isEmpty ? nil : build(Array(mesh.cells.indices))
    }

    private func validate(_ point: [Double]) throws {
        guard point.count == mesh.spatialDimension, point.allSatisfy(\.isFinite) else {
            throw MeshError("Query point must have finite mesh coordinates")
        }
    }

    public func nearestCentroid(to q: [Double]) throws -> (cell: Int, distance: Double)? {
        try validate(q)
        guard let root else { return nil }
        var best = (cell: -1, squared: Double.infinity)
        func visit(_ node: Node) {
            if node.bounds.squaredDistance(q) > best.squared { return }
            switch node {
            case .leaf(_, let ids):
                for id in ids {
                    let dist = q.indices.reduce(0.0) { s,d in
                        let v = q[d]-centers[id][d]
                        return s + v*v
                    }
                    if dist < best.squared || (dist == best.squared && (best.cell < 0 || id < best.cell)) {
                        best = (id,dist)
                    }
                }
            case .branch(_, let a, let b):
                if a.bounds.squaredDistance(q) <= b.bounds.squaredDistance(q) { visit(a); visit(b) }
                else { visit(b); visit(a) }
            }
        }
        visit(root)
        return (best.cell,sqrt(best.squared))
    }

    public struct Hit {
        public let cell: Int
        public let barycentric: [Double]
    }

    public func containing(_ q: [Double], tolerance: Double = 1e-6) throws -> [Hit] {
        try validate(q)
        guard tolerance.isFinite, tolerance >= 0 else { throw MeshError("Invalid containment tolerance") }
        var hits = [Hit]()
        func visit(_ node: Node) throws {
            guard node.bounds.contains(q, tolerance: tolerance) else { return }
            switch node {
            case .branch(_, let a, let b):
                try visit(a)
                try visit(b)
            case .leaf(_, let ids):
                for id in ids where cellBounds[id].contains(q,tolerance: tolerance) {
                    let cell = mesh.cells[id], origin = mesh.points[cell[0]]
                    let grads = try mesh.barycentricGradients(cell: id)
                    let weights = grads.dropFirst().map { grad in
                        q.indices.reduce(0.0) { $0 + (q[$1]-origin[$1])*grad[$1] }
                    }
                    let bary = [1 - weights.reduce(0,+)] + weights
                    guard bary.allSatisfy({ $0 >= -tolerance }) else { continue }
                    let residual = q.indices.reduce(0.0) { s,d in
                        let projected = zip(cell,bary).reduce(0.0) { $0 + mesh.points[$1.0][d]*$1.1 }
                        let delta = q[d]-projected
                        return s + delta*delta
                    }
                    if sqrt(residual) <= tolerance { hits.append(Hit(cell: id,barycentric: bary)) }
                }
            }
        }
        if let root { try visit(root) }
        return hits.sorted { $0.cell < $1.cell }
    }

    public func sample(_ field: MeshField, association: MeshAssociation, at queries: [[Double]],
                       shared: SharedCellPolicy = .mean, projectToNearestCentroid: Bool = false,
                       tolerance: Double = 1e-6) throws -> MeshField {
        let n = association == .points ? mesh.points.count : mesh.cells.count
        guard let values = field.real, field.shape.first == n else { throw MeshError("Incompatible sampled field") }
        let tail = Array(field.shape.dropFirst()), width = try MeshField.count(tail)
        let shape = [queries.count]+tail
        var out = Array(repeating: Double.nan, count: try MeshField.count(shape))
        for (i,input) in queries.enumerated() {
            var q = input
            if projectToNearestCentroid, let nearest = try nearestCentroid(to: q) { q = centers[nearest.cell] }
            let hits = try containing(q, tolerance: tolerance)
            if hits.isEmpty || (shared == .nan && hits.count > 1) { continue }
            for k in 0..<width {
                var sum = 0.0
                for hit in hits {
                    if association == .cells { sum += values[hit.cell*width+k] }
                    else {
                        sum += zip(mesh.cells[hit.cell],hit.barycentric).reduce(0.0) {
                            $0 + $1.1 * values[$1.0*width+k]
                        }
                    }
                }
                out[i*width+k] = sum/Double(hits.count)
            }
        }
        return try MeshField(shape: shape, values: out, dtype: field.dtype)
    }
}
