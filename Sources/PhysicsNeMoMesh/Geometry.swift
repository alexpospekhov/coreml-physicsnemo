import Foundation

private func difference(_ a: [Double], _ b: [Double]) -> [Double] { zip(a,b).map(-) }
private func dot(_ a: [Double], _ b: [Double]) -> Double { zip(a,b).reduce(0) { $0 + $1.0 * $1.1 } }
private func unit(_ a: [Double]) -> [Double] {
    let length = max(sqrt(dot(a,a)), 1e-12)
    return a.map { $0/length }
}

/// Partial pivoting also handles embedded simplices via their Gram matrices.
private func determinant(_ matrix: [[Double]]) -> Double {
    var a = matrix, result = 1.0
    for j in a.indices {
        let pivot = (j..<a.count).max { abs(a[$0][j]) < abs(a[$1][j]) }!
        guard a[pivot][j] != 0 else { return 0 }
        if pivot != j { a.swapAt(pivot,j); result = -result }
        let diagonal = a[j][j]
        result *= diagonal
        for i in (j+1)..<a.count {
            let factor = a[i][j]/diagonal
            for k in (j+1)..<a.count { a[i][k] -= factor*a[j][k] }
        }
    }
    return result
}

extension SimplexMesh {
    private func edges(_ cell: [Int]) -> [[Double]] {
        cell.dropFirst().map { difference(points[$0],points[cell[0]]) }
    }

    public var measures: [Double] {
        let dim = verticesPerCell - 1
        let factorial = (1..<verticesPerCell).reduce(1.0) { $0 * Double($1) }
        return cells.map { cell in
            let e = edges(cell)
            if dim == spatialDimension { return abs(determinant(e))/factorial }
            let gram = e.map { a in e.map { dot(a,$0) } }
            return sqrt(max(0,determinant(gram)))/factorial
        }
    }

    public func normals() throws -> [[Double]] {
        guard verticesPerCell == spatialDimension else {
            throw MeshError("Cell normals require codimension one")
        }
        return cells.map { cell in
            let e = edges(cell)
            return unit((0..<spatialDimension).map { j in
                let minor = e.map { row in row.enumerated().compactMap { $0.offset == j ? nil : $0.element } }
                return (spatialDimension-1+j).isMultiple(of: 2) ? determinant(minor) : -determinant(minor)
            })
        }
    }

    public func pointNormals() throws -> [[Double]] {
        let normals = try normals(), sizes = measures
        guard verticesPerCell == 2 || verticesPerCell == 3 else {
            throw MeshError("Vertex normal weighting supports curves and triangle surfaces")
        }
        var sums = points.map { _ in [Double](repeating: 0, count: spatialDimension) }
        for (i,cell) in cells.enumerated() {
            for (j,p) in cell.enumerated() {
                var weight = sizes[i]
                if cell.count == 3 {
                    let a = difference(points[cell[(j+1)%3]],points[p])
                    let b = difference(points[cell[(j+2)%3]],points[p])
                    let cross = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
                    weight *= atan2(sqrt(dot(cross,cross)),dot(a,b))
                }
                for k in 0..<spatialDimension { sums[p][k] += weight*normals[i][k] }
            }
        }
        return sums.map(unit)
    }

    /// Gradient of a continuous piecewise-linear nodal field, evaluated per cell.
    /// The new trailing axis holds ambient-space components of its tangent gradient.
    public func linearGradient(of field: MeshField) throws -> MeshField {
        guard let values = field.real, field.shape.first == points.count else {
            throw MeshError("Expected a continuous point-associated field")
        }
        let tail = Array(field.shape.dropFirst()), width = try MeshField.count(tail)
        let shape = [cells.count]+tail+[spatialDimension]
        var output = [Double](repeating:0,count:try MeshField.count(shape))
        for (i,cell) in cells.enumerated() {
            let basis = try barycentricGradients(cell:i)
            for (j,p) in cell.enumerated() {
                for k in 0..<width {
                    for d in 0..<spatialDimension {
                        output[(i*width+k)*spatialDimension+d] += values[p*width+k]*basis[j][d]
                    }
                }
            }
        }
        return try MeshField(shape:shape,values:output,dtype:field.dtype)
    }

    /// Gradients of the linear nodal basis in the tangent space of a nonsingular simplex.
    public func barycentricGradients(cell i: Int) throws -> [[Double]] {
        guard cells.indices.contains(i) else { throw MeshError("Cell index out of range") }
        let e = edges(cells[i]), n = e.count
        let gram = e.map { a in e.map { dot(a,$0) } }
        let det = determinant(gram)
        guard det > 0, det.isFinite else { throw MeshError("Degenerate simplex at cell \(i)") }
        var gradients = [[Double]]()
        for j in 0..<n {
            let coeff = (0..<n).map { k -> Double in
                var a = gram
                for r in 0..<n { a[r][k] = r == j ? 1 : 0 }
                return determinant(a)/det
            }
            gradients.append((0..<spatialDimension).map { d in (0..<n).reduce(0) { $0+coeff[$1]*e[$1][d] } })
        }
        let base = (0..<spatialDimension).map { d in -gradients.reduce(0.0) { $0 + $1[d] } }
        return [base] + gradients
    }
}
