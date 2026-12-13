import Foundation

extension MeshField {
    /// Mean squared error over all sites or one axis, with trailing-axis broadcasting.
    public func meanSquaredError(to target: Self, axis: Int? = nil, root: Bool = false) throws -> Self {
        guard let a = real, let b = target.real else { throw MeshError("MSE requires continuous fields") }
        let rank = max(shape.count, target.shape.count)
        let left = Array(repeating: 1, count: rank - shape.count) + shape
        let right = Array(repeating: 1, count: rank - target.shape.count) + target.shape
        let dims = try zip(left,right).map { x,y -> Int in
            if x == y || y == 1 { return x }
            if x == 1 { return y }
            throw MeshError("Incompatible broadcast dimensions")
        }
        let count = try Self.count(dims)
        let k = axis.map { $0 < 0 ? rank + $0 : $0 }
        if let k, !dims.indices.contains(k) { throw MeshError("Invalid metric reduction dimension") }
        var outputShape = dims
        if let k { outputShape.remove(at:k) } else { outputShape = [] }
        var output = [Double](repeating:0,count: try Self.count(outputShape))
        for row in 0..<count {
            var x = 0, y = 0, dest = 0, remainder = row
            var sx = 1, sy = 1, sd = 1
            for j in dims.indices.reversed() {
                let position = remainder % dims[j]
                remainder /= dims[j]
                if left[j] != 1 { x += position*sx }
                if right[j] != 1 { y += position*sy }
                if let k, k != j { dest += position*sd; sd *= dims[j] }
                sx *= left[j]; sy *= right[j]
            }
            let delta = a[x]-b[y]
            output[dest] += delta*delta
        }
        let divisor = Double(k.map { dims[$0] } ?? count)
        output = output.map { root ? sqrt($0/divisor) : $0/divisor }
        let dtype = self.dtype == "torch.float64" || target.dtype == "torch.float64" ? "torch.float64" : "torch.float32"
        return try Self(shape:outputShape,values:output,dtype:dtype)
    }
}
