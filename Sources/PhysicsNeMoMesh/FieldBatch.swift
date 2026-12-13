import Foundation

/// A CPU random stream compatible with torch.randperm for the uniform SubsamplePoints path.
public struct UniformPointSampler {
    private var state: [UInt32]
    private var position: Int

    public init(seed: UInt64) {
        var words = [UInt32(truncatingIfNeeded: seed)]
        for i in 1..<624 {
            let previous = words[i-1]
            words.append(1812433253 &* (previous ^ (previous >> 30)) &+ UInt32(i))
        }
        state = words
        position = words.count
    }

    private mutating func next() -> UInt32 {
        if position == state.count {
            for i in state.indices {
                let bits = (state[i] & 0x80000000) | (state[(i+1)%624] & 0x7fffffff)
                state[i] = state[(i+397)%624] ^ (bits >> 1) ^ (bits & 1 == 1 ? 0x9908b0df : 0)
            }
            position = 0
        }
        var y = state[position]
        position += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9d2c5680
        y ^= (y << 15) & 0xefc60000
        return y ^ (y >> 18)
    }

    public mutating func indices(population: Int, count: Int) throws -> [Int] {
        guard population >= 0, count >= 0 else { throw MeshError("Negative sample size") }
        if population <= count { return Array(0..<population) }
        var ids = Array(0..<population)
        // Consume the entire permutation so subsequent draws share PyTorch's RNG position.
        if population < Int(UInt32.max)/20 {
            for i in 0..<(population-1) {
                let draw = Int(next()) % (population-i)
                ids.swapAt(i, i+draw)
            }
        } else {
            for i in 0..<population {
                let high = UInt64(next())
                let draw = high << 32 | UInt64(next())
                let j = Int(draw % UInt64(i+1))
                ids[i] = ids[j]
                ids[j] = i
            }
        }
        return Array(ids.prefix(count))
    }
}

extension MeshField {
    /// Gather along the leading dimension, preserving duplicates, order and integer precision.
    public func selecting(rows: [Int]) throws -> MeshField {
        guard let population = shape.first, rows.allSatisfy({ (0..<population).contains($0) }) else {
            throw MeshError("Gather needs a site axis and valid source rows")
        }
        let tail = Array(shape.dropFirst())
        let stride = try Self.count(tail)
        let selectedShape = [rows.count] + tail
        _ = try Self.count(selectedShape)
        func gather<T>(_ values: [T]) -> [T] {
            rows.flatMap { values[($0*stride)..<(($0+1)*stride)] }
        }
        if let real { return try MeshField(shape: selectedShape, values: gather(real), dtype: dtype) }
        return try MeshField(shape: selectedShape, integers: gather(integers!), dtype: dtype)
    }

    /// Stack inserts an axis; concatenation extends an existing one (including negative axes).
    public static func collate(_ fields: [Self], axis: Int = 0, stack: Bool) throws -> Self {
        guard let first = fields.first else { throw MeshError("Cannot collate an empty batch") }
        let rank = first.shape.count + (stack ? 1 : 0)
        let k = axis < 0 ? rank + axis : axis
        guard (0..<rank).contains(k) else { throw MeshError("Invalid batch axis") }
        var expanded = [[Int]]()
        for field in fields {
            var dims = field.shape
            guard field.dtype == first.dtype, dims.count == first.shape.count else {
                throw MeshError("Incompatible batch dtype or rank")
            }
            if stack { dims.insert(1,at:k) }
            if let previous = expanded.first {
                guard dims.indices.allSatisfy({ $0 == k || dims[$0] == previous[$0] }) else {
                    throw MeshError("Incompatible batch shapes")
                }
            }
            expanded.append(dims)
        }
        var shape = expanded[0]
        shape[k] = 0
        for dims in expanded {
            let (size, overflow) = shape[k].addingReportingOverflow(dims[k])
            guard !overflow else { throw MeshError("Batch size overflow") }
            shape[k] = size
        }
        let count = try Self.count(shape)
        let outer = try Self.count(Array(shape.prefix(k)))
        let inner = try Self.count(Array(shape.dropFirst(k+1)))
        func join<T>(_ arrays: [[T]]) -> [T] {
            var result = [T]()
            result.reserveCapacity(count)
            if count > 0 {
                for group in 0..<outer {
                    for (array,dims) in zip(arrays,expanded) {
                        let stride = dims[k]*inner
                        result.append(contentsOf: array[group*stride..<(group+1)*stride])
                    }
                }
            }
            return result
        }
        if first.real != nil { return try Self(shape: shape, values: join(fields.map { $0.real! }), dtype: first.dtype) }
        return try Self(shape: shape, integers: join(fields.map { $0.integers! }), dtype: first.dtype)
    }
}

/// Collate a set of associated fields, with optional per-row sample identities for concatenation.
public func collateFields(_ samples: [[String: MeshField]], keys: [String]? = nil,
                          axis: Int = 0, stack: Bool, batchIndexKey: String? = nil) throws -> [String: MeshField] {
    guard let first = samples.first else { throw MeshError("Cannot collate an empty batch") }
    let names = keys ?? first.keys.sorted()
    if keys == nil && stack && samples.contains(where: { Set($0.keys) != Set(first.keys) }) {
        throw MeshError("Stacked samples have different field names")
    }
    var result: [String: MeshField] = [:]
    for name in names {
        let series = try samples.map { fields in
            guard let value = fields[name] else { throw MeshError("Missing batch field "+name) }
            return value
        }
        result[name] = try MeshField.collate(series, axis: axis, stack: stack)
    }
    if let batchIndexKey {
        guard !stack, let name = names.first, result[batchIndexKey] == nil else {
            throw MeshError("Batch indices require concatenated fields and a fresh field name")
        }
        var indices = [Int64]()
        for (i,sample) in samples.enumerated() {
            let shape = sample[name]!.shape
            let k = axis < 0 ? shape.count + axis : axis
            indices.append(contentsOf: repeatElement(Int64(i), count: shape[k]))
        }
        result[batchIndexKey] = try MeshField(shape: [indices.count], integers: indices)
    }
    return result
}
