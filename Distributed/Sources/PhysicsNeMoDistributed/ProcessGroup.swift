import Foundation
import COpenMPI

/// Synchronous collectives on an isolated MPI communicator. All ranks must enter operations in order.
public final class ProcessGroup {
    public enum Failure: Error { case mpi(Int32), closed, invalidShape, countOverflow, checkpoint(String) }
    private var comm: MPI_Comm?
    public let rank: Int
    public let size: Int

    private static func check(_ code: Int32) throws {
        if code != MPI_SUCCESS { throw Failure.mpi(code) }
    }

    private init(_ communicator: MPI_Comm) throws {
        comm = communicator
        var r: Int32 = 0, n: Int32 = 0
        try Self.check(MPI_Comm_rank(communicator, &r))
        try Self.check(MPI_Comm_size(communicator, &n))
        rank = Int(r)
        size = Int(n)
    }

    /// Run on the MPI calling thread. An existing initialized MPI runtime remains owned by its caller.
    public static func withWorld<T>(_ body: (ProcessGroup) throws -> T) throws -> T {
        var initialized: Int32 = 0, finalized: Int32 = 0
        try check(MPI_Finalized(&finalized))
        guard finalized == 0 else { throw Failure.closed }
        try check(MPI_Initialized(&initialized))
        if initialized == 0 { try check(MPI_Init(nil, nil)) }
        defer { if initialized == 0 { MPI_Finalize() } }
        var duplicate: MPI_Comm?
        try check(MPI_Comm_dup(pn_world(), &duplicate))
        guard let communicator = duplicate else { throw Failure.closed }
        defer { MPI_Comm_free(&duplicate) }
        try check(pn_errors_return(communicator))
        let group = try ProcessGroup(communicator)
        defer { group.comm = nil }
        return try body(group)
    }

    /// NVIDIA's ceil-first partition, including its floor fallback for an empty last shard.
    public func splitCounts(_ total: Int) throws -> [Int] {
        guard total >= 0 else { throw Failure.invalidShape }
        var chunk = total / size + (total % size == 0 ? 0 : 1)
        if chunk > 0 && (total - 1) / chunk < size - 1 { chunk = total / size }
        return Array(repeating: chunk, count: size - 1) + [total - chunk * (size - 1)]
    }

    private func counts(_ local: Int, on c: MPI_Comm) throws -> [Int32] {
        var all = Array(repeating: Int32.zero, count: size)
        try Self.check(pn_counts(c, Int32(exactly: local) ?? -1, &all))
        guard !all.contains(-1) else { throw Failure.countOverflow }
        return all
    }

    func agreed(_ value: Int) throws -> Bool {
        guard let comm else { throw Failure.closed }
        let all = try counts(value, on: comm)
        return all.allSatisfy { Int($0) == value }
    }

    public func sum(_ local: [Float]) throws -> [Float] {
        guard let comm else { throw Failure.closed }
        let sizes = try counts(local.count, on: comm)
        guard sizes.allSatisfy({ $0 == sizes[0] }) else { throw Failure.invalidShape }
        var result = Array(repeating: Float.zero, count: local.count)
        try Self.check(pn_sum(comm, local, &result, sizes[0]))
        return result
    }

    public func gather(_ local: [Float]) throws -> [Float] {
        guard let comm else { throw Failure.closed }
        let sizes = try counts(local.count, on: comm)
        var total: Int32 = 0
        var offsets = [Int32]()
        for n in sizes {
            offsets.append(total)
            let (new, overflow) = total.addingReportingOverflow(n)
            guard !overflow else { throw Failure.countOverflow }
            total = new
        }
        var result = Array(repeating: Float.zero, count: Int(total))
        try Self.check(pn_gather(comm, local, sizes[rank], &result, sizes, offsets))
        return result
    }

    /// One-cell periodic halos from adjacent nonempty partitions. Empty partitions receive nil.
    public func periodicHalo(_ local: [Float]) throws -> (left: Float, right: Float)? {
        guard let comm else { throw Failure.closed }
        let sizes = try counts(local.count, on: comm)
        let ranks = sizes.indices.filter { sizes[$0] > 0 }
        guard let i = ranks.firstIndex(of: rank), let first = local.first, let last = local.last else { return nil }
        let left = Int32(ranks[(i + ranks.count - 1) % ranks.count])
        let right = Int32(ranks[(i + 1) % ranks.count])
        var before: Float = 0, after: Float = 0
        try Self.check(pn_boundary(comm, last, right, &before, left, 0))
        try Self.check(pn_boundary(comm, first, left, &after, right, 1))
        return (before, after)
    }
}

extension ProcessGroup {
    /// Transpose a row-major complex slab from split columns to split rows.
    /// Input [height, localWidth], output [localHeight, width].
    func transposeSlab(_ local: [SIMD2<Float>], height: Int, width: Int) throws -> [SIMD2<Float>] {
        guard let comm else { throw Failure.closed }
        let heights = try counts(height, on: comm)
        let widths = try counts(width, on: comm)
        guard height > 0, width > 0, heights.allSatisfy({ Int($0) == height }),
              widths.allSatisfy({ Int($0) == width }), height <= Int(Int32.max) / 2 / width
        else { throw Failure.invalidShape }
        let rows = try splitCounts(height), cols = try splitCounts(width)
        let inputCounts = try counts(local.count, on: comm)
        guard cols.indices.allSatisfy({ Int(inputCounts[$0]) == height * cols[$0] }) else { throw Failure.invalidShape }
        let send = rows.map { Int32(2 * $0 * cols[rank]) }
        let receive = cols.map { Int32(2 * $0 * rows[rank]) }
        func offsets(_ counts: [Int32]) -> [Int32] {
            var start: Int32 = 0
            return counts.map { count in defer { start += count }; return start }
        }
        let sdisp = offsets(send), rdisp = offsets(receive)
        var packed = Array(repeating: SIMD2<Float>.zero, count: rows[rank] * width)
        let status = local.withUnsafeBytes { src in packed.withUnsafeMutableBytes { dst in
            pn_exchange(comm, src.bindMemory(to: Float.self).baseAddress, send, sdisp,
                        dst.bindMemory(to: Float.self).baseAddress, receive, rdisp)
        }}
        try Self.check(status)
        var result = packed
        var column = 0
        for p in cols.indices {
            for row in 0..<rows[rank] {
                let start = Int(rdisp[p]) / 2 + row * cols[p]
                let dest = row * width + column
                result.replaceSubrange(dest..<dest+cols[p], with: packed[start..<start+cols[p]])
            }
            column += cols[p]
        }
        return result
    }
}

extension ProcessGroup {
    /// Run filesystem I/O on rank zero and relay its result or failure to all participants.
    private func rootData(_ operation: () throws -> Data) throws -> Data {
        guard let comm else { throw Failure.closed }
        var payload = Data()
        var header: [Int32] = [0, 0]
        if rank == 0 {
            do { payload = try operation() }
            catch {
                header[0] = 1
                payload = Data(String(describing: error).utf8)
            }
            header[1] = Int32(exactly: payload.count) ?? -1
        }
        try Self.check(pn_bcast_ints(comm, &header, 2))
        guard header[1] >= 0 else { throw Failure.countOverflow }
        if rank != 0 { payload = Data(count: Int(header[1])) }
        if header[1] > 0 {
            try payload.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) in
                try Self.check(pn_bcast_bytes(comm, buffer.bindMemory(to: UInt8.self).baseAddress, header[1]))
            }
        }
        guard header[0] == 0 else { throw Failure.checkpoint(String(decoding: payload, as: UTF8.self)) }
        return payload
    }

    /// Collectively commit a replicated state. Only rank zero encodes and writes the snapshot.
    public func saveCheckpoint<T: Encodable>(_ state: T, to url: URL) throws {
        _ = try rootData {
            try JSONEncoder().encode(state).write(to: url, options: .atomic)
            return Data()
        }
    }

    /// Restore the same replicated state on every rank from rank zero's filesystem.
    public func loadCheckpoint<T: Decodable>(_ type: T.Type, from url: URL) throws -> T {
        let data = try rootData { try Data(contentsOf: url) }
        return try JSONDecoder().decode(type, from: data)
    }
}
