import Foundation

/// Deterministic reflected patches with uniform overlap averaging, in NVIDIA's (tileX,tileY,batch) order.
public struct GridPatching2D {
    public let height, width, patchHeight, patchWidth: Int
    public let overlapCounts: [Int]
    public var patchCount: Int { extraction.origins.count }
    private let padding: Int, extraction: RandomPatching2D
    private let reflectedRows, reflectedColumns: [Int]
    public enum Failure: Error { case invalidGeometry, invalidShape }

    public init(height: Int, width: Int, patchHeight: Int, patchWidth: Int, overlap: Int = 0, boundary: Int = 0) throws {
        func axis(_ n: Int, _ p: Int) throws -> (origins: [Int], reflected: [Int], counts: [Int]) {
            guard n > 0, p > 0, overlap >= 0, boundary >= 0, boundary < n, p > overlap,
                  boundary <= (p - overlap - 1)/2 else { throw Failure.invalidGeometry }
            let stride = p - overlap - boundary
            let last = ((n-1)/stride)*stride
            let (extent, overflow) = last.addingReportingOverflow(p)
            guard !overflow, extent-n < n, extent <= Int.max-boundary else { throw Failure.invalidGeometry }
            let origins = Array(Swift.stride(from: 0, through: last, by: stride))
            let reflected = (0..<(extent+boundary)).map { i -> Int in
                let c = i - boundary
                return c < 0 ? -c : (c >= n ? n-1-(c-n+1) : c)
            }
            var counts = Array(repeating: 0, count: n)
            for start in origins {
                for i in max(0,start-boundary)..<min(n,start-boundary+p) { counts[i] += 1 }
            }
            return (origins, reflected, counts)
        }
        let y = try axis(height, patchHeight), x = try axis(width, patchWidth)
        self.height = height
        self.width = width
        self.patchHeight = patchHeight
        self.patchWidth = patchWidth
        padding = boundary
        reflectedRows = y.reflected
        reflectedColumns = x.reflected
        extraction = try RandomPatching2D(height: y.reflected.count, width: x.reflected.count,
            patchHeight: patchHeight, patchWidth: patchWidth,
            origins: x.origins.flatMap { col in y.origins.map { SIMD2($0,col) } })
        overlapCounts = y.counts.flatMap { count in x.counts.map { $0 * count } }
    }

    public var globalIndices: [Int] {
        var result = [Int]()
        for o in extraction.origins {
            for axis in 0..<2 {
                for y in 0..<patchHeight {
                    for x in 0..<patchWidth {
                        result.append(axis == 0 ? reflectedRows[o.x+y] : reflectedColumns[o.y+x])
                    }
                }
            }
        }
        return result
    }

    public func apply(_ field: [Float], batch: Int, additional: RandomPatching2D.AdditionalField? = nil) throws -> [Float] {
        let sites = height*width
        guard batch > 0, field.count.isMultiple(of: batch), (field.count/batch).isMultiple(of: sites)
        else { throw Failure.invalidShape }
        var padded = [Float]()
        for plane in 0..<(field.count/sites) {
            for y in reflectedRows {
                let offset = (plane*height+y)*width
                for x in reflectedColumns { padded.append(field[offset+x]) }
            }
        }
        return try extraction.apply(padded, batch: batch, additional: additional)
    }

    public func fuse(_ patches: [Float], batch: Int) throws -> [Float] {
        let tile = patchHeight*patchWidth, sites = width*height
        guard batch > 0, patches.count.isMultiple(of: patchCount),
              (patches.count/patchCount).isMultiple(of: batch),
              (patches.count/patchCount/batch).isMultiple(of: tile) else { throw Failure.invalidShape }
        let planes = patches.count/patchCount/tile
        var output = Array(repeating: Float.zero, count: planes*sites)
        forInteriorSites { p, local, site in
            for plane in 0..<planes { output[plane*sites+site] += patches[(p*planes+plane)*tile+local] }
        }
        return output.indices.map { output[$0] / Float(overlapCounts[$0 % sites]) }
    }

    private func forInteriorSites(_ visit: (Int, Int, Int) -> Void) {
        for (p,o) in extraction.origins.enumerated() {
            for dy in 0..<patchHeight {
                let y = o.x + dy - padding
                guard (0..<height).contains(y) else { continue }
                for dx in 0..<patchWidth {
                    let x = o.y + dx - padding
                    guard (0..<width).contains(x) else { continue }
                    visit(p, dy*patchWidth+dx, y*width+x)
                }
            }
        }
    }

    public func fuseBackward(_ gradient: [Float], batch: Int) throws -> [Float] {
        let tile = patchHeight*patchWidth, sites = height*width
        guard batch > 0, gradient.count.isMultiple(of: batch), (gradient.count/batch).isMultiple(of: sites)
        else { throw Failure.invalidShape }
        let planes = gradient.count/sites
        guard planes <= Int.max/tile/patchCount else { throw Failure.invalidShape }
        var result = Array(repeating: Float.zero, count: patchCount*planes*tile)
        forInteriorSites { p, local, site in
            for plane in 0..<planes {
                result[(p*planes+plane)*tile+local] = gradient[plane*sites+site] / Float(overlapCounts[site])
            }
        }
        return result
    }

    public func applyBackward(_ gradient: [Float], batch: Int, channels: Int,
                              additional: RandomPatching2D.AdditionalField? = nil)
        throws -> (field: [Float], additional: [Float]) {
        let padded = try extraction.applyBackward(gradient, batch: batch, channels: channels, additional: additional)
        var field = Array(repeating: Float.zero, count: batch*channels*height*width)
        var i = 0
        for plane in 0..<batch*channels {
            for y in reflectedRows {
                let offset = (plane*height+y)*width
                for x in reflectedColumns {
                    field[offset+x] += padded.field[i]
                    i += 1
                }
            }
        }
        return (field,padded.additional)
    }
}
