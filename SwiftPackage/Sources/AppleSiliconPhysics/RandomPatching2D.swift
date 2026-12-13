import Foundation

/// Extracts NCHW fields in patch-major, then batch-major order.
public struct RandomPatching2D {
    public let height, width, patchHeight, patchWidth: Int
    public private(set) var origins: [SIMD2<Int>]
    public enum Failure: Error { case invalidShape, invalidOrigin }

    /// Coordinates are (row, column). Repeated patches are retained.
    public init(height: Int, width: Int, patchHeight: Int, patchWidth: Int, origins: [SIMD2<Int>]) throws {
        guard height > 0, width > 0, height <= Int.max / width,
              (1...height).contains(patchHeight), (1...width).contains(patchWidth) else { throw Failure.invalidShape }
        guard origins.allSatisfy({ (0...(height-patchHeight)).contains($0.x) &&
                                   (0...(width-patchWidth)).contains($0.y) }) else { throw Failure.invalidOrigin }
        self.height = height
        self.width = width
        self.patchHeight = patchHeight
        self.patchWidth = patchWidth
        self.origins = origins
    }

    public mutating func redraw<R: RandomNumberGenerator>(count: Int, using generator: inout R) throws {
        guard count >= 0 else { throw Failure.invalidShape }
        origins = (0..<count).map { _ in SIMD2(Int.random(in: 0...(height-patchHeight), using: &generator),
                                               Int.random(in: 0...(width-patchWidth), using: &generator)) }
    }

    /// Shape [patches, 2, patchHeight, patchWidth]. Shared by every batch member.
    public var globalIndices: [Int] {
        var result = [Int]()
        for o in origins {
            for axis in 0..<2 {
                for y in 0..<patchHeight {
                    for x in 0..<patchWidth { result.append(axis == 0 ? o.x + y : o.y + x) }
                }
            }
        }
        return result
    }

    public struct AdditionalField {
        public let values: [Float]
        public let height, width: Int
        public init(_ values: [Float], height: Int, width: Int) {
            self.values = values
            self.height = height
            self.width = width
        }
    }

    private func coordinate(_ i: Int, from: Int, to: Int) -> (Int, Int, Float) {
        let v = min(Float(from-1), max(0, (Float(i)+0.5) * (Float(from)/Float(to)) - 0.5))
        let lo = Int(v)
        return (lo, min(lo+1, from-1), v-Float(lo))
    }

    public func apply(_ field: [Float], batch: Int, additional: AdditionalField? = nil) throws -> [Float] {
        guard batch > 0, field.count.isMultiple(of: batch), (field.count/batch).isMultiple(of: height*width)
        else { throw Failure.invalidShape }
        let channels = (field.count/batch)/(height*width)
        var extra = Array(repeating: [Float](), count: batch)
        if let a = additional {
            guard a.height > 0, a.width > 0, a.height <= Int.max/a.width, a.values.count.isMultiple(of: batch),
                  (a.values.count/batch).isMultiple(of: a.height*a.width) else { throw Failure.invalidShape }
            let n = (a.values.count/batch)/(a.height*a.width)
            for b in 0..<batch {
                for c in 0..<n {
                    let offset = (b*n+c)*a.height*a.width
                    for y in 0..<patchHeight {
                        let (y0,y1,fy) = coordinate(y, from: a.height, to: patchHeight)
                        for x in 0..<patchWidth {
                            let (x0,x1,fx) = coordinate(x, from: a.width, to: patchWidth)
                            let top = a.values[offset+y0*a.width+x0]*(1-fx) + a.values[offset+y0*a.width+x1]*fx
                            let bottom = a.values[offset+y1*a.width+x0]*(1-fx) + a.values[offset+y1*a.width+x1]*fx
                            extra[b].append(top*(1-fy) + bottom*fy)
                        }
                    }
                }
            }
        }
        var result = [Float]()
        for o in origins {
            for b in 0..<batch {
                for c in 0..<channels {
                    for y in o.x..<o.x+patchHeight {
                        let start = ((b*channels+c)*height+y)*width+o.y
                        result.append(contentsOf: field[start..<start+patchWidth])
                    }
                }
                result.append(contentsOf: extra[b])
            }
        }
        return result
    }

    /// Reverse extraction, including the bilinear global conditioning channels.
    public func applyBackward(_ gradient: [Float], batch: Int, channels: Int, additional: AdditionalField? = nil)
        throws -> (field: [Float], additional: [Float]) {
        guard batch > 0, channels >= 0 else { throw Failure.invalidShape }
        let ah = additional?.height ?? 1, aw = additional?.width ?? 1, count = additional?.values.count ?? 0
        guard ah > 0, aw > 0, ah <= Int.max/aw, count.isMultiple(of: batch),
              (count/batch).isMultiple(of: ah*aw) else { throw Failure.invalidShape }
        let extra = count/batch/(ah*aw), tile = patchWidth*patchHeight
        func volume(_ factors: [Int]) throws -> Int {
            try factors.reduce(1) { product, value in
                let (next, overflow) = product.multipliedReportingOverflow(by: value)
                guard !overflow else { throw Failure.invalidShape }
                return next
            }
        }
        guard channels <= Int.max-extra,
              try volume([origins.count,batch,channels+extra,tile]) == gradient.count else { throw Failure.invalidShape }
        var field = Array(repeating: Float.zero, count: try volume([batch,channels,height,width]))
        var resized = Array(repeating: Float.zero, count: try volume([batch,extra,tile]))
        for (p,o) in origins.enumerated() {
            for b in 0..<batch {
                let start = (p*batch+b)*(channels+extra)*tile
                for c in 0..<channels {
                    for y in 0..<patchHeight {
                        let dst = ((b*channels+c)*height+o.x+y)*width+o.y
                        let src = start+c*tile+y*patchWidth
                        for x in 0..<patchWidth { field[dst+x] += gradient[src+x] }
                    }
                }
                for j in 0..<extra*tile { resized[b*extra*tile+j] += gradient[start+channels*tile+j] }
            }
        }
        var coarse = Array(repeating: Float.zero, count: count)
        for plane in 0..<batch*extra {
            let offset = plane*ah*aw
            for y in 0..<patchHeight {
                let (y0,y1,fy) = coordinate(y, from: ah, to: patchHeight)
                for x in 0..<patchWidth {
                    let (x0,x1,fx) = coordinate(x, from: aw, to: patchWidth)
                    let g = resized[plane*tile+y*patchWidth+x]
                    coarse[offset+y0*aw+x0] += g*(1-fy)*(1-fx)
                    coarse[offset+y0*aw+x1] += g*(1-fy)*fx
                    coarse[offset+y1*aw+x0] += g*fy*(1-fx)
                    coarse[offset+y1*aw+x1] += g*fy*fx
                }
            }
        }
        return (field,coarse)
    }
}
