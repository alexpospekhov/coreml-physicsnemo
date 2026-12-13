import Foundation

try ProcessGroup.withWorld { group in
    var results: [String: [Float]] = [:]
    for (h,w) in [(8,10),(7,9),(2,5),(5,2)] {
        let cols = try group.splitCounts(w), start = cols.prefix(group.rank).reduce(0,+)
        var x = [Float]()
        for r in 0..<h {
            for c in start..<(start+cols[group.rank]) { x.append(Float(((r*w+c)*7) % 19 - 9)/8) }
        }
        for (name, norm) in [("ortho",FourierNormalization.ortho),("backward",.backward),("forward",.forward)] {
            let key = "\(h)_\(w)_\(name)"
            let spectrum = try group.rfft2(x, height: h, width: w, norm: norm)
            results[key+"_spectrum"] = try group.gather(spectrum.flatMap { [$0.x,$0.y] })
            // Perturb independent complex bins to exercise inverse inputs outside the forward image.
            let altered = spectrum.map { $0 + SIMD2(0.125, -0.25) }
            let restored = try group.irfft2(altered, height: h, width: w, norm: norm)
            let half = w / 2 + 1
            let rowStart = try group.splitCounts(h).prefix(group.rank).reduce(0, +)
            let cotangent = spectrum.indices.map { i -> SIMD2<Float> in
                let j = rowStart * half + i
                return SIMD2(Float((j*5)%17-8)/8, Float((j*3)%11-5)/8)
            }
            for (label, convention) in [("nvidia", FourierGradientConvention.physicsNeMo211), ("euclidean", .euclidean)] {
                let dx = try group.rfft2Backward(cotangent, height: h, width: w, norm: norm, convention: convention)
                let dg = try group.irfft2Backward(x, height: h, width: w, norm: norm, convention: convention)
                let packed = (0..<cols[group.rank]).flatMap { c in (0..<h).map { dx[$0*cols[group.rank]+c] } }
                results[key+label+"_dx"] = try group.gather(packed)
                results[key+label+"_dg"] = try group.gather(dg.flatMap { [$0.x,$0.y] })
            }
            var byColumn = [Float]()
            for c in 0..<cols[group.rank] {
                for r in 0..<h { byColumn.append(restored[r*cols[group.rank]+c]) }
            }
            results[key+"_inverse"] = try group.gather(byColumn)
        }
    }
    if group.rank == 0 {
        try JSONEncoder().encode(results).write(to: URL(fileURLWithPath: CommandLine.arguments[1]), options: .atomic)
    }
}
