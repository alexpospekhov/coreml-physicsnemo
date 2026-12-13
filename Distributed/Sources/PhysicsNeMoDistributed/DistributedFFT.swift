import Foundation

public enum FourierNormalization: Int { case ortho, forward, backward }

/// PhysicsNeMo 2.1.1 custom backward, or the Euclidean adjoint used by torch.fft autograd.
public enum FourierGradientConvention: Int { case physicsNeMo211, euclidean }

private extension FourierNormalization {
    var adjoint: Self {
        switch self {
        case .ortho: return .ortho
        case .forward: return .backward
        case .backward: return .forward
        }
    }
}

/// Decimation in time, with direct transforms for prime factors.
private func transform(_ x: [SIMD2<Float>], inverse: Bool) -> [SIMD2<Float>] {
    let n = x.count
    guard n > 1 else { return x }
    var radix = 2
    while radix <= n / radix && n % radix != 0 { radix += 1 }
    if n % radix != 0 { radix = n }
    let span = n / radix
    let branches = (0..<radix).map { r in
        transform((0..<span).map { x[$0 * radix + r] }, inverse: inverse)
    }
    let roots = (0..<n).map { j -> SIMD2<Float> in
        let angle = (inverse ? 2.0 : -2.0) * Double.pi * Double(j) / Double(n)
        return SIMD2(Float(cos(angle)), Float(sin(angle)))
    }
    return (0..<n).map { k in
        var sum = SIMD2<Float>.zero
        for r in 0..<radix {
            let z = branches[r][k % span], w = roots[(r * k) % n]
            sum += SIMD2(z.x*w.x - z.y*w.y, z.x*w.y + z.y*w.x)
        }
        return sum
    }
}

extension ProcessGroup {
    private func checkFFT(_ height: Int, _ width: Int, _ localCount: Int, inverse: Bool,
                          normalization: FourierNormalization) throws -> (rows: Int, cols: Int) {
        let valid = height > 0 && width > 0 && height <= Int(Int32.max) / 2 / width
        let configuration = normalization.rawValue * 2 + (inverse ? 1 : 0)
        guard try agreed(height), try agreed(width), try agreed(configuration), valid else { throw Failure.invalidShape }
        let rows = try splitCounts(height)[rank], cols = try splitCounts(width)[rank]
        let expected = inverse ? rows * (width / 2 + 1) : height * cols
        guard try sum([localCount == expected ? 0 : 1])[0] == 0 else { throw Failure.invalidShape }
        return (rows, cols)
    }

    private func scale(_ n: Int, _ norm: FourierNormalization, inverse: Bool) -> Float {
        if norm == .ortho { return 1 / sqrt(Float(n)) }
        return (inverse ? norm == .backward : norm == .forward) ? 1 / Float(n) : 1
    }

    public func rfft2(_ local: [Float], height h: Int, width w: Int,
                      norm: FourierNormalization = .ortho) throws -> [SIMD2<Float>] {
        let (rows, cols) = try checkFFT(h, w, local.count, inverse: false, normalization: norm)
        var vertical = Array(repeating: SIMD2<Float>.zero, count: local.count)
        for c in 0..<cols {
            let line = transform((0..<h).map { SIMD2(local[$0*cols+c], 0) }, inverse: false)
            for r in 0..<h { vertical[r*cols+c] = line[r] }
        }
        let horizontal = try transposeSlab(vertical, height: h, width: w)
        let factor = scale(h*w, norm, inverse: false)
        return (0..<rows).flatMap { r in
            transform(Array(horizontal[r*w..<(r+1)*w]), inverse: false).prefix(w/2+1).map { $0 * factor }
        }
    }

    public func irfft2(_ spectrum: [SIMD2<Float>], height h: Int, width w: Int,
                       norm: FourierNormalization = .ortho) throws -> [Float] {
        try inverseHalfSpectrum(spectrum, height: h, width: w, norm: norm, mirrorInterior: true)
    }

    /// Pull a distributed half-spectrum cotangent back to the real input's column slabs.
    public func rfft2Backward(_ gradient: [SIMD2<Float>], height h: Int, width w: Int,
                              norm: FourierNormalization = .ortho,
                              convention: FourierGradientConvention = .physicsNeMo211) throws -> [Float] {
        guard try agreed(convention.rawValue) else { throw Failure.invalidShape }
        return try inverseHalfSpectrum(gradient, height: h, width: w,
            norm: convention == .euclidean ? norm.adjoint : norm, mirrorInterior: false)
    }

    /// Pull a real-space cotangent back to the input's distributed complex spectrum.
    public func irfft2Backward(_ gradient: [Float], height h: Int, width w: Int,
                               norm: FourierNormalization = .ortho,
                               convention: FourierGradientConvention = .physicsNeMo211) throws -> [SIMD2<Float>] {
        guard try agreed(convention.rawValue) else { throw Failure.invalidShape }
        var bins = try rfft2(gradient, height: h, width: w, norm: convention == .euclidean ? norm.adjoint : norm)
        if convention == .euclidean {
            for i in bins.indices {
                let k = i % (w / 2 + 1)
                if k != 0 && 2 * k != w { bins[i] *= 2 }
            }
        }
        return bins
    }

    private func inverseHalfSpectrum(_ spectrum: [SIMD2<Float>], height h: Int, width w: Int,
                                     norm: FourierNormalization, mirrorInterior: Bool) throws -> [Float] {
        let (rows, cols) = try checkFFT(h, w, spectrum.count, inverse: true, normalization: norm)
        var byColumn = Array(repeating: SIMD2<Float>.zero, count: rows*w)
        let half = w/2+1
        for r in 0..<rows {
            // Taking the real part after both inverse transforms restores conjugate partners.
            var line = Array(repeating: SIMD2<Float>.zero, count: w)
            for k in 0..<half {
                line[k] = spectrum[r*half+k] * (mirrorInterior && k != 0 && 2*k != w ? 2 : 1)
            }
            let inverse = transform(line, inverse: true)
            for c in 0..<w { byColumn[c*rows+r] = inverse[c] }
        }
        let byRow = try transposeSlab(byColumn, height: w, width: h)
        let factor = scale(h*w, norm, inverse: true)
        var output = Array(repeating: Float.zero, count: h*cols)
        for c in 0..<cols {
            let line = transform(Array(byRow[c*h..<(c+1)*h]), inverse: true)
            for r in 0..<h { output[r*cols+c] = line[r].x * factor }
        }
        return output
    }
}
