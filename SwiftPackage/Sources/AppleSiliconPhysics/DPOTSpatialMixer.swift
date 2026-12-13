import Accelerate
import Foundation

/// Complex one-dimensional transform. Accelerate plans are reused for all lines on an axis.
private final class DPOTFourierAxis {
    let length: Int
    let plan: vDSP_DFT_Setup?
    let roots: [SIMD2<Float>]
    init(_ length: Int, inverse: Bool) {
        self.length = length
        plan = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(length), inverse ? .INVERSE : .FORWARD)
        roots = plan == nil ? (0..<length).map {
            let phase = (inverse ? 2.0 : -2.0) * .pi * Double($0) / Double(length)
            return SIMD2(Float(cos(phase)), Float(sin(phase)))
        } : []
    }
    deinit { if let plan { vDSP_DFT_DestroySetup(plan) } }
    func transform(_ x: [SIMD2<Float>]) -> [SIMD2<Float>] {
        if let plan {
            var re = Array(repeating: Float.zero, count: length), im = re
            vDSP_DFT_Execute(plan, x.map(\.x), x.map(\.y), &re, &im)
            return re.indices.map { SIMD2(re[$0], im[$0]) }
        }
        return (0..<length).map { k in
            var sum = SIMD2<Float>.zero
            for j in x.indices {
                let w = roots[(k*j)%length], a = x[j]
                sum += SIMD2(a.x*w.x-a.y*w.y, a.x*w.y+a.y*w.x)
            }
            return sum
        }
    }
}

public struct DPOTSpatialMixer {
    public enum Failure: Error { case invalidShape }
    public enum Activation: String {
        case gelu, tanh, sigmoid, relu, softplus, elu, silu
        case leakyRelu = "leaky_relu"
        func derivative(_ x: Float) -> Float {
            switch self {
            case .gelu: return 0.5*(1+erf(x/sqrt(2))) + x*exp(-0.5*x*x)/sqrt(2 * Float.pi)
            case .tanh: let y = apply(x); return 1-y*y
            case .sigmoid: let y = apply(x); return y*(1-y)
            case .relu: return x > 0 ? 1 : 0
            case .leakyRelu: return x > 0 ? 1 : 0.1
            case .softplus: return x > 20 ? 1 : 1/(1+exp(-x))
            case .elu: return x >= 0 ? 1 : exp(x)
            case .silu: let y: Float = 1/(1+exp(-x)); return y*(1+x*(1-y))
            }
        }

        func apply(_ x: Float) -> Float {
            switch self {
            case .gelu: return 0.5*x*(1+erf(x/sqrt(2)))
            case .tanh: return Foundation.tanh(x)
            case .sigmoid: return 1/(1+exp(-x))
            case .relu: return max(0,x)
            case .leakyRelu: return x >= 0 ? x : 0.1*x
            case .softplus: return max(0,x)+log1p(exp(-abs(x)))
            case .elu: return x >= 0 ? x : expm1(x)
            case .silu: return x/(1+exp(-x))
            }
        }
    }

    private let blocks, blockSize, hidden, channels: Int
    private let w1, w2, b1, b2: [Float]
    private let activation: Activation

    /// Parameter arrays follow the checkpoint's [real/imaginary, block, input, output] order.
    public init(blocks: Int, blockSize: Int, hidden: Int, activation: Activation,
                w1: [Float], b1: [Float], w2: [Float], b2: [Float]) throws {
        guard blocks > 0, blockSize > 0, hidden > 0, blocks <= Int.max/2/max(hidden,blockSize),
              blocks <= Int.max/2/hidden/blockSize, b1.count == 2*blocks*hidden,
              b2.count == 2*blocks*blockSize, w1.count == b1.count*blockSize, w2.count == w1.count
        else { throw Failure.invalidShape }
        self.blocks = blocks; self.blockSize = blockSize; self.hidden = hidden
        self.channels = blocks*blockSize; self.activation = activation
        self.w1 = w1; self.w2 = w2; self.b1 = b1; self.b2 = b2
    }

    private func axes(_ array: inout [SIMD2<Float>], shape: [Int], inverse: Bool) {
        var stride = channels
        for length in shape.reversed() {
            let axis = DPOTFourierAxis(length, inverse: inverse)
            for base in Swift.stride(from: 0, to: array.count, by: length*stride) {
                for offset in 0..<stride {
                    let line = (0..<length).map { array[base+$0*stride+offset] }
                    let result = axis.transform(line)
                    for j in 0..<length { array[base+j*stride+offset] = result[j] }
                }
            }
            stride *= length
        }
    }

    private func project(_ values: [SIMD2<Float>], _ weights: [Float], _ bias: [Float], _ block: Int, _ outputs: Int) -> [SIMD2<Float>] {
        (0..<outputs).map { j in
            let bj = block*outputs+j
            var z = SIMD2(bias[bj], bias[bias.count/2+bj])
            for i in values.indices {
                let wi = (block*values.count+i)*outputs+j
                let a = values[i], re = weights[wi], im = weights[weights.count/2+wi]
                z += SIMD2(a.x*re-a.y*im,a.y*re+a.x*im)
            }
            return z
        }
    }

    private func spatialSize(input: [Float], shape: [Int], modes: Int, depthModes: Int) throws -> Int {
        guard (2...3).contains(shape.count), modes >= 0, depthModes >= 0 else { throw Failure.invalidShape }
        var sites = 1
        for length in shape {
            guard length > 0, sites <= Int.max/length else { throw Failure.invalidShape }
            sites *= length
        }
        guard sites <= Int.max/channels, input.count.isMultiple(of: sites*channels) else { throw Failure.invalidShape }
        return sites
    }

    private func retainedBlocks(sites: Int, batch: Int, shape: [Int], modes: Int, depthModes: Int,
                                visit: (Int, Int, Float) -> Void) {
        let last = shape.last!, half = last/2+1
        let kept2D = min(modes,shape[0],half)
        let limits = shape.count == 2 ? [kept2D,kept2D] : [min(modes,shape[0]),min(modes,shape[1]),min(depthModes,half)]
        for site in 0..<sites {
            var coord = site
            var keep = true
            for a in shape.indices.reversed() {
                if coord % shape[a] >= limits[a] { keep = false; break }
                coord /= shape[a]
            }
            guard keep else { continue }
            // The real part after inverse FFT reconstructs the missing conjugate half.
            let k = site % last
            let mirror: Float = k == 0 || 2*k == last ? 1 : 2
            for b in 0..<batch {
                for block in 0..<blocks {
                    let start = (b*sites+site)*channels+block*blockSize
                    visit(start, block, mirror)
                }
            }
        }
    }

    /// Input and output are batch-major and channels-last. The final spatial axis is the real FFT axis.
    public func forward(_ input: [Float], shape: [Int], modes: Int, depthModes: Int = 8) throws -> [Float] {
        let sites = try spatialSize(input: input, shape: shape, modes: modes, depthModes: depthModes)
        let factor = 1/sqrt(Float(sites))
        var spectrum = input.map { SIMD2($0,0) }
        axes(&spectrum,shape:shape,inverse:false)
        var mixed = Array(repeating: SIMD2<Float>.zero,count: input.count)
        retainedBlocks(sites: sites, batch: input.count/sites/channels, shape: shape, modes: modes, depthModes: depthModes) { start, block, mirror in
            let x = spectrum[start..<start+blockSize].map { $0*factor }
            let mid = project(x,w1,b1,block,hidden).map { SIMD2(activation.apply($0.x),activation.apply($0.y)) }
            let output = project(mid,w2,b2,block,blockSize)
            for j in output.indices { mixed[start+j] = output[j]*mirror }
        }
        axes(&mixed,shape:shape,inverse:true)
        return input.indices.map { input[$0]+mixed[$0].x*factor }
    }

    private func reverseProjection(_ values: [SIMD2<Float>], _ weights: [Float], _ block: Int,
                                   _ dy: [SIMD2<Float>], _ dw: inout [Float], _ db: inout [Float]) -> [SIMD2<Float>] {
        var dx = Array(repeating: SIMD2<Float>.zero, count: values.count)
        let halfW = weights.count/2, halfB = db.count/2
        for (j,g) in dy.enumerated() {
            let bj = block*dy.count+j
            db[bj] += g.x
            db[halfB+bj] += g.y
            for (i,a) in values.enumerated() {
                let w = (block*values.count+i)*dy.count+j
                dw[w] += a.x*g.x+a.y*g.y
                dw[halfW+w] += a.x*g.y-a.y*g.x
                dx[i] += SIMD2(weights[w]*g.x+weights[halfW+w]*g.y,
                               weights[w]*g.y-weights[halfW+w]*g.x)
            }
        }
        return dx
    }

    public func backward(_ input: [Float], cotangent: [Float], shape: [Int], modes: Int, depthModes: Int = 8)
        throws -> (input: [Float], w1: [Float], b1: [Float], w2: [Float], b2: [Float]) {
        let sites = try spatialSize(input: input, shape: shape, modes: modes, depthModes: depthModes)
        guard cotangent.count == input.count else { throw Failure.invalidShape }
        let factor = 1/sqrt(Float(sites))
        var spectrum = input.map { SIMD2($0,0) }, probe = cotangent.map { SIMD2($0,0) }
        axes(&spectrum,shape:shape,inverse:false)
        axes(&probe,shape:shape,inverse:false)
        var dx = Array(repeating: SIMD2<Float>.zero,count: input.count)
        var dw1 = Array(repeating: Float.zero,count: w1.count), db1 = Array(repeating: Float.zero,count: b1.count)
        var dw2 = Array(repeating: Float.zero,count: w2.count), db2 = Array(repeating: Float.zero,count: b2.count)
        retainedBlocks(sites: sites, batch: input.count/sites/channels, shape: shape, modes: modes, depthModes: depthModes) { start,block,mirror in
            let xs = spectrum[start..<start+blockSize].map { $0*factor }
            let pre = project(xs,w1,b1,block,hidden)
            let mid = pre.map { SIMD2(activation.apply($0.x),activation.apply($0.y)) }
            let dy = probe[start..<start+blockSize].map { $0*(factor*mirror) }
            let dm = reverseProjection(mid,w2,block,dy,&dw2,&db2)
            let dp = dm.indices.map { dm[$0] * SIMD2(activation.derivative(pre[$0].x),activation.derivative(pre[$0].y)) }
            let back = reverseProjection(xs,w1,block,dp,&dw1,&db1)
            for i in back.indices { dx[start+i] = back[i] }
        }
        axes(&dx,shape:shape,inverse:true)
        return (cotangent.indices.map { cotangent[$0]+dx[$0].x*factor },dw1,db1,dw2,db2)
    }
}
