import MLX

struct SpatialConvolution {
    let key: String, kernel: Int, stride: Int, padding: Int, outputPadding: Int
    let input, output: Int
    let transpose, bias: Bool

    func apply(_ x: MLXArray, weights: [String:MLXArray]) -> MLXArray {
        let filter=weights[key+".weight"]!
        let order=[transpose ? 1 : 0]+Array(2..<filter.ndim)+[transpose ? 0 : 1]
        let w=filter.transposed(axes:order)
        let y: MLXArray
        switch (x.ndim,transpose) {
        case (3,false): y=conv1d(x,w,stride:stride,padding:padding)
        case (4,false): y=conv2d(x,w,stride:IntOrPair(stride),padding:IntOrPair(padding))
        case (5,false): y=conv3d(x,w,stride:IntOrTriple(stride),padding:IntOrTriple(padding))
        case (3,true): y=convTransposed1d(x,w,stride:stride,padding:padding,outputPadding:outputPadding)
        case (4,true): y=convTransposed2d(x,w,stride:IntOrPair(stride),padding:IntOrPair(padding),outputPadding:IntOrPair(outputPadding))
        default: y=convTransposed3d(x,w,stride:IntOrTriple(stride),padding:IntOrTriple(padding),outputPadding:IntOrTriple(outputPadding))
        }
        return bias ? y+weights[key+".bias"]! : y
    }
}
