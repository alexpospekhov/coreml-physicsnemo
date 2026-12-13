import MLX

/// Neighbor transport for the 12 faces of the PhysicsNeMo HEALPix grid.
/// Equatorial corner diagonals interpolate two source sites with equal weights.
public struct HEALPixHalo {
    public let side, padding: Int
    public let sourceA, sourceB: MLXArray
    private let blended: MLXArray

    public init(side n: Int, padding p: Int) throws {
        guard n>0,p>0,p<=n,n<=Int(Int32.max)/12/n else {throw TrainingError("Invalid HEALPix face extent or halo")}
        let width=n+2*p
        guard width<=Int(Int32.max)/12/width else {throw TrainingError("HEALPix halo exceeds Int32 indexing")}
        func site(_ face:Int,_ y:Int,_ x:Int,_ rotation:Int=0)->Int32 {
            let row,col:Int
            switch rotation {
            case 1: (row,col)=(x,n-1-y)
            case -1: (row,col)=(n-1-x,y)
            case 2: (row,col)=(n-1-y,n-1-x)
            default: (row,col)=(y,x)
            }
            return Int32((face*n+row)*n+col)
        }
        var a=[Int32](),b=[Int32]()
        a.reserveCapacity(12*width*width);b.reserveCapacity(12*width*width)
        for f in 0..<12 {
            let q=f%4,prev=(q+3)%4,next=(q+1)%4,opposite=(q+2)%4
            for y in -p..<(n+p) {
                for x in -p..<(n+p) {
                    let yy=(y+n)%n,xx=(x+n)%n
                    var first:Int32,second:Int32?
                    if y>=0 && y<n && x>=0 && x<n {first=site(f,y,x)}
                    else if f<4 {
                        if x<0 {
                            if y<0 {first=site(opposite,yy,xx,2)}
                            else if y>=n {first=site(prev,yy,xx)}
                            else {first=site(prev,yy,xx,-1)}
                        } else if x>=n {
                            first=site(y<0 ? next : (y>=n ? 8+q : 4+next),yy,xx)
                        } else {first=y<0 ? site(next,yy,xx,1) : site(4+q,yy,xx)}
                    } else if f<8 {
                        if x<0 && y<0 {
                            let i = -y-1,j = -x-1
                            if i>j {first=site(q,n-1-i,i-j-1)}
                            else if j>i {first=site(prev,j-i-1,n-1-j)}
                            else {first=site(q,n-1-i,0);second=site(prev,0,n-1-i)}
                        } else if x>=n && y>=n {
                            let i=y-n,j=x-n
                            if i>j {first=site(8+prev,i,n-i+j)}
                            else if j>i {first=site(8+q,n-j+i,j)}
                            else {first=site(8+prev,i,n-1);second=site(8+q,n-1,i)}
                        } else if x<0 {first=site(y>=n ? 4+prev : prev,yy,xx)}
                        else if x>=n {first=site(y<0 ? 4+next : 8+q,yy,xx)}
                        else {first=site(y<0 ? q : 8+prev,yy,xx)}
                    } else {
                        if x<0 {first=site(y<0 ? q : (y>=n ? 8+prev : 4+q),yy,xx)}
                        else if x>=n {
                            if y<0 {first=site(8+next,yy,xx)}
                            else if y>=n {first=site(8+opposite,yy,xx,2)}
                            else {first=site(8+next,yy,xx,-1)}
                        } else {first=y<0 ? site(4+next,yy,xx) : site(8+prev,yy,xx,1)}
                    }
                    a.append(first);b.append(second ?? first)
                }
            }
        }
        side=n;padding=p;sourceA=MLXArray(a);sourceB=MLXArray(b)
        blended=(sourceA .!= sourceB).reshaped([1,-1,1])
    }

    /// Folded [B*12,C,S,S] input and output. Gather and corner interpolation are differentiable.
    public func callAsFunction(_ x:MLXArray) throws -> MLXArray {
        guard x.ndim==4,x.dim(0).isMultiple(of:12),x.dim(1)>0,x.dim(2)==side,x.dim(3)==side,x.dtype == .float32 else {
            throw TrainingError("Expected a folded FP32 HEALPix grid")
        }
        let b=x.dim(0)/12,c=x.dim(1),w=side+2*padding
        let flat=x.transposed(0,2,3,1).reshaped([b,12*side*side,c])
        let left=flat.take(sourceA,axis:1),right=flat.take(sourceB,axis:1)
        return which(blended,0.5*left+0.5*right,left).reshaped([b*12,w,w,c]).transposed(0,3,1,2)
    }
}
