import Foundation
import MLX

/// Window axes are latitude/longitude or level/latitude/longitude, with channels last.
public struct EarthWindows {
    public let resolution, window, shift: [Int]
    public let tokenCount, windowTypes, longitudeWindows: Int
    public let positionIndex: MLXArray
    public let biasRows: Int

    public init(resolution: [Int], window: [Int], shift: [Int]) throws {
        let rank=resolution.count
        guard (2...3).contains(rank), window.count==rank, shift.count==rank else {
            throw TrainingError("Expected matching 2-D or 3-D earth-window axes")
        }
        for axis in resolution.indices {
            guard resolution[axis]>0,window[axis]>0,resolution[axis].isMultiple(of:window[axis]),
                  shift[axis]>=0,shift[axis]<window[axis] else {
                throw TrainingError("Window must tile the resolution and contain its shift")
            }
        }
        func product(_ dims:[Int]) throws -> Int {
            var value=1
            for n in dims {
                guard value<=Int(Int32.max)/n else { throw TrainingError("Earth-window index exceeds Int32 range") }
                value *= n
            }
            return value
        }
        _=try product(resolution)
        let p=rank==3 ? window[0] : 1,h=window[rank-2],w=window[rank-1]
        let count=try product(window)
        _=try product([count,count])
        let rows=try product([p,p,h,h,2*w-1])
        var index=[Int32]();index.reserveCapacity(count*count)
        for query in 0..<count {
            let qz=query/(h*w),qy=query/w%h,qx=query%w
            for key in 0..<count {
                let kz=key/(h*w),ky=key/w%h,kx=key%w
                let pair=((qz+kz*p)*h*h + qy+ky*h)*(2*w-1)+qx-kx+w-1
                index.append(Int32(pair))
            }
        }
        self.resolution=resolution;self.window=window;self.shift=shift;tokenCount=count;biasRows=rows
        longitudeWindows=resolution[rank-1]/w
        windowTypes=zip(resolution.dropLast(),window.dropLast()).reduce(1) { $0*($1.0/$1.1) }
        positionIndex=MLXArray(index,[count,count])
    }

    public func partition(_ x: MLXArray) throws -> MLXArray {
        guard x.ndim==resolution.count+2,Array(x.shape.dropFirst().dropLast())==resolution else {
            throw TrainingError("Earth-window partition input differs from its grid")
        }
        let b=x.dim(0),c=x.dim(-1),l=longitudeWindows
        if resolution.count==2 {
            let h=window[0],w=window[1]
            return x.reshaped([b,windowTypes,h,l,w,c]).transposed(0,3,1,2,4,5)
                .reshaped([b*l,windowTypes,h,w,c])
        }
        let p=window[0],h=window[1],w=window[2]
        return x.reshaped([b,resolution[0]/p,p,resolution[1]/h,h,l,w,c]).transposed(0,5,1,3,2,4,6,7)
            .reshaped([b*l,windowTypes,p,h,w,c])
    }

    public func reverse(_ x: MLXArray) throws -> MLXArray {
        guard x.ndim==window.count+3,x.dim(1)==windowTypes,x.dim(0).isMultiple(of:longitudeWindows),
              Array(x.shape.dropFirst(2).dropLast())==window else { throw TrainingError("Invalid partitioned earth-window tensor") }
        let b=x.dim(0)/longitudeWindows,c=x.dim(-1)
        if resolution.count==2 {
            return x.reshaped([b,longitudeWindows,windowTypes,window[0],window[1],c]).transposed(0,2,3,1,4,5)
                .reshaped([b]+resolution+[c])
        }
        return x.reshaped([b,longitudeWindows,resolution[0]/window[0],resolution[1]/window[1]]+window+[c])
            .transposed(0,2,4,3,5,1,6,7).reshaped([b]+resolution+[c])
    }

    /// Longitude labels use the extended grid before cropping, matching the periodic seam.
    public func attentionMask() throws -> MLXArray? {
        guard shift.contains(where: { $0 != 0 }) else {return nil}
        var labels=MLXArray(Int32(0))
        for i in resolution.indices {
            let n=resolution[i],s=shift[i],extended=n+(i==resolution.count-1 ? s : 0)
            let values=(0..<n).map { j -> Int32 in
                if s==0 {return 2} // The final Python slice starts at -0.
                return j<extended-window[i] ? 0 : (j<extended-s ? 1 : 2)
            }
            var dims=Array(repeating:1,count:resolution.count+2);dims[i+1]=n
            labels=labels*3+MLXArray(values,dims)
        }
        let windows=try partition(labels).reshaped([longitudeWindows,windowTypes,tokenCount])
        return which(windows.expandedDimensions(axis:2) .== windows.expandedDimensions(axis:3),
                     MLXArray(Float(0)),MLXArray(Float(-100)))
    }
}
