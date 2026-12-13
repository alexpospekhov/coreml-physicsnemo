import Foundation
import MLX
import simd

/// Edge features of the PhysicsNeMo deforming-plate recipe in its reference and current coordinates.
public struct MeshContactFeatures {
    public let graph: HybridMeshGraph
    public let meshEdges, worldEdges: MLXArray

    public init(mesh: DirectedMeshGraph, reference: [SIMD3<Float>], current: [SIMD3<Float>],
                radius: Float, mean: SIMD4<Float>, standardDeviation: SIMD4<Float>) throws {
        guard reference.count == mesh.nodeCount, current.count == mesh.nodeCount,
              radius.isFinite, radius > 0, (radius*radius).isFinite,
              (0..<4).allSatisfy({ mean[$0].isFinite && standardDeviation[$0].isFinite && standardDeviation[$0] > 0 }),
              (reference+current).allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw TrainingError("Invalid contact coordinates, radius or normalization")
        }
        typealias Bin = SIMD3<Int64>
        var buckets = [Bin: [Int]](), keys = [Bin]()
        for (i,p) in current.enumerated() {
            func index(_ x: Float) throws -> Int64 {
                guard let k = Int64(exactly:floor(Double(x)/Double(radius))) else { throw TrainingError("Contact bin overflow") }
                return k
            }
            let key = try Bin(index(p.x),index(p.y),index(p.z))
            buckets[key, default: []].append(i); keys.append(key)
        }
        var meshPairs = Set<UInt64>()
        func pair(_ i: Int32,_ j: Int32) -> UInt64 { UInt64(UInt32(i)) << 32 | UInt64(UInt32(j)) }
        for (s,t) in zip(mesh.sources,mesh.destinations) { meshPairs.insert(pair(s,t)) }
        var sources = [Int32](), destinations = [Int32]()
        for (i,k) in keys.enumerated() {
            var neighbors = [Int32]()
            for dx: Int64 in -1...1 {
                for dy: Int64 in -1...1 {
                    for dz: Int64 in -1...1 {
                        let (bx,ox) = k.x.addingReportingOverflow(dx), (by,oy) = k.y.addingReportingOverflow(dy)
                        let (bz,oz) = k.z.addingReportingOverflow(dz)
                        guard !ox && !oy && !oz, let candidates = buckets[Bin(bx,by,bz)] else { continue }
                        for j in candidates where i != j && !meshPairs.contains(pair(Int32(i),Int32(j))) {
                            if simd_length_squared(current[i]-current[j]) <= radius*radius { neighbors.append(Int32(j)) }
                        }
                    }
                }
            }
            neighbors.sort()
            sources.append(contentsOf:repeatElement(Int32(i),count:neighbors.count))
            destinations.append(contentsOf:neighbors)
        }
        let world = try DirectedMeshGraph(nodeCount:mesh.nodeCount,sources:sources,destinations:destinations)
        self.graph = try HybridMeshGraph(mesh:mesh, world:world)
        func normalized(_ coords: [SIMD3<Float>], _ g: DirectedMeshGraph) -> MLXArray {
            var data = [Float](); data.reserveCapacity(g.sources.count*4)
            for (i,j) in zip(g.sources,g.destinations) {
                let v = coords[Int(i)]-coords[Int(j)]
                let scaled = (SIMD4(v.x,v.y,v.z,simd_length(v))-mean)/standardDeviation
                data.append(contentsOf:[scaled.x,scaled.y,scaled.z,scaled.w])
            }
            return data.isEmpty ? MLXArray.zeros([0,4]) : MLXArray(data,[g.sources.count,4])
        }
        self.meshEdges = mesh.sources.isEmpty ? MLXArray.zeros([0,8]) :
            concatenated([normalized(reference,mesh),normalized(current,mesh)],axis:1)
        let contact = normalized(current,world)
        self.worldEdges = sources.isEmpty ? MLXArray.zeros([0,8]) : concatenated([contact,contact],axis:1)
    }
}
