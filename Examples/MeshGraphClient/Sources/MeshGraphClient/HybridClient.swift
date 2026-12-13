import Foundation
import MLX
import PhysicsNeMoTraining

struct HybridRequest: Decodable {
    let nodes, meshEdges, worldEdges, cotangent: FloatTensor
    let meshSources, meshDestinations, worldSources, worldDestinations: [Int32]
}

func runHybrid(_ args: [String]) throws {
    func file(_ i: Int) -> URL { URL(fileURLWithPath: args[i]) }
    switch args[0] {
    case "hybrid-init":
        let cfg = try JSONDecoder().decode(MeshGraphConfiguration.self,from:Data(contentsOf:file(1)))
        guard let seed = UInt64(args[2]) else { throw Usage.invalid }
        try HybridMeshGraphNetwork(configuration:cfg,seed:seed).save(to:file(3))
    case "hybrid-gradient":
        let network = try HybridMeshGraphNetwork(contentsOf:file(1))
        try network.save(to:file(3))
        let model = try HybridMeshGraphNetwork(contentsOf:file(3))
        let r = try JSONDecoder().decode(HybridRequest.self,from:Data(contentsOf:file(2)))
        guard let count = r.nodes.shape.first else { throw Usage.invalid }
        let graph = try HybridMeshGraph(mesh:DirectedMeshGraph(nodeCount:count,sources:r.meshSources,destinations:r.meshDestinations),
                                        world:DirectedMeshGraph(nodeCount:count,sources:r.worldSources,destinations:r.worldDestinations))
        let out = try model.pullback(nodes:r.nodes,meshEdges:r.meshEdges,worldEdges:r.worldEdges,graph:graph,cotangent:r.cotangent)
        FileHandle.standardOutput.write(try JSONEncoder().encode(out))
    case "hybrid-contact":
        let model = try HybridMeshGraphNetwork(contentsOf:file(1))
        let data = try loadArrays(url:file(2))
        guard let n = data["nodes"], n.ndim == 2, n.dim(0) > 0,
              let ij = data["mesh_index"], ij.ndim == 2, ij.dim(0) == 2, ij.dtype == .int32,
              let rad = data["radius"], rad.shape == [], rad.dtype == .float32 else { throw Usage.invalid }
        func coords(_ key: String) throws -> [SIMD3<Float>] {
            guard let a = data[key], a.shape == [n.dim(0),3], a.dtype == .float32 else { throw Usage.invalid }
            let flat = a.asArray(Float.self)
            return stride(from:0,to:flat.count,by:3).map { SIMD3(flat[$0],flat[$0+1],flat[$0+2]) }
        }
        func vector(_ name: String) throws -> SIMD4<Float> {
            guard let v = data[name], v.shape == [4], v.dtype == .float32 else { throw Usage.invalid }
            let a = v.asArray(Float.self)
            return SIMD4(a[0],a[1],a[2],a[3])
        }
        let mesh = try DirectedMeshGraph(nodeCount:n.dim(0), sources:ij.size == 0 ? [] : ij[0].asArray(Int32.self),
                                         destinations:ij.size == 0 ? [] : ij[1].asArray(Int32.self))
        let features = try MeshContactFeatures(mesh:mesh,reference:coords("reference"),current:coords("current"),
                                               radius:rad.item(Float.self),mean:vector("mean"),standardDeviation:vector("std"))
        let y = try model(nodes:n,meshEdges:features.meshEdges,worldEdges:features.worldEdges,graph:features.graph)
        guard isFinite(y).all().item(Bool.self) else { throw Usage.nonfinite }
        let world = features.graph.world
        let index = MLXArray(world.sources+world.destinations,[2,world.sources.count])
        try save(arrays:["world_index":index,"mesh_edges":features.meshEdges,"world_edges":features.worldEdges,
                         "prediction":y],url:file(3))
    case "hybrid-predict":
        let model = try HybridMeshGraphNetwork(contentsOf:file(1))
        let data = try loadArrays(url:file(2))
        guard let n = data["nodes"],let m = data["mesh_edges"],let w = data["world_edges"],n.ndim==2 else { throw Usage.invalid }
        func edges(_ key: String) throws -> DirectedMeshGraph {
            guard let ij = data[key], ij.dtype == .int32, ij.ndim==2,ij.dim(0)==2 else { throw Usage.invalid }
            return try DirectedMeshGraph(nodeCount:n.dim(0),sources:ij.size==0 ? [] : ij[0].asArray(Int32.self),
                                         destinations:ij.size==0 ? [] : ij[1].asArray(Int32.self))
        }
        let g = try HybridMeshGraph(mesh:edges("mesh_index"), world:edges("world_index"))
        let y = try model(nodes:n,meshEdges:m,worldEdges:w,graph:g)
        guard isFinite(y).all().item(Bool.self) else { throw Usage.nonfinite }
        try save(array:y,url:file(3))
    default: throw Usage.invalid
    }
}
