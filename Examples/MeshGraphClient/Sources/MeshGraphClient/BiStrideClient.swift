import Foundation
import MLX
import PhysicsNeMoTraining

private struct BiStrideRequest: Decodable {
    let nodes, edges, positions, cotangent: FloatTensor
    let sources, destinations: [Int32]
    let levelEdges: [[[Int32]]]
    let retained: [[Int32]]
}

func runBiStride(_ args: [String]) throws {
    func url(_ index: Int) -> URL { URL(fileURLWithPath: args[index]) }
    switch args[0] {
    case "bistride-init":
        let cfg = try JSONDecoder().decode(BiStrideConfiguration.self, from: Data(contentsOf: url(1)))
        guard let seed = UInt64(args[2]) else { throw Usage.invalid }
        try BiStrideMeshGraphNetwork(configuration: cfg, seed: seed).save(to: url(3))
    case "bistride-gradient":
        let model = try BiStrideMeshGraphNetwork(contentsOf: url(1))
        try model.save(to: url(3))
        let restored = try BiStrideMeshGraphNetwork(contentsOf: url(3))
        let q = try JSONDecoder().decode(BiStrideRequest.self, from: Data(contentsOf: url(2)))
        guard let count = q.nodes.shape.first else { throw Usage.invalid }
        let graph = try DirectedMeshGraph(nodeCount: count, sources: q.sources, destinations: q.destinations)
        let pool = try BiStridePooling(nodeCount: count, edges: q.levelEdges, retained: q.retained)
        let result = try restored.pullback(nodes: q.nodes, edges: q.edges, positions: q.positions,
            graph: graph, hierarchy: pool, cotangent: q.cotangent)
        FileHandle.standardOutput.write(try JSONEncoder().encode(result))
    case "bistride-predict":
        let model = try BiStrideMeshGraphNetwork(contentsOf: url(1))
        let data = try loadArrays(url: url(2))
        guard let n = data["nodes"], n.ndim == 2, let e = data["edges"], let pos = data["positions"] else { throw Usage.invalid }
        func connectivity(_ name: String) throws -> [[Int32]] {
            guard let v = data[name], v.ndim == 2, v.dim(0) == 2, v.dtype == .int32 else { throw Usage.invalid }
            return v.size == 0 ? [[],[]] : [v[0].asArray(Int32.self),v[1].asArray(Int32.self)]
        }
        let edge = try connectivity("edge_index")
        let g = try DirectedMeshGraph(nodeCount: n.dim(0), sources: edge[0], destinations: edge[1])
        var levels = [[[Int32]]](), retained = [[Int32]]()
        for i in 0...model.configuration.meshLevels {
            levels.append(try connectivity("level_\(i)"))
            if i < model.configuration.meshLevels {
                guard let ids = data["keep_\(i)"], ids.ndim == 1, ids.size > 0, ids.dtype == .int32 else { throw Usage.invalid }
                retained.append(ids.asArray(Int32.self))
            }
        }
        let pool = try BiStridePooling(nodeCount: n.dim(0), edges: levels, retained: retained)
        let result = try model(nodes: n, edges: e, positions: pos, graph: g, hierarchy: pool)
        guard isFinite(result).all().item(Bool.self) else { throw Usage.nonfinite }
        try save(array: result, url: url(3))
    default: throw Usage.invalid
    }
}
