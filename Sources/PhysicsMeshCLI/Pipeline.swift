import Foundation
import PhysicsNeMoMesh

struct QueryRequest: Decodable {
    let queries: [[Double]]
    let pointField, cellField: String
    let transform: [[Double]], offset: [Double]
}

struct QueryResult: Encodable {
    let nearestCell: [Int], distance: [Double]
    let samples: [String:MeshField]
    let boundaryCells: [[Int]], boundaryData: [String:MeshField]
    let transformedPoints: [[Double]]
    let pointFieldGradient: MeshField?

    init(mesh: SimplexMesh, request: QueryRequest) throws {
        guard let p = mesh.pointData[request.pointField], let c = mesh.cellData[request.cellField] else {
            throw MeshError("Requested query field unavailable")
        }
        pointFieldGradient = try [3,4].contains(mesh.verticesPerCell) ? mesh.linearGradient(of: p) : nil
        let boundary = try mesh.boundary()
        boundaryCells = boundary.cells
        boundaryData = boundary.cellData
        transformedPoints = try mesh.transformed(by: request.transform, offset: request.offset).points
        let q = request.queries, index = try MeshSpatialIndex(mesh: mesh)
        let near = try q.map { point in
            guard let hit = try index.nearestCentroid(to: point) else { throw MeshError("Empty query mesh") }
            return hit
        }
        nearestCell = near.map { $0.cell }
        distance = near.map { $0.distance }
        var sampled = [String:MeshField]()
        for (name,field,association) in [("points",p,MeshAssociation.points),("cells",c,.cells)] {
            sampled[name+"_mean"] = try index.sample(field,association:association,at:q)
            sampled[name+"_unique"] = try index.sample(field,association:association,at:q,shared:.nan)
            sampled[name+"_projected"] = try index.sample(field,association:association,at:q,projectToNearestCentroid:true)
        }
        samples = sampled
    }
}

struct BatchRequest: Decodable {
    let cases: [[String:String]]
    let seed: UInt64
    let uniformCount: Int
}

struct BatchResult: Encodable {
    let concat, stack: [String:MeshField]
    let metadata: [[String:String]]
    init(files: [String], request: BatchRequest) throws {
        guard files.count == request.cases.count else { throw MeshError("Batch metadata count mismatch") }
        var sampler = UniformPointSampler(seed: request.seed)
        var full = [[String:MeshField]](), selected = [[String:MeshField]]()
        for path in files {
            let m = try PMeshReader.load(URL(fileURLWithPath:path))
            let xyz = try MeshField(shape:[m.points.count,m.spatialDimension],values:m.points.flatMap { $0 },dtype:m.coordinateDtype)
            guard let ids = m.pointData["sourcePointID"] else { throw MeshError("Missing sourcePointID") }
            let row = ["xyz":xyz,"sourceID":ids]
            full.append(row)
            let ix = try sampler.indices(population:m.points.count,count:request.uniformCount)
            selected.append(try row.mapValues { try $0.selecting(rows:ix) })
        }
        concat = try collateFields(full,keys:["xyz","sourceID"],stack:false,batchIndexKey:"batch_idx")
        stack = try collateFields(selected,stack:true)
        metadata = request.cases
    }
}

struct MetricRequest: Decodable {
    let predicted, reference: MeshField
    let axes: [String:Int?]
    func evaluate() throws -> [String:MeshField] {
        var metrics=[String:MeshField]()
        for (label,axis) in axes {
            metrics["mse_"+label] = try predicted.meanSquaredError(to:reference,axis:axis)
            metrics["rmse_"+label] = try predicted.meanSquaredError(to:reference,axis:axis,root:true)
        }
        return metrics
    }
}
