import Foundation
import PhysicsNeMoMesh

private struct Report: Encodable {
    let points: [[Double]], cells: [[Int]]
    let pointData, cellData, globalData: [String: MeshField]
    let centroids: [[Double]], measures: [Double]
    let normals, pointNormals: [[Double]]?
    let pointCells, pointNeighbors, facetNeighbors: [[Int]]
    let cellMeans, pointMeans: [String: MeshField]
    let pointIntegrals, cellIntegrals: [String: MeshField]
    let barycentricGradients: [[[Double]]]?

    init(_ m: SimplexMesh) throws {
        points = m.points; cells = m.cells
        pointData = m.pointData; cellData = m.cellData; globalData = m.globalData
        centroids = m.centroids; measures = m.measures
        normals = try m.verticesPerCell == m.spatialDimension ? m.normals() : nil
        pointNormals = try m.verticesPerCell == m.spatialDimension && [2,3].contains(m.verticesPerCell) ? m.pointNormals() : nil
        pointCells = m.pointCells; pointNeighbors = m.pointNeighbors; facetNeighbors = m.facetNeighbors
        let p = pointData.filter { $0.value.real != nil }, c = cellData.filter { $0.value.real != nil }
        cellMeans = try p.mapValues { try m.pointMeanOnCells($0) }
        pointMeans = try c.mapValues { try m.cellMeanOnPoints($0) }
        pointIntegrals = try cells.isEmpty ? [:] : p.mapValues { try m.integrate($0, atPoints: true) }
        cellIntegrals = try cells.isEmpty ? [:] : c.mapValues { try m.integrate($0, atPoints: false) }
        barycentricGradients = try [3,4].contains(m.verticesPerCell)
            ? m.cells.indices.map { try m.barycentricGradients(cell: $0) } : nil
    }
}

private struct GraphCastRequest: Decodable {
    let gridDegrees: [SIMD2<Float>]
    let refinements, maximumHops: Int
    let multimesh: Bool
    let decoderFaceOverrides: [Int:Int32]?
}

private struct GraphCastReport: Encodable {
    let geometry: GraphCastGeometry
    let mask: [[Bool]]?
}

private struct HierarchyRequest: Decodable {
    let positions: [[Double]]
    let edges: [[Int]]
    let levels: Int
    let coordinateDtype: String

    func evaluate() throws -> BiStrideHierarchy {
        switch coordinateDtype {
        case "float64": return try BiStrideHierarchy(positions: positions, edges: edges, levels: levels)
        case "float32": return try BiStrideHierarchy(positions: positions.map { $0.map(Float.init) }, edges: edges, levels: levels)
        default: throw MeshError("Expected float32 or float64 coordinates")
        }
    }
}

private func read<T: Decodable>(_ type: T.Type, _ file: String) throws -> T {
    try JSONDecoder().decode(type, from: Data(contentsOf: URL(fileURLWithPath: file)))
}

do {
    let args = Array(CommandLine.arguments.dropFirst())
    let encoder = JSONEncoder()
    encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
    let data: Data
    switch (args.first, args.count) {
    case ("graphcast", 2):
        let q = try read(GraphCastRequest.self, args[1])
        let geometry = try GraphCastGeometry(gridDegrees: q.gridDegrees, refinements: q.refinements, multimesh: q.multimesh,
                                             decoderFaceOverrides: q.decoderFaceOverrides ?? [:])
        data = try encoder.encode(GraphCastReport(geometry: geometry, mask: geometry.attentionMask(maximumHops: q.maximumHops)))
    case ("bistride", 2):
        data = try encoder.encode(read(HierarchyRequest.self, args[1]).evaluate())
    case ("query", 3):
        let mesh = try PMeshReader.load(URL(fileURLWithPath: args[1]))
        data = try encoder.encode(QueryResult(mesh: mesh, request: read(QueryRequest.self,args[2])))
    case ("batch", 3...):
        data = try encoder.encode(BatchResult(files: Array(args.dropFirst(2)), request: read(BatchRequest.self,args[1])))
    case ("metrics", 2):
        data = try encoder.encode(read(MetricRequest.self,args[1]).evaluate())
    case (_, 1):
        data = try encoder.encode(Report(PMeshReader.load(URL(fileURLWithPath: args[0]))))
    default:
        throw MeshError("Usage: physics-mesh CASE.pmsh | query CASE.pmsh QUERIES.json | batch BATCH.json CASE.pmsh ... | metrics INPUTS.json | bistride GRAPH.json | graphcast GRID.json")
    }
    FileHandle.standardOutput.write(data)
    print()
} catch {
    FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8))
    exit(1)
}
