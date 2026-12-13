import Foundation

private typealias XYZ = SIMD3<Float>

private func length(_ v: XYZ) -> Float { sqrt(v.x*v.x + v.y*v.y + v.z*v.z) }

/// A spatial hash on unit-sphere coordinates. Search spheres cover every intersecting bin.
private struct SphereIndex {
    let points: [XYZ]
    let width: Double
    let bins: [SIMD3<Int32>: [Int32]]

    init(_ points: [XYZ], spacing: Float) {
        self.points = points
        self.width = Double(spacing)
        var bins = [SIMD3<Int32>: [Int32]]()
        for (id, p) in points.enumerated() {
            bins[Self.cell(p, Double(spacing)), default: []].append(Int32(id))
        }
        self.bins = bins
    }

    private static func cell(_ p: XYZ, _ width: Double) -> SIMD3<Int32> {
        SIMD3(Int32(floor(Double(p.x)/width)), Int32(floor(Double(p.y)/width)), Int32(floor(Double(p.z)/width)))
    }

    func nearest(to p: XYZ, radius: Double, limit: Int) -> [Int32] {
        let c = Self.cell(p,width), reach = Int32(ceil(radius / width))
        var best = [(id: Int32, distance: Double)]()
        for x in (c.x-reach)...(c.x+reach) {
            for y in (c.y-reach)...(c.y+reach) {
                for z in (c.z-reach)...(c.z+reach) {
                    guard let bucket = bins[SIMD3(x,y,z)] else { continue }
                    for id in bucket {
                        let v = points[Int(id)]
                        let dx = Double(p.x)-Double(v.x), dy = Double(p.y)-Double(v.y), dz = Double(p.z)-Double(v.z)
                        let distance = dx*dx + dy*dy + dz*dz
                        guard distance <= radius*radius else { continue }
                        let i = best.firstIndex { distance < $0.distance || (distance == $0.distance && id < $0.id) } ?? best.count
                        if i < limit {
                            best.insert((id,distance), at: i)
                            if best.count > limit { best.removeLast() }
                        }
                    }
                }
            }
        }
        return best.map(\.id)
    }
}

public struct GraphCastEdges: Encodable {
    public let senders, receivers: [Int32]
    public let features: [SIMD4<Float>]

    fileprivate init(_ senders: [Int32], _ receivers: [Int32], from sources: [XYZ], to destinations: [XYZ]) throws {
        self.senders = senders
        self.receivers = receivers
        let tau = Float(2 * Double.pi)
        let rotations = destinations.map { p -> SIMD4<Float> in
            let lon = atan2(p.y,p.x), lat = asin(p.z)
            let azimuth = lon >= 0 ? tau-lon : -lon
            let polar = lat >= 0 ? lat : tau+lat
            return SIMD4(cos(azimuth),sin(azimuth),cos(polar),sin(polar))
        }
        func rotate(_ p: XYZ, _ t: SIMD4<Float>) -> XYZ {
            let x = t.x*p.x - t.y*p.y
            return XYZ(t.z*x + t.w*p.z, t.y*p.x + t.x*p.y, -t.w*x + t.z*p.z)
        }
        var local = [SIMD4<Float>]()
        local.reserveCapacity(senders.count)
        var maxLength: Float = 0
        for (source, target) in zip(senders, receivers) {
            let t = rotations[Int(target)]
            let d = rotate(sources[Int(source)],t) - rotate(destinations[Int(target)],t)
            let norm = length(d)
            maxLength = max(maxLength,norm)
            local.append(SIMD4(d.x,d.y,d.z,norm))
        }
        guard maxLength.isFinite && maxLength > 0 else { throw MeshError("No nonzero edges to normalize in GraphCast relation") }
        for i in local.indices { local[i] /= maxLength }
        self.features = local
    }
}

/// Static mesh processor and directed encoder/decoder relations for the pinned PyG GraphCast model.
public struct GraphCastGeometry: Encodable {
    public let sphere: GraphCastSphere
    public let gridPositions: [SIMD3<Float>]
    public let meshNodeFeatures: [SIMD3<Float>]
    public let mesh, gridToMesh, meshToGrid: GraphCastEdges
    public let decoderFaces: [Int32]

    /// Local coordinates are latitude, longitude in degrees in model input order.
    public init(gridDegrees: [SIMD2<Float>], refinements: Int, multimesh: Bool = true,
                decoderFaceOverrides: [Int:Int32] = [:]) throws {
        let pi = Float(Double.pi)
        guard !gridDegrees.isEmpty, gridDegrees.count <= Int(Int32.max)/3,
              gridDegrees.allSatisfy({ $0.x.isFinite && ($0.y*pi).isFinite && abs($0.x) <= 90 }) else {
            throw MeshError("Invalid GraphCast latitude/longitude input")
        }
        let grid = gridDegrees.map { loc -> XYZ in
            let lat = loc.x * pi / 180, lon = loc.y * pi / 180
            return XYZ(cos(lat)*cos(lon),cos(lat)*sin(lon),sin(lat))
        }
        let sphere = try GraphCastSphere(refinements: refinements)
        let vertices = sphere.vertices, finest = sphere.levels[refinements]
        let faces = multimesh ? sphere.levels.flatMap { $0 } : finest
        var row = Array(repeating: Set<Int32>(), count: vertices.count)
        for f in faces {
            row[Int(f.x)].formUnion([f.y,f.z])
            row[Int(f.y)].formUnion([f.x,f.z])
            row[Int(f.z)].formUnion([f.x,f.y])
        }
        var src = [Int32](), dst = [Int32]()
        for (i, ids) in row.enumerated() {
            let ordered = ids.sorted()
            src.append(contentsOf: repeatElement(Int32(i),count: ordered.count))
            dst.append(contentsOf: ordered)
        }
        let mesh = try GraphCastEdges(src,dst,from: vertices,to: vertices)
        var longest: Float = 0
        for f in finest {
            let a = vertices[Int(f.x)], b = vertices[Int(f.y)], c = vertices[Int(f.z)]
            longest = max(longest,length(a-b),length(b-c),length(c-a))
        }
        let vertexIndex = SphereIndex(vertices,spacing: longest)
        let centers = faces.map { f in (vertices[Int(f.x)]+vertices[Int(f.y)]+vertices[Int(f.z)])/3 }
        guard decoderFaceOverrides.allSatisfy({ grid.indices.contains($0.key) && centers.indices.contains(Int($0.value)) }) else {
            throw MeshError("GraphCast decoder tie references an invalid vertex or face")
        }
        let faceIndex = SphereIndex(centers,spacing: longest)
        var encoderSrc = [Int32](), encoderDst = [Int32]()
        var decoderSrc = [Int32](), decoderDst = [Int32](), chosen = [Int32]()
        decoderSrc.reserveCapacity(grid.count*3)
        decoderDst.reserveCapacity(grid.count*3)
        for (i,p) in grid.enumerated() {
            let ids = vertexIndex.nearest(to: p,radius: Double(0.6*longest),limit: 4)
            encoderSrc.append(contentsOf: repeatElement(Int32(i),count: ids.count))
            encoderDst.append(contentsOf: ids)
            var radius = Double(longest)
            var closest = faceIndex.nearest(to: p,radius: radius,limit: 1)
            while closest.isEmpty {
                radius *= 2
                closest = faceIndex.nearest(to: p,radius: radius,limit: 1)
            }
            var selected = closest[0]
            if let pinned = decoderFaceOverrides[i] {
                // A reference nearest-neighbor backend may break geometric ties differently.
                // Only allow face choices within four millionths of a unit-sphere chord.
                let nearestDistance = length(centers[Int(selected)] - p)
                guard abs(length(centers[Int(pinned)] - p) - nearestDistance) <= 4e-6 else {
                    throw MeshError("Pinned decoder face is outside the nearest-face tolerance")
                }
                selected = pinned
            }
            let face = faces[Int(selected)]
            chosen.append(selected)
            decoderSrc.append(contentsOf: [face.x,face.y,face.z])
            decoderDst.append(contentsOf: repeatElement(Int32(i),count: 3))
        }
        self.sphere = sphere
        gridPositions = grid
        self.mesh = mesh
        decoderFaces = chosen
        gridToMesh = try GraphCastEdges(encoderSrc,encoderDst,from: grid,to: vertices)
        meshToGrid = try GraphCastEdges(decoderSrc,decoderDst,from: vertices,to: grid)
        meshNodeFeatures = vertices.map { p in
            // PhysicsNeMo 2.1.1 calls xyz2latlon in degree mode before constructing these three features.
            let lat = asin(p.z) * 180 / pi, lon = atan2(p.y,p.x) * 180 / pi
            return XYZ(cos(lat),sin(lon),cos(lon))
        }
    }

    /// True entries exclude attention. Paths of length 1 through maximumHops are visible.
    public func attentionMask(maximumHops: Int) throws -> [[Bool]]? {
        guard maximumHops >= 0 else { throw MeshError("Negative graph attention distance") }
        if maximumHops == 0 { return nil }
        var neighbors = Array(repeating: [Int](),count: sphere.vertices.count)
        for (a,b) in zip(mesh.senders,mesh.receivers) { neighbors[Int(a)].append(Int(b)) }
        return neighbors.indices.map { start in
            var visible = Set(neighbors[start]), frontier = visible
            for _ in 1..<maximumHops {
                var next = Set<Int>()
                for node in frontier { next.formUnion(neighbors[node]) }
                next.subtract(visible)
                visible.formUnion(next)
                if next.isEmpty { break }
                frontier = next
            }
            return neighbors.indices.map { !visible.contains($0) }
        }
    }
}
