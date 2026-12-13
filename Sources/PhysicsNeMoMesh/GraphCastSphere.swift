// Sphere construction adapted from DeepMind's GraphCast implementation.
// Copyright 2023 DeepMind Technologies Limited. SPDX-License-Identifier: Apache-2.0
import Foundation

/// Unit-sphere icosahedral refinements in PhysicsNeMo GraphCast vertex and face order.
public struct GraphCastSphere: Encodable {
    public let vertices: [SIMD3<Float>]
    public let levels: [[SIMD3<Int32>]]

    public init(refinements: Int) throws {
        guard refinements >= 0 else { throw MeshError("Negative icosahedron refinement level") }
        // Three COO edges per face must fit the model's signed 32-bit index space.
        var faceCount = 20
        for _ in 0..<refinements {
            guard faceCount <= Int(Int32.max) / 12 else { throw MeshError("GraphCast mesh exceeds Int32 indexing") }
            faceCount *= 4
        }
        let phi = (1 + sqrt(5.0)) / 2
        let magnitude = sqrt(1 + phi * phi)
        let tilt = (Double.pi - 2 * asin(phi / sqrt(3))) / 2
        let cosine = cos(tilt), sine = sin(tilt)
        var vertices = [SIMD3<Float>]()
        for sign in [Float(1), -1] {
            for golden in [Float(phi), -Float(phi)] {
                for v in [SIMD3(sign,golden,0),SIMD3(0,sign,golden),SIMD3(golden,0,sign)] {
                    // The reference rounds normalized vertices to FP32 before applying the rotation.
                    let x = Double(Float(Double(v.x) / magnitude))
                    let y = Float(Double(v.y) / magnitude)
                    let z = Double(Float(Double(v.z) / magnitude))
                    vertices.append(SIMD3(Float(x * cosine - z * sine),y,Float(x * sine + z * cosine)))
                }
            }
        }
        let initial: [SIMD3<Int32>] = [
            .init(0,1,2), .init(0,6,1), .init(8,0,2), .init(8,4,0), .init(3,8,2),
            .init(3,2,7), .init(7,2,1), .init(0,4,6), .init(4,11,6), .init(6,11,5),
            .init(1,5,7), .init(4,10,11), .init(4,8,10), .init(10,8,3), .init(10,3,9),
            .init(11,10,9), .init(11,9,5), .init(5,9,7), .init(9,3,7), .init(1,6,5)
        ]
        var levels = [initial]
        for i in 0..<refinements {
            var midpoints = [SIMD2<Int32>: Int32]()
            func midpoint(_ a: Int32, _ b: Int32) -> Int32 {
                let edge = SIMD2(min(a,b),max(a,b))
                if let id = midpoints[edge] { return id }
                let v = (vertices[Int(a)] + vertices[Int(b)]) * 0.5
                let length = sqrt(v.x*v.x + v.y*v.y + v.z*v.z)
                let id = Int32(vertices.count)
                vertices.append(v / length)
                midpoints[edge] = id
                return id
            }
            var children = [SIMD3<Int32>]()
            children.reserveCapacity(4 * levels[i].count)
            for f in levels[i] {
                let ab = midpoint(f.x,f.y), bc = midpoint(f.y,f.z), ca = midpoint(f.z,f.x)
                children.append(contentsOf: [.init(f.x,ab,ca),.init(ab,f.y,bc),.init(ca,bc,f.z),.init(ab,bc,ca)])
            }
            levels.append(children)
        }
        self.vertices = vertices
        self.levels = levels
    }
}
