import Foundation

/// Bi-stride graph hierarchy. Each retained ID addresses the preceding level.
public struct BiStrideHierarchy: Encodable {
    public let edges: [[[Int]]]
    public let retained: [[Int]]

    /// Input edges are directed COO rows [senders, receivers]. Coordinates select a seed per cluster.
    public init<T: BinaryFloatingPoint>(positions: [[T]], edges: [[Int]], levels: Int) throws {
        guard levels >= 0, let dimension = positions.first?.count, dimension > 0,
              positions.allSatisfy({ $0.count == dimension && $0.allSatisfy(\.isFinite) }),
              edges.count == 2, edges[0].count == edges[1].count,
              edges.allSatisfy({ $0.allSatisfy(positions.indices.contains) }) else {
            throw MeshError("Invalid bi-stride graph dimensions, coordinates or edge indices")
        }
        var coordinates = positions
        var graphs = [edges]
        var selections = [[Int]]()
        for _ in 0..<levels {
            let current = graphs[graphs.count - 1]
            var neighbors = Array(repeating: [Int](), count: coordinates.count)
            for (sender, receiver) in zip(current[0], current[1]) {
                neighbors[sender].append(receiver)
            }
            let selected = Self.select(coordinates, neighbors: neighbors)
            graphs.append(Self.pool(neighbors, keeping: selected))
            selections.append(selected)
            coordinates = selected.map { coordinates[$0] }
        }
        self.edges = graphs
        self.retained = selections
    }

    private static func distances(from start: Int, in neighbors: [[Int]]) -> [Int: Int] {
        var depth = [start: 0]
        var queue = [start]
        var head = 0
        while head < queue.count {
            let node = queue[head]
            head += 1
            let nextDepth = depth[node]! + 1
            for next in neighbors[node] where depth[next] == nil {
                depth[next] = nextDepth
                queue.append(next)
            }
        }
        return depth
    }

    private static func select<T: BinaryFloatingPoint>(_ positions: [[T]], neighbors: [[Int]]) -> [Int] {
        var assigned = Set<Int>()
        var retained = Set<Int>()
        for root in positions.indices where !assigned.contains(root) {
            let cluster = distances(from: root, in: neighbors).keys.filter { !assigned.contains($0) }.sorted()
            assigned.formUnion(cluster)
            var center = Array(repeating: T.zero, count: positions[root].count)
            for node in cluster {
                for axis in center.indices { center[axis] += positions[node][axis] }
            }
            center = center.map { $0 / T(cluster.count) }
            var seed = root
            var bestDistance = T.infinity
            for node in cluster {
                var sum = T.zero
                for axis in center.indices {
                    let delta = positions[node][axis] - center[axis]
                    sum += delta * delta
                }
                let distance = sum.squareRoot()
                if distance < bestDistance { seed = node; bestDistance = distance }
            }
            // The original searches the directed graph again from the geometric seed.
            let byNode = distances(from: seed, in: neighbors)
            var even = [Int](), odd = [Int]()
            for (node, depth) in byNode {
                if depth.isMultiple(of: 2) { even.append(node) } else { odd.append(node) }
            }
            retained.formUnion(odd.isEmpty || even.count <= odd.count ? even : odd)
        }
        return retained.sorted()
    }

    private static func pool(_ neighbors: [[Int]], keeping ids: [Int]) -> [[Int]] {
        let newID = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        var senders = [Int](), receivers = [Int]()
        for (sender, old) in ids.enumerated() {
            // The nonzero pattern of (A + I)^2 contains paths of length one and two.
            var reachable = Set(neighbors[old])
            for via in neighbors[old] { reachable.formUnion(neighbors[via]) }
            reachable.remove(old)
            for receiver in reachable.compactMap({ newID[$0] }).sorted() {
                senders.append(sender)
                receivers.append(receiver)
            }
        }
        return [senders, receivers]
    }
}
