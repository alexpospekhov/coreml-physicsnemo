import Foundation
import MLX
import PhysicsNeMoTraining

private struct GraphCastRequest: Decodable {
    let grid, cotangent: FloatTensor
}

func runGraphCast(_ args: [String]) throws {
    let op = args[0]
    let modelURL = URL(fileURLWithPath:args[1]), inputURL = URL(fileURLWithPath:args[2])
    let outputURL = URL(fileURLWithPath:args[3])
    if op == "graphcast-init" {
        let c = try JSONDecoder().decode(GraphCastConfiguration.self,from:Data(contentsOf:modelURL))
        guard let seed = UInt64(args[2]) else { throw Usage.invalid }
        let graph = try GraphCastFeatures(configuration:c)
        try GraphCastNetwork(configuration:c,graph:graph,seed:seed).save(to:outputURL)
        return
    }
    func readModel(_ shape: [Int]) throws -> GraphCastNetwork {
        guard shape.count == 4, shape[2] > 0, shape[3] > 0, shape[2] <= Int(Int32.max)/shape[3] else { throw Usage.invalid }
        if op.hasPrefix("graphcast-native-") { return try GraphCastNetwork(contentsOf:modelURL) }
        let source = inputURL.deletingLastPathComponent().appendingPathComponent("geometry.safetensors")
        let graph = try GraphCastFeatures(tensors:loadArrays(url:source),gridCount:shape[2]*shape[3])
        return try GraphCastNetwork(contentsOf:modelURL,graph:graph)
    }
    if op.hasSuffix("-gradient") {
        let req = try JSONDecoder().decode(GraphCastRequest.self,from:Data(contentsOf:inputURL))
        let model = try readModel(req.grid.shape)
        try model.save(to:outputURL)
        let reloaded = try GraphCastNetwork(contentsOf:outputURL,graph:model.graph)
        let result = try reloaded.pullback(req.grid,cotangent:req.cotangent)
        FileHandle.standardOutput.write(try JSONEncoder().encode(result))
    } else {
        let x = try loadArray(url:inputURL)
        let model = try readModel(x.shape)
        let y = try model(x)
        guard isFinite(y).all().item(Bool.self) else { throw Usage.nonfinite }
        // The channel-first view can have mixed strides that NPY's C/Fortran flag cannot describe.
        try save(array:y.contiguous(),url:outputURL)
    }
}
