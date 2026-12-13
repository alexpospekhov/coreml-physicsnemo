import Foundation
import MLX
import PhysicsNeMoTraining

struct Request: Decodable {
    let sources, destinations: [Int32]
    let nodes, edges, cotangent: FloatTensor
}
enum Usage: Error { case invalid, nonfinite }
func run() throws {
    let args=Array(CommandLine.arguments.dropFirst())
    guard args.count==5,["cpu","gpu"].contains(args[4]) else { throw Usage.invalid }
    func url(_ i: Int) -> URL { URL(fileURLWithPath:args[i]) }
    try Device.withDefaultDevice(args[4]=="cpu" ? .cpu : .gpu) {
        switch args[0] {
        case "hybrid-init","hybrid-gradient","hybrid-predict","hybrid-contact": try runHybrid(args)
        case "bistride-init","bistride-gradient","bistride-predict": try runBiStride(args)
        case "graphcast-init","graphcast-gradient","graphcast-native-gradient","graphcast-predict","graphcast-native-predict": try runGraphCast(args)
        case "init":
            let c=try JSONDecoder().decode(MeshGraphConfiguration.self,from:Data(contentsOf:url(1)))
            guard let seed=UInt64(args[2]) else { throw Usage.invalid }
            try MeshGraphNetwork(configuration:c,seed:seed).save(to:url(3))
        case "gradient":
            let model=try MeshGraphNetwork(contentsOf:url(1))
            try model.save(to:url(3))
            let restored=try MeshGraphNetwork(contentsOf:url(3))
            let q=try JSONDecoder().decode(Request.self,from:Data(contentsOf:url(2)))
            guard let n=q.nodes.shape.first else { throw Usage.invalid }
            let g=try DirectedMeshGraph(nodeCount:n,sources:q.sources,destinations:q.destinations)
            let result=try restored.pullback(nodes:q.nodes,edges:q.edges,graph:g,cotangent:q.cotangent)
            FileHandle.standardOutput.write(try JSONEncoder().encode(result))
        case "predict":
            let model=try MeshGraphNetwork(contentsOf:url(1))
            let data=try loadArrays(url:url(2))
            guard let n=data["nodes"],let e=data["edges"],let ij=data["edge_index"],
                  n.ndim==2, ij.ndim==2,ij.shape[0]==2,ij.dtype == .int32 else { throw Usage.invalid }
            let g=try DirectedMeshGraph(nodeCount:n.dim(0),sources:ij.size == 0 ? [] : ij[0].asArray(Int32.self),destinations:ij.size == 0 ? [] : ij[1].asArray(Int32.self))
            let y=try model(nodes:n,edges:e,graph:g)
            guard isFinite(y).all().item(Bool.self) else { throw Usage.nonfinite }
            try save(array:y,url:url(3))
        default: throw Usage.invalid
        }
    }
}
do { try run() } catch {
    FileHandle.standardError.write(Data((String(describing:error)+"\n").utf8));exit(1)
}
