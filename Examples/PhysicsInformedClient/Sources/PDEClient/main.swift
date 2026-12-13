import Foundation
import MLX
import PhysicsNeMoTraining

struct Input: Decodable { let interior, wall, flux: [[Float]] }
struct State: Codable {
    let version: Int, model: String
    var step: Int
    var parameters, velocity: [Float]
    let learningRate, momentum: Float
}
struct ClientError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

func coordinates(_ rows: [[Float]]) throws -> [MLXArray] {
    guard !rows.isEmpty, rows.allSatisfy({ $0.count == 2 && $0.allSatisfy(\.isFinite) }) else {
        throw ClientError("Expected finite 2D sites")
    }
    return [MLXArray(rows.map { $0[0] }), MLXArray(rows.map { $0[1] })]
}

func equations() throws -> PointwiseEquations {
    typealias E = FieldExpression
    let x = E.name("x"), y = E.name("y"), u = E.name("u")
    let ax = E.name("a"), by = E.name("b")
    let f = x*x*x+x*y, g = y*y
    return try PointwiseEquations(coordinates:["x","y"],parameters:["a","b"],equations:[
        "u": ax*f+by*g,
        "dx": u.differentiated(by:"x"),
        "xx": E.name("dx").differentiated(by:"x"),
        "yy": u.differentiated(by:"y").differentiated(by:"y"),
        "mixed": E.name("dx").differentiated(by:"y"),
        "residual": E.name("xx")+E.name("yy") - .number(6)*x - .number(2),
        "dirichlet": u-(f+g),
        "neumann": E.name("dx") - (.number(3)+y)
    ])
}

struct Receipt: Encodable {
    let outputs: [String:[Float]]
    let loss: Float
    let gradient: [Float]
}

func run() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    guard args.count == 4, ["step","evaluate"].contains(args[0]) else {
        throw ClientError("Usage: PDEClient step|evaluate POINTS.json CHECKPOINT.json DESTINATION")
    }
    let decoder = JSONDecoder()
    let input = try decoder.decode(Input.self, from:Data(contentsOf:URL(fileURLWithPath:args[1])))
    var state = try decoder.decode(State.self, from:Data(contentsOf:URL(fileURLWithPath:args[2])))
    guard state.version == 1, state.model == "manufactured-poisson-2d",
          state.parameters.count == 2, state.velocity.count == 2, state.step >= 0, state.step < Int.max,
          (state.parameters+state.velocity).allSatisfy(\.isFinite), state.learningRate.isFinite,
          state.learningRate > 0, (0..<1).contains(state.momentum) else { throw ClientError("Invalid checkpoint") }
    let eq = try equations(), params = state.parameters.map { MLXArray($0) }
    let sites = try coordinates(input.interior), wall = try coordinates(input.wall), flux = try coordinates(input.flux)
    var out = [String:[Float]]()
    for name in ["residual","dx","xx","yy","mixed"] {
        out[name] = try eq.evaluate(name,at:sites,parameters:params).asArray(Float.self)
    }
    out["dirichlet"] = try eq.evaluate("dirichlet",at:wall,parameters:params).asArray(Float.self)
    out["neumann"] = try eq.evaluate("neumann",at:flux,parameters:params).asArray(Float.self)
    let (value,grads) = try eq.lossAndGradients([.init("residual",at:sites),.init("dirichlet",at:wall),
                                                 .init("neumann",at:flux)],parameters:params)
    let loss = value.item(Float.self), gradient = grads.map { $0.item(Float.self) }
    guard loss.isFinite, gradient.allSatisfy(\.isFinite), out.values.allSatisfy({ $0.allSatisfy(\.isFinite) }) else {
        throw ClientError("Nonfinite physics loss or derivative")
    }
    if args[0] == "step" {
        for i in params.indices {
            state.velocity[i] = state.momentum*state.velocity[i]+gradient[i]
            state.parameters[i] -= state.learningRate*state.velocity[i]
        }
        state.step += 1
    }
    let snapshot = try JSONEncoder().encode(state)
    let receipt = try JSONEncoder().encode(Receipt(outputs:out,loss:loss,gradient:gradient))
    try snapshot.write(to:URL(fileURLWithPath:args[3]),options:.atomic)
    FileHandle.standardOutput.write(receipt)
    print()
}

do { try run() } catch {
    FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8))
    exit(1)
}
