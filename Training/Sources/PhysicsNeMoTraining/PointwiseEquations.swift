import Foundation
import MLX

/// A scalar expression evaluated independently at each collocation site.
public indirect enum FieldExpression {
    case name(String), number(Float)
    case sum(Self, Self), difference(Self, Self), product(Self, Self), quotient(Self, Self)
    case sine(Self), cosine(Self), exponential(Self), hyperbolicTangent(Self)
    case derivative(Self, withRespectTo: String)

    public static func + (a: Self, b: Self) -> Self { .sum(a,b) }
    public static func - (a: Self, b: Self) -> Self { .difference(a,b) }
    public static func * (a: Self, b: Self) -> Self { .product(a,b) }
    public static func / (a: Self, b: Self) -> Self { .quotient(a,b) }
    public func differentiated(by axis: String) -> Self { .derivative(self, withRespectTo: axis) }
}

public struct PhysicsConstraint {
    public let equation: String
    public let coordinates: [MLXArray]
    public let weight: Float
    public init(_ equation: String, at coordinates: [MLXArray], weight: Float = 1) {
        self.equation = equation
        self.coordinates = coordinates
        self.weight = weight
    }
}

public struct PointwiseEquations {
    /// Arguments are coordinate arrays followed by parameter arrays in declared order.
    /// A field callback must be site-local; reductions/coupling between sites change the Jacobian.
    public typealias FieldFunction = ([MLXArray]) -> MLXArray
    public let coordinateNames, parameterNames: [String]
    private let compiled: [String:FieldFunction]

    public init(coordinates: [String], parameters: [String], fields: [String:FieldFunction] = [:],
                equations: [String:FieldExpression]) throws {
        let inputs = coordinates + parameters
        let names = inputs + Array(fields.keys) + Array(equations.keys)
        guard !coordinates.isEmpty, !equations.isEmpty, names.allSatisfy({ !$0.isEmpty }),
              Set(names).count == names.count else { throw TrainingError("Duplicate or empty graph name") }
        var cache = fields
        for (i,name) in inputs.enumerated() { cache[name] = { $0[i] } }
        var visiting = Set<String>()
        func resolve(_ name: String) throws -> FieldFunction {
            if let f = cache[name] { return f }
            guard let e = equations[name] else { throw TrainingError("Unknown symbol: "+name) }
            guard visiting.insert(name).inserted else { throw TrainingError("Cyclic equation at "+name) }
            defer { visiting.remove(name) }
            let f = try compile(e)
            cache[name] = f
            return f
        }
        func compile(_ e: FieldExpression) throws -> FieldFunction {
            switch e {
            case .name(let n): return try resolve(n)
            case .number(let v):
                guard v.isFinite else { throw TrainingError("Nonfinite equation coefficient") }
                return { _ in MLXArray(v) }
            case .sum(let a,let b):
                let l = try compile(a), r = try compile(b)
                return { l($0) + r($0) }
            case .difference(let a,let b):
                let l = try compile(a), r = try compile(b)
                return { l($0) - r($0) }
            case .product(let a,let b):
                let l = try compile(a), r = try compile(b)
                return { l($0) * r($0) }
            case .quotient(let a,let b):
                let l = try compile(a), r = try compile(b)
                return { l($0) / r($0) }
            case .sine(let a):
                let f = try compile(a)
                return { sin(f($0)) }
            case .cosine(let a):
                let f = try compile(a)
                return { cos(f($0)) }
            case .exponential(let a):
                let f = try compile(a)
                return { exp(f($0)) }
            case .hyperbolicTangent(let a):
                let f = try compile(a)
                return { tanh(f($0)) }
            case .derivative(let e,let axis):
                guard let i = coordinates.firstIndex(of: axis) else {
                    throw TrainingError("Unknown differentiation coordinate: "+axis)
                }
                let expression = try compile(e)
                let derivative = grad({ (args: [MLXArray]) -> [MLXArray] in [expression(args).sum()] },
                                      argumentNumbers:[i])
                return { derivative($0)[0] }
            }
        }
        var output = [String:FieldFunction]()
        for key in equations.keys { output[key] = try resolve(key) }
        self.coordinateNames = coordinates
        self.parameterNames = parameters
        self.compiled = output
    }

    private func checked(_ name: String, _ coords: [MLXArray], _ params: [MLXArray]) throws -> FieldFunction {
        guard let f = compiled[name], coords.count == coordinateNames.count, params.count == parameterNames.count,
              let first = coords.first, first.ndim == 1, first.size > 0,
              coords.allSatisfy({ $0.shape == first.shape && $0.dtype == .float32 }),
              params.allSatisfy({ $0.dtype == .float32 }) else {
            throw TrainingError("Invalid equation inputs for "+name)
        }
        let value = f(coords+params)
        guard value.ndim == 0 || value.shape == first.shape else {
            throw TrainingError("Expected a scalar field at each site for "+name)
        }
        return f
    }

    public func evaluate(_ name: String, at coords: [MLXArray], parameters: [MLXArray]) throws -> MLXArray {
        let f = try checked(name,coords,parameters)
        return f(coords+parameters) + MLXArray.zeros(like: coords[0])
    }

    /// Sum of per-constraint mean-square residuals; sample counts may differ by constraint.
    public func lossAndGradients(_ terms: [PhysicsConstraint], parameters: [MLXArray]) throws
        -> (loss: MLXArray, gradients: [MLXArray]) {
        guard !terms.isEmpty, !parameters.isEmpty else { throw TrainingError("Missing constraints or parameters") }
        let functions = try terms.map { term in
            guard term.weight.isFinite, term.weight >= 0 else { throw TrainingError("Invalid constraint weight") }
            return try checked(term.equation,term.coordinates,parameters)
        }
        let loss: ([MLXArray]) -> [MLXArray] = { params in
            var total = MLXArray(Float(0))
            for (term,f) in zip(terms,functions) {
                let residual = f(term.coordinates+params)
                total = total + term.weight*square(residual).mean()
            }
            return [total]
        }
        let (values,gradients) = valueAndGrad(loss, argumentNumbers:Array(parameters.indices))(parameters)
        return (values[0],gradients)
    }
}
