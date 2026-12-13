import Foundation
import MLX

/// Common parameter shapes and FP32 math for the graph-model MLPs in PhysicsNeMo.
enum GraphMLP {
    static func register(_ shapes: inout [String:[Int]], _ key: String, input: Int, hidden: Int, output: Int,
                         depth: Int, norm: Bool, splitWidth: Int? = nil) {
        func affine(_ name: String, _ inputs: Int, _ outputs: Int) {
            shapes[name+".weight"] = [outputs,inputs]
            shapes[name+".bias"] = [outputs]
        }
        var index: Int
        if let width = splitWidth {
            for suffix in ["lin_src","lin_dst","lin_efeat"] { shapes[key+"."+suffix] = [hidden,width] }
            shapes[key+".bias"] = [hidden]
            index = 1
        } else {
            affine(key+".model.0",input,hidden)
            index = 2
        }
        for _ in 1..<depth { affine(key+".model.\(index)",hidden,hidden); index += 2 }
        affine(key+".model.\(index)",hidden,output)
        if norm {
            shapes[key+".model.\(index+1).weight"] = [output]
            shapes[key+".model.\(index+1).bias"] = [output]
        }
    }

    static func validate(_ parameters: [String:MLXArray], layout: [String:[Int]]) throws {
        guard Set(layout.keys) == Set(parameters.keys) else { throw TrainingError("Incorrect graph network parameter names") }
        for (name,shape) in layout {
            guard let p = parameters[name], p.shape == shape, p.dtype == .float32, isFinite(p).all().item(Bool.self) else {
                throw TrainingError("Invalid graph network weight "+name)
            }
        }
    }

    static func initialize(layout: [String:[Int]], width: Int, seed: UInt64) -> [String:MLXArray] {
        var tensors = [String:MLXArray](), key = MLXRandom.key(seed)
        for name in layout.keys.sorted() {
            let shape = layout[name]!
            let prefix = name.split(separator:".").dropLast().joined(separator:".")
            let (next,k) = MLXRandom.split(key:key)
            key = next
            if name == "node_encoder.fourier_coeffs" {
                tensors[name] = MLXRandom.normal(shape,scale:1/sqrt(Float(shape[2]*shape[3])),key:k)
            } else if name == "node_encoder.bias" {
                tensors[name] = MLXArray.zeros(shape)
            } else if let w = layout[prefix+".weight"], w.count == 1 {
                tensors[name] = name.hasSuffix(".weight") ? MLXArray.ones(shape) : MLXArray.zeros(shape)
            } else {
                let fan = layout[prefix+".weight"]?.last ?? (3*width)
                let bound = 1/sqrt(Float(fan))
                tensors[name] = MLXRandom.uniform(-bound..<bound,shape,key:k)
            }
        }
        return tensors
    }

    static func forward(_ p: [String:MLXArray], _ x: MLXArray, _ key: String, _ depth: Int,
                        activation: MeshGraphConfiguration.Activation, norm: Bool = true, split: Bool = false) -> MLXArray {
        func linear(_ x: MLXArray,_ key: String) -> MLXArray { x.matmul(p[key+".weight"]!.transposed())+p[key+".bias"]! }
        let base = key + ".model."
        var v = activation(split ? x : linear(x,base+"0"))
        var index = split ? 1 : 2
        for _ in 1..<depth { v = activation(linear(v,base+String(index))); index += 2 }
        v = linear(v,base+String(index))
        if norm {
            let prefix = base+String(index+1)
            v = MLXFast.layerNorm(v,weight:p[prefix+".weight"],bias:p[prefix+".bias"],eps:1e-5)
        }
        return v
    }
}
