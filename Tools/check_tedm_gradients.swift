import Foundation

struct Case: Decodable {
    let clean, condition, fieldNormal, levelNormal, chiSquare: [Float]
    let origins: [[Int]]
    let ph, pw: Int
    let includeMean,patched: Bool
    let cotangent: [Float]
}
let controls = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var rows = [[String:[Float]]]()
for c in controls {
    let plan = try RandomPatching2D(height: 5, width: 7, patchHeight: c.ph, patchWidth: c.pw,
                                    origins: c.origins.map { SIMD2($0[0],$0[1]) })
    let op = try StudentTResidualLoss(includeRegressionMean: c.includeMean)
    let draws = StudentTResidualLoss.Draws(logSigmaNormal: c.levelNormal, fieldNormal: c.fieldNormal, chiSquare: c.chiSquare)
    var row: [String: [Float]] = c.patched ? ["index":plan.globalIndices.map(Float.init)] : [:]
    var parameters = Array(repeating: Float.zero, count: 4)
    let result = try op.gradients(clean: c.clean, lowResolution: c.condition, batch: 2, sites: 35,
        patching: c.patched ? plan : nil, draws: draws, cotangent: c.cotangent,
        regression: { low in
            (low.map { $0 * 0.25 }, { gradient in
                parameters[0] = zip(gradient,low).reduce(0) { $0 + $1.0 * $1.1 }
                return gradient.map { $0 * 0.25 }
            })
        }, denoise: { noisy, condition, times in
            row["condition"] = condition
            row["noisy"] = noisy
            let sites = c.ph*c.pw, channels = condition.count/noisy.count
            var sums = Array(repeating: Float.zero,count: noisy.count)
            for i in noisy.indices {
                for ch in 0..<channels { sums[i] += condition[(i/sites*channels+ch)*sites+i%sites] }
            }
            let value = noisy.indices.map { noisy[$0]*0.25 + sums[$0]*0.5 + times[$0/sites]*0.125 }
            return (value, { gradient in
                var dc = Array(repeating: Float.zero,count: condition.count)
                for i in gradient.indices {
                    parameters[1] += gradient[i]*noisy[i]
                    parameters[2] += gradient[i]*sums[i]
                    parameters[3] += gradient[i]*times[i/sites]
                    for ch in 0..<channels { dc[(i/sites*channels+ch)*sites+i%sites] = gradient[i]*0.5 }
                }
                return (gradient.map { $0*0.25 }, dc)
            })
        })
    row["loss"] = result.loss
    row["cleanGrad"] = result.clean
    row["coarseGrad"] = result.lowResolution
    row["paramGrad"] = parameters
    rows.append(row)
}
print(String(decoding: try JSONEncoder().encode(rows), as: UTF8.self))
