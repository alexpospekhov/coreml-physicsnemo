import Foundation

struct Control: Decodable {
    let clean, coarse, fieldNormal, levelNormal, chiSquare: [Float]
    let nu: Int
    let includeMean: Bool
}
let controls = try JSONDecoder().decode([Control].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var results = [[String: [Float]]]()
for c in controls {
    let op = try StudentTResidualLoss(degreesOfFreedom: c.nu, includeRegressionMean: c.includeMean)
    let draws = StudentTResidualLoss.Draws(logSigmaNormal: c.levelNormal, fieldNormal: c.fieldNormal, chiSquare: c.chiSquare)
    let n = try op.noise(batch: 2, count: c.clean.count, draws: draws)
    var seen = [Float]()
    let loss = try op.evaluate(clean: c.clean, lowResolution: c.coarse, batch: 2, sites: 6, draws: draws,
        regression: { zero, low in
            zero.indices.map { i in low[(i/12)*6+i%6] * 0.75 + Float((i%12)/6) * 0.125 }
        }, denoise: { noisy, condition, sigma in
            seen = condition
            return noisy.indices.map { i in
                noisy[i] * 0.25 + condition[(i/12)*(condition.count/2)+i%6] * 0.5 + sigma[i/12] * 0.125
            }
        })
    results.append(["noise": n.field, "sigma": n.sigma, "weight": n.weight, "condition": seen, "loss": loss])
}
print(String(decoding: try JSONEncoder().encode(results), as: UTF8.self))
