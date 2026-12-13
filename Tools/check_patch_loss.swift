import Foundation

struct Case: Decodable {
    let clean, condition, fieldNormal, levelNormal, chiSquare: [Float]
    let origins: [[Int]]
    let ph, pw: Int
    let includeMean: Bool
}
let controls = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var rows = [[String:[Float]]]()
for c in controls {
    let plan = try RandomPatching2D(height: 5, width: 7, patchHeight: c.ph, patchWidth: c.pw,
                                    origins: c.origins.map { SIMD2($0[0],$0[1]) })
    let op = try StudentTResidualLoss(includeRegressionMean: c.includeMean)
    let draws = StudentTResidualLoss.Draws(logSigmaNormal: c.levelNormal, fieldNormal: c.fieldNormal, chiSquare: c.chiSquare)
    var row = ["index":plan.globalIndices.map(Float.init)]
    row["loss"] = try op.evaluate(clean: c.clean, lowResolution: c.condition, batch: 2, sites: 35, patching: plan,
                                  draws: draws, regression: { _, coarse in coarse.map { $0 * 0.25 } },
                                  denoise: { noisy, condition, times in
        row["condition"] = condition
        row["noisy"] = noisy
        let sites = c.ph * c.pw, channels = c.includeMean ? 3 : 2
        return noisy.indices.map { i in
            let b = i / sites
            return noisy[i] * 0.25 + condition[(b*channels+channels-1)*sites + i%sites] * 0.5 + times[b] * 0.125
        }
    })
    rows.append(row)
}
print(String(decoding: try JSONEncoder().encode(rows), as: UTF8.self))
