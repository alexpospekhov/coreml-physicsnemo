import Foundation

struct Case: Decodable {
    let timesteps, channels: Int
    let x, w, probe: [Float]
    let gamma: [Float]?
}
let controls = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var answers = [[String: [Float]]]()
for c in controls {
    let net = try DPOTTimeAggregator(timesteps: c.timesteps, channels: c.channels, weights: c.w, gamma: c.gamma)
    let back = try net.backward(c.x, cotangent: c.probe)
    var row = ["inputGradient": back.input, "weightGradient": back.weights, "output": try net.forward(c.x)]
    row["gammaGradient"] = back.gamma
    answers.append(row)
}
print(String(decoding: try JSONEncoder().encode(answers), as: UTF8.self))
