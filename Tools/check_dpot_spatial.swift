import Foundation

struct Control: Decodable {
    let blocks,blockSize,hidden,modes,depthModes: Int
    let shape: [Int]
    let x,probe,w1,b1,w2,b2: [Float]
    let activation: String
}
let cases = try JSONDecoder().decode([Control].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var outputs = [[String:[Float]]]()
for c in cases {
    let mixer = try DPOTSpatialMixer(blocks: c.blocks, blockSize: c.blockSize, hidden: c.hidden,
        activation: DPOTSpatialMixer.Activation(rawValue: c.activation)!, w1: c.w1,b1: c.b1,w2: c.w2,b2: c.b2)
    let y = try mixer.forward(c.x,shape: c.shape,modes: c.modes,depthModes: c.depthModes)
    let back = try mixer.backward(c.x,cotangent:c.probe,shape:c.shape,modes:c.modes,depthModes:c.depthModes)
    outputs.append(["output":y,"input":back.input,"w1":back.w1,"b1":back.b1,"w2":back.w2,"b2":back.b2])
}
print(String(decoding: try JSONEncoder().encode(outputs),as: UTF8.self))
