import Foundation

struct Fixture: Decodable {
    let xy: [[Float]], labels: [Float], datasetID: String
}
struct Learner: Codable {
    var weights: [Float] = [0.75, -0.5, 0.125]
    var velocity: [Float] = [0, 0, 0]
    var updates = 0
    var measured: [Float] = []
    func logit(_ xy: [Float]) -> Float { weights[0] * xy[0] + weights[1] * xy[1] + weights[2] }
}
let args = CommandLine.arguments
let data = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
let file = URL(fileURLWithPath: args[2])
let pool = try ActiveLearningPool(datasetID: data.datasetID, count: data.labels.count, trainingIDs: [4, 2, 17])
var driver = try args[3] == "resume" ? ActiveLearningDriver<Learner>(checkpoint: file, datasetID: data.datasetID)
                                      : ActiveLearningDriver(pool: pool, payload: Learner())
var advances = 0
while driver.pool.completedRounds < 3 && advances < Int(args[4])! {
    try driver.advance(train: { learner, ids in
        var gradient: [Float] = [0, 0, 0]
        for id in ids {
            let xy = data.xy[id]
            let residual = (1 / (1 + exp(-learner.logit(xy))) - data.labels[id]) / Float(ids.count)
            gradient[0] += residual * xy[0]
            gradient[1] += residual * xy[1]
            gradient[2] += residual
        }
        for j in gradient.indices {
            learner.velocity[j] = 0.8 * learner.velocity[j] + gradient[j]
            learner.weights[j] -= 0.1 * learner.velocity[j]
        }
        learner.updates += 1
        return learner.updates.isMultiple(of: 2)
    }, measure: { learner, ids in
        let correct = ids.filter { (learner.logit(data.xy[$0]) >= 0) == (data.labels[$0] == 1) }
        learner.measured.append(Float(correct.count) / Float(ids.count))
    }, query: { learner, ids in
        try ActiveLearningPool.uncertainIDs(ids, limit: 7, logits: ids.map { learner.logit(data.xy[$0]) })
    }, label: { _, ids in Array(ids.prefix(2)) })
    advances += 1
}
try driver.save(to: file)
