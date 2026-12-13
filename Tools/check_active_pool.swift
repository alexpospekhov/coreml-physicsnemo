import Foundation

struct Case: Decodable {
    let coordinates: [[Float]]
    let initial: [Int]
    let datasetID: String
}
let args = CommandLine.arguments
let fixture = try JSONDecoder().decode(Case.self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
let checkpoint = URL(fileURLWithPath: args[2])
let mode = args[3]
var pool = try mode == "resume"
    ? ActiveLearningPool(checkpoint: checkpoint, datasetID: fixture.datasetID)
    : ActiveLearningPool(datasetID: fixture.datasetID, count: fixture.coordinates.count, trainingIDs: fixture.initial)
if mode == "resume" {
    precondition(pool.pendingIDs?.count == 5 && pool.completedRounds == 0)
    try pool.appendLabeled(pool.pendingIDs!)
}
while pool.completedRounds < 3 {
    let round = pool.completedRounds
    try pool.acquireUncertain(limit: 7) { ids in
        ids.map { id in
            let xy = fixture.coordinates[id]
            return xy[0] * 0.75 - xy[1] * 0.5 + Float(round) * 0.125
        }
    }
    if mode == "interrupt" {
        try pool.appendLabeled(Array(pool.pendingIDs!.prefix(2)))
        try pool.save(to: checkpoint)
        break
    }
    try pool.appendLabeled(pool.pendingIDs!)
}
print(String(decoding: try JSONEncoder().encode(pool.trainingIDs), as: UTF8.self))
