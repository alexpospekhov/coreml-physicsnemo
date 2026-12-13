import CoreML
import Foundation

let args = CommandLine.arguments
let config = MLModelConfiguration()
config.computeUnits = .cpuAndGPU
let model = try MLModel(contentsOf: URL(fileURLWithPath: args[1]), configuration: config)
let sample = try JSONDecoder().decode(DrivAerSamples.self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
typealias Pack = (MLModel, DrivAerSamples, Int, Int) throws -> MLFeatureProvider
let previous: Pack = PhysicsSession.previousFeatures
let current: Pack = PhysicsSession.features
func timed(_ pack: Pack, repetitions: Int, predict: Bool) throws -> Double {
  let start = ProcessInfo.processInfo.systemUptime
  for _ in 0..<repetitions {
    try autoreleasepool {
      let input = try pack(model,sample,0,1024)
      if predict { _ = try model.prediction(from: input) }
    }
  }
  return (ProcessInfo.processInfo.systemUptime-start)*1000/Double(repetitions)
}
var checks = 0
for offset in Set([0,max(0,sample.pointIDs.count-1024)]).sorted() {
  let baseline = try previous(model,sample,offset,1024)
  let candidate = try current(model,sample,offset,1024)
  for n in baseline.featureNames {
    let a = baseline.featureValue(for:n)!.multiArrayValue!, b = candidate.featureValue(for:n)!.multiArrayValue!
    precondition(a.shape == b.shape && a.dataType == b.dataType)
    for i in 0..<a.count { precondition(a[i].floatValue.bitPattern == b[i].floatValue.bitPattern) }
    checks += a.count
  }
}
struct Row: Codable { let implementation: String; let packingMS, packingAndPredictionMS: Double }
var results = [Row]()
for fn in [previous,current] { _ = try timed(fn,repetitions:4,predict:true) }
for round in 0..<6 {
  for old in [round.isMultiple(of:2), !round.isMultiple(of:2)] {
    let fn = old ? previous : current
    let packing = try timed(fn,repetitions:100,predict:false)
    _ = try timed(fn,repetitions:8,predict:true)
    results.append(Row(implementation:old ? "previous" : "vector", packingMS:packing,
                       packingAndPredictionMS:try timed(fn,repetitions:32,predict:true)))
  }
}
struct Result: Codable {let caseID, domain: String; let elementsCompared: Int; let rows: [Row]}
let receipt = Result(caseID:sample.caseID,domain:sample.domain.rawValue,elementsCompared:checks,rows:results)
try JSONEncoder().encode(receipt).write(to:URL(fileURLWithPath:args[3]))
