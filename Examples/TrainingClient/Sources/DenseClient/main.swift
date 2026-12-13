import Foundation
import PhysicsNeMoTraining

struct Start: Decodable {
    let model: FullyConnected
    let optimizer: AdamConfiguration
    let seed: UInt64
    let parameters, buffers: [String: FloatTensor]?
    let sourceRandomState: Data?
}
struct Batch: Decodable {
    let input, target: FloatTensor
}

func file(_ path: String) -> URL { URL(fileURLWithPath: path) }
func read<T: Decodable>(_ type: T.Type, _ path: String) throws -> T {
    try JSONDecoder().decode(type, from: Data(contentsOf: file(path)))
}

do {
    let args = Array(CommandLine.arguments.dropFirst())
    switch (args.first, args.count) {
    case ("init", 3):
        let cfg = try read(Start.self, args[1])
        let trainer = try DenseTraining(model: cfg.model, optimizer: cfg.optimizer,
                                       seed: cfg.seed, parameters: cfg.parameters, buffers: cfg.buffers,
                                       sourceRandomState: cfg.sourceRandomState)
        try trainer.checkpoint.save(to: file(args[2]))
    case ("step", 5):
        var trainer = try DenseTraining(checkpoint: .load(from: file(args[1])))
        let batch = try read(Batch.self, args[2])
        let result = try trainer.step(input: batch.input, target: batch.target)
        try JSONEncoder().encode(result).write(to: file(args[4]), options: .atomic)
        try trainer.checkpoint.save(to: file(args[3]))
    case ("predict", 4):
        var trainer = try DenseTraining(checkpoint: .load(from: file(args[1])))
        trainer.train(false)
        let output = try trainer.predict(read(FloatTensor.self, args[2]))
        try JSONEncoder().encode(output).write(to: file(args[3]), options: .atomic)
    default:
        print("DenseClient init CONFIG CHECKPOINT | step CHECKPOINT BATCH NEXT RECEIPT | predict CHECKPOINT INPUT OUTPUT")
        exit(2)
    }
} catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}
