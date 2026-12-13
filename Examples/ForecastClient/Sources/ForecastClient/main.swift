import AppleSiliconPhysics
import Foundation

let args = CommandLine.arguments
guard args.count == 7 else {
    FileHandle.standardError.write(Data("Usage: ForecastClient CATALOG SHA256 CACHE INPUT.f32 VARIABLE OUTPUT.f32\n".utf8))
    exit(2)
}
let catalog = try PhysicsModelCatalog(manifest: URL(fileURLWithPath: args[1]), expectedSHA256: args[2])
let forecast = try FourCastNetForecast(catalog: catalog, cache: URL(fileURLWithPath: args[3]))
let input = try Data(contentsOf: URL(fileURLWithPath: args[4]), options: .mappedIfSafe)
guard input.count == 26 * 720 * 1440 * 4 else { throw CocoaError(.fileReadCorruptFile) }
let values = input.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
let field = try forecast.forecast(values, variable: args[5])
try field.values.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: args[6]), options: .atomic) }
print("\(args[5]) [\(field.unit)], +6 h, 720 × 1440")
