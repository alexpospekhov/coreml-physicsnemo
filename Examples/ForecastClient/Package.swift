// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PhysicsForecastClient",
    platforms: [.macOS("15.0")],
    dependencies: [.package(name: "AppleSiliconPhysics", path: "../..")],
    targets: [
        .executableTarget(
            name: "ForecastClient",
            dependencies: [.product(name: "AppleSiliconPhysics", package: "AppleSiliconPhysics")])
    ]
)
