// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PhysicsFieldClient",
    platforms: [.macOS(.v14)],
    dependencies: [.package(name: "AppleSiliconPhysics", path: "../..")],
    targets: [
        .executableTarget(
            name: "FieldClient",
            dependencies: [.product(name: "AppleSiliconPhysics", package: "AppleSiliconPhysics")])
    ]
)
