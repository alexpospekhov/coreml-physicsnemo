// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "DenseClient",
    platforms: [.macOS(.v14)],
    dependencies: [.package(name: "PhysicsNeMoTraining", path: "../../Training")],
    targets: [
        .executableTarget(name: "DenseClient", dependencies: [
            .product(name: "PhysicsNeMoTraining", package: "PhysicsNeMoTraining")
        ])
    ]
)
