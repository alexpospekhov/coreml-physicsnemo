// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "AppleSiliconPhysics",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .visionOS(.v1)
    ],
    products: [
        .library(name: "PhysicsNeMoMesh", targets: ["PhysicsNeMoMesh"]),
        .executable(name: "physics-mesh", targets: ["PhysicsMeshCLI"]),
        .executable(name: "physicsnemo-run", targets: ["PhysicsNeMoRun"]),
        .executable(name: "PhysicalAIStudio", targets: ["StudioApp"]),
        .library(
            name: "AppleSiliconPhysics",
            targets: ["AppleSiliconPhysics"]
        ),
    ],
    targets: [
        .target(name: "PhysicsNeMoMesh"),
        .executableTarget(name: "PhysicsMeshCLI", dependencies: ["PhysicsNeMoMesh"]),
        .executableTarget(name: "PhysicsNeMoRun", dependencies: ["AppleSiliconPhysics"], path: "Sources/PhysicsNeMoRun"),
        .executableTarget(name: "StudioApp", dependencies: ["AppleSiliconPhysics"], path: "NativeApp/Sources"),
        .testTarget(name: "PhysicsRuntimeTests", dependencies: ["AppleSiliconPhysics"]),
        .target(
            name: "AppleSiliconPhysics",
            dependencies: [],
            path: "SwiftPackage/Sources/AppleSiliconPhysics"
        ),
    ]
)
