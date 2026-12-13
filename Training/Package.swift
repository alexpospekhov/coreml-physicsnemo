// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "PhysicsNeMoTraining",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "PhysicsNeMoTraining", targets: ["PhysicsNeMoTraining"]),
        .executable(name: "physics-backend-probe", targets: ["PhysicsBackendProbe"])
    ],
    dependencies: [
        .package(name: "AppleSiliconPhysics", path: ".."),
        .package(url: "https://github.com/ml-explore/mlx-swift.git", exact: "0.32.3")
    ],
    targets: [
        .target(name: "PhysicsNeMoTraining", dependencies: [
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "PhysicsNeMoMesh", package: "AppleSiliconPhysics")
        ]),
        .executableTarget(name: "PhysicsBackendProbe", dependencies: [
            .product(name: "MLX", package: "mlx-swift")
        ])
    ]
)
