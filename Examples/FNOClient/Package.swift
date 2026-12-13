// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "FNOClient", platforms: [.macOS(.v14)],
    dependencies: [.package(name:"PhysicsNeMoTraining",path:"../../Training"),
                   .package(url:"https://github.com/ml-explore/mlx-swift.git",exact:"0.32.3")],
    targets: [.executableTarget(name:"FNOClient",dependencies:[
        .product(name:"PhysicsNeMoTraining",package:"PhysicsNeMoTraining"),
        .product(name:"MLX",package:"mlx-swift")
    ])]
)
