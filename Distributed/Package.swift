// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PhysicsNeMoDistributed",
    platforms: [.macOS(.v14)],
    products: [.library(name: "PhysicsNeMoDistributed", targets: ["PhysicsNeMoDistributed"])],
    targets: [
        .systemLibrary(name: "COpenMPI", pkgConfig: "ompi"),
        .target(name: "PhysicsNeMoDistributed", dependencies: ["COpenMPI"])
    ])
