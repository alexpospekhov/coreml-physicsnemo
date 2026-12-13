// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PhysicalAIStudio",
    platforms: [
        .macOS(.v14)
    ],
    dependencies: [.package(name: "AppleSiliconPhysics", path: "../SwiftPackage")],
    targets: [
        .executableTarget(
            name: "PhysicalAIStudio",
            dependencies: [.product(name: "AppleSiliconPhysics", package: "AppleSiliconPhysics")],
            path: "Sources"
        )
    ]
)
