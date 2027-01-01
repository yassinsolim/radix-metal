// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "RadixMetal",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "RadixMetalCore", targets: ["RadixMetalCore"]),
        .executable(name: "radix-metal-cli", targets: ["radix-metal-cli"]),
    ],
    targets: [
        // Copied rather than processed: the MSL is compiled at run time, or ahead of time by
        // Scripts/build-metallib.sh.
        .target(name: "RadixMetalShaders", resources: [.copy("Shaders")]),
        .target(name: "RadixMetalCore", dependencies: ["RadixMetalShaders"]),
        .executableTarget(name: "radix-metal-cli", dependencies: ["RadixMetalCore"]),
        .testTarget(name: "RadixMetalTests", dependencies: ["RadixMetalCore", "RadixMetalShaders"]),
    ]
)
