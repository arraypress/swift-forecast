// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Forecasting",
    platforms: [.macOS(.v15)],
    products: [
        // Past numbers in, a range of likely futures out: Amazon's Chronos-3
        // on the GPU. The weights are fetched separately.
        .library(name: "Forecasting", targets: ["Forecasting"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", .upToNextMajor(from: "0.32.3")),
    ],
    targets: [
        // GPU work behind `async` calls: the nonsending default stays off, or
        // the work would run on a main-actor caller's thread.
        .target(name: "Forecasting", dependencies: [.product(name: "MLX", package: "mlx-swift")]),
        .testTarget(name: "ForecastingTests",
                    dependencies: ["Forecasting", .product(name: "MLX", package: "mlx-swift")]),
    ]
)

// Swift 7's import rule, today: a file must import every module whose members
// it uses, rather than leaning on another file's imports.
for target in package.targets where target.type != .system && target.type != .binary && target.type != .plugin {
    target.swiftSettings = (target.swiftSettings ?? []) + [.enableUpcomingFeature("MemberImportVisibility")]
}
