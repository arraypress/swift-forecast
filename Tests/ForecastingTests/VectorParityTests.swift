//
//  VectorParityTests.swift
//  ForecastingTests
//
//  Created by David Sherlock on 2026.
//

import Foundation
import Testing
@testable import Forecasting

/// The same vectors as the authors' own program, recorded by `Tools/reference_vectors.py` in `FORECAST_VECTORS`.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["FORECAST_VECTORS"] != nil))
struct VectorParityTests {

    struct Recorded: Decodable {
        struct One: Decodable { let input: [[Float?]]; let vectors: [[[Float]]]; let level, spread: [Float] }
        let together: [One]
    }

    @Test func matchesTheOriginal() async throws {
        let environment = ProcessInfo.processInfo.environment
        let data = try #require(FileManager.default.contents(atPath: environment["FORECAST_VECTORS"] ?? ""))
        let recorded = try JSONDecoder().decode(Recorded.self, from: data).together
        let forecaster = try Forecaster(folder: URL(filePath: environment["FORECAST_WEIGHTS"] ?? ""))
        let ours = try await forecaster.vectors(of: recorded.map { TimeSeries(targets: $0.input.map { $0.map { $0 ?? .nan } }) })
        #expect(ours.count == recorded.count && recorded.count >= 3)
        for (index, (mine, theirs)) in zip(ours, recorded).enumerated() {
            for row in theirs.vectors.indices {
                // Theirs also lists the empty patches that pad a short series to its batch.
                let length = (theirs.input[row].count + 15) / 16 + 2
                #expect(mine.vectors[row].count == length)
                let a = mine.vectors[row].flatMap { $0 }, b = theirs.vectors[row].suffix(length).flatMap { $0 }
                let size = (b.map { $0 * $0 }.reduce(0, +) / Float(b.count)).squareRoot()
                let worst = (zip(a, b).map { abs($0 - $1) }.max() ?? .infinity) / size
                print("vectors \(index).\(row): worst difference \(worst) of their size")
                #expect(a.count == b.count && worst < 1e-3)
                #expect(abs(mine.level[row] - theirs.level[row]) <= 1e-4 * abs(theirs.level[row]) + 1e-5)
                #expect(abs(mine.spread[row] - theirs.spread[row]) <= 1e-4 * theirs.spread[row])
            }
        }
        await #expect(throws: ForecastError.self) { try await forecaster.vectors(of: [TimeSeries([1, 2], statements: [Statement("a.", kind: .jump)])]) }
    }
}
