//
//  ParityTests.swift
//  ForecastingTests
//
//  Created by David Sherlock on 2026.
//

import Foundation
import Testing
@testable import Forecasting

/// The same forecasts as the authors' own program, recorded by `Tools/reference.py`.
///
/// Needs the weights: `FORECAST_WEIGHTS` is their folder, `FORECAST_REFERENCE` the recorded answers.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["FORECAST_WEIGHTS"] != nil))
struct ParityTests {

    static let recorded: Recorded? = {
        guard let path = ProcessInfo.processInfo.environment["FORECAST_REFERENCE"],
              let data = FileManager.default.contents(atPath: path) else { return nil }
        return try? JSONDecoder().decode(Recorded.self, from: data)
    }()
    static let forecaster: Result<Forecaster, any Error> = Result {
        try Forecaster(folder: URL(filePath: ProcessInfo.processInfo.environment["FORECAST_WEIGHTS"] ?? ""))
    }

    @Test(arguments: recorded.map { $0.cases.keys.sorted() } ?? [])
    func matchesTheOriginal(_ name: String) async throws {
        let one = try #require(Self.recorded?.cases[name])
        let ours = try await Self.forecaster.get().forecast(one.series, options: one.options.options)
        #expect(ours.count == one.forecast.count)
        for (mine, theirs) in zip(ours, one.forecast) {
            let flat = mine.values.flatMap { $0.flatMap { $0 } }
            #expect(theirs.shape == [mine.values.count, mine.levels.count, mine.values[0][0].count])
            let expected = theirs.values.map { $0 ?? .nan }
            let size = max((expected.map { $0 * $0 }.reduce(0, +) / Float(expected.count)).squareRoot(), 1e-3)
            let worst = zip(flat, expected).map { abs($0 - $1) }.max() ?? 0
            print("\(name): worst difference \(worst / size) of the forecast's size")
            #expect(flat.count == expected.count && worst / size < 1e-3)
        }
    }

    /// A weekly pattern with one day ten times too high.
    static let shop: [Float] = (0..<140).map { day in
        let usual = 50 + 20 * sinf(Float(day) * 2 * .pi / 7) + Float((day * 7919) % 11) / 5
        return day == 120 ? usual * 10 : usual
    }

    @Test func findsTheOddDay() async throws {
        let odd = try await Self.forecaster.get().unusual(TimeSeries(Self.shop), options: ForecastOptions(steps: 7), recent: 42, window: 7)
        #expect(odd[0].contains { $0.index == 120 })
        #expect(odd[0].count <= 3)
    }

    @Test func checksItself() async throws {
        let calm = Array(Self.shop.prefix(119))
        let check = try #require(try await Self.forecaster.get().check(TimeSeries(calm), options: ForecastOptions(steps: 14), season: 7))[0]
        #expect(check.stretches == 3 && check.steps == 14 && check.error < check.lastValueError)
        #expect(try await Self.forecaster.get().check(TimeSeries([1, 2, 3]), options: ForecastOptions(steps: 14), season: 7) == nil)
    }

    @Test func theAnswersWereRead() { #expect(Self.recorded?.cases.count ?? 0 >= 16) }
}

struct Recorded: Decodable {
    enum Values: Decodable {
        case numbers([Float]), labels([String])
        init(from decoder: any Decoder) throws {
            let box = try decoder.singleValueContainer()
            if let words = try? box.decode([String].self) { self = .labels(words) } else {
                self = .numbers(try box.decode([Float?].self).map { $0 ?? .nan })
            }
        }
        var column: ColumnValues {
            switch self { case .numbers(let n): .numbers(n); case .labels(let l): .labels(l) }
        }
    }
    struct Input: Decodable { let targets: [[Float?]]; let past: [String: Values]; let future: [String: Values] }
    struct Answer: Decodable { let shape: [Int]; let values: [Float?] }
    struct Options: Decodable {
        let prediction_length: Int
        let context_length: Int?
        let aggregation: String?
        let aggregation_indices: [Int]?
        let cross_learning, symmetric_averaging, trend_differencing, context_upsampling, clip_nonnegative: Bool?
        var options: ForecastOptions {
            ForecastOptions(steps: prediction_length, contextLength: context_length,
                            aggregation: aggregation.flatMap(Aggregation.init), aggregationSteps: aggregation_indices,
                            crossLearning: cross_learning ?? true, symmetricAveraging: symmetric_averaging ?? true,
                            trendDifferencing: trend_differencing ?? false, contextUpsampling: context_upsampling ?? true,
                            clipNonnegative: clip_nonnegative ?? true)
        }
    }
    struct Case: Decodable {
        let inputs: [Input]; let options: Options; let forecast: [Answer]
        var series: [TimeSeries] {
            inputs.map { input in
                TimeSeries(targets: input.targets.map { $0.map { $0 ?? .nan } }, related: input.past.map { name, past in
                    RelatedColumn(name: name, past: past.column, future: input.future[name]?.column)
                })
            }
        }
    }
    let cases: [String: Case]
}
