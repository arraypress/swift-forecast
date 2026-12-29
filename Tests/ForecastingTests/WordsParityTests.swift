//
//  WordsParityTests.swift
//  ForecastingTests
//
//  Created by David Sherlock on 2026.
//

import Foundation
import Testing
@testable import Forecasting

/// The same forecasts as the authors' own program when it is told things, recorded by `Tools/reference_words.py`.
///
/// Needs `FORECAST_WEIGHTS`, `FORECAST_READER` (the sentence reader's folder) and `FORECAST_WORDS`, the recorded answers.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["FORECAST_READER"] != nil))
struct WordsParityTests {

    struct Recorded: Decodable {
        struct Said: Decodable {
            let sentence: String, type: StatementKind, variate: String?, episodes: [[Int]], period_steps: Int?, lows: [Int]
            let value_hints: [Float], floor: Float?, ceiling: Float?
            var statement: Statement {
                Statement(sentence, kind: type, column: variate, episodes: episodes.map { $0[0]...$0[1] }, period: period_steps, lows: lows,
                          values: value_hints, floor: floor, ceiling: ceiling)
            }
        }
        struct Case: Decodable { let statements: [Said]; let forecast: [Float] }
        let past, steps: Int
        struct Several: Decodable { let statements: [Said]; let forecasts: [[Float]] }
        let units, price, visits: [Float]
        let pair, mixed: Several
        let cases: [String: Case]
    }

    private static let environment = ProcessInfo.processInfo.environment
    static let recorded: Recorded? = environment["FORECAST_WORDS"].flatMap(FileManager.default.contents).flatMap {
        try? JSONDecoder().decode(Recorded.self, from: $0)
    }
    static let forecaster: Result<Forecaster, any Error> = Result {
        try Forecaster(folder: URL(filePath: environment["FORECAST_WEIGHTS"] ?? ""), sentenceReader: URL(filePath: environment["FORECAST_READER"] ?? ""))
    }

    private static func series(_ recorded: Recorded, _ statements: [Statement]) -> TimeSeries {
        TimeSeries(recorded.units, related: [RelatedColumn(name: "price", past: .numbers(Array(recorded.price.prefix(recorded.past))),
                                                           future: .numbers(Array(recorded.price.suffix(recorded.steps))))], statements: statements)
    }

    @Test(arguments: recorded.map { $0.cases.keys.sorted() } ?? [])
    func matchesTheOriginal(_ name: String) async throws {
        let recorded = try #require(Self.recorded), one = try #require(recorded.cases[name])
        let ours = try await Self.forecaster.get().forecast([Self.series(recorded, one.statements.map(\.statement))],
                                                            options: ForecastOptions(steps: recorded.steps))[0]
        Self.compare(name, ours.values[0], one.forecast)
    }

    private static func compare(_ name: String, _ ours: [[Float]], _ theirs: [Float]) {
        let flat = ours.flatMap { $0 }
        let size = (theirs.map { $0 * $0 }.reduce(0, +) / Float(theirs.count)).squareRoot()
        let worst = zip(flat, theirs).map { abs($0 - $1) }.max() ?? 0
        print("\(name): worst difference \(worst / size) of the forecast's size")
        #expect(!theirs.isEmpty && flat.count == theirs.count && worst / size < 1e-3)
    }

    @Test func twoColumnsTogether() async throws {
        let recorded = try #require(Self.recorded)
        var series = TimeSeries(targets: [recorded.units, recorded.visits], statements: recorded.pair.statements.map(\.statement))
        series.targetNames = ["units", "visits"]
        let ours = try await Self.forecaster.get().forecast([series], options: ForecastOptions(steps: recorded.steps))[0]
        for (index, theirs) in recorded.pair.forecasts.enumerated() { Self.compare("pair \(index)", ours.values[index], theirs) }
    }

    @Test func onlyOneSeriesIsTold() async throws {
        let recorded = try #require(Self.recorded)
        let ours = try await Self.forecaster.get().forecast(
            [TimeSeries(recorded.units, statements: recorded.mixed.statements.map(\.statement)), TimeSeries(recorded.visits)],
            options: ForecastOptions(steps: recorded.steps))
        for (index, theirs) in recorded.mixed.forecasts.enumerated() { Self.compare("mixed \(index)", ours[index].values[0], theirs) }
    }

    /// The smallest sizes read the same sentences and follow them less closely.
    @Test(.enabled(if: !["tiny", "synth-mini"].contains { (environment["FORECAST_WEIGHTS"] ?? "").contains($0) })) func eventsAreUnderstood() async throws {
        let recorded = try #require(Self.recorded), units = recorded.units
        func told(_ event: Event) async throws -> [Float] {
            try await Self.forecaster.get().forecast([TimeSeries(units, statements: [event.statement(after: units, steps: 14)])],
                                                     options: ForecastOptions(steps: 14))[0].median()
        }
        let closed = try await told(.level(0, from: 4, until: 6))
        #expect(closed[4...6].allSatisfy { $0 < 25 } && closed[7] > 60)
        let doubled = try await told(.change(1, from: 5, until: nil))
        #expect(doubled[5...].allSatisfy { $0 > 150 } && doubled[..<5].allSatisfy { $0 < 170 })
        let peak = try await told(.peak(400, at: 8))
        #expect(peak[8] > 250 && peak[7] < 200 && peak[9] < 200)
        let slide = try await told(.drift(40, from: 0, until: 13))
        #expect(slide[13] < 110)
        #expect(try await told(.ceiling(100)).allSatisfy { $0 <= 100 })
        #expect(try await told(.floor(90)).allSatisfy { $0 >= 90 })
        print("closed", closed, "doubled", doubled, "peak", peak, "slide", slide)
    }

    @Test func theAnswersWereRead() { #expect(Self.recorded?.cases.count ?? 0 >= 10) }
}
