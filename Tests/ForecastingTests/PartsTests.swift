//
//  PartsTests.swift
//  ForecastingTests
//
//  Created by David Sherlock on 2026.
//

import Foundation
import Testing
@testable import Forecasting

struct PartsTests {

    @Test func normalLevels() {
        for (p, x) in [(0.5, 0), (0.975, 1.959963984540054), (0.001, -3.090232306167813), (0.8413447460685429, 1)] {
            #expect(abs(Quantiles.normal(p) - x) < 1e-12)
        }
    }

    @Test func levelsBetweenLevels() {
        let forecast = Forecast(levels: [0.1, 0.5, 0.9], values: [[[1], [3], [4]]])
        #expect(forecast.median() == [3])
        #expect(abs(forecast.values(at: 0.3)[0] - 2) < 1e-6)
        #expect(forecast.values(at: 0.01) == [1] && forecast.values(at: 0.99) == [4])
    }

    @Test func weightedLevels() {
        let even = Quantiles.weighted(at: [0.5], samples: [3, 1, 2], weights: [1, 1, 1])
        #expect(abs(even[0] - 2) < 1e-6)
        #expect(Quantiles.weighted(at: [0.0, 1.0], samples: [3, 1, 2], weights: [1, 1, 1]) == [1, 3])
    }

    @Test func wordsBecomeNumbers() {
        let one = LabelEncoding.byTarget(past: ["a", "a", "b", nil], future: ["b", "new", nil], target: [2, 4, 9, 5])
        #expect(one.past == [Float(11.0 / 3), Float(11.0 / 3), 7, 5])
        #expect(one.future == [7, 5, 5])
        let many = LabelEncoding.byOrder(past: ["b", "a", nil], future: ["a", "new"], words: ["a", "b"])
        #expect(many.past == [1, 0, 2] && many.future?[0] == 0 && many.future?[1].isNaN == true)
    }

    @Test func trends() {
        #expect(Trend.isTrending((0..<20).map(Float.init)))
        #expect(!Trend.isTrending((0..<5).map(Float.init)))
        #expect(!Trend.isTrending((0..<40).map { Float($0 % 4) }))
        #expect(Trend.cumulate([[1, 1], [2, 2]], after: [5, .nan], median: 1)[1] == [7, 9])
    }

    @Test func scales() {
        #expect(Scaling.measure([.nan, .nan]) == RowScale(level: 0, spread: 1))
        #expect(Scaling.measure([4, 4, .nan]) == RowScale(level: 4, spread: 1e-5))
        #expect(Scaling.measure([1, 3]) == RowScale(level: 2, spread: 1))
    }

    @Test func badSeriesAreRefused() {
        func refuses(_ series: [TimeSeries]) { #expect(throws: ForecastError.self) { try SeriesPreparation.prepare(series, steps: 2, contextLength: 9) } }
        refuses([])
        refuses([TimeSeries([])])
        refuses([TimeSeries(targets: [[1, 2], [1]])])
        refuses([TimeSeries([1, 2], related: [RelatedColumn(name: "x", past: .numbers([1]))])])
        refuses([TimeSeries([1, 2], related: [RelatedColumn(name: "x", past: .numbers([1, 2]), future: .numbers([1]))])])
        refuses([TimeSeries([1, 2], related: [RelatedColumn(name: "x", past: .numbers([1, 2]), future: .labels(["a", "b"]))])])
        refuses([TimeSeries([1, 2]), TimeSeries([1, 2], related: [RelatedColumn(name: "x", past: .numbers([1, 2]))])])
    }

    @Test func badOptionsAreRefused() {
        func refuses(_ options: ForecastOptions) { #expect(throws: ForecastError.self) { try options.coveredSteps(stepsPerPass: 1024) } }
        refuses(ForecastOptions(steps: 0))
        refuses(ForecastOptions(steps: 5, contextLength: 0))
        refuses(ForecastOptions(steps: 5, batchSize: 0))
        refuses(ForecastOptions(steps: 2000, limitSteps: true))
        refuses(ForecastOptions(steps: 2000, aggregation: .sum))
        refuses(ForecastOptions(steps: 5, aggregationSteps: [1]))
        refuses(ForecastOptions(steps: 5, aggregation: .max, aggregationSteps: [5]))
        refuses(ForecastOptions(steps: 5, aggregation: .max, aggregationSteps: [1, 1]))
    }

    @Test func simpleGuesses() {
        #expect(SimpleGuess.lastValue([1, 2, .nan], steps: 2) == [2, 2])
        #expect(SimpleGuess.lastSeason([9, 1, 2], season: 2, steps: 3) == [1, 2, 1])
        #expect(SimpleGuess.lastSeason([1], season: 2, steps: 3) == nil)
    }

    @Test func aCutKnowsOnlyWhatWasKnown() {
        let series = TimeSeries([1, 2, 3, 4], related: [
            RelatedColumn(name: "known", past: .numbers([5, 6, 7, 8]), future: .numbers([9])),
            RelatedColumn(name: "past", past: .labels(["a", "b", "c", "d"]))])
        let cut = series.cut(at: 2, steps: 2)
        #expect(cut.targets == [[1, 2]])
        #expect(cut.related[0] == RelatedColumn(name: "known", past: .numbers([5, 6]), future: .numbers([7, 8])))
        #expect(cut.related[1] == RelatedColumn(name: "past", past: .labels(["a", "b"])))
    }
}
