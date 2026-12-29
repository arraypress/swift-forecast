//
//  SpokenSeries.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// What was said about one series, laid out as the model reads it.
struct SpokenSeries {

    struct Row {
        var text: String?
        var tag: Int?
        var hints: [Float] = []
    }

    /// One for each row of numbers, then one for each statement.
    var rows: [Row]
    /// The rows of the statements themselves, across the past and the forecast.
    var markers: [[Float]]
    /// The bounds of each target at each step ahead.
    var floor: [[Float]]
    var ceiling: [[Float]]
}
