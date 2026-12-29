//
//  PreparedSeries.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// A series as rows of numbers: the targets, then what is only known so far, then what is known ahead.
struct PreparedSeries: Sendable {
    var rows: [[Float]]
    var future: [[Float]]
    let targetCount: Int
    /// The rows' names, where they have one.
    let names: [String?]
}
