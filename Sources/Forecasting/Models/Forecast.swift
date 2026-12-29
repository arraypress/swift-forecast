//
//  Forecast.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// The likely futures of one series.
public struct Forecast: Sendable, Equatable {

    /// The levels the model answers at, rising: 0.9 is the value it expects to stay under nine times in ten.
    public let levels: [Float]
    /// `values[target][level][step]`. An aggregation has one step.
    public let values: [[[Float]]]

    public init(levels: [Float], values: [[[Float]]]) {
        self.levels = levels
        self.values = values
    }
}
