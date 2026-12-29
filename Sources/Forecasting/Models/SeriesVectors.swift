//
//  SeriesVectors.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// What the model makes of a series, before it forecasts: for comparing, grouping or training on.
public struct SeriesVectors: Sendable, Equatable {
    /// For each target, a vector for every patch of the past in order, then one that stands between past and
    /// future, then one for the patch ahead.
    public let vectors: [[[Float]]]
    /// The average each target was scaled from.
    public let level: [Float]
    /// The standard deviation each target was scaled by.
    public let spread: [Float]
}
