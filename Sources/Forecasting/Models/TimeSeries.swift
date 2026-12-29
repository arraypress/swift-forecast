//
//  TimeSeries.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// A history to forecast, with evenly spaced steps, oldest first.
public struct TimeSeries: Sendable, Equatable {

    /// One or more columns of the same length, forecast together; `.nan` where a value is missing.
    public var targets: [[Float]]
    public var related: [RelatedColumn]

    public init(targets: [[Float]], related: [RelatedColumn] = []) {
        self.targets = targets
        self.related = related
    }

    public init(_ values: [Float], related: [RelatedColumn] = []) {
        self.init(targets: [values], related: related)
    }
}
