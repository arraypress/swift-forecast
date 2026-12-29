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
    /// The targets' names, for statements about one of several; may be left empty.
    public var targetNames: [String] = []
    /// What is known that the numbers do not show.
    public var statements: [Statement]

    public init(targets: [[Float]], related: [RelatedColumn] = [], statements: [Statement] = []) {
        self.targets = targets
        self.related = related
        self.statements = statements
    }

    public init(_ values: [Float], related: [RelatedColumn] = [], statements: [Statement] = []) {
        self.init(targets: [values], related: related, statements: statements)
    }
}
