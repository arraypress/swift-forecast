//
//  ColumnValues.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// The values of a related column.
public enum ColumnValues: Sendable, Equatable {
    /// Numbers; `.nan` where one is missing.
    case numbers([Float])
    /// Words, such as the day of the week or a promotion's name; `nil` where one is missing.
    case labels([String?])
}
