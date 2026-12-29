//
//  StepRule.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// How far apart the steps of a series are.
public enum StepRule: Sendable, Equatable {
    case seconds(Int)
    case days(Int)
    /// Monday to Friday.
    case weekdays
    case months(Int)
}
