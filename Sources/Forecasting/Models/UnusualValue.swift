//
//  UnusualValue.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// A value the past gave no reason to expect.
public struct UnusualValue: Sendable, Equatable {
    /// Its place in the series, from 0.
    public let index: Int
    public let value: Float
    public let expected: Float
    /// The range it fell outside.
    public let low: Float
    public let high: Float
}
