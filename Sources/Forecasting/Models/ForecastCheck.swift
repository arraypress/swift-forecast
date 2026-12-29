//
//  ForecastCheck.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// How forecasts of the recent past compare with what then happened.
public struct ForecastCheck: Sendable, Equatable {
    /// How many stretches of the past were forecast, and how many steps each.
    public let stretches: Int
    public let steps: Int
    /// How far out the forecast was, on average, in the series' own units.
    public let error: Float
    /// The same for guessing that nothing changes.
    public let lastValueError: Float
    /// The same for guessing a repeat of last season; `nil` where there is no season.
    public let lastSeasonError: Float?
    /// How much of the truth fell between the 0.1 and 0.9 levels: 0.8, if the range is right.
    public let insideRange: Float
}
