//
//  Statement.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// One thing known about a series that its numbers do not show, in a sentence the model was trained to read.
///
/// The model knows a fixed set of sentence forms, and reads others poorly: ``Event`` writes the common ones.
/// Amazon's list of them all is in chronos-forecasting, `chronos3/text/prompts/v1/system.md`.
public struct Statement: Sendable, Equatable {

    public var sentence: String
    public var kind: StatementKind
    /// The column it is about; `nil` for the ones being forecast.
    public var column: String?
    /// Where it happens, first and last step: 0 is the first step ahead, -1 the last known one.
    public var episodes: [ClosedRange<Int>]
    /// The steps between repeats, for a seasonality.
    public var period: Int?
    /// Steps where a seasonality is at its low.
    public var lows: [Int]
    /// Values the sentence says the series reaches.
    public var values: [Float]
    /// The forecast is held at or above this while the statement holds.
    public var floor: Float?
    /// The forecast is held at or below this while the statement holds.
    public var ceiling: Float?

    public init(_ sentence: String, kind: StatementKind, column: String? = nil, episodes: [ClosedRange<Int>] = [],
                period: Int? = nil, lows: [Int] = [], values: [Float] = [], floor: Float? = nil, ceiling: Float? = nil) {
        self.sentence = sentence
        self.kind = kind
        self.column = column
        self.episodes = episodes
        self.period = period
        self.lows = lows
        self.values = values
        self.floor = floor
        self.ceiling = ceiling
    }
}
