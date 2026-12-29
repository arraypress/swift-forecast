//
//  ForecastCheck+Verdict.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

extension ForecastCheck {

    /// The better of the simple guesses.
    public var simpleError: Float { min(lastValueError, lastSeasonError ?? .infinity) }

    /// The forecast was nearer the truth than every simple guess.
    public var beatsSimpleGuesses: Bool { error < simpleError }
}
