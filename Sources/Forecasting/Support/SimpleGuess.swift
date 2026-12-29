//
//  SimpleGuess.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// The guesses any forecast has to beat.
public enum SimpleGuess {

    /// Nothing changes: the last known value, again and again.
    public static func lastValue(_ past: [Float], steps: Int) -> [Float] {
        [Float](repeating: past.last(where: \.isFinite) ?? .nan, count: steps)
    }

    /// The same as last time: yesterday's hours, last week's days, last year's months.
    public static func lastSeason(_ past: [Float], season: Int, steps: Int) -> [Float]? {
        guard season > 1, past.count >= season else { return nil }
        let last = Array(past.suffix(season))
        return (0..<steps).map { last[$0 % season] }
    }

    /// How far a guess was out, on average, over the steps where the truth is known.
    static func errors(_ guess: [Float], _ truth: [Float]) -> [Float] {
        zip(guess, truth).compactMap { $0.isFinite && $1.isFinite ? abs($0 - $1) : nil }
    }
}
