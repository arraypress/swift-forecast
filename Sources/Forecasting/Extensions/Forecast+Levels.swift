//
//  Forecast+Levels.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

extension Forecast {

    /// One target's forecast at any level from 0 to 1: a value for every step.
    /// Levels the model was not trained at are read between its nearest two.
    public func values(at level: Float, target: Int = 0) -> [Float] {
        if let exact = levels.firstIndex(of: level) { return values[target][exact] }
        guard let first = values[target].first else { return [] }
        return first.indices.map { step in
            Quantiles.interpolate(at: level, levels: levels, values: values[target].map { $0[step] })
        }
    }

    /// The middle forecast: as likely to be too high as too low.
    public func median(target: Int = 0) -> [Float] { values(at: 0.5, target: target) }
}
