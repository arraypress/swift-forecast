//
//  Scaling.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Putting every row on one scale.
enum Scaling {

    /// The average and standard deviation of the known values. A row that never changes has almost no spread.
    static func measure(_ row: [Float]) -> RowScale {
        let known = row.filter { !$0.isNaN }
        guard let low = known.min(), let high = known.max() else { return RowScale(level: 0, spread: 1) }
        if low == high { return RowScale(level: high, spread: 1e-5) }
        let mean = known.reduce(0.0) { $0 + Double($1) } / Double(known.count)
        let variance = known.reduce(0.0) { $0 + (Double($1) - mean) * (Double($1) - mean) } / Double(known.count)
        let spread = Float(variance.squareRoot())
        return RowScale(level: Float(mean), spread: spread == 0 ? 1e-5 : spread)
    }

    static func apply(_ value: Float, _ scale: RowScale, arcsinh: Bool) -> Float {
        let scaled = (value - scale.level) / scale.spread
        return arcsinh ? asinh(scaled) : scaled
    }

    /// What the model is told about a row's level, and about how its spread has changed lately.
    static func frame(_ row: [Float], _ scale: RowScale) -> [Float] {
        let spread = max(scale.spread, 1e-3)
        let level = scale.level
        let sign: Float = level > 0 ? 1 : level < 0 ? -1 : 0
        return [asinh(level / spread), sign * log1p(abs(level)), log(spread), scale.spread < 1e-3 ? 1 : 0]
            + recentSpreads(row, spread)
    }

    /// The spread of the whole row, its last half, quarter and eighth: standard deviations (not the whole row's,
    /// which is the scale itself) and interquartile ranges.
    private static func recentSpreads(_ row: [Float], _ spread: Float) -> [Float] {
        let length = row.firstIndex(where: \.isFinite).map { row.count - $0 } ?? 0
        return [1, 0.5, 0.25, 0.125].flatMap { fraction -> [Float] in
            let known = row.suffix(Int(Double(length) * fraction)).filter(\.isFinite).sorted()
            var deviation: Float = 0, middle: Float = 0
            if known.count >= 2 {
                let mean = known.reduce(0.0) { $0 + Double($1) } / Double(known.count)
                let squares = known.reduce(0.0) { $0 + (Double($1) - mean) * (Double($1) - mean) }
                deviation = Float((squares / Double(known.count)).squareRoot())
                middle = quantile(0.75, known) - quantile(0.25, known)
            }
            return (fraction < 1 ? [deviation, middle] : [middle]).map { log(max($0 / spread, 1e-3)) }
        }
    }

    private static func quantile(_ p: Float, _ sorted: [Float]) -> Float {
        let place = p * Float(sorted.count - 1)
        let low = Int(place), high = min(low + 1, sorted.count - 1)
        return sorted[low] + (sorted[high] - sorted[low]) * (place - Float(low))
    }
}
