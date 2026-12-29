//
//  Trend.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Forecasting a trending series from its step-to-step changes.
enum Trend {

    /// Close to a straight line or a running total, with enough unbroken steps to tell.
    static func isTrending(_ row: [Float], minimumFit: Double = 0.7, minimumSteps: Int = 8) -> Bool {
        let steps = zip(row.dropFirst(), row).filter { ($0 - $1).isFinite }.count
        return steps >= minimumSteps && (isLinear(row, minimumFit) || isRunningTotal(row))
    }

    /// A straight line explains at least `minimumFit` of the variance.
    static func isLinear(_ row: [Float], _ minimumFit: Double) -> Bool {
        let points = row.enumerated().filter { $0.element.isFinite }.map { (Double($0.offset), Double($0.element)) }
        guard !points.isEmpty else { return false }
        let n = Double(points.count)
        let meanX = points.reduce(0) { $0 + $1.0 } / n, meanY = points.reduce(0) { $0 + $1.1 } / n
        var xx = 0.0, xy = 0.0, yy = 0.0
        for (x, y) in points {
            xx += (x - meanX) * (x - meanX)
            xy += (x - meanX) * (y - meanY)
            yy += (y - meanY) * (y - meanY)
        }
        return yy > 0 && xy * xy / max(xx, 1e-12) >= minimumFit * yy
    }

    /// Every step goes the same way, and at least half of them move.
    static func isRunningTotal(_ row: [Float]) -> Bool {
        let seen = row.filter(\.isFinite)
        let steps = zip(seen.dropFirst(), seen).map { $0 - $1 }
        let moving = steps.filter { $0 != 0 }.count
        return (steps.allSatisfy { $0 >= 0 } || steps.allSatisfy { $0 <= 0 }) && moving * 2 >= steps.count
    }

    /// The change at every step; the first is unknown.
    static func difference(_ row: [Float]) -> [Float] {
        row.isEmpty ? [] : [.nan] + zip(row.dropFirst(), row).map { $0 - $1 }
    }

    /// A forecast of changes, `[level][step]`, added back onto the last known value. The spread of each level
    /// grows as the root of its summed squares, as independent steps would.
    static func cumulate(_ changes: [[Float]], after row: [Float], median: Int) -> [[Float]] {
        let start = row.last(where: \.isFinite) ?? 0
        var path: Float = 0
        let middle = changes[median].map { change -> Float in path += change; return path }
        return changes.map { level in
            let offsets = zip(level, changes[median]).map { $0 - $1 }
            let total = offsets.reduce(0, +)
            let sign: Float = total > 0 ? 1 : total < 0 ? -1 : 0
            var squares: Float = 0
            return offsets.indices.map { step in
                squares += offsets[step] * offsets[step]
                return start + middle[step] + sign * squares.squareRoot()
            }
        }
    }
}
