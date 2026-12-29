//
//  Quantiles.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Reading between the levels of a forecast.
enum Quantiles {

    /// The value at `level`, on a straight line between its neighbours; flat beyond the ends. `levels` rise.
    static func interpolate(at level: Float, levels: [Float], values: [Float]) -> Float {
        guard let upper = levels.firstIndex(where: { $0 > level }) else { return values[values.count - 1] }
        guard upper > 0 else { return values[0] }
        let gap = levels[upper] - levels[upper - 1]
        let weight = gap > 0 ? (level - levels[upper - 1]) / gap : 0
        return values[upper - 1] + weight * (values[upper] - values[upper - 1])
    }

    /// The share of the probability each level stands for: half the gap to each neighbour, with 0 and 1 at the ends.
    static func mass(_ levels: [Float]) -> [Float] {
        let edges = [0] + levels + [1]
        let mass = levels.indices.map { (edges[$0 + 2] - edges[$0]) / 2 }
        let total = mass.reduce(0, +)
        return mass.map { $0 / total }
    }

    /// The values at rising `levels` of weighted samples, each placed at the middle of its own weight.
    static func weighted(at levels: [Float], samples: [Float], weights: [Float]) -> [Float] {
        let order = samples.indices.sorted { samples[$0] < samples[$1] }
        let total = weights.reduce(0, +)
        var running: Float = 0
        let sorted = order.map { samples[$0] }
        let middles = order.map { index -> Float in
            let weight = weights[index] / total
            running += weight
            return Swift.min(Swift.max(running - weight / 2, 0), 1)
        }
        var upper = 0
        return levels.map { level in
            while upper < middles.count, middles[upper] <= level { upper += 1 }
            guard upper < middles.count else { return sorted[sorted.count - 1] }
            guard upper > 0 else { return sorted[0] }
            let gap = middles[upper] - middles[upper - 1]
            let weight = gap > 0 ? (level - middles[upper - 1]) / gap : 0
            return sorted[upper - 1] + weight * (sorted[upper] - sorted[upper - 1])
        }
    }

    /// The standard normal value below which `p` of the probability lies.
    static func normal(_ p: Double) -> Double {
        guard p != 0.5 else { return 0 }
        let tail = Swift.min(p, 1 - p)
        let r = (-2 * log(tail)).squareRoot()
        // A rough start, then Newton's steps to full precision.
        var x = r - (2.515517 + 0.802853 * r + 0.010328 * r * r)
            / (1 + 1.432788 * r + 0.189269 * r * r + 0.001308 * r * r * r)
        for _ in 0..<4 {
            let error = erfc(x / 2.0.squareRoot()) / 2 - tail
            x += error / (exp(-x * x / 2) / (2 * Double.pi).squareRoot())
        }
        return p < 0.5 ? -x : x
    }
}
