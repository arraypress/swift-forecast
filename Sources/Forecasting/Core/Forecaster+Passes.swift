//
//  Forecaster+Passes.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation
import MLX

/// The passes behind one forecast: upside down, stretched, as changes, and in stages.
extension Forecaster {

    /// How far a short history is stretched, and what counts as short.
    static let stretch = 4, longestStretched = 1024
    /// The futures followed when a forecast goes on past one pass.
    static let paths: [Float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    /// `[row][level][step]`, with every adjustment made. `targets` marks the rows whose forecast is wanted.
    func forecast(_ batch: RowBatch, targets: [Bool], options: ForecastOptions, covered: [Bool]?) throws -> [[[Float]]] {
        var seen = batch
        if options.crossLearning { seen.groups = batch.groups.map { _ in 0 } }
        let single = options.aggregation != nil
        let stretched = options.contextUpsampling && !single ? stretchedRows(seen, steps: options.steps)
            : [Bool](repeating: false, count: seen.rows.count)
        let mirror = options.symmetricAveraging && !single
        func run(_ part: RowBatch, _ stretched: [Bool], _ wanted: [Bool]) throws -> [[[Float]]] {
            try averaged(part, stretched: stretched, wanted: wanted, mirror: mirror, options: options, covered: covered)
        }
        var result = try run(seen, stretched, targets)
        if options.trendDifferencing, !single {
            let trending = batch.rows.indices.map {
                targets[$0] && batch.rows[$0].last?.isFinite == true && Trend.isTrending(batch.rows[$0])
            }
            let groups = Set(batch.groups.indices.filter { trending[$0] }.map { batch.groups[$0] })
            let rows = batch.groups.indices.filter { groups.contains(batch.groups[$0]) }
            if !rows.isEmpty {
                var changes = seen.picking(rows)
                for (index, row) in rows.enumerated() where targets[row] { changes.rows[index] = Trend.difference(changes.rows[index]) }
                let forecast = try run(changes, rows.map { stretched[$0] }, rows.map { trending[$0] })
                for (index, row) in rows.enumerated() where trending[row] {
                    result[row] = mean(result[row], Trend.cumulate(forecast[index], after: batch.rows[row], median: middle))
                }
            }
        }
        for row in result.indices { result[row] = tidied(result[row], batch.rows[row], options) }
        return result
    }

    /// Never below zero, whole, or nothing at all: whatever the past always was.
    private func tidied(_ forecast: [[Float]], _ row: [Float], _ options: ForecastOptions) -> [[Float]] {
        let known = row.filter { !$0.isNaN }
        if options.zeroWhenEmpty, !row.contains(where: \.isFinite) { return forecast.map { $0.map { _ in 0 } } }
        let floor = options.clipNonnegative && known.allSatisfy { $0 >= 0 }
        let whole = options.snapIntegers && known.allSatisfy { $0 == $0.rounded() }
        guard floor || whole else { return forecast }
        return forecast.map { level in
            level.map { value in
                let kept = floor ? max(value, 0) : value
                return whole ? kept.rounded(.toNearestOrEven) : kept
            }
        }
    }

    /// The forecast, averaged with that of the series upside down, except where zero is the floor.
    private func averaged(_ batch: RowBatch, stretched: [Bool], wanted: [Bool], mirror: Bool, options: ForecastOptions,
                          covered: [Bool]?) throws -> [[[Float]]] {
        let upright = try stretchedPass(batch, stretched, options, covered)
        let floored = batch.rows.map { $0.filter { !$0.isNaN }.min() == 0 }
        guard mirror, zip(floored, wanted).contains(where: { !$0 && $1 }) else { return upright }
        var flipped = batch
        flipped.rows = batch.rows.map { $0.map { -$0 } }
        flipped.future = batch.future.map { $0.map { -$0 } }
        let mirrored = try stretchedPass(flipped, stretched, options, covered)
        return upright.indices.map { row in
            floored[row] ? upright[row] : mean(upright[row], mirrored[row].reversed().map { $0.map { -$0 } })
        }
    }

    private func mean(_ a: [[Float]], _ b: [[Float]]) -> [[Float]] {
        zip(a, b).map { zip($0, $1).map { ($0 + $1) / 2 } }
    }

    /// Rows whose group's longest history is short enough to stretch.
    private func stretchedRows(_ batch: RowBatch, steps: Int) -> [Bool] {
        guard Self.stretch * steps <= stepsPerPass else { return batch.rows.map { _ in false } }
        var longest: [Int: Int] = [:]
        for (row, group) in zip(batch.rows, batch.groups) {
            let length = row.firstIndex(where: \.isFinite).map { row.count - $0 } ?? 0
            longest[group] = max(longest[group] ?? 0, length)
        }
        return batch.groups.map { longest[$0] ?? 0 <= min(Self.longestStretched, contextLength / Self.stretch) }
    }

    /// Some rows with every step repeated, and their forecast averaged back.
    private func stretchedPass(_ batch: RowBatch, _ stretched: [Bool], _ options: ForecastOptions,
                               _ covered: [Bool]?) throws -> [[[Float]]] {
        guard stretched.contains(true) else { return try staged(batch, steps: options.steps, options, covered) }
        var result = [[[Float]]](repeating: [], count: batch.rows.count)
        let plain = stretched.indices.filter { !stretched[$0] }, long = stretched.indices.filter { stretched[$0] }
        if !plain.isEmpty {
            let forecast = try staged(batch.picking(plain), steps: options.steps, options, covered)
            for (index, row) in plain.enumerated() { result[row] = forecast[index] }
        }
        let factor = Self.stretch, keep = min(Self.longestStretched, contextLength / factor)
        var wide = batch.picking(long)
        wide.rows = wide.rows.map { $0.suffix(keep).flatMap { [Float](repeating: $0, count: factor) } }
        wide.future = wide.future.map { $0.flatMap { [Float](repeating: $0, count: factor) } }
        let forecast = try staged(wide, steps: factor * options.steps, options, covered)
        for (index, row) in long.enumerated() {
            result[row] = forecast[index].map { level in
                (0..<options.steps).map { step in
                    level[(step * factor)..<((step + 1) * factor)].reduce(0, +) / Float(factor)
                }
            }
        }
        return result
    }

    /// One pass, or as many as it takes: each later one reads nine of the futures so far as if they had happened.
    private func staged(_ batch: RowBatch, steps: Int, _ options: ForecastOptions, _ covered: [Bool]?) throws -> [[[Float]]] {
        let alone = Set(batch.groups).count == batch.groups.count
        func pass(_ batch: RowBatch, _ remaining: Int) throws -> [[[Float]]] {
            try Task.checkCancellation()
            return try network(NetworkInput(batch: batch, patches: (min(remaining, stepsPerPass) + patch - 1) / patch,
                                            standsAlone: alone, aggregationSteps: covered, aggregation: options.aggregation))
        }
        var forecast = try pass(batch, steps)
        if options.aggregation != nil { return forecast }
        var result = forecast
        let count = Self.paths.count
        let followed = Self.paths.map { path in levels.indices.min { abs(levels[$0] - path) < abs(levels[$1] - path) } ?? middle }
        let shares = Quantiles.mass(Self.paths), each = Quantiles.mass(levels)
        let weights = shares.flatMap { share in each.map { share * $0 } }
        var paths = RowBatch(rows: batch.rows.flatMap { [[Float]](repeating: $0, count: count) },
                             future: batch.future.flatMap { [[Float]](repeating: $0, count: count) },
                             groups: batch.groups.flatMap { group in (0..<count).map { group * count + $0 } })
        while result[0][0].count < steps {
            let step = forecast[0][0].count
            for index in paths.rows.indices {
                let ahead = forecast[index / count][followed[index % count]]
                let known = paths.future[index].prefix(step)
                // What is already known of the future takes the place of its forecast.
                paths.rows[index] = Array((paths.rows[index] + zip(ahead, known).map { $1.isNaN ? $0 : $1 }).suffix(contextLength))
                paths.future[index].removeFirst(step)
            }
            let next = try pass(paths, steps - result[0][0].count)
            forecast = batch.rows.indices.map { row in
                let mine = next[(row * count)..<((row + 1) * count)]
                let bySteps = next[0][0].indices.map { step in
                    Quantiles.weighted(at: levels, samples: mine.flatMap { $0.map { $0[step] } }, weights: weights)
                }
                return levels.indices.map { level in bySteps.map { $0[level] } }
            }
            for row in result.indices { for level in levels.indices { result[row][level] += forecast[row][level] } }
        }
        return result.map { $0.map { Array($0.prefix(steps)) } }
    }
}
