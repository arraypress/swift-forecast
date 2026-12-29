//
//  MarkerRows.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Where a statement happens, as a row beside the numbers: 1 while it does and 0 while it does not, or a wave for a
/// seasonality.
enum MarkerRows {

    /// The highs and lows a wave runs on to past the start of the forecast.
    private static let peaksAhead = 3

    static func row(_ statement: Statement, past: Int, steps: Int) -> [Float] {
        let count = past + steps
        if statement.kind == .seasonality, let period = statement.period {
            return wave(count, Double(period), marks(statement, period, past: past, steps: steps))
        }
        if statement.kind == .censor, statement.episodes.isEmpty { return [Float](repeating: 1, count: count) }
        var row = [Float](repeating: 0, count: count)
        for episode in statement.episodes {
            let last = statement.kind == .jump ? episode.lowerBound : episode.upperBound
            let from = max(0, episode.lowerBound + past), to = min(count - 1, last + past)
            if from <= to { for index in from...to { row[index] = 1 } }
        }
        return row
    }

    private typealias Mark = (first: Double, last: Double, level: Double)

    /// A cosine from high to low and back, flat across each.
    private static func wave(_ count: Int, _ period: Double, _ marks: [Mark]) -> [Float] {
        let marks = marks.sorted { ($0.first, $0.last, $0.level) < ($1.first, $1.last, $1.level) }
        guard let first = marks.first, let last = marks.last else {
            return (0..<count).map { Float((Double($0) / period).truncatingRemainder(dividingBy: 1)) }
        }
        var row = (0..<count).map { index -> Double in
            let t = Double(index)
            if t > last.last { return last.level * cos(2 * .pi * (t - last.last) / period) }
            return t < first.first ? first.level * cos(2 * .pi * (t - first.first) / period) : 0
        }
        for mark in marks { for index in 0..<count where Double(index) >= mark.first && Double(index) <= mark.last { row[index] = mark.level } }
        for (here, next) in zip(marks, marks.dropFirst()) {
            for index in 0..<count where Double(index) > here.last && Double(index) < next.first {
                let share = (Double(index) - here.last) / (next.first - here.last)
                row[index] = here.level * cos((here.level == next.level ? 2 : 1) * .pi * share)
            }
        }
        return row.map(Float.init)
    }

    /// Every high and low, repeated by the period across the past and the forecast.
    private static func marks(_ statement: Statement, _ period: Int, past: Int, steps: Int) -> [Mark] {
        [1.0, -1.0].flatMap { level -> [Mark] in
            let side = statement.episodes.filter { episode in
                let isLow = statement.lows.contains { low in
                    let gap = (low - episode.lowerBound) % period
                    return (gap < 0 ? gap + period : gap) <= episode.upperBound - episode.lowerBound
                }
                return isLow == (level < 0)
            }.sorted { ($0.lowerBound, $0.upperBound) < ($1.lowerBound, $1.upperBound) }
            guard !side.isEmpty else { return [] }
            let train = repeats(side, period, from: -past, to: past + steps)
            let inside = train.filter { $0.0 < steps }
            let room = max(0, peaksAhead - inside.count { $0.0 >= 0 })
            let beyond = train.filter { $0.0 >= steps && $0.0 <= past + steps }.prefix(room)
            return (inside + beyond).map { (Double($0.0 + past), Double($0.1 + past), level) }
        }
    }

    private static func repeats(_ side: [ClosedRange<Int>], _ period: Int, from: Int, to end: Int) -> [(Int, Int)] {
        let start = side[0]
        let before = Int((Double(start.lowerBound - from) / Double(period)).rounded(.down))
        var all = stride(from: before, to: 0, by: -1).map { (start.lowerBound - $0 * period, start.upperBound - $0 * period) }
        for (index, one) in side.enumerated() {
            all.append((one.lowerBound, one.upperBound))
            let stop = index + 1 < side.count ? Double(side[index + 1].lowerBound) - Double(period) / 2 : Double(end)
            var turn = 1
            while Double(one.lowerBound + turn * period) <= stop {
                all.append((one.lowerBound + turn * period, one.upperBound + turn * period))
                turn += 1
            }
        }
        return all
    }
}
