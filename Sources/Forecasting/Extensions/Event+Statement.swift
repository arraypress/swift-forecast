//
//  Event+Statement.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

extension Event {

    /// The event in the words the model was trained on, for a series with this past.
    public func statement(after past: [Float], steps: Int) -> Statement {
        let known = past.filter(\.isFinite)
        let recent = Self.median(Array(known.suffix(max(8, known.count / 8))))
        switch self {
        case .level(let value, let from, let until):
            let quantity = until == nil ? "taking the series to around \(Self.number(value))" : "with values at exactly \(Self.number(value)) while it lasts"
            return Self.shift(value > recent, from, until, steps, quantity, reaching: value)
        case .change(let share, let from, let until):
            let percent = Self.number(abs(share) * 100) + "%"
            // Either form is allowed for good. Measured on four weekly series: a rise keeps its pattern better given its
            // height (out by 8%, against 13%), a drop a little better given its level (6%, against 7%).
            let quantity = until == nil && share < 0 ? "taking the series to about \(percent) below its recent level"
                : "with a height about \(percent) of its recent level"
            return Self.shift(share > 0, from, until, steps, quantity, reaching: recent * (1 + share))
        case .peak(let value, let at):
            return Statement("a one-off \(value > recent ? "positive" : "negative") shock, at \(Self.place(at)), a one-step impulse, "
                             + "with its extreme at about \(Self.number(value)).", kind: .jump, episodes: [at...at], values: [value])
        case .drift(let value, let from, let until):
            let start = from < 0 ? "beginning \(Self.count(-from)) before the forecast window" : "starting \(Self.place(from))"
            return Statement("a \(value > recent ? "rising" : "falling") drift in the mean, \(start), at a steady rate, arriving at about "
                             + "\(Self.number(value)) by its end, ending around \(Self.place(until + 1)).",
                             kind: .meanTrend, episodes: [from...max(from, until)], values: [value])
        case .floor(let value):
            let inside = value >= known.min() ?? value
            return Statement(inside ? "a hard floor holds future values inside the observed range, at a level about \(Self.number(value))."
                             : "the series is floored below the lowest value seen so far.", kind: .censor, values: [value], floor: value)
        case .ceiling(let value):
            let inside = value <= known.max() ?? value
            return Statement(inside ? "a hard ceiling caps future values inside the observed range, at a level about \(Self.number(value))."
                             : "the series is capped above the highest value seen so far.", kind: .censor, values: [value], ceiling: value)
        }
    }

    private static func shift(_ up: Bool, _ from: Int, _ until: Int?, _ steps: Int, _ quantity: String, reaching value: Float) -> Statement {
        let sign = up ? "positive" : "negative"
        let sentence = until.map { last in
            "a temporary \(sign) level shift, occurring at \(place(from)), returning to the previous baseline \(place(last + 1)), \(quantity)."
        } ?? "a lasting \(sign) level shift, occurring at \(place(from)), settling at a new baseline going forward, \(quantity)."
        return Statement(sentence, kind: .levelShift, episodes: [from...max(from, until ?? steps - 1)], values: [value])
    }

    private static func count(_ steps: Int) -> String { steps == 1 ? "1 step" : "\(steps) steps" }

    private static func place(_ step: Int) -> String {
        step < 0 ? "\(count(-step)) before the forecast window" : "\(count(step)) into the forecast window"
    }

    private static func number(_ value: Float) -> String {
        value == value.rounded() && abs(value) < 1e9 ? String(Int(value)) : String(format: "%.6g", value)
    }

    private static func median(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted(), middle = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
    }
}
