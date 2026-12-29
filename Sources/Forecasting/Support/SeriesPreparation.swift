//
//  SeriesPreparation.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// Checking series and laying them out as rows.
enum SeriesPreparation {

    static func prepare(_ all: [TimeSeries], steps: Int, contextLength: Int) throws -> [PreparedSeries] {
        guard let first = all.first else { throw ForecastError.badInput("there is no series to forecast") }
        let words = alphabets(all)
        return try all.enumerated().map { index, series in
            guard series.targets.count == first.targets.count, shape(series) == shape(first) else {
                throw ForecastError.badInput("series \(index + 1) does not have the same columns as the first")
            }
            return try prepare(series, words: words, steps: steps, contextLength: contextLength)
        }
    }

    private static func shape(_ series: TimeSeries) -> [String] {
        series.related.map { "\($0.name)|\($0.future != nil)" }.sorted()
    }

    /// Every word each column uses, across all the series.
    private static func alphabets(_ all: [TimeSeries]) -> [String: [String]] {
        var words: [String: Set<String>] = [:]
        for column in all.flatMap(\.related) {
            if case .labels(let labels) = column.past { words[column.name, default: []].formUnion(labels.compactMap { $0 }) }
        }
        return words.mapValues { $0.sorted() }
    }

    private static func prepare(_ series: TimeSeries, words: [String: [String]], steps: Int,
                                contextLength: Int) throws -> PreparedSeries {
        guard let length = series.targets.first?.count, length > 0 else {
            throw ForecastError.badInput("a series has no values")
        }
        guard series.targets.allSatisfy({ $0.count == length }) else {
            throw ForecastError.badInput("the columns to forecast together differ in length")
        }
        guard Set(series.related.map(\.name)).count == series.related.count else {
            throw ForecastError.badInput("two related columns have the same name")
        }
        var rows = series.targets
        var future = series.targets.map { _ in [Float](repeating: .nan, count: steps) }
        let byName = series.related.sorted { $0.name < $1.name }
        let ordered = byName.filter { $0.future == nil } + byName.filter { $0.future != nil }
        for column in ordered {
            let encoded = try encode(column, targets: series.targets, words: words[column.name] ?? [])
            guard encoded.past.count == length else {
                throw ForecastError.badInput("\(column.name) has \(encoded.past.count) past values, not \(length)")
            }
            guard encoded.future.map({ $0.count == steps }) ?? true else {
                throw ForecastError.badInput("\(column.name) needs \(steps) future values, one for each step ahead")
            }
            rows.append(encoded.past)
            future.append(encoded.future ?? [Float](repeating: .nan, count: steps))
        }
        return PreparedSeries(rows: rows.map { Array($0.suffix(contextLength)) }, future: future,
                              targetCount: series.targets.count, names: series.targets.indices.map { series.targetNames.indices.contains($0) ? series.targetNames[$0] : nil } + ordered.map(\.name))
    }

    private static func encode(_ column: RelatedColumn, targets: [[Float]],
                               words: [String]) throws -> (past: [Float], future: [Float]?) {
        switch (column.past, column.future) {
        case (.numbers(let past), nil): return (past, nil)
        case (.numbers(let past), .numbers(let future)?): return (past, future)
        case (.labels(let past), nil): return labels(past, nil, targets, words)
        case (.labels(let past), .labels(let future)?): return labels(past, future, targets, words)
        default: throw ForecastError.badInput("\(column.name) is words in one place and numbers in another")
        }
    }

    private static func labels(_ past: [String?], _ future: [String?]?, _ targets: [[Float]],
                               _ words: [String]) -> (past: [Float], future: [Float]?) {
        targets.count == 1 ? LabelEncoding.byTarget(past: past, future: future, target: targets[0])
            : LabelEncoding.byOrder(past: past, future: future, words: words)
    }

    /// Whole series in batches of at least `size` rows, padded on the left to one length.
    static func batches(_ prepared: [PreparedSeries], size: Int) -> [(series: Range<Int>, batch: RowBatch)] {
        var batches: [(Range<Int>, RowBatch)] = []
        var start = 0
        while start < prepared.count {
            var end = start, count = 0
            while end < prepared.count, count < size { count += prepared[end].rows.count; end += 1 }
            let members = prepared[start..<end]
            let longest = members.map { $0.rows[0].count }.max() ?? 0
            let rows = members.flatMap(\.rows).map { [Float](repeating: .nan, count: longest - $0.count) + $0 }
            let groups = members.enumerated().flatMap { index, one in one.rows.map { _ in index } }
            batches.append((start..<end, RowBatch(rows: rows, future: members.flatMap(\.future), groups: groups)))
            start = end
        }
        return batches
    }
}
