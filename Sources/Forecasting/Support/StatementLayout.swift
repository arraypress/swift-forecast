//
//  StatementLayout.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Laying out what was said about a series: a sentence for each column, and a row for each statement.
enum StatementLayout {

    /// - Parameter columns: the names of the rows, in order, the targets first.
    static func lay(_ statements: [Statement], columns: [String?], targets: Int, past: Int, steps: Int) throws -> SpokenSeries {
        for statement in statements {
            if let column = statement.column, !columns.contains(column) {
                throw ForecastError.badInput("a statement is about \(column), which is not one of the columns")
            }
            if let period = statement.period, period < 1 { throw ForecastError.badInput("a statement repeats every \(period) steps") }
            if let floor = statement.floor, let ceiling = statement.ceiling, floor > ceiling {
                throw ForecastError.badInput("a statement's floor, \(floor), is above its ceiling, \(ceiling)")
            }
        }
        func place(_ statement: Statement) -> Int { statement.column.flatMap { columns.firstIndex(of: $0) } ?? 0 }
        func isAbout(_ statement: Statement, _ row: Int) -> Bool { statement.column == nil ? row < targets : place(statement) == row }

        let ordered = statements.enumerated().sorted { (place($0.element), $0.offset) < (place($1.element), $1.offset) }.map(\.element)
        var rows = columns.indices.map { row -> SpokenSeries.Row in
            guard !statements.isEmpty else { return SpokenSeries.Row() }
            let said = prose(statements.filter { isAbout($0, row) })
            return SpokenSeries.Row(text: "This is variate <variate_\(row)>." + (said.isEmpty ? "" : " " + said))
        }
        rows += ordered.enumerated().map { index, statement in
            SpokenSeries.Row(text: "This is <marker_\(index)> of <variate_\(place(statement))>.",
                             tag: StatementKind.allCases.firstIndex(of: statement.kind))
        }
        var floor = (0..<targets).map { _ in [Float](repeating: -.infinity, count: steps) }
        var ceiling = (0..<targets).map { _ in [Float](repeating: .infinity, count: steps) }
        for statement in statements {
            rows[place(statement)].hints += statement.values.filter(\.isFinite)
            for target in 0..<targets where isAbout(statement, target) {
                for step in 0..<steps where statement.episodes.isEmpty || statement.episodes.contains(where: { $0.contains(step) }) {
                    floor[target][step] = max(floor[target][step], statement.floor ?? -.infinity)
                    ceiling[target][step] = min(ceiling[target][step], statement.ceiling ?? .infinity)
                }
            }
        }
        return SpokenSeries(rows: rows, markers: ordered.map { MarkerRows.row($0, past: past, steps: steps) }, floor: floor, ceiling: ceiling)
    }

    /// The sentences in a row, a seasonality's once however many cycles it covers.
    private static func prose(_ statements: [Statement]) -> String {
        var seen: Set<String> = []
        return statements.filter { $0.kind != .seasonality || seen.insert($0.sentence).inserted }
            .map { decimals($0.sentence) }.joined(separator: " ")
    }

    /// Whole ratios as the model learned them: "3.0 of the context range", "2.0x".
    static func decimals(_ sentence: String) -> String {
        guard let pattern = try? NSRegularExpression(pattern: #"(?<![\d.])(\d+)(?![.\d])(?=(\s*of the (?:context|visible) (?:range|span)|x\b))"#) else {
            return sentence
        }
        let whole = NSRange(sentence.startIndex..., in: sentence)
        return pattern.stringByReplacingMatches(in: sentence, range: whole, withTemplate: "$1.0")
    }
}
