//
//  TimeSeries+Cut.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

extension TimeSeries {

    /// The series as it stood after `count` steps, with what was already known of the next `steps`.
    func cut(at count: Int, steps: Int) -> TimeSeries {
        TimeSeries(targets: targets.map { Array($0[..<count]) }, related: related.map { column in
            RelatedColumn(name: column.name, past: column.past.slice(0..<count),
                          future: column.future == nil ? nil : column.past.slice(count..<(count + steps)))
        })
    }
}

extension ColumnValues {

    func slice(_ range: Range<Int>) -> ColumnValues {
        switch self {
        case .numbers(let values): .numbers(Array(values[range]))
        case .labels(let labels): .labels(Array(labels[range]))
        }
    }
}
