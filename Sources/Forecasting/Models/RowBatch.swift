//
//  RowBatch.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// Rows of one length, read by the model in one pass. Rows of a group see one another.
struct RowBatch {
    var rows: [[Float]]
    var future: [[Float]]
    var groups: [Int]

    /// Some of the rows.
    func picking(_ indices: [Int]) -> RowBatch {
        RowBatch(rows: indices.map { rows[$0] }, future: indices.map { future[$0] }, groups: indices.map { groups[$0] })
    }
}
