//
//  Forecaster+Vectors.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import MLX

extension Forecaster {

    /// The model's own vectors for series, one for each patch of the past and two more.
    ///
    /// Vectors are only comparable within one size of the model.
    /// - Parameters:
    ///   - series: targets only; related columns and statements are refused.
    ///   - contextLength: read only this many of the latest steps.
    public func vectors(of series: [TimeSeries], contextLength: Int? = nil, batchSize: Int = 128) throws -> [SeriesVectors] {
        guard batchSize >= 1, contextLength ?? 1 >= 1 else { throw ForecastError.badOption("the batch size and context must be at least 1") }
        guard series.allSatisfy({ $0.related.isEmpty && $0.statements.isEmpty }) else {
            throw ForecastError.badInput("vectors are of the targets alone, without related columns or statements")
        }
        let limit = min(contextLength ?? self.contextLength, self.contextLength)
        let prepared = try series.flatMap { try SeriesPreparation.prepare([$0], steps: patch, contextLength: limit) }
        return try SeriesPreparation.batches(prepared, size: batchSize).flatMap { members, batch in
            try Task.checkCancellation()
            let (all, scales) = network.vectors(NetworkInput(batch: batch, patches: 1, standsAlone: false))
            var row = 0
            return members.map { index in
                let one = prepared[index], own = (one.rows[0].count + patch - 1) / patch + all[0].count - (batch.rows[0].count + patch - 1) / patch
                defer { row += one.rows.count }
                let rows = row..<(row + one.targetCount)
                return SeriesVectors(vectors: rows.map { Array(all[$0].suffix(own)) }, level: rows.map { scales[$0].level }, spread: rows.map { scales[$0].spread })
            }
        }
    }
}
