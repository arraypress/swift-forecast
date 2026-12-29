//
//  Forecaster+Statements.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// Forecasts that take statements into account.
extension Forecaster {

    /// Each series by itself and as it is, whatever the options say: a statement is about one series, the right way up.
    func forecastTold(_ series: [TimeSeries], _ prepared: [PreparedSeries], options: ForecastOptions) throws -> [Forecast] {
        guard options.steps <= stepsPerPass else {
            throw ForecastError.badOption("with statements, at most \(stepsPerPass) steps can be forecast")
        }
        guard let limits = network.config.text_config else { throw ForecastError.badOption("this model cannot read statements") }
        let told = try zip(series, prepared).map { one, rows in
            try StatementLayout.lay(one.statements, columns: rows.names, targets: rows.targetCount, past: one.targets[0].count, steps: options.steps)
        }
        var meanings: [String: [[Float]]] = [:]
        for row in told.flatMap(\.rows) {
            guard let text = row.text, meanings[text] == nil else { continue }
            try Task.checkCancellation()
            meanings[text] = try sentenceReader().read(text, limit: (row.tag == nil ? limits.max_series_tokens : limits.max_position_row_tokens) ?? 7)
        }
        let full = zip(prepared, told).map { one, said in
            let kept = one.rows[0].count
            return PreparedSeries(rows: one.rows + said.markers.map { Array($0.dropLast(options.steps).suffix(kept)) },
                                  future: one.future + said.markers.map { Array($0.suffix(options.steps)) },
                                  targetCount: one.targetCount, names: one.names)
        }
        return try SeriesPreparation.batches(full, size: options.batchSize).flatMap { members, batch in
            try Task.checkCancellation()
            let text = members.flatMap { told[$0].rows }.map { row in
                RowText(vectors: row.text.flatMap { meanings[$0] } ?? [], tag: row.tag, hints: row.hints)
            }
            let values = try network(NetworkInput(batch: batch, patches: (options.steps + patch - 1) / patch, standsAlone: false, text: text))
            var row = 0
            return members.map { index in
                defer { row += full[index].rows.count }
                return Forecast(levels: levels, values: (0..<full[index].targetCount).map { target in
                    let ahead = values[row + target].map { Array($0.prefix(options.steps)) }
                    return tidied(ahead, batch.rows[row + target], options).map { level in
                        level.enumerated().map { step, value in min(max(value, told[index].floor[target][step]), told[index].ceiling[target][step]) }
                    }
                })
            }
        }
    }

    private func sentenceReader() throws -> SentenceReader {
        if let reader { return reader }
        guard let readerFolder else { throw ForecastError.badOption("reading statements needs the sentence reader, Qwen3-Embedding-0.6B") }
        let loaded = try SentenceReader(folder: readerFolder)
        reader = loaded
        return loaded
    }
}
