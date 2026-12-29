//
//  Forecaster.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation
import MLX

/// Forecasts numbers from their own past, on this Mac.
///
/// One forecast runs at a time. The model is read from a folder holding its `config.json` and `model.safetensors`.
/// To be told things in words it needs a second model, which reads sentences.
public actor Forecaster {

    let network: ForecastNetwork
    let levels: [Float]
    let middle: Int

    /// The most steps of history the model can read.
    public nonisolated let contextLength: Int
    /// The most steps ahead it forecasts in one pass.
    public nonisolated let stepsPerPass: Int
    let patch: Int
    /// Reads statements; loaded with the first one.
    var reader: SentenceReader?
    let readerFolder: URL?

    /// - Parameters:
    ///   - folder: a size of Chronos-3.
    ///   - sentenceReader: Qwen3-Embedding-0.6B: its `config.json`, `model.safetensors`, `vocab.json` and `merges.txt`.
    ///     Needed only for series with statements.
    public init(folder: URL, sentenceReader: URL? = nil) throws {
        readerFolder = sentenceReader
        let settings = folder.appending(path: "config.json")
        guard FileManager.default.fileExists(atPath: settings.path) else { throw ForecastError.fileMissing(settings.path) }
        let config: ModelConfiguration
        do { config = try JSONDecoder().decode(ModelConfiguration.self, from: Data(contentsOf: settings)) } catch {
            throw ForecastError.badWeights("config.json does not describe one")
        }
        network = try ForecastNetwork(WeightScope(contentsOf: folder.appending(path: "model.safetensors"), type: .float32), config)
        levels = config.chronos_config.quantiles.map(Float.init)
        middle = network.middle
        contextLength = config.chronos_config.context_length
        patch = config.chronos_config.input_patch_size
        stepsPerPass = patch * (config.chronos_config.max_output_patches ?? 1)
    }

    /// The likely futures of each series, in the order given.
    public func forecast(_ series: [TimeSeries], options: ForecastOptions) throws -> [Forecast] {
        let covered = try options.coveredSteps(stepsPerPass: stepsPerPass)
        let prepared = try SeriesPreparation.prepare(series, steps: options.steps,
                                                     contextLength: min(options.contextLength ?? contextLength, contextLength))
        if series.contains(where: { !$0.statements.isEmpty }) {
            guard covered == nil else { throw ForecastError.badOption("a sum, highest or lowest cannot take statements into account") }
            return try forecastTold(series, prepared, options: options)
        }
        var order = Array(prepared.indices)
        if !options.crossLearning, prepared.reduce(0, { $0 + $1.rows.count }) > options.batchSize {
            // Rows of like length together waste the least room.
            order.sort { (prepared[$1].rows[0].count, $0) < (prepared[$0].rows[0].count, $1) }
        }
        let sorted = order.map { prepared[$0] }
        var results = [Forecast?](repeating: nil, count: prepared.count)
        for (members, batch) in SeriesPreparation.batches(sorted, size: options.batchSize) {
            try Task.checkCancellation()
            var targets: [Bool] = []
            for index in members { targets += sorted[index].rows.indices.map { $0 < sorted[index].targetCount } }
            let values = try forecast(batch, targets: targets, options: options, covered: covered)
            var row = 0
            for index in members {
                results[order[index]] = Forecast(levels: levels, values: Array(values[row..<(row + sorted[index].targetCount)]))
                row += sorted[index].rows.count
            }
        }
        return results.compactMap { $0 }
    }
}
