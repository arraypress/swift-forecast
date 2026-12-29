//
//  TextPrefix.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import MLX

/// What stands in front of each row: what was said about it, and its level.
struct TextPrefix {
    let projector: ResidualBlock
    /// Stands for nothing having been said.
    let silence: MLXArray
    let tags: MLXArray?
    let frame: ResidualBlock
    let width: Int

    init(_ scope: WeightScope, _ config: ModelConfiguration, _ text: ModelConfiguration.Text) throws {
        width = text.embed_dim
        projector = try ResidualBlock(scope["text"]["projector"], width, config.d_ff, config.d_model)
        silence = try scope["text"]["sentinel"].tensor("weight", 1, config.d_model)
        tags = try text.num_row_tags.map { try scope["text"]["tags"].tensor("weight", $0, text.embed_dim) }
        frame = try ResidualBlock(scope["frame"]["mlp"], 11, config.d_ff, config.d_model)
    }

    /// The tokens, `[rows, count, model width]`, and which are to be seen.
    func callAsFunction(_ batch: RowBatch, _ scales: [RowScale], _ text: [RowText]?) -> (MLXArray, MLXArray) {
        let rows = batch.rows.count
        let quiet = broadcast(silence, to: [rows, 1, silence.dim(1)])
        let features = zip(batch.rows, scales).flatMap { Scaling.frame($0, $1) }
        let raw = MLXArray(scales.map { Float($0.isRaw ? 0 : 1) }).reshaped(rows, 1, 1)
        let level = frame(MLXArray(features, [rows, 1, 11])) * raw
        let seen = MLXArray.ones([rows, 1])
        let (words, wordsSeen) = text.flatMap { said($0) } ?? (quiet, seen)
        return (concatenated([quiet, words, level], axis: 1), concatenated([seen, wordsSeen, seen], axis: 1))
    }

    /// Each row's words, then its tag; rows with neither keep one silent token.
    private func said(_ text: [RowText]) -> (MLXArray, MLXArray)? {
        let slots = text.map(\.vectors.count).max() ?? 0
        let tagged = tags != nil && text.contains { $0.tag != nil }
        let count = slots + (tagged ? 1 : 0)
        guard count > 0 else { return nil }
        var parts: [MLXArray] = []
        if slots > 0 {
            let flat = text.flatMap { row in
                row.vectors.flatMap { $0 } + [Float](repeating: 0, count: (slots - row.vectors.count) * width)
            }
            parts.append(MLXArray(flat, [text.count, slots, width]))
        }
        if let tags, tagged {
            parts.append(tags[MLXArray(text.map { Int32($0.tag ?? 0) })].expandedDimensions(axis: 1))
        }
        let filled = text.flatMap { row in
            (0..<count).map { $0 < slots ? $0 < row.vectors.count : row.tag != nil }
        }
        var visible = filled
        for row in text.indices where !filled[(row * count)..<((row + 1) * count)].contains(true) {
            visible[row * count] = true
        }
        let said = projector(concatenated(parts, axis: 1))
        let tokens = which(MLXArray(filled, [text.count, count, 1]), said, silence)
        return (tokens, MLXArray(visible, [text.count, count]).asType(.float32))
    }
}
