//
//  EncoderBlock.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import MLX

/// One block: along time, then across the rows of a group, then on its own.
struct EncoderBlock {
    let timeScale, groupScale: RootMeanSquareScale
    let time, group: Attention
    let phase: SeriesPhase
    let forward: FeedForward

    init(_ scope: WeightScope, _ config: ModelConfiguration) throws {
        let layers = scope["layer"]
        timeScale = try RootMeanSquareScale(layers[0]["layer_norm"], config.d_model, config.layer_norm_epsilon)
        time = try Attention(layers[0]["self_attention"], config, scalesWithLength: true)
        groupScale = try RootMeanSquareScale(layers[1]["layer_norm"], config.d_model, config.layer_norm_epsilon)
        group = try Attention(layers[1]["self_attention"], config, scalesWithLength: true)
        phase = try SeriesPhase(layers[1]["series_rope"], config)
        forward = try FeedForward(layers[2], config)
    }

    /// - Parameters:
    ///   - isFinal: the final block, which compares the rows by what came in, not by what it made of them.
    ///   - last: only that many positions at the end come out: all the forecast needs of the final block.
    func callAsFunction(_ x: MLXArray, _ view: AttentionView, isFinal: Bool, last: Int? = nil) -> MLXArray {
        var y = (last.map { x[0..., (x.dim(1) - $0)..., 0...] } ?? x)
            + time(timeScale(x), mask: view.timeMask, length: view.timeLength, rotation: view.time, last: last)
        if let groupMask = view.groupMask, let groupLength = view.groupLength {
            let angles = phase(isFinal ? x : y, known: view.knownPatches, offset: view.prefix)
            let from = x.dim(1) - (last ?? x.dim(1))
            let across = y.transposed(1, 0, 2)
            y = (across + group(groupScale(across), mask: groupMask[from...], length: groupLength[from...],
                                rotation: angles, unturned: last == nil ? view.prefix : 0)).transposed(1, 0, 2)
        } else {
            y = y + group.alone(groupScale(y))
        }
        return forward(y)
    }
}
