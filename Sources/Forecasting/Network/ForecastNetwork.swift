//
//  ForecastNetwork.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation
import MLX

/// Chronos-3: rows of the past in, every level of every step ahead out.
struct ForecastNetwork {
    let config: ModelConfiguration
    let patchBlock, outputBlock: ResidualBlock
    /// Stands between the past and the future.
    let divider: MLXArray?
    let prefix: TextPrefix?
    let blocks: [EncoderBlock]
    let scale: RootMeanSquareScale
    let aggregation: AggregationHead?
    /// How far each level lies from the next in a normal distribution.
    let gaps: MLXArray
    let middle: Int

    init(_ scope: WeightScope, _ config: ModelConfiguration) throws {
        self.config = config
        let settings = config.chronos_config, levels = settings.quantiles
        guard let middle = levels.firstIndex(of: 0.5) else { throw ForecastError.badWeights("no middle level") }
        self.middle = middle
        let normals = levels.map(Quantiles.normal)
        let between = zip(normals.dropFirst(), normals).map { Float(($0 - $1) / log(2.0)) }
        gaps = MLXArray(Array(between[..<middle]) + [0] + between[middle...])
        let patch = settings.input_patch_size
        patchBlock = try ResidualBlock(scope["input_patch_embedding"], 3 * patch, config.d_ff, config.d_model)
        outputBlock = try ResidualBlock(scope["output_patch_embedding"], config.d_model, config.d_ff, levels.count * patch)
        divider = settings.use_reg_token ?? true ? try scope["shared"].tensor("weight", 2, config.d_model)[1] : nil
        prefix = try config.text_config.map { try TextPrefix(scope, config, $0) }
        blocks = try (0..<config.num_layers).map { try EncoderBlock(scope["encoder"]["block"][$0], config) }
        scale = try RootMeanSquareScale(scope["encoder"]["final_layer_norm"], config.d_model, config.layer_norm_epsilon)
        aggregation = config.use_aggregation_head ?? false ? try AggregationHead(scope["aggregation_head"], config) : nil
    }

    private var usesArcsinh: Bool { config.chronos_config.use_arcsinh ?? true }

    /// `[row][level][step]`; an aggregation has one step.
    func callAsFunction(_ input: NetworkInput) throws -> [[[Float]]] {
        let scales = rowScales(input)
        let forecast = encode(input, scales)
        let rows = input.batch.rows.count, levels = gaps.dim(0)
        let steps = monotone(outputBlock(forecast).reshaped(rows, input.patches, levels, -1)
            .transposed(0, 2, 1, 3).reshaped(rows, levels, -1))
        let level = MLXArray(scales.map(\.level)).reshaped(rows, 1, 1)
        let spread = MLXArray(scales.map(\.spread)).reshaped(rows, 1, 1)
        let raw = MLXArray(scales.map(\.isRaw)).reshaped(rows, 1, 1)
        func restore(_ x: MLXArray) -> MLXArray { (usesArcsinh ? which(raw, x, sinh(x)) : x) * spread + level }

        guard let kind = input.aggregation, let covered = input.aggregationSteps else {
            return nested(cummax(restore(steps), axis: 1))
        }
        guard let aggregation else { throw ForecastError.badOption("this model cannot forecast a sum, highest or lowest") }
        let mask = coverage(covered, input, length: steps.dim(2))
        let all = restore(aggregation(forecast, steps: steps, mask: mask, arcsinh: usesArcsinh))
        var one = all[0..., Aggregation.allCases.firstIndex(of: kind) ?? 0]
        // The sum was forecast as the average.
        if kind == .sum { one = one * mask.sum(axis: 1, keepDims: true) }
        return nested(cummax(one, axis: 1).expandedDimensions(axis: 2))
    }

    /// `[row][position][width]`: the patches of the past, the divider and the patches ahead; and each row's scale.
    func vectors(_ input: NetworkInput) -> ([[[Float]]], [RowScale]) {
        let scales = rowScales(input)
        return (nested(encode(input, scales, everywhere: true)), scales)
    }

    /// The levels, never crossing: the middle, and steps away from it that cannot be negative.
    private func monotone(_ x: MLXArray) -> MLXArray {
        let center = x[0..., middle..<(middle + 1)]
        let gap = softplus(x) * gaps.reshaped(-1, 1)
        return concatenated([center - cumsum(gap[0..., ..<middle], axis: 1, reverse: true), center,
                             center + cumsum(gap[0..., (middle + 1)...], axis: 1)], axis: 1)
    }

    private func nested(_ x: MLXArray) -> [[[Float]]] {
        let flat = x.asArray(Float.self), levels = x.dim(1), steps = x.dim(2)
        return (0..<x.dim(0)).map { row in
            (0..<levels).map { level in
                let start = (row * levels + level) * steps
                return Array(flat[start..<(start + steps)])
            }
        }
    }

    /// The steps an aggregation covers, leaving out those already known.
    private func coverage(_ covered: [Bool], _ input: NetworkInput, length: Int) -> MLXArray {
        let flat = input.batch.future.flatMap { future in
            (0..<length).map { step -> Float in
                let known = step < future.count && !future[step].isNaN
                return step < covered.count && covered[step] && !known ? 1 : 0
            }
        }
        return MLXArray(flat, [input.batch.rows.count, length])
    }

    private func rowScales(_ input: NetworkInput) -> [RowScale] {
        input.batch.rows.enumerated().map { index, row in
            let text = input.text?[index]
            if text?.tag != nil { return RowScale(level: 0, spread: 1, isRaw: true) }
            var scale = Scaling.measure(row)
            // A value said to lie far outside the past needs a scale it fits on.
            if let limit = config.text_config?.scale_hint_distance,
               let far = text?.hints.map({ abs($0 - scale.level) }).max(), far > limit * scale.spread {
                scale.spread = far / 3
            }
            return scale
        }
    }

    /// The forecast's tokens, `[rows, patches, model width]`, or with `everywhere` the past's as well.
    private func encode(_ input: NetworkInput, _ scales: [RowScale], everywhere: Bool = false) -> MLXArray {
        let rows = input.batch.rows.count
        let patches = PatchLayout(input, scales, patch: config.chronos_config.input_patch_size,
                                  timeScale: config.chronos_config.time_encoding_scale ?? config.chronos_config.context_length,
                                  arcsinh: usesArcsinh)
        let past = patches.pastCount
        let embedded = patchBlock(MLXArray(patches.values, [rows, past + input.patches, patches.width]))
        let known = MLXArray(patches.known.map { Float($0 ? 1 : 0) }, [rows, past])
        var parts = [embedded[0..., ..<past]], kept = [known], positions = past + input.patches
        if let divider {
            parts.append(broadcast(divider, to: [rows, 1, divider.dim(0)]))
            kept.append(MLXArray.ones([rows, 1]))
            positions += 1
        }
        parts.append(embedded[0..., past...])
        kept.append(MLXArray.ones([rows, input.patches]))
        var places = [broadcast(MLXArray(0..<positions).asType(.float32), to: [rows, positions])]
        var inFront = 0
        if let prefix {
            let (tokens, seen) = prefix(input.batch, scales, input.text)
            inFront = tokens.dim(1)
            parts.insert(tokens, at: 0)
            kept.insert(seen, at: 0)
            let anchors = MLXArray(patches.anchors(groups: input.batch.groups)).expandedDimensions(axis: 1)
            places.insert(broadcast(anchors, to: [rows, inFront]), at: 0)
        }
        let view = AttentionView(kept: concatenated(kept, axis: 1), positions: concatenated(places, axis: 1),
                                 groups: input.standsAlone ? nil : input.batch.groups, knownPatches: known,
                                 prefix: inFront, patches: input.patches, config)
        var x = concatenated(parts, axis: 1)
        for (index, block) in blocks.enumerated() {
            let isFinal = index == blocks.count - 1
            x = block(x, view, isFinal: isFinal, last: isFinal && !everywhere ? input.patches : nil)
        }
        return scale(everywhere ? x[0..., inFront...] : x)
    }
}
