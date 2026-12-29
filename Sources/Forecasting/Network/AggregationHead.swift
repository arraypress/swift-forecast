//
//  AggregationHead.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import MLX

/// One number for a stretch of steps: what the single steps suggest, corrected for how they move together.
struct AggregationHead {
    let tokens: ResidualBlock
    let questions: MLXArray
    let layers: [(scale: RootMeanSquareScale, attention: Attention, forward: FeedForward)]
    let scale: RootMeanSquareScale
    let output: ResidualBlock
    let config: ModelConfiguration

    init(_ scope: WeightScope, _ config: ModelConfiguration) throws {
        self.config = config
        let patch = config.chronos_config.input_patch_size
        tokens = try ResidualBlock(scope["token_block"], config.d_model + patch + 1, config.d_ff, config.d_model)
        questions = stacked(try Aggregation.allCases.indices.map { try scope["queries"].tensor("\($0)", config.d_model) })
        layers = try (0..<(config.aggregation_head_num_layers ?? 2)).map { index in
            let first = scope["layers"][index * 2]
            return (try RootMeanSquareScale(first["layer_norm"], config.d_model, config.layer_norm_epsilon),
                    try Attention(first["self_attention"], config, scalesWithLength: false),
                    try FeedForward(scope["layers"][index * 2 + 1], config))
        }
        scale = try RootMeanSquareScale(scope["final_layer_norm"], config.d_model, config.layer_norm_epsilon)
        output = try ResidualBlock(scope["output_block"], config.d_model, config.d_ff, config.chronos_config.quantiles.count)
    }

    /// - Parameters:
    ///   - forecast: the forecast's own tokens, `[rows, patches, model width]`.
    ///   - steps: `[rows, levels, steps]` on the model's scale.
    ///   - mask: the steps to cover, `[rows, steps]`.
    /// - Returns: `[rows, 3, levels]`: the average, the highest and the lowest.
    func callAsFunction(_ forecast: MLXArray, steps: MLXArray, mask: MLXArray, arcsinh usesArcsinh: Bool) -> MLXArray {
        let count = maximum(mask.sum(axis: 1), 1).reshaped(-1, 1)
        let on = mask.expandedDimensions(axis: 1) .> 0
        let some = on.any(axis: -1)
        let values = usesArcsinh ? sinh(clip(steps, min: -80, max: 80)) : steps
        let mean = which(on, values, 0).sum(axis: -1) / count
        let average = usesArcsinh ? asinh(mean) : mean
        let highest = which(some, which(on, steps, -Float.infinity).max(axis: -1), 0)
        let lowest = which(some, which(on, steps, Float.infinity).min(axis: -1), 0)
        let gate = 1 - 1 / count
        let correction = corrections(forecast, mask)
        let high = highest + gate * softplus(correction[0..., 1])
        let low = lowest - gate * softplus(correction[0..., 2])
        let middle = minimum(maximum(average + gate * correction[0..., 0], low), high)
        return stacked([middle, high, low], axis: 1)
    }

    private func corrections(_ forecast: MLXArray, _ mask: MLXArray) -> MLXArray {
        let rows = forecast.dim(0), patches = forecast.dim(1), count = questions.dim(0)
        let patched = mask.reshaped(rows, patches, -1)
        let size = broadcast(log1p(mask.sum(axis: 1)).reshaped(rows, 1, 1), to: [rows, patches, 1])
        let read = tokens(concatenated([forecast, patched, size], axis: -1))
        var x = concatenated([broadcast(questions, to: [rows, count, questions.dim(1)]), read], axis: 1)
        let kept = concatenated([MLXArray.ones([rows, count]), (patched.sum(axis: -1) .> 0).asType(.float32)], axis: 1)
        let hidden = ((1 - kept) * -Float.greatestFiniteMagnitude).reshaped(rows, 1, 1, -1)
        // The three questions share the first position.
        let places = ((1 - count)...patches).map { Float(max($0, 0)) }
        let rotation = Rotation.time(MLXArray(places).expandedDimensions(axis: 0), width: config.d_kv,
                                     theta: config.rope_theta)
        for layer in layers {
            x = layer.forward(x + layer.attention(layer.scale(x), mask: hidden, rotation: rotation))
        }
        return output(scale(x[0..., ..<count]))
    }
}
