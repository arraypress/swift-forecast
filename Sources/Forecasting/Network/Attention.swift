//
//  Attention.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import MLX

/// Weighing the entries along the second axis against one another.
struct Attention {
    let query, key, value, output: Dense
    let queryScale, keyScale: RootMeanSquareScale
    /// Sharpens the weighing as there is more to weigh.
    let lengthGain: MLXArray?
    let heads, width: Int

    init(_ scope: WeightScope, _ config: ModelConfiguration, scalesWithLength: Bool) throws {
        heads = config.num_heads
        width = config.d_kv
        let inner = heads * width
        query = try Dense(scope["q"], config.d_model, inner)
        key = try Dense(scope["k"], config.d_model, inner)
        value = try Dense(scope["v"], config.d_model, inner)
        output = try Dense(scope["o"], inner, config.d_model)
        queryScale = try RootMeanSquareScale(scope["q_norm"], width, config.layer_norm_epsilon)
        keyScale = try RootMeanSquareScale(scope["k_norm"], width, config.layer_norm_epsilon)
        lengthGain = scalesWithLength ? try scope.tensor("logn_gain", heads) : nil
    }

    /// - Parameters:
    ///   - mask: added to the scores, `[_, 1, 1 or queries, entries]`.
    ///   - length: how much there is to weigh at each entry, on a log scale.
    ///   - rotation: broadcast over `[_, entries, heads, width]`.
    ///   - unturned: the first of the leading axis, left as they are.
    ///   - last: answer only for this many entries at the end.
    func callAsFunction(_ x: MLXArray, mask: MLXArray, length: MLXArray? = nil, rotation: Rotation,
                        unturned: Int = 0, last: Int? = nil) -> MLXArray {
        let asking = last.map { x[0..., (x.dim(1) - $0)..., 0...] } ?? x
        var q = queryScale(split(query(asking))), k = keyScale(split(key(x)))
        if let lengthGain, let length {
            let asked = last.map { length[0..., (length.dim(1) - $0)...] } ?? length
            q = q * (asked.expandedDimensions(axis: -1) * lengthGain).expandedDimensions(axis: -1)
        }
        let turned = turn(q, k, rotation, unturned, last)
        (q, k) = (turned.0, turned.1)
        let weighed = MLXFast.scaledDotProductAttention(
            queries: q.transposed(0, 2, 1, 3), keys: k.transposed(0, 2, 1, 3),
            values: split(value(x)).transposed(0, 2, 1, 3), scale: 1, mask: .array(mask))
        return output(weighed.transposed(0, 2, 1, 3).flattened(start: 2))
    }

    /// What is left when every entry weighs only itself.
    func alone(_ x: MLXArray) -> MLXArray { output(value(x)) }

    private func split(_ x: MLXArray) -> MLXArray { x.reshaped(x.dim(0), x.dim(1), heads, width) }

    private func turn(_ q: MLXArray, _ k: MLXArray, _ rotation: Rotation, _ unturned: Int,
                      _ last: Int?) -> (MLXArray, MLXArray) {
        if unturned > 0 {
            return (concatenated([q[..<unturned], rotation(q[unturned...])], axis: 0),
                    concatenated([k[..<unturned], rotation(k[unturned...])], axis: 0))
        }
        guard let last else { return (rotation(q), rotation(k)) }
        let start = rotation.cosine.dim(1) - last
        let end = Rotation(cosine: rotation.cosine[0..., start...], sine: rotation.sine[0..., start...])
        return (end(q), rotation(k))
    }
}
