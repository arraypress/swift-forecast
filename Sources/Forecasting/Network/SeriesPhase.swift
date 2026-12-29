//
//  SeriesPhase.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import MLX

/// An angle for every row and head, read from the row's history: rows that move together get angles that agree.
struct SeriesPhase {
    let signal: MLXArray
    let speeds: [Float]
    let epsilon: Float

    init(_ scope: WeightScope, _ config: ModelConfiguration) throws {
        signal = try scope.tensor("signal", config.num_heads, config.d_model).T
        speeds = Rotation.speeds(config.d_kv, config.rope_theta)
        epsilon = config.layer_norm_epsilon
    }

    /// `known` marks the patches of history with a value in them, `offset` positions into `x`.
    func callAsFunction(_ x: MLXArray, known: MLXArray, offset: Int) -> Rotation {
        let count = known.dim(1), pairs = speeds.count
        let history = x[0..., offset..<(offset + count), 0...]
        let strength = matmul(history, signal) * rsqrt(mean(square(history), axis: -1, keepDims: true) + epsilon)
        let read = strength * known.expandedDimensions(axis: -1)
        let clock = (MLXArray(0..<count).asType(.float32) - Float(count)).expandedDimensions(axis: 1) * MLXArray(speeds)
        let sums = matmul(read.transposed(0, 2, 1), concatenated([cos(clock), sin(clock)], axis: -1))
        let total = maximum(known.sum(axis: 1), 1).reshaped(-1, 1, 1)
        let real = 1 + sums[.ellipsis, ..<pairs] / total, imaginary = -sums[.ellipsis, pairs...] / total
        let size = square(real) + square(imaginary)
        let inverse = rsqrt(maximum(size, Float.leastNormalMagnitude))
        // Time turns the even pairs; these are the odd ones.
        let mine = MLXArray((0..<pairs).map { $0 % 2 == 1 })
        let cosine = which(mine, which(size .> 0, real * inverse, 1), 1)
        let sine = which(mine, imaginary * inverse, 0)
        return Rotation(cosine: concatenated([cosine, cosine], axis: -1), sine: concatenated([sine, sine], axis: -1))
    }
}
