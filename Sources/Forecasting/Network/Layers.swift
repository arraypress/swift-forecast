//
//  Layers.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import MLX

/// `x · W + b`
struct Dense {
    let weight: MLXArray
    let bias: MLXArray?

    init(_ scope: WeightScope, _ input: Int, _ output: Int, bias hasBias: Bool = false) throws {
        weight = try scope.tensor("weight", output, input).T
        bias = hasBias ? try scope.tensor("bias", output) : nil
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { bias.map { addMM($0, x, weight) } ?? matmul(x, weight) }
}

/// Scaling by the root of the mean square, with a learned gain.
struct RootMeanSquareScale {
    let weight: MLXArray
    let epsilon: Float

    init(_ scope: WeightScope, _ width: Int, _ epsilon: Float) throws {
        weight = try scope.tensor("weight", width)
        self.epsilon = epsilon
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.rmsNorm(x, weight: weight, eps: epsilon) }
}

/// Two layers beside a straight line: how patches come in, and how forecasts go out.
struct ResidualBlock {
    let hidden: Dense
    let output: Dense
    let residual: Dense

    init(_ scope: WeightScope, _ input: Int, _ width: Int, _ output: Int) throws {
        hidden = try Dense(scope["hidden_layer"], input, width, bias: true)
        self.output = try Dense(scope["output_layer"], width, output, bias: true)
        residual = try Dense(scope["residual_layer"], input, output, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { output(silu(hidden(x))) + residual(x) }
}

/// The two-layer step at the end of every block.
struct FeedForward {
    let scale: RootMeanSquareScale
    let inward: Dense
    let outward: Dense

    init(_ scope: WeightScope, _ config: ModelConfiguration) throws {
        scale = try RootMeanSquareScale(scope["layer_norm"], config.d_model, config.layer_norm_epsilon)
        inward = try Dense(scope["mlp"]["wi"], config.d_model, config.d_ff)
        outward = try Dense(scope["mlp"]["wo"], config.d_ff, config.d_model)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { x + outward(silu(inward(scale(x)))) }
}

let silu: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { x in x * sigmoid(x) }

func softplus(_ x: MLXArray) -> MLXArray { logAddExp(x, MLXArray(Float(0))) }
