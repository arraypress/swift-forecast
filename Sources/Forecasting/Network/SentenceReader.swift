//
//  SentenceReader.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation
import MLX

/// Qwen3-Embedding-0.6B: what sentences mean, as vectors.
struct SentenceReader {

    private struct Settings: Decodable {
        let hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim, vocab_size: Int
        let rms_norm_eps: Float
        let rope_theta: Float?
    }

    private struct Block {
        let before, after, queryScale, keyScale: RootMeanSquareScale
        let query, key, value, output, gate, up, down: Dense

        init(_ scope: WeightScope, _ s: Settings) throws {
            let attention = scope["self_attn"], inner = s.num_attention_heads * s.head_dim, shared = s.num_key_value_heads * s.head_dim
            before = try RootMeanSquareScale(scope["input_layernorm"], s.hidden_size, s.rms_norm_eps)
            after = try RootMeanSquareScale(scope["post_attention_layernorm"], s.hidden_size, s.rms_norm_eps)
            queryScale = try RootMeanSquareScale(attention["q_norm"], s.head_dim, s.rms_norm_eps)
            keyScale = try RootMeanSquareScale(attention["k_norm"], s.head_dim, s.rms_norm_eps)
            query = try Dense(attention["q_proj"], s.hidden_size, inner)
            key = try Dense(attention["k_proj"], s.hidden_size, shared)
            value = try Dense(attention["v_proj"], s.hidden_size, shared)
            output = try Dense(attention["o_proj"], inner, s.hidden_size)
            gate = try Dense(scope["mlp"]["gate_proj"], s.hidden_size, s.intermediate_size)
            up = try Dense(scope["mlp"]["up_proj"], s.hidden_size, s.intermediate_size)
            down = try Dense(scope["mlp"]["down_proj"], s.intermediate_size, s.hidden_size)
        }

        func callAsFunction(_ x: MLXArray, width: Int, theta: Float) -> MLXArray {
            func heads(_ x: MLXArray) -> MLXArray { x.reshaped(x.dim(0), x.dim(1), -1, width) }
            func turned(_ x: MLXArray) -> MLXArray {
                MLXFast.RoPE(x.transposed(0, 2, 1, 3), dimensions: width, traditional: false, base: theta, scale: 1, offset: 0)
            }
            let y = before(x)
            let read = MLXFast.scaledDotProductAttention(
                queries: turned(queryScale(heads(query(y)))), keys: turned(keyScale(heads(key(y)))),
                values: heads(value(y)).transposed(0, 2, 1, 3), scale: 1 / Float(width).squareRoot(), mask: .causal)
            let z = x + output(read.transposed(0, 2, 1, 3).flattened(start: 2))
            let w = after(z)
            return z + down(silu(gate(w)) * up(w))
        }
    }

    private let settings: Settings
    private let tokenizer: Tokenizer
    private let words: MLXArray
    private let blocks: [Block]
    private let scale: RootMeanSquareScale

    /// What the model was told it was reading.
    private static let instruction = "Instruct: Represent the description of a time series' augmentation (spikes, jumps, level shifts, "
        + "trends, variance-scale changes, volatility regimes and bursts including recurring bursts, seasonality, clipping) for "
        + "forecasting conditioning.\n\nQuery: "

    /// A folder with `config.json`, `model.safetensors`, `vocab.json` and `merges.txt`.
    init(folder: URL) throws {
        let file = folder.appending(path: "config.json")
        guard let data = FileManager.default.contents(atPath: file.path) else { throw ForecastError.fileMissing(file.path) }
        guard let settings = try? JSONDecoder().decode(Settings.self, from: data) else {
            throw ForecastError.badWeights("the sentence reader's config.json does not describe one")
        }
        self.settings = settings
        tokenizer = try Tokenizer(folder: folder)
        let scope = try WeightScope(contentsOf: folder.appending(path: "model.safetensors"), type: .float32)
        words = try scope["embed_tokens"].tensor("weight", settings.vocab_size, settings.hidden_size)
        blocks = try (0..<settings.num_hidden_layers).map { try Block(scope["layers"][$0], settings) }
        scale = try RootMeanSquareScale(scope["norm"], settings.hidden_size, settings.rms_norm_eps)
    }

    /// A text as at most `limit` vectors: one for its first sentence, and one for each even share of the rest.
    func read(_ text: String, limit: Int) -> [[Float]] {
        let tokens = tokenizer.tokens(Self.instruction + text), start = Self.instruction.utf8.count
        var x = words[MLXArray(tokens.map(\.id) + [Tokenizer.endOfText])].expandedDimensions(axis: 0)
        for block in blocks { x = block(x, width: settings.head_dim, theta: settings.rope_theta ?? 1_000_000) }
        let read = scale(x)[0]
        let first = tokens.firstIndex { $0.end > start } ?? 0
        let sentence = start + (text.utf8.firstIndex(of: UInt8(ascii: ".")).map { text.utf8.distance(from: text.utf8.startIndex, to: $0) + 1 } ?? text.utf8.count)
        let middle = tokens.lastIndex { $0.end <= sentence }.map { $0 + 1 } ?? first
        // The end marker counts among the rest.
        let rest = tokens.count + 1 - middle, shares = min(limit - 1, rest)
        let edges = (0...shares).map { middle + Int((Double($0) * Double(rest) / Double(shares)).rounded(.toNearestOrEven)) }
        let groups = [first..<middle] + zip(edges, edges.dropFirst()).map { $0..<$1 }
        let means = stacked(groups.map { read[$0].mean(axis: 0) })
        let flat = means.asArray(Float.self), width = settings.hidden_size
        return groups.indices.map { Array(flat[($0 * width)..<(($0 + 1) * width)]) }
    }
}
