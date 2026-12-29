//
//  ModelConfiguration.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// The settings in a checkpoint's `config.json`.
struct ModelConfiguration: Decodable, Sendable {

    struct Forecasting: Decodable, Sendable {
        let context_length: Int
        let input_patch_size: Int
        let quantiles: [Double]
        let max_output_patches: Int?
        let time_encoding_scale: Int?
        let use_arcsinh: Bool?
        let use_reg_token: Bool?
    }

    struct Text: Decodable, Sendable {
        let embed_dim: Int
        let scale_hint_distance: Float?
        let num_row_tags: Int?
        let anchor_skips_unobserved_rows: Bool?
        let text_version: Int?
        let max_series_tokens: Int?
        let max_position_row_tokens: Int?
    }

    let d_model: Int
    let d_kv: Int
    let d_ff: Int
    let num_layers: Int
    let num_heads: Int
    let layer_norm_epsilon: Float
    let rope_theta: Double
    let logn_ref_time: Float
    let logn_ref_group: Float
    let use_aggregation_head: Bool?
    let aggregation_head_num_layers: Int?
    let chronos_config: Forecasting
    let text_config: Text?
}
