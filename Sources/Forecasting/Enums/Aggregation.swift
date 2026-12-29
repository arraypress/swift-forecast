//
//  Aggregation.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// One number for a whole stretch of the future, forecast directly.
///
/// The order is the order of the model's own outputs.
public enum Aggregation: String, Sendable, CaseIterable, Codable {
    case sum, max, min
}
