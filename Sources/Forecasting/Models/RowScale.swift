//
//  RowScale.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// A row's level and spread, which the model works relative to.
struct RowScale: Equatable {
    var level: Float
    var spread: Float
    /// Read as it is: a statement's row of zeros and ones.
    var isRaw = false
}
