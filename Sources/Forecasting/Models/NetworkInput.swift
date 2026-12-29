//
//  NetworkInput.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// One pass of the network.
struct NetworkInput {
    var batch: RowBatch
    /// How many patches ahead to forecast.
    var patches: Int
    /// Every row stands alone, so none needs comparing with another.
    var standsAlone: Bool
    var text: [RowText]?
    /// The steps ahead one number covers.
    var aggregationSteps: [Bool]?
    var aggregation: Aggregation?
}
