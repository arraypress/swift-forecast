//
//  RowText.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// What the model is told in words about one row.
struct RowText: Sendable {
    /// The meaning of the words, as vectors.
    var vectors: [[Float]] = []
    /// The kind of statement a marker row stands for; `nil` for a column of data.
    var tag: Int?
    /// Values the words say the row will reach.
    var hints: [Float] = []
}
