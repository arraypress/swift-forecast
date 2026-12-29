//
//  ForecastError.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Why a forecast could not be made.
public enum ForecastError: Error, Equatable, LocalizedError {
    case fileMissing(String)
    case badWeights(String)
    case badInput(String)
    case badOption(String)

    public var errorDescription: String? {
        switch self {
        case .fileMissing(let path): "no such file: \(path)"
        case .badWeights(let why): "these are not Chronos-3 weights: \(why)"
        case .badInput(let why), .badOption(let why): why
        }
    }
}
