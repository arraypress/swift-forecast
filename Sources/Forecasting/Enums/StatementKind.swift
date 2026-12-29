//
//  StatementKind.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// What a statement says happens. The order is the order the model learned them in.
public enum StatementKind: String, Sendable, CaseIterable, Codable {
    case spike
    /// A one-off shock.
    case jump
    /// Up or down to a new level, for a while or for good.
    case levelShift = "level_shift"
    /// A steady climb or slide.
    case meanTrend = "mean_trend"
    case volatilityRegime = "volatility_regime"
    case volatilityBurst = "volatility_burst"
    case periodicVolatility = "periodic_volatility"
    case seasonality
    case amplitudeTrend = "amplitude_trend"
    /// A floor or a ceiling.
    case censor
    /// A value it passes through.
    case waypoint
}
