//
//  Event.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// Something that will happen, in steps ahead: 0 is the first.
public enum Event: Sendable, Equatable {
    /// At exactly this value from one step to another, both included, and then back; or from one step on, for good.
    case level(Float, from: Int, until: Int?)
    /// Up or down by a share of the recent level: 0.2 is a fifth more, -1 is nothing left.
    case change(Float, from: Int, until: Int?)
    /// A single step at about this value.
    case peak(Float, at: Int)
    /// A steady climb or slide, arriving at this value.
    case drift(Float, from: Int, until: Int)
    /// Never below this.
    case floor(Float)
    /// Never above this.
    case ceiling(Float)
}
