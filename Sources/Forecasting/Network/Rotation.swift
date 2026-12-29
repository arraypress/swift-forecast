//
//  Rotation.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation
import MLX

/// Turning pairs of numbers by an angle, so that a comparison depends on the gap between two angles.
struct Rotation {
    let cosine: MLXArray
    let sine: MLXArray

    /// Each pair has one number in either half of the last axis.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let halves = split(x, parts: 2, axis: -1)
        return x * cosine + concatenated([-halves[1], halves[0]], axis: -1) * sine
    }

    /// How fast each pair turns.
    static func speeds(_ width: Int, _ theta: Double) -> [Float] {
        stride(from: 0, to: width, by: 2).map { Float(pow(theta, -Double($0) / Double(width))) }
    }

    /// The angles of positions in time, on every other pair: `[rows, positions, 1, width]`.
    static func time(_ positions: MLXArray, width: Int, theta: Double) -> Rotation {
        let speeds = speeds(width, theta).enumerated().map { $0.offset % 2 == 0 ? $0.element : 0 }
        let angles = positions.expandedDimensions(axis: -1) * MLXArray(speeds)
        let both = concatenated([angles, angles], axis: -1).expandedDimensions(axis: 2)
        return Rotation(cosine: cos(both), sine: sin(both))
    }
}
