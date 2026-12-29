//
//  ForecastOptions.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// How to forecast. The defaults are the model authors' own.
public struct ForecastOptions: Sendable, Equatable {

    /// How many steps ahead. More than one pass covers (1,024) is forecast in stages, less surely.
    public var steps: Int
    /// The most recent steps to read; `nil` reads as many as the model can.
    public var contextLength: Int?
    /// Forecast one number for a stretch of the future instead of every step.
    public var aggregation: Aggregation?
    /// The steps ahead that number covers, from 0; `nil` covers them all.
    public var aggregationSteps: [Int]?
    /// Let the series in a batch inform one another.
    public var crossLearning: Bool
    /// Refuse, rather than forecast in stages, when `steps` is more than one pass covers.
    public var limitSteps: Bool
    /// Also forecast the series upside down, and average the two.
    public var symmetricAveraging: Bool
    /// Also forecast a clearly trending series from its step-to-step changes, and average the two.
    /// The authors turn this on for daily or slower data.
    public var trendDifferencing: Bool
    /// Stretch a short history before reading it.
    public var contextUpsampling: Bool
    /// Never forecast below zero for a series that has never been below zero.
    public var clipNonnegative: Bool
    /// Forecast whole numbers for a series of whole numbers.
    public var snapIntegers: Bool
    /// Forecast zero for a series with no values at all, rather than the model's raw guess.
    public var zeroWhenEmpty: Bool
    /// Columns read in one pass, counting related ones.
    public var batchSize: Int

    public init(steps: Int, contextLength: Int? = nil, aggregation: Aggregation? = nil, aggregationSteps: [Int]? = nil,
                crossLearning: Bool = true, limitSteps: Bool = false, symmetricAveraging: Bool = true,
                trendDifferencing: Bool = false, contextUpsampling: Bool = true, clipNonnegative: Bool = true,
                snapIntegers: Bool = true, zeroWhenEmpty: Bool = true, batchSize: Int = 128) {
        self.steps = steps
        self.contextLength = contextLength
        self.aggregation = aggregation
        self.aggregationSteps = aggregationSteps
        self.crossLearning = crossLearning
        self.limitSteps = limitSteps
        self.symmetricAveraging = symmetricAveraging
        self.trendDifferencing = trendDifferencing
        self.contextUpsampling = contextUpsampling
        self.clipNonnegative = clipNonnegative
        self.snapIntegers = snapIntegers
        self.zeroWhenEmpty = zeroWhenEmpty
        self.batchSize = batchSize
    }
}
