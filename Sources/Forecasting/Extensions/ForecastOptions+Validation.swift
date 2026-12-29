//
//  ForecastOptions+Validation.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

extension ForecastOptions {

    /// Checks the choices that do not depend on the model's size.
    public func validate() throws { _ = try coveredSteps(stepsPerPass: 1024) }

    /// Checks the choices, and gives the steps an aggregation covers.
    func coveredSteps(stepsPerPass: Int) throws -> [Bool]? {
        guard steps >= 1 else { throw ForecastError.badOption("forecast at least one step") }
        guard batchSize >= 1 else { throw ForecastError.badOption("the batch size must be at least 1") }
        guard contextLength ?? 1 >= 1 else { throw ForecastError.badOption("read at least one step of history") }
        if limitSteps, steps > stepsPerPass {
            throw ForecastError.badOption("\(steps) steps is more than the \(stepsPerPass) this model forecasts in one pass")
        }
        guard aggregation != nil else {
            guard aggregationSteps == nil else { throw ForecastError.badOption("say which number to forecast: sum, max or min") }
            return nil
        }
        guard steps <= stepsPerPass else {
            throw ForecastError.badOption("a sum, highest or lowest covers at most \(stepsPerPass) steps")
        }
        let chosen = aggregationSteps ?? Array(0..<steps)
        guard !chosen.isEmpty, Set(chosen).count == chosen.count, chosen.allSatisfy({ (0..<steps).contains($0) }) else {
            throw ForecastError.badOption("the steps to cover must be different, and within the \(steps) forecast")
        }
        let set = Set(chosen)
        return (0..<steps).map(set.contains)
    }
}
