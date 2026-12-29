//
//  Forecaster+Checks.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// Looking back: how good forecasts would have been, and what they did not expect.
extension Forecaster {

    /// Forecasts the last few stretches of each target from what came before them, and measures how far out it was.
    ///
    /// - Parameters:
    ///   - season: how many steps before the pattern comes round again, for the guess it is measured against.
    ///   - stretches: how many to try, as far as the history allows.
    /// - Returns: one for each target; `nil` when there is too little history to spare any.
    public func check(_ series: TimeSeries, options: ForecastOptions, season: Int, stretches: Int = 3) throws -> [ForecastCheck]? {
        guard let length = series.targets.first?.count else { return nil }
        let steps = min(options.steps, length / 4)
        let needed = max(12, 2 * season, steps)
        let count = steps > 0 ? min(stretches, (length - needed) / steps) : 0
        guard count > 0 else { return nil }
        var options = options
        options.steps = steps
        options.aggregation = nil
        options.aggregationSteps = nil
        var ours = series.targets.map { _ in [Float]() }, last = ours, seasonal = ours
        var inside = series.targets.map { _ in 0 }, known = inside
        // One at a time: forecast together, a later stretch would show an earlier one its own future.
        for stretch in 1...count {
            let cut = length - stretch * steps
            guard let forecast = try self.forecast([series.cut(at: cut, steps: steps)], options: options).first else { continue }
            for (target, values) in series.targets.enumerated() {
                let truth = Array(values[cut..<(cut + steps)]), past = Array(values[..<cut])
                ours[target] += SimpleGuess.errors(forecast.median(target: target), truth)
                last[target] += SimpleGuess.errors(SimpleGuess.lastValue(past, steps: steps), truth)
                seasonal[target] += SimpleGuess.lastSeason(past, season: season, steps: steps).map { SimpleGuess.errors($0, truth) } ?? []
                let low = forecast.values(at: 0.1, target: target), high = forecast.values(at: 0.9, target: target)
                for step in truth.indices where truth[step].isFinite {
                    known[target] += 1
                    if (low[step]...max(low[step], high[step])).contains(truth[step]) { inside[target] += 1 }
                }
            }
        }
        guard !known.contains(0) else { return nil }
        func mean(_ errors: [Float]) -> Float { errors.reduce(0, +) / Float(max(errors.count, 1)) }
        return series.targets.indices.map { target in
            ForecastCheck(stretches: count, steps: steps, error: mean(ours[target]), lastValueError: mean(last[target]),
                          lastSeasonError: seasonal[target].isEmpty ? nil : mean(seasonal[target]),
                          insideRange: Float(inside[target]) / Float(known[target]))
        }
    }

    /// The recent values that fell outside the range forecast from what came before them.
    ///
    /// - Parameters:
    ///   - recent: how many steps to look back over.
    ///   - range: how much of what usually happens the range covers: 0.99 is meant to flag one ordinary value in a hundred.
    ///   - window: how many steps to forecast at a time.
    /// - Returns: for each target, oldest first.
    public func unusual(_ series: TimeSeries, options: ForecastOptions, recent: Int, range: Float = 0.99,
                        window: Int) throws -> [[UnusualValue]] {
        guard range > 0, range < 1 else { throw ForecastError.badOption("the range must be between 0 and 1") }
        guard recent >= 1, window >= 1 else { throw ForecastError.badOption("look back over at least one step") }
        let length = series.targets.first?.count ?? 0
        var start = max(length - recent, 12)
        guard start < length else { throw ForecastError.badInput("there is too little history to say what is usual") }
        var seen = series
        var found = series.targets.map { _ in [UnusualValue]() }
        var options = options
        options.aggregation = nil
        options.aggregationSteps = nil
        while start < length {
            let steps = min(window, length - start)
            options.steps = steps
            guard let forecast = try self.forecast([seen.cut(at: start, steps: steps)], options: options).first else { break }
            for target in series.targets.indices {
                let middle = forecast.median(target: target)
                let low = forecast.values(at: (1 - range) / 2, target: target), high = forecast.values(at: (1 + range) / 2, target: target)
                for step in 0..<steps {
                    let value = series.targets[target][start + step]
                    guard value.isFinite, value < low[step] || value > high[step] else { continue }
                    found[target].append(UnusualValue(index: start + step, value: value, expected: middle[step],
                                                      low: low[step], high: high[step]))
                    // What is unusual says nothing about what is usual.
                    seen.targets[target][start + step] = .nan
                }
            }
            start += steps
        }
        return found
    }
}
