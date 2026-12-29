//
//  StatementTests.swift
//  ForecastingTests
//
//  Created by David Sherlock on 2026.
//

import Testing
@testable import Forecasting

struct StatementTests {

    @Test func eventsInTheModelsWords() {
        let past = [Float](repeating: 50, count: 20) + [10, 90]
        func say(_ event: Event) -> String { event.statement(after: past, steps: 14).sentence }
        #expect(say(.level(0, from: 4, until: 6)) == "a temporary negative level shift, occurring at 4 steps into the forecast window, "
                + "returning to the previous baseline 7 steps into the forecast window, with values at exactly 0 while it lasts.")
        #expect(say(.change(0.2, from: 1, until: nil)) == "a lasting positive level shift, occurring at 1 step into the forecast window, "
                + "settling at a new baseline going forward, with a height about 20% of its recent level.")
        #expect(say(.change(-0.2, from: 1, until: nil)).hasSuffix("taking the series to about 20% below its recent level."))
        #expect(say(.peak(72.5, at: 3)).hasSuffix("with its extreme at about 72.5."))
        #expect(say(.drift(20, from: -3, until: 9)).hasPrefix("a falling drift in the mean, beginning 3 steps before the forecast window, "))
        #expect(say(.ceiling(80)).contains("inside the observed range") && say(.ceiling(200)).contains("above the highest value"))
        #expect(Event.level(9, from: 2, until: nil).statement(after: past, steps: 14).episodes == [2...13])
    }

    @Test func ratiosAreWrittenAsLearned() {
        #expect(StatementLayout.decimals("about 3 of the context range, 2x, 2.5x, 40 steps") == "about 3.0 of the context range, 2.0x, 2.5x, 40 steps")
    }

    @Test func markersShowWhen() {
        #expect(MarkerRows.row(Statement("", kind: .levelShift, episodes: [-1...1]), past: 3, steps: 3) == [0, 0, 1, 1, 1, 0])
        #expect(MarkerRows.row(Statement("", kind: .jump, episodes: [1...2]), past: 1, steps: 3) == [0, 0, 1, 0])
        #expect(MarkerRows.row(Statement("", kind: .censor), past: 1, steps: 1) == [1, 1])
        let wave = MarkerRows.row(Statement("", kind: .seasonality, episodes: [0...0], period: 4), past: 4, steps: 4)
        #expect(zip(wave, [1, 0, -1, 0, 1, 0, -1, 0]).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    @Test func badStatementsAreRefused() {
        func refuses(_ statement: Statement) {
            #expect(throws: ForecastError.self) { try StatementLayout.lay([statement], columns: [nil, "price"], targets: 1, past: 4, steps: 2) }
        }
        refuses(Statement("", kind: .censor, column: "weather"))
        refuses(Statement("", kind: .seasonality, period: 0))
        refuses(Statement("", kind: .censor, floor: 2, ceiling: 1))
    }
}
