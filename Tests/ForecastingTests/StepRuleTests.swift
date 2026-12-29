//
//  StepRuleTests.swift
//  ForecastingTests
//
//  Created by David Sherlock on 2026.
//

import Foundation
import Testing
@testable import Forecasting

struct StepRuleTests {

    private func days(_ text: String...) -> [Date] {
        text.map { try! Date("\($0)T00:00:00Z", strategy: .iso8601) }
    }

    @Test func readsEachKindOfCalendar() {
        #expect(StepRule(dates: days("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-05")) == .days(1))
        #expect(StepRule(dates: days("2026-01-05", "2026-01-12", "2026-01-26")) == .days(7))
        #expect(StepRule(dates: days("2026-01-01", "2026-02-01", "2026-04-01")) == .months(1))
        #expect(StepRule(dates: days("2025-12-31", "2026-03-31", "2026-06-30")) == .months(3))
        #expect(StepRule(dates: days("2024-02-29", "2025-02-28", "2026-02-28")) == .months(12))
        #expect(StepRule(dates: days("2026-01-08", "2026-01-09", "2026-01-12", "2026-01-13")) == .weekdays)
        let hours = (0..<5).map { Date(timeIntervalSince1970: Double($0) * 1800) }
        #expect(StepRule(dates: hours) == .seconds(1800))
    }

    @Test func refusesDatesWithNoRule() {
        #expect(StepRule(dates: days("2026-01-01")) == nil)
        #expect(StepRule(dates: days("2026-01-02", "2026-01-01")) == nil)
        #expect(StepRule(dates: days("2026-01-01", "2026-01-01")) == nil)
        #expect(StepRule(dates: days("2026-01-01", "2026-01-14", "2026-02-03", "2026-02-20", "2026-03-15")) == nil)
    }

    @Test(arguments: [StepRule.days(1), .days(7), .weekdays, .months(1), .months(3), .seconds(900)])
    func datesAndPositionsAgree(_ rule: StepRule) {
        // A Thursday, so that weekends fall inside.
        let first = days("2026-01-01")[0]
        let dates = (0..<40).map { rule.date($0, after: first) }
        #expect(rule.positions(of: dates) == Array(0..<40))
        #expect(StepRule(dates: dates) == rule)
    }

    @Test func monthEndsStayMonthEnds() {
        let end = days("2026-01-31")[0]
        #expect((1...3).map { StepRule.months(1).date($0, after: end) } == days("2026-02-28", "2026-03-31", "2026-04-30"))
    }
}
