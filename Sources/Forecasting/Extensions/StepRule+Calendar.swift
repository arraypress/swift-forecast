//
//  StepRule+Calendar.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

extension StepRule {

    /// Dates are read and counted in one fixed calendar, so that no day is an hour short.
    static let calendar: Calendar = {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = .gmt
        return calendar
    }()

    /// The rule that rising dates follow, gaps allowed; `nil` when they follow none.
    public init?(dates: [Date]) {
        guard dates.count > 1, zip(dates.dropFirst(), dates).allSatisfy({ $0 > $1 }) else { return nil }
        let calendar = Self.calendar
        let parts = dates.map { calendar.dateComponents([.year, .month, .day, .hour, .minute, .second, .weekday], from: $0) }
        func same(_ path: KeyPath<DateComponents, Int?>) -> Bool { Set(parts.map { $0[keyPath: path] }).count == 1 }
        let sameTime = same(\.hour) && same(\.minute) && same(\.second)
        let monthEnds = dates.allSatisfy { calendar.component(.day, from: $0.addingTimeInterval(86_400)) == 1 }
        if sameTime, same(\.day) || monthEnds {
            let months = parts.map { ($0.year ?? 0) * 12 + ($0.month ?? 0) }
            self = .months(Self.commonStep(zip(months.dropFirst(), months).map { $0 - $1 }))
            return
        }
        let gaps = zip(dates.dropFirst(), dates).map { Int($0.timeIntervalSince($1).rounded()) }
        guard sameTime else {
            let step = Self.commonStep(gaps)
            // A step far smaller than the usual gap means the dates only happen to share a divisor.
            guard step > 0, gaps.sorted()[gaps.count / 2] <= step * 4 else { return nil }
            self = .seconds(step)
            return
        }
        let days = gaps.map { $0 / 86_400 }
        let weekends = parts.contains { $0.weekday == 1 || $0.weekday == 7 }
        if !weekends, days.min() == 1, days.reduce(0, +) >= 5 { self = .weekdays; return }
        let step = Self.commonStep(days)
        guard days.sorted()[days.count / 2] <= step * 4 else { return nil }
        self = .days(step)
    }

    private static func commonStep(_ gaps: [Int]) -> Int {
        gaps.reduce(0) { a, b in
            var (a, b) = (a, b)
            while b != 0 { (a, b) = (b, a % b) }
            return a
        }
    }

    /// The date `count` steps after `date`.
    public func date(_ count: Int, after date: Date) -> Date {
        let calendar = Self.calendar
        switch self {
        case .seconds(let size): return date.addingTimeInterval(Double(size * count))
        case .days(let size): return date.addingTimeInterval(Double(size * count) * 86_400)
        case .months(let size):
            let isEnd = calendar.component(.day, from: date.addingTimeInterval(86_400)) == 1
            guard isEnd else { return calendar.date(byAdding: .month, value: size * count, to: date) ?? date }
            // The last day of a month leads to the last day of another.
            let next = calendar.date(byAdding: .month, value: size * count, to: date.addingTimeInterval(86_400)) ?? date
            return next.addingTimeInterval(-86_400)
        case .weekdays:
            var day = date, left = count
            while left > 0 {
                day = day.addingTimeInterval(86_400)
                if !calendar.isDateInWeekend(day) { left -= 1 }
            }
            return day
        }
    }

    /// Where each date falls, in steps from the first. The dates follow this rule.
    public func positions(of dates: [Date]) -> [Int] {
        guard let first = dates.first else { return [] }
        let calendar = Self.calendar
        func months(_ date: Date) -> Int { calendar.component(.year, from: date) * 12 + calendar.component(.month, from: date) }
        switch self {
        case .seconds(let size): return dates.map { Int($0.timeIntervalSince(first).rounded()) / size }
        case .days(let size): return dates.map { Int($0.timeIntervalSince(first).rounded()) / (86_400 * size) }
        case .months(let size): return dates.map { (months($0) - months(first)) / size }
        case .weekdays:
            let offset = (calendar.component(.weekday, from: first) + 5) % 7
            return dates.map { date in
                let days = offset + Int(date.timeIntervalSince(first).rounded()) / 86_400
                return days / 7 * 5 + min(days % 7, 5) - offset
            }
        }
    }

    /// How many steps before the usual pattern comes round again: a day, a week or a year. 1 where there is none.
    public var season: Int {
        switch self {
        case .seconds(let size): size < 86_400 && 86_400 % size == 0 ? 86_400 / size : 1
        case .days(1): 7
        case .days(7): 52
        case .days: 1
        case .weekdays: 5
        case .months(let size): size < 12 && 12 % size == 0 ? 12 / size : 1
        }
    }

    /// Steps of a day or more, for which the model's authors look for trends.
    public var isDailyOrSlower: Bool {
        if case .seconds(let size) = self { size >= 86_400 } else { true }
    }

    /// In words: "day", "2 weeks", "month".
    public var name: String {
        func many(_ count: Int, _ unit: String) -> String { count == 1 ? unit : "\(count) \(unit)s" }
        switch self {
        case .weekdays: return "weekday"
        case .months(let size): return size % 12 == 0 ? many(size / 12, "year") : many(size, "month")
        case .days(let size): return size % 7 == 0 ? many(size / 7, "week") : many(size, "day")
        case .seconds(let size):
            if size % 3600 == 0 { return many(size / 3600, "hour") }
            return size % 60 == 0 ? many(size / 60, "minute") : many(size, "second")
        }
    }
}
