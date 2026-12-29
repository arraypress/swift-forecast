//
//  RelatedColumn.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// Something that moves with the series being forecast: a price, the weather, the day of the week.
public struct RelatedColumn: Sendable, Equatable {

    public var name: String
    /// One value for every step of the series' history.
    public var past: ColumnValues
    /// One value for every step of the forecast, where the future is already known.
    public var future: ColumnValues?

    public init(name: String, past: ColumnValues, future: ColumnValues? = nil) {
        self.name = name
        self.past = past
        self.future = future
    }
}
