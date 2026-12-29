//
//  PatchLayout.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// Rows cut into patches of a few steps: when they are, what they hold, and which steps are known.
struct PatchLayout {
    let values: [Float]
    /// Which patches of the past hold a value, row after row.
    let known: [Bool]
    let pastCount: Int
    let width: Int
    private let rows: Int

    init(_ input: NetworkInput, _ scales: [RowScale], patch: Int, timeScale: Int, arcsinh: Bool) {
        let length = input.batch.rows.first?.count ?? 0
        let past = (length + patch - 1) / patch, empty = past * patch - length
        var values: [Float] = [], known: [Bool] = []
        values.reserveCapacity(input.batch.rows.count * (past + input.patches) * patch * 3)
        for (index, row) in input.batch.rows.enumerated() {
            let future = input.batch.future[index]
            for block in 0..<(past + input.patches) {
                let steps = (block * patch)..<((block + 1) * patch)
                values += steps.map { Float($0 - past * patch) / Float(timeScale) }
                let raw = steps.map { step -> Float in
                    if block < past { return step < empty ? .nan : row[step - empty] }
                    let ahead = step - past * patch
                    return ahead < future.count ? future[ahead] : .nan
                }
                let scale = scales[index]
                values += raw.map { value in
                    guard !value.isNaN else { return 0 }
                    return scale.isRaw ? value : Scaling.apply(value, scale, arcsinh: arcsinh)
                }
                values += raw.map { $0.isNaN ? 0 : 1 }
                if block < past { known.append(raw.contains { !$0.isNaN }) }
            }
        }
        self.values = values
        self.known = known
        pastCount = past
        width = patch * 3
        rows = input.batch.rows.count
    }

    /// Where the words in front of each row stand in time: one place before its group's history begins, so that a
    /// row's forecast does not depend on how long the other rows in the batch are.
    func anchors(groups: [Int]) -> [Float] {
        var first: [Int: Int] = [:]
        for row in 0..<rows {
            guard let start = known[(row * pastCount)..<((row + 1) * pastCount)].firstIndex(of: true) else { continue }
            first[groups[row]] = min(first[groups[row]] ?? .max, start - row * pastCount)
        }
        return groups.map { Float((first[$0] ?? pastCount - 1) - 1) }
    }
}
