//
//  LabelEncoding.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

/// Turning a column of words into numbers the model can read.
enum LabelEncoding {

    /// One target: each word becomes the target's average beside it, pulled a little towards the overall average.
    /// A word never seen before becomes the overall average; a missing word counts as a word of its own.
    static func byTarget(past: [String?], future: [String?]?, target: [Float]) -> (past: [Float], future: [Float]?) {
        var sums: [String?: Double] = [:], counts: [String?: Double] = [:]
        var sum = 0.0, count = 0.0
        for (label, value) in zip(past, target) where value.isFinite {
            sums[label, default: 0] += Double(value)
            counts[label, default: 0] += 1
            sum += Double(value)
            count += 1
        }
        let mean = count > 0 ? sum / count : 0
        let encode = { (label: String?) in Float((mean + sums[label, default: 0]) / (1 + counts[label, default: 0])) }
        return (past.map(encode), future?.map(encode))
    }

    /// Several targets: each word becomes its place in the alphabet, and a missing word the place after the last.
    static func byOrder(past: [String?], future: [String?]?, words: [String]) -> (past: [Float], future: [Float]?) {
        let places = Dictionary(uniqueKeysWithValues: words.enumerated().map { ($0.element, Float($0.offset)) })
        let encode = { (label: String?) in label.map { places[$0] ?? .nan } ?? Float(words.count) }
        return (past.map(encode), future?.map(encode))
    }
}
