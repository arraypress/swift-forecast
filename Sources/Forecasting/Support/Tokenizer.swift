//
//  Tokenizer.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Text into the tokens of Qwen's language models, each with where it ends in the text.
struct Tokenizer: Sendable {

    private let vocabulary: [String: Int32]
    private let ranks: [String: Int]
    private let symbols: [Character]
    static let endOfText: Int32 = 151_643

    /// A folder with the model's `vocab.json` and `merges.txt`.
    init(folder: URL) throws {
        func read(_ name: String) throws -> Data {
            let file = folder.appending(path: name)
            guard let data = FileManager.default.contents(atPath: file.path) else { throw ForecastError.fileMissing(file.path) }
            return data
        }
        guard let vocabulary = try? JSONDecoder().decode([String: Int32].self, from: read("vocab.json")) else {
            throw ForecastError.badWeights("vocab.json is not a vocabulary")
        }
        self.vocabulary = vocabulary
        let merges = String(decoding: try read("merges.txt"), as: UTF8.self).split(separator: "\n").filter { !$0.hasPrefix("#version") }
        ranks = Dictionary(merges.enumerated().map { (String($0.element), $0.offset) }) { first, _ in first }
        // Every byte has a printable stand-in.
        let printable = Set(Array(33...126) + Array(161...172) + Array(174...255))
        var next = 256
        symbols = (0..<256).map { byte in
            defer { if !printable.contains(byte) { next += 1 } }
            return Character(UnicodeScalar(UInt32(printable.contains(byte) ? byte : next)) ?? " ")
        }
    }

    private static let pieces = try? NSRegularExpression(
        pattern: #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)

    /// The tokens, and how many bytes of the text there are up to the end of each.
    func tokens(_ text: String) -> [(id: Int32, end: Int)] {
        let text = text.precomposedStringWithCanonicalMapping as NSString
        var all: [(Int32, Int)] = [], end = 0
        for match in Self.pieces?.matches(in: text as String, range: NSRange(location: 0, length: text.length)) ?? [] {
            for token in merge(text.substring(with: match.range).utf8.map { String(symbols[Int($0)]) }) {
                // One stand-in for each byte.
                end += token.count
                if let id = vocabulary[token] { all.append((id, end)) }
            }
        }
        return all
    }

    private func merge(_ symbols: [String]) -> [String] {
        var word = symbols
        while word.count > 1 {
            let ranked = (0..<(word.count - 1)).compactMap { index in ranks[word[index] + " " + word[index + 1]].map { ($0, index) } }
            guard let best = ranked.min(by: { $0 < $1 }) else { break }
            word.replaceSubrange(best.1...(best.1 + 1), with: [word[best.1] + word[best.1 + 1]])
        }
        return word
    }
}
