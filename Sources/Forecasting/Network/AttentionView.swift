//
//  AttentionView.swift
//  Forecasting
//
//  Created by David Sherlock on 2026.
//

import Foundation
import MLX

/// What each position may look at, the same for every block.
struct AttentionView {
    /// `[rows, 1, 1, positions]`
    let timeMask: MLXArray
    let timeLength: MLXArray
    let time: Rotation
    /// `[positions, 1, rows, rows]`, unless every row stands alone.
    let groupMask: MLXArray?
    /// `[positions, rows]`
    let groupLength: MLXArray?
    /// The patches of history with a value in them.
    let knownPatches: MLXArray
    /// The words and the level in front of the history.
    let prefix: Int

    /// `kept` is 1 at every position there is something to see: `[rows, positions]`.
    init(kept: MLXArray, positions: MLXArray, groups: [Int]?, knownPatches: MLXArray, prefix: Int, patches: Int,
         _ config: ModelConfiguration) {
        let hidden = -Float.greatestFiniteMagnitude
        func length(_ n: MLXArray, _ reference: Float) -> MLXArray {
            1 + log(maximum(n, 1) / reference) / logf(reference)
        }
        timeMask = ((1 - kept) * hidden).reshaped(kept.dim(0), 1, 1, kept.dim(1))
        let read = kept[0..., ..<(kept.dim(1) - patches)].sum(axis: 1, keepDims: true)
        timeLength = broadcast(length(read, config.logn_ref_time), to: kept.shape)
        time = .time(positions, width: config.d_kv, theta: config.rope_theta)
        self.knownPatches = knownPatches
        self.prefix = prefix
        guard let groups else { (groupMask, groupLength) = (nil, nil); return }
        let ids = MLXArray(groups.map(Int32.init))
        let together = (ids.expandedDimensions(axis: 1) .== ids.expandedDimensions(axis: 0)).asType(.float32)
        let seen = together.expandedDimensions(axis: 0) * kept.T.expandedDimensions(axis: 1)
        groupMask = ((1 - seen) * hidden).expandedDimensions(axis: 1)
        groupLength = length(matmul(together, kept), config.logn_ref_group).T
    }
}
