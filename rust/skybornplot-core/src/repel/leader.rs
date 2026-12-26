//! Leader-line segment generation clipped accurately to label bounding-box edges.

use super::{safe_clamp, RepelConfig};

/// Compute clipped leader-line segments from anchor points to label bounding-box borders.
///
/// For each label `i`, finds the closest point `(bx, by)` on the inset label rectangle
/// `[px - hw, px + hw] x [py - hh, py + hh]` to `(ax, ay)`. Segments shorter than
/// `config.leader_min_dist_px` are omitted.
pub fn build_leader_segments(
    anchors: &[f64],
    positions: &[f64],
    box_sizes: &[f64],
    config: &RepelConfig,
) -> (Vec<f64>, Vec<usize>) {
    let n = anchors.len() / 2;
    let mut segments = Vec::with_capacity(n * 4);
    let mut indices = Vec::with_capacity(n);

    for i in 0..n {
        let base = i * 2;
        let ax = anchors[base];
        let ay = anchors[base + 1];
        let px = positions[base];
        let py = positions[base + 1];
        let bw = box_sizes[base];
        let bh = box_sizes[base + 1];

        let inset = config.leader_inset_px.min(0.25 * bw.min(bh));
        let hw = (0.5 * bw - inset).max(0.0);
        let hh = (0.5 * bh - inset).max(0.0);

        let ex = safe_clamp(ax, px - hw, px + hw);
        let ey = safe_clamp(ay, py - hh, py + hh);
        let dist = (ex - ax).hypot(ey - ay);
        if dist >= config.leader_min_dist_px {
            segments.push(ax);
            segments.push(ay);
            segments.push(ex);
            segments.push(ey);
            indices.push(i);
        }
    }

    (segments, indices)
}
