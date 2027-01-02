//! NCL-faithful streamline integrator, spatial-hash crossover checking,
//! periodic post-crossover arrowhead placement, and arrowhead geometry builders.

use crate::common::spatial_hash::{clamp_f64_to_i64, SpatialBuckets, EMPTY, NEIGHBOR_OFFSETS};
use crate::ncl_curly::spatial_hash::normalize_viewport_dims;
use crate::ncl_curly::{fast_hypot, thin_display_candidates};

use super::grid::RectilinearDisplayGrid;
use super::interp::VectorField2D;
use super::{
    IntegrationDirection, NclStreamError, NclStreamResult, StreamArrowStyle, StreamlineConfig,
};

const MIN_STEP_EPS: f64 = 1e-6;
const MIN_CURVE_LEN_PX: f64 = 1e-4;
const TANGENT_EPS: f64 = 1e-12;

#[derive(Clone, Copy)]
struct PointState {
    cx: f64,
    cy: f64,
    ix: usize,
    iy: usize,
    disp_x: f64,
    disp_y: f64,
    data_x: f64,
    data_y: f64,
    tx: f64,
    ty: f64,
    duv: f64,
}

#[derive(Clone, Copy)]
struct TraceVertex {
    ix: usize,
    iy: usize,
    disp_x: f64,
    disp_y: f64,
    data_x: f64,
    data_y: f64,
    tx: f64,
    ty: f64,
    signed_box_seq: i32,
    signed_arc_px: f64,
}

#[derive(Clone, Copy)]
pub(super) struct HashPoint {
    x: f64,
    y: f64,
    curve_id: u32,
    signed_box_seq: i32,
    signed_arc_px: f64,
    next: u32,
}

pub(super) struct PendingSelfHash {
    buckets: SpatialBuckets,
    points: Vec<HashPoint>,
    touched_buckets: Vec<(i64, i64)>,
}

impl PendingSelfHash {
    pub(super) fn new(viewport_width: f64, viewport_height: f64, spacing_px: f64) -> Self {
        let bucket_size = spacing_px.max(1.0);
        let bucket_scale = 1.0 / bucket_size;
        let max_dim = viewport_width.max(viewport_height).max(1.0);
        Self {
            buckets: SpatialBuckets::new(max_dim * bucket_scale),
            points: Vec::with_capacity(256),
            touched_buckets: Vec::with_capacity(256),
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        for &(bx, by) in &self.touched_buckets {
            self.buckets.set_head(bx, by, EMPTY);
        }
        self.touched_buckets.clear();
        self.points.clear();
    }

    #[inline]
    pub(super) fn insert(
        &mut self,
        (bx, by): (i64, i64),
        x: f64,
        y: f64,
        curve_id: u32,
        signed_box_seq: i32,
        signed_arc_px: f64,
    ) {
        let new_id = self.points.len() as u32;
        let prev = self.buckets.push(bx, by, new_id);
        if prev == EMPTY {
            self.touched_buckets.push((bx, by));
        }
        self.points.push(HashPoint {
            x,
            y,
            curve_id,
            signed_box_seq,
            signed_arc_px,
            next: prev,
        });
    }

    #[cfg(test)]
    pub(super) fn points(&self) -> &[HashPoint] {
        &self.points
    }

    #[cfg(test)]
    pub(super) fn is_overflow_empty(&self) -> bool {
        self.buckets.overflow.is_empty()
    }
}

pub(super) struct LineSpatialHash {
    origin_x: f64,
    origin_y: f64,
    bucket_scale: f64,
    spacing_sq: f64,
    buckets: SpatialBuckets,
    points: Vec<HashPoint>,
}

impl LineSpatialHash {
    pub(super) fn new(
        origin_x: f64,
        origin_y: f64,
        viewport_width: f64,
        viewport_height: f64,
        spacing_px: f64,
    ) -> Self {
        let bucket_size = spacing_px.max(1.0);
        let bucket_scale = 1.0 / bucket_size;
        let max_dim = viewport_width.max(viewport_height).max(1.0);
        Self {
            origin_x,
            origin_y,
            bucket_scale,
            spacing_sq: spacing_px * spacing_px,
            buckets: SpatialBuckets::new(max_dim * bucket_scale),
            points: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn bucket_coords(&self, x: f64, y: f64) -> (i64, i64) {
        let bx = clamp_f64_to_i64(((x - self.origin_x) * self.bucket_scale).floor());
        let by = clamp_f64_to_i64(((y - self.origin_y) * self.bucket_scale).floor());
        (bx, by)
    }

    #[inline]
    fn is_self_collision(
        pt: &HashPoint,
        signed_box_seq: i32,
        signed_arc_px: f64,
        self_exclusion_boxes: i32,
        self_exclusion_arc_px: f64,
    ) -> bool {
        if self_exclusion_arc_px > 0.0 {
            (signed_arc_px - pt.signed_arc_px).abs() > self_exclusion_arc_px
        } else {
            (signed_box_seq - pt.signed_box_seq).abs() > self_exclusion_boxes
        }
    }

    fn point_collides_within(&self, px: f64, py: f64, radius_px: f64) -> bool {
        if radius_px <= 0.0 {
            return false;
        }
        let radius_sq = radius_px * radius_px;
        let (bx, by) = self.bucket_coords(px, py);
        for &(ox, oy) in &NEIGHBOR_OFFSETS {
            let mut cur = self.buckets.get(bx + ox, by + oy);
            while cur != EMPTY {
                let pt = &self.points[cur as usize];
                let dx = pt.x - px;
                let dy = pt.y - py;
                if dx * dx + dy * dy < radius_sq {
                    return true;
                }
                cur = pt.next;
            }
        }
        let reach = ((radius_px * self.bucket_scale).ceil() as i64).clamp(1, 16);
        if reach <= 1 {
            return false;
        }
        for oy in -reach..=reach {
            for ox in -reach..=reach {
                if ox.abs() <= 1 && oy.abs() <= 1 {
                    continue;
                }
                let mut cur = self.buckets.get(bx + ox, by + oy);
                while cur != EMPTY {
                    let pt = &self.points[cur as usize];
                    let dx = pt.x - px;
                    let dy = pt.y - py;
                    if dx * dx + dy * dy < radius_sq {
                        return true;
                    }
                    cur = pt.next;
                }
            }
        }
        false
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "spatial hash point collision check takes unpacked coordinates, exclusion range, and spacing radii"
    )]
    pub(super) fn point_collides(
        &self,
        px: f64,
        py: f64,
        curve_id: u32,
        signed_box_seq: i32,
        signed_arc_px: f64,
        self_exclusion_boxes: i32,
        self_exclusion_arc_px: f64,
        pending_self: Option<&PendingSelfHash>,
    ) -> bool {
        let (bx, by) = self.bucket_coords(px, py);
        for &(ox, oy) in &NEIGHBOR_OFFSETS {
            let mut cur = self.buckets.get(bx + ox, by + oy);
            while cur != EMPTY {
                let pt = &self.points[cur as usize];
                let dx = pt.x - px;
                let dy = pt.y - py;
                if dx * dx + dy * dy < self.spacing_sq {
                    if pt.curve_id != curve_id {
                        return true;
                    }
                    if Self::is_self_collision(
                        pt,
                        signed_box_seq,
                        signed_arc_px,
                        self_exclusion_boxes,
                        self_exclusion_arc_px,
                    ) {
                        return true;
                    }
                }
                cur = pt.next;
            }
        }
        if let Some(pending) = pending_self {
            for &(ox, oy) in &NEIGHBOR_OFFSETS {
                let mut cur = pending.buckets.get(bx + ox, by + oy);
                while cur != EMPTY {
                    let pt = &pending.points[cur as usize];
                    if Self::is_self_collision(
                        pt,
                        signed_box_seq,
                        signed_arc_px,
                        self_exclusion_boxes,
                        self_exclusion_arc_px,
                    ) {
                        let dx = pt.x - px;
                        let dy = pt.y - py;
                        if dx * dx + dy * dy < self.spacing_sq {
                            return true;
                        }
                    }
                    cur = pt.next;
                }
            }
        }
        false
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "spatial hash segment collision check takes unpacked endpoints, exclusion range, and spacing radii"
    )]
    pub(super) fn segment_collides(
        &self,
        x0: f64,
        y0: f64,
        arc0: f64,
        x1: f64,
        y1: f64,
        arc1: f64,
        curve_id: u32,
        signed_box_seq: i32,
        self_exclusion_boxes: i32,
        self_exclusion_arc_px: f64,
        pending_self: Option<&PendingSelfHash>,
        spacing_px: f64,
        subsample_ratio: f64,
    ) -> bool {
        if self.point_collides(
            x1,
            y1,
            curve_id,
            signed_box_seq,
            arc1,
            self_exclusion_boxes,
            self_exclusion_arc_px,
            pending_self,
        ) {
            return true;
        }
        let seg_len = fast_hypot(x1 - x0, y1 - y0);
        if seg_len > spacing_px * 0.5 && spacing_px > 0.0 {
            let sub_steps = (seg_len / (spacing_px * subsample_ratio)).ceil() as usize;
            let n_sub = sub_steps.clamp(2, 32);
            for s in 1..n_sub {
                let t = (s as f64) / (n_sub as f64);
                let mx = x0 + t * (x1 - x0);
                let my = y0 + t * (y1 - y0);
                let ma = arc0 + t * (arc1 - arc0);
                if self.point_collides(
                    mx,
                    my,
                    curve_id,
                    signed_box_seq,
                    ma,
                    self_exclusion_boxes,
                    self_exclusion_arc_px,
                    pending_self,
                ) {
                    return true;
                }
            }
        }
        false
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "linear point collision check takes unpacked coordinates, polyline slices, and spacing radii"
    )]
    pub(super) fn point_collides_linear(
        &self,
        px: f64,
        py: f64,
        curve_id: u32,
        signed_box_seq: i32,
        signed_arc_px: f64,
        self_exclusion_boxes: i32,
        self_exclusion_arc_px: f64,
        pending_self: &[HashPoint],
    ) -> bool {
        if self.point_collides(
            px,
            py,
            curve_id,
            signed_box_seq,
            signed_arc_px,
            self_exclusion_boxes,
            self_exclusion_arc_px,
            None,
        ) {
            return true;
        }
        for pt in pending_self {
            if Self::is_self_collision(
                pt,
                signed_box_seq,
                signed_arc_px,
                self_exclusion_boxes,
                self_exclusion_arc_px,
            ) {
                let dx = pt.x - px;
                let dy = pt.y - py;
                if dx * dx + dy * dy < self.spacing_sq {
                    return true;
                }
            }
        }
        false
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "linear segment collision check takes unpacked endpoints, polyline slices, and spacing radii"
    )]
    pub(super) fn segment_collides_linear(
        &self,
        x0: f64,
        y0: f64,
        arc0: f64,
        x1: f64,
        y1: f64,
        arc1: f64,
        curve_id: u32,
        signed_box_seq: i32,
        self_exclusion_boxes: i32,
        self_exclusion_arc_px: f64,
        pending_self: &[HashPoint],
        spacing_px: f64,
        subsample_ratio: f64,
    ) -> bool {
        if self.point_collides_linear(
            x1,
            y1,
            curve_id,
            signed_box_seq,
            arc1,
            self_exclusion_boxes,
            self_exclusion_arc_px,
            pending_self,
        ) {
            return true;
        }
        let seg_len = fast_hypot(x1 - x0, y1 - y0);
        if seg_len > spacing_px * 0.5 && spacing_px > 0.0 {
            let sub_steps = (seg_len / (spacing_px * subsample_ratio)).ceil() as usize;
            let n_sub = sub_steps.clamp(2, 32);
            for s in 1..n_sub {
                let t = (s as f64) / (n_sub as f64);
                let mx = x0 + t * (x1 - x0);
                let my = y0 + t * (y1 - y0);
                let ma = arc0 + t * (arc1 - arc0);
                if self.point_collides_linear(
                    mx,
                    my,
                    curve_id,
                    signed_box_seq,
                    ma,
                    self_exclusion_boxes,
                    self_exclusion_arc_px,
                    pending_self,
                ) {
                    return true;
                }
            }
        }
        false
    }

    fn insert_point(
        &mut self,
        x: f64,
        y: f64,
        curve_id: u32,
        signed_box_seq: i32,
        signed_arc_px: f64,
    ) {
        let (bx, by) = self.bucket_coords(x, y);
        let new_id = self.points.len() as u32;
        let prev = self.buckets.push(bx, by, new_id);
        self.points.push(HashPoint {
            x,
            y,
            curve_id,
            signed_box_seq,
            signed_arc_px,
            next: prev,
        });
    }

    fn commit_polyline(
        &mut self,
        poly: &[TraceVertex],
        curve_id: u32,
        spacing_px: f64,
        subsample_ratio: f64,
    ) {
        if poly.is_empty() {
            return;
        }
        self.insert_point(
            poly[0].disp_x,
            poly[0].disp_y,
            curve_id,
            poly[0].signed_box_seq,
            poly[0].signed_arc_px,
        );
        for win in poly.windows(2) {
            let a = win[0];
            let b = win[1];
            let seg_len = fast_hypot(b.disp_x - a.disp_x, b.disp_y - a.disp_y);
            if seg_len > spacing_px * 0.5 && spacing_px > 0.0 {
                let sub_steps = (seg_len / (spacing_px * subsample_ratio)).ceil() as usize;
                let n_sub = sub_steps.clamp(2, 32);
                for s in 1..n_sub {
                    let t = (s as f64) / (n_sub as f64);
                    self.insert_point(
                        a.disp_x + t * (b.disp_x - a.disp_x),
                        a.disp_y + t * (b.disp_y - a.disp_y),
                        curve_id,
                        b.signed_box_seq,
                        a.signed_arc_px + t * (b.signed_arc_px - a.signed_arc_px),
                    );
                }
            }
            self.insert_point(
                b.disp_x,
                b.disp_y,
                curve_id,
                b.signed_box_seq,
                b.signed_arc_px,
            );
        }
    }
}

struct ArrowSpatialHash {
    origin_x: f64,
    origin_y: f64,
    bucket_scale: f64,
    buckets: SpatialBuckets,
    points: Vec<(f64, f64, u32)>,
}

impl ArrowSpatialHash {
    fn new(
        origin_x: f64,
        origin_y: f64,
        viewport_width: f64,
        viewport_height: f64,
        nominal_sep_px: f64,
    ) -> Self {
        let bucket_size = nominal_sep_px.max(1.0);
        let bucket_scale = 1.0 / bucket_size;
        let max_dim = viewport_width.max(viewport_height).max(1.0);
        Self {
            origin_x,
            origin_y,
            bucket_scale,
            buckets: SpatialBuckets::new(max_dim * bucket_scale),
            points: Vec::new(),
        }
    }

    #[inline]
    fn bucket_coords(&self, x: f64, y: f64) -> (i64, i64) {
        let bx = clamp_f64_to_i64(((x - self.origin_x) * self.bucket_scale).floor());
        let by = clamp_f64_to_i64(((y - self.origin_y) * self.bucket_scale).floor());
        (bx, by)
    }

    fn overlaps(&self, x: f64, y: f64, min_sep_px: f64) -> bool {
        if min_sep_px <= 0.0 {
            return false;
        }
        let sep_sq = min_sep_px * min_sep_px;
        let (bx, by) = self.bucket_coords(x, y);
        let cell_reach = (min_sep_px * self.bucket_scale).ceil() as i64;
        let reach = cell_reach.clamp(1, 4);
        for oy in -reach..=reach {
            for ox in -reach..=reach {
                let mut cur = self.buckets.get(bx + ox, by + oy);
                while cur != EMPTY {
                    let (ax, ay, next) = self.points[cur as usize];
                    let dx = ax - x;
                    let dy = ay - y;
                    if dx * dx + dy * dy < sep_sq {
                        return true;
                    }
                    cur = next;
                }
            }
        }
        false
    }

    fn insert(&mut self, x: f64, y: f64) {
        let (bx, by) = self.bucket_coords(x, y);
        let new_id = self.points.len() as u32;
        let prev = self.buckets.push(bx, by, new_id);
        self.points.push((x, y, prev));
    }
}

/// Evaluate local vector field, `duv`, and display-space unit tangent at computational `(cx, cy)`.
#[inline]
fn sample_point_state(
    grid: &RectilinearDisplayGrid<'_>,
    field: &VectorField2D,
    config: &StreamlineConfig,
    cx: f64,
    cy: f64,
) -> Option<PointState> {
    let (ix, ix_next, sx, iy, sy) = grid.resolve_cell(cx, cy)?;
    if !field.is_cell_valid(ix, iy) {
        return None;
    }
    let eval = grid.eval_display(cx, cy)?;
    let (data_x, data_y) = grid.compc_to_data(cx, cy)?;
    if config.geographic_cos_lat && data_y.abs() >= config.polar_lat_limit_deg {
        return None;
    }

    let sample = field.interp_norm_and_raw_cell(ix, ix_next, sx, iy, sy, config.interpolation)?;
    let (u_scaled, v_scaled, raw_scale, duv) = (
        sample.u_scaled,
        sample.v_scaled,
        sample.raw_scale,
        sample.duv,
    );
    if !duv.is_finite()
        || duv <= config.min_duv_cutoff
        || !raw_scale.is_finite()
        || raw_scale <= 0.0
    {
        return None;
    }
    let raw_norm = fast_hypot(u_scaled, v_scaled);
    if !raw_norm.is_finite() || raw_norm <= TANGENT_EPS * raw_scale {
        return None;
    }

    let (tx, ty) = if config.map_direction {
        if eval.dx_cell <= 0.0 || eval.dy_cell <= 0.0 {
            return None;
        }
        let u_eff = if config.geographic_cos_lat {
            let cos_lat = data_y.to_radians().cos();
            if !cos_lat.is_finite() || cos_lat.abs() <= MIN_STEP_EPS {
                return None;
            }
            u_scaled / cos_lat
        } else {
            u_scaled
        };
        let j00_d = eval.j00_c / eval.dx_cell;
        let j01_d = eval.j01_c / eval.dy_cell;
        let j10_d = eval.j10_c / eval.dx_cell;
        let j11_d = eval.j11_c / eval.dy_cell;
        let col_scale =
            (fast_hypot(j00_d, j10_d) * u_eff.abs()).max(fast_hypot(j01_d, j11_d) * v_scaled.abs());
        if !col_scale.is_finite() || col_scale <= 0.0 {
            return None;
        }
        let vx = j00_d * u_eff + j01_d * v_scaled;
        let vy = j10_d * u_eff + j11_d * v_scaled;
        let norm = fast_hypot(vx, vy);
        if !norm.is_finite() || norm <= TANGENT_EPS * col_scale {
            return None;
        }
        (vx / norm, vy / norm)
    } else {
        (u_scaled / raw_norm, v_scaled / raw_norm)
    };

    Some(PointState {
        cx,
        cy,
        ix,
        iy,
        disp_x: eval.disp_x,
        disp_y: eval.disp_y,
        data_x,
        data_y,
        tx,
        ty,
        duv,
    })
}

/// Verify every intermediate cell traversed along computational segment `(cx0, cy0) -> (cx1, cy1)`
/// is valid in `field`, guaranteeing 1-cell invalid/NaN barriers are never skipped on fine grids.
#[inline]
fn compc_segment_cells_valid(
    grid: &RectilinearDisplayGrid<'_>,
    field: &VectorField2D,
    start: (f64, f64, usize, usize),
    end: (f64, f64, usize, usize),
) -> bool {
    let (cx0, cy0, ix0, iy0) = start;
    let (cx1, cy1, ix1, iy1) = end;
    if ix0 == ix1 && iy0 == iy1 {
        return true;
    }
    let raw_dx = ix1.abs_diff(ix0);
    let dx_seg = if grid.cyclic.cyclic_x && grid.cell_nx > 0 {
        raw_dx.min(grid.cell_nx.saturating_sub(raw_dx))
    } else {
        raw_dx
    };
    let dy_seg = iy1.abs_diff(iy0);
    let seg_span = dx_seg.max(dy_seg);
    if seg_span == 0 {
        return true;
    }
    let mut dcx = cx1 - cx0;
    if grid.cyclic.cyclic_x {
        let period = grid.cyclic.cx_period;
        if dcx > 0.5 * period {
            dcx -= period;
        } else if dcx < -0.5 * period {
            dcx += period;
        }
    }
    let dcy = cy1 - cy0;
    let denom = (seg_span + 1) as f64;
    for k in 1..=seg_span {
        let u = (k as f64) / denom;
        let Some((cix, _, _, ciy, _)) = grid.resolve_cell(cx0 + u * dcx, cy0 + u * dcy) else {
            return false;
        };
        if !field.is_cell_valid(cix, ciy) {
            return false;
        }
    }
    true
}

/// Check that a step between two display positions does not cross a seam cell or jump excessively.
#[inline]
fn step_preserves_continuity(
    grid: &RectilinearDisplayGrid<'_>,
    field: &VectorField2D,
    cur: &PointState,
    next: &PointState,
    max_jump_px: f64,
    config: &StreamlineConfig,
) -> bool {
    let dist = fast_hypot(next.disp_x - cur.disp_x, next.disp_y - cur.disp_y);
    if !dist.is_finite() || dist > max_jump_px {
        return false;
    }
    if next.ix == cur.ix && next.iy == cur.iy {
        return true;
    }
    let raw_dx = next.ix.abs_diff(cur.ix);
    let dx_cells_cyclic = if grid.cyclic.cyclic_x && grid.cell_nx > 0 {
        raw_dx.min(grid.cell_nx.saturating_sub(raw_dx))
    } else {
        raw_dx
    };
    let dy_cells = next.iy.abs_diff(cur.iy);
    let span = dx_cells_cyclic.max(dy_cells);
    let n_samples = span.clamp(1, 8);
    let denom = (n_samples + 1) as f64;

    let mut hint_cx = cur.cx;
    let mut hint_cy = cur.cy;
    let mut prev_ix = cur.ix;
    let mut prev_iy = cur.iy;
    let mut prev_dx = cur.disp_x;
    let mut prev_dy = cur.disp_y;

    for s in 1..=n_samples {
        let t = (s as f64) / denom;
        let sample_dx = cur.disp_x + t * (next.disp_x - cur.disp_x);
        let sample_dy = cur.disp_y + t * (next.disp_y - cur.disp_y);
        let Some((mcx, mcy)) = grid.display_to_compc_local(
            sample_dx,
            sample_dy,
            hint_cx,
            hint_cy,
            config.inverse_max_iters,
            config.newton_max_cell_step,
            config.newton_residual_sq_loose,
        ) else {
            return false;
        };
        let Some((mix, _, _, miy, _)) = grid.resolve_cell(mcx, mcy) else {
            return false;
        };
        if !field.is_cell_valid(mix, miy) {
            return false;
        }
        if !compc_segment_cells_valid(
            grid,
            field,
            (hint_cx, hint_cy, prev_ix, prev_iy),
            (mcx, mcy, mix, miy),
        ) {
            return false;
        }
        let Some(meval) = grid.eval_display(mcx, mcy) else {
            return false;
        };
        let sub_dist = fast_hypot(meval.disp_x - prev_dx, meval.disp_y - prev_dy);
        let from_cur = fast_hypot(meval.disp_x - cur.disp_x, meval.disp_y - cur.disp_y);
        if !sub_dist.is_finite()
            || !from_cur.is_finite()
            || sub_dist > max_jump_px
            || from_cur > max_jump_px
        {
            return false;
        }
        hint_cx = mcx;
        hint_cy = mcy;
        prev_ix = mix;
        prev_iy = miy;
        prev_dx = meval.disp_x;
        prev_dy = meval.disp_y;
    }

    if !compc_segment_cells_valid(
        grid,
        field,
        (hint_cx, hint_cy, prev_ix, prev_iy),
        (next.cx, next.cy, next.ix, next.iy),
    ) {
        return false;
    }

    let tail_dist = fast_hypot(next.disp_x - prev_dx, next.disp_y - prev_dy);
    tail_dist.is_finite() && tail_dist <= max_jump_px
}

#[inline]
fn to_trace_vertex(state: &PointState, signed_box_seq: i32, signed_arc_px: f64) -> TraceVertex {
    TraceVertex {
        ix: state.ix,
        iy: state.iy,
        disp_x: state.disp_x,
        disp_y: state.disp_y,
        data_x: state.data_x,
        data_y: state.data_y,
        tx: state.tx,
        ty: state.ty,
        signed_box_seq,
        signed_arc_px,
    }
}

/// Verify unverified branch segments `[verified_len..branch.len()]` against `line_hash`
/// and `pending_self`, inserting each verified vertex into `pending_self` lazily.
/// If a collision occurs at index `k`, truncates `branch` to before `k`.
#[expect(
    clippy::too_many_arguments,
    reason = "pending branch validator takes unpacked polyline points, collision index, and continuity thresholds"
)]
fn verify_pending_branch_segments(
    lh: &LineSpatialHash,
    seed_disp: (f64, f64),
    branch: &mut Vec<TraceVertex>,
    verified_len: &mut usize,
    curve_id: u32,
    self_excl: i32,
    self_excl_arc: f64,
    pending_self: &mut PendingSelfHash,
    config: &StreamlineConfig,
) -> bool {
    let start_k = *verified_len;
    for k in start_k..branch.len() {
        let (x0, y0, arc0) = if k == 0 {
            (seed_disp.0, seed_disp.1, 0.0)
        } else {
            let prev = &branch[k - 1];
            (prev.disp_x, prev.disp_y, prev.signed_arc_px)
        };
        let pt = &branch[k];
        if lh.segment_collides(
            x0,
            y0,
            arc0,
            pt.disp_x,
            pt.disp_y,
            pt.signed_arc_px,
            curve_id,
            pt.signed_box_seq,
            self_excl,
            self_excl_arc,
            Some(pending_self),
            config.min_line_spacing_px,
            config.subsample_ratio,
        ) {
            branch.truncate(k);
            *verified_len = k;
            return false;
        }
        pending_self.insert(
            lh.bucket_coords(pt.disp_x, pt.disp_y),
            pt.disp_x,
            pt.disp_y,
            curve_id,
            pt.signed_box_seq,
            pt.signed_arc_px,
        );
    }
    *verified_len = branch.len();
    true
}

/// Integrate one half-branch (`direction_sign = +1.0` or `-1.0`) from `seed`.
#[expect(
    clippy::too_many_arguments,
    reason = "streamline half-branch integrator takes unpacked field grids, seed state, collision index, and limits"
)]
fn trace_half_branch(
    grid: &RectilinearDisplayGrid<'_>,
    field: &VectorField2D,
    config: &StreamlineConfig,
    seed: &PointState,
    direction_sign: f64,
    bounds: [f64; 4],
    curve_id: u32,
    line_hash: Option<&LineSpatialHash>,
    mut pending_self: Option<&mut PendingSelfHash>,
) -> Vec<TraceVertex> {
    let mut branch = Vec::with_capacity(64);
    let mut cur = *seed;
    let mut has_prev = false;
    let mut prev_disp_x = 0.0;
    let mut prev_disp_y = 0.0;

    let box_delta: i32 = if direction_sign > 0.0 { 1 } else { -1 };
    let mut signed_box_seq: i32 = 0;
    let mut signed_arc_px: f64 = 0.0;
    let mut last_ix = seed.ix;
    let mut last_iy = seed.iy;

    let mut chk_disp_x = seed.disp_x;
    let mut chk_disp_y = seed.disp_y;
    let mut steps_since_chk = 0usize;
    let mut crossover_counter = 0usize;
    let mut arc_since_xo_chk = 0.0_f64;
    let xo_arc_cadence = config.min_line_spacing_px.max(config.step_px);
    let mut verified_len = 0usize;
    let self_excl = config.self_exclusion_boxes.min(i32::MAX as usize) as i32;
    let self_excl_arc = config.self_exclusion_arc_factor * config.min_line_spacing_px;

    for _step in 0..config.max_steps_per_direction {
        let slowdown = cur.duv.min(1.0);
        let step_len = config.step_px * slowdown;
        if !step_len.is_finite() || step_len <= MIN_STEP_EPS {
            break;
        }

        let dir_x = direction_sign * cur.tx;
        let dir_y = direction_sign * cur.ty;
        let (origin_x, origin_y) = if has_prev {
            (
                cur.disp_x - (cur.disp_x - prev_disp_x) * (1.0 / 3.0),
                cur.disp_y - (cur.disp_y - prev_disp_y) * (1.0 / 3.0),
            )
        } else {
            (cur.disp_x, cur.disp_y)
        };

        let mut target_dx = origin_x + dir_x * step_len;
        let mut target_dy = origin_y + dir_y * step_len;
        if (target_dx - cur.disp_x) * dir_x + (target_dy - cur.disp_y) * dir_y <= 0.0 {
            target_dx = cur.disp_x + dir_x * step_len;
            target_dy = cur.disp_y + dir_y * step_len;
        }

        let Some((clipped_dx, clipped_dy, was_vp_clipped)) =
            RectilinearDisplayGrid::clip_to_viewport(
                cur.disp_x, cur.disp_y, target_dx, target_dy, bounds,
            )
        else {
            break;
        };
        if fast_hypot(clipped_dx - cur.disp_x, clipped_dy - cur.disp_y) <= MIN_STEP_EPS {
            break;
        }

        let max_jump = step_len * config.max_step_jump_mult + 1.0;
        let candidate_state = grid
            .display_to_compc_local(
                clipped_dx,
                clipped_dy,
                cur.cx,
                cur.cy,
                config.inverse_max_iters,
                config.newton_max_cell_step,
                config.newton_residual_sq_loose,
            )
            .and_then(|(ncx, ncy)| sample_point_state(grid, field, config, ncx, ncy))
            .filter(|ns| step_preserves_continuity(grid, field, &cur, ns, max_jump, config));

        let (next_state, is_boundary_stop) = match candidate_state {
            Some(ns) => (ns, was_vp_clipped),
            None => {
                let bisected = grid.bisect_boundary(
                    cur.disp_x,
                    cur.disp_y,
                    cur.cx,
                    cur.cy,
                    clipped_dx,
                    clipped_dy,
                    config.boundary_bisect_iters,
                    config.inverse_max_iters,
                    config.newton_max_cell_step,
                    config.newton_residual_sq_loose,
                    max_jump,
                    |mcx, mcy| {
                        sample_point_state(grid, field, config, mcx, mcy).is_some_and(|mstate| {
                            step_preserves_continuity(grid, field, &cur, &mstate, max_jump, config)
                        })
                    },
                );
                let Some((_bdx, _bdy, bcx, bcy)) = bisected else {
                    break;
                };
                let Some(bstate) = sample_point_state(grid, field, config, bcx, bcy) else {
                    break;
                };
                if fast_hypot(bstate.disp_x - cur.disp_x, bstate.disp_y - cur.disp_y)
                    <= MIN_CURVE_LEN_PX
                {
                    break;
                }
                if !step_preserves_continuity(grid, field, &cur, &bstate, max_jump, config) {
                    break;
                }
                (bstate, true)
            }
        };

        let seg_disp_len = fast_hypot(
            next_state.disp_x - cur.disp_x,
            next_state.disp_y - cur.disp_y,
        );
        signed_arc_px += direction_sign * seg_disp_len;
        arc_since_xo_chk += seg_disp_len;

        let entered_new_box = next_state.ix != last_ix || next_state.iy != last_iy;
        if entered_new_box {
            signed_box_seq += box_delta;
            last_ix = next_state.ix;
            last_iy = next_state.iy;
        }

        branch.push(to_trace_vertex(&next_state, signed_box_seq, signed_arc_px));

        if let (Some(lh), Some(pending)) = (line_hash, pending_self.as_deref_mut()) {
            crossover_counter += 1;
            let do_check = if config.crossover_check_count < 0 {
                entered_new_box || is_boundary_stop || arc_since_xo_chk >= xo_arc_cadence
            } else {
                entered_new_box
                    || is_boundary_stop
                    || crossover_counter.is_multiple_of(config.crossover_check_count as usize)
            };
            if do_check {
                arc_since_xo_chk = 0.0;
                if !verify_pending_branch_segments(
                    lh,
                    (seed.disp_x, seed.disp_y),
                    &mut branch,
                    &mut verified_len,
                    curve_id,
                    self_excl,
                    self_excl_arc,
                    pending,
                    config,
                ) {
                    break;
                }
            }
        }

        if is_boundary_stop {
            break;
        }

        steps_since_chk += 1;
        if steps_since_chk >= config.length_check_count {
            let chord = fast_hypot(
                next_state.disp_x - chk_disp_x,
                next_state.disp_y - chk_disp_y,
            );
            if !chord.is_finite() || chord < config.min_step_factor * config.step_px {
                break;
            }
            chk_disp_x = next_state.disp_x;
            chk_disp_y = next_state.disp_y;
            steps_since_chk = 0;
        }

        prev_disp_x = cur.disp_x;
        prev_disp_y = cur.disp_y;
        has_prev = true;
        cur = next_state;
    }

    if let (Some(lh), Some(pending)) = (line_hash, pending_self.as_deref_mut()) {
        if verified_len < branch.len() {
            verify_pending_branch_segments(
                lh,
                (seed.disp_x, seed.disp_y),
                &mut branch,
                &mut verified_len,
                curve_id,
                self_excl,
                self_excl_arc,
                pending,
                config,
            );
        }
    }

    branch
}

/// Compute smooth incoming display unit tangent `[cos_ta, sin_ta]` at polyline vertex `k`.
#[inline]
fn polyline_tangent_at(
    poly: &[TraceVertex],
    cum_len: &[f64],
    k: usize,
    arrow_len: f64,
) -> (f64, f64) {
    let tip = &poly[k];
    let target_back = (cum_len[k] - arrow_len * 0.5).max(0.0);
    let mut back_idx = k;
    while back_idx > 0 && cum_len[back_idx] > target_back {
        back_idx -= 1;
    }
    if back_idx < k {
        let dx = tip.disp_x - poly[back_idx].disp_x;
        let dy = tip.disp_y - poly[back_idx].disp_y;
        let norm = fast_hypot(dx, dy);
        if norm.is_finite() && norm > TANGENT_EPS {
            let inv = 1.0 / norm;
            let cx = dx * inv;
            let cy = dy * inv;
            if cx * tip.tx + cy * tip.ty > 0.5 {
                return (cx, cy);
            }
        }
    }
    if k > 0 {
        let sdx = tip.disp_x - poly[k - 1].disp_x;
        let sdy = tip.disp_y - poly[k - 1].disp_y;
        let snorm = fast_hypot(sdx, sdy);
        if snorm.is_finite() && snorm > TANGENT_EPS {
            let inv = 1.0 / snorm;
            let sx = sdx * inv;
            let sy = sdy * inv;
            if sx * tip.tx + sy * tip.ty > 0.0 {
                return (sx, sy);
            }
        }
    }
    (tip.tx, tip.ty)
}

/// Place arrowheads periodically along an already-accepted polyline after crossover checks pass.
fn place_polyline_arrows(
    poly: &[TraceVertex],
    curve_idx: usize,
    config: &StreamlineConfig,
    field: &mut VectorField2D,
    arrow_hash: &mut ArrowSpatialHash,
    result: &mut NclStreamResult,
) {
    if poly.len() < 2 || config.arrow_length_px <= 0.0 {
        return;
    }

    let mut cum_len = Vec::with_capacity(poly.len());
    cum_len.push(0.0);
    let mut total_len = 0.0;
    for win in poly.windows(2) {
        total_len += fast_hypot(win[1].disp_x - win[0].disp_x, win[1].disp_y - win[0].disp_y);
        cum_len.push(total_len);
    }
    if !total_len.is_finite() || total_len < config.arrow_length_px * 0.5 {
        return;
    }

    let mut emitted_count = 0usize;
    let mut emit_at = |k: usize,
                       field: &mut VectorField2D,
                       arrow_hash: &mut ArrowSpatialHash,
                       emitted_count: &mut usize| {
        let pt = &poly[k];
        let (cos_ta, sin_ta) = polyline_tangent_at(poly, &cum_len, k, config.arrow_length_px);
        result
            .arrow_disp
            .extend_from_slice(&[pt.disp_x, pt.disp_y, cos_ta, sin_ta]);
        result.arrow_data.extend_from_slice(&[pt.data_x, pt.data_y]);
        result.arrow_curve_idx.push(curve_idx);
        field.mark_cell_arrowed(pt.ix, pt.iy);
        arrow_hash.insert(pt.disp_x, pt.disp_y);
        *emitted_count += 1;
    };

    let (arc_sep, spatial_sep) = if config.min_arrow_spacing_px > 0.0 {
        (config.min_arrow_spacing_px, config.min_arrow_spacing_px)
    } else {
        let arc_min = config.min_arrow_sep_factor * config.arrow_length_px;
        let cross_min = config.arrow_cross_sep_factor * config.arrow_length_px;
        (arc_min, cross_min)
    };

    let mut last_arrow_arc: Option<f64> = None;

    if config.min_arrow_spacing_px > 0.0 {
        let min_start_arc = (config.arrow_length_px * 0.5).min(total_len * 0.5);
        for (k, pt) in poly.iter().enumerate().skip(1) {
            let arc = cum_len[k];
            if arc < min_start_arc {
                continue;
            }
            if let Some(prev_arc) = last_arrow_arc {
                if arc - prev_arc < arc_sep {
                    continue;
                }
            }
            if !arrow_hash.overlaps(pt.disp_x, pt.disp_y, spatial_sep) {
                emit_at(k, field, arrow_hash, &mut emitted_count);
                last_arrow_arc = Some(arc);
            }
        }
    } else {
        let min_start_arc = config.arrow_length_px * 0.5;
        let mut prev_ix = poly[0].ix;
        let mut prev_iy = poly[0].iy;
        let mut box_transitions_since_arrow: usize = config.arrow_stride;

        for (k, pt) in poly.iter().enumerate().skip(1) {
            if pt.ix != prev_ix || pt.iy != prev_iy {
                box_transitions_since_arrow += 1;
                prev_ix = pt.ix;
                prev_iy = pt.iy;
                let arc = cum_len[k];
                if box_transitions_since_arrow >= config.arrow_stride
                    && arc >= min_start_arc
                    && last_arrow_arc.is_none_or(|prev_arc| arc - prev_arc >= arc_sep)
                    && !field.is_cell_arrowed(pt.ix, pt.iy)
                    && !arrow_hash.overlaps(pt.disp_x, pt.disp_y, spatial_sep)
                {
                    emit_at(k, field, arrow_hash, &mut emitted_count);
                    box_transitions_since_arrow = 0;
                    last_arrow_arc = Some(arc);
                }
            }
        }
    }

    // Fallback for short/single-cell valid curves that had no eligible box transition.
    if emitted_count == 0 && total_len >= config.arrow_length_px * 1.2 {
        let mid_arc = total_len * 0.5;
        let mid_k = cum_len
            .partition_point(|&s| s < mid_arc)
            .min(poly.len() - 1)
            .max(1);
        let pt = &poly[mid_k];
        let cell_ok = config.min_arrow_spacing_px > 0.0 || !field.is_cell_arrowed(pt.ix, pt.iy);
        if cell_ok && !arrow_hash.overlaps(pt.disp_x, pt.disp_y, spatial_sep) {
            emit_at(mid_k, field, arrow_hash, &mut emitted_count);
        }
    }
}

/// Trace NCL-faithful streamlines on a native irregular rectilinear grid `(x_coords, y_coords)`
/// mapped to display coordinates `(display_grid, cell_valid)`.
#[expect(
    clippy::too_many_arguments,
    reason = "public streamline tracing API exposes flat grid, viewport, spacing, and arrow parameters for FFI callers"
)]
pub fn trace_ncl_streamlines(
    u: &[f64],
    v: &[f64],
    x_coords: &[f64],
    y_coords: &[f64],
    display_grid: &[f64],
    cell_valid: &[bool],
    viewport_x0: f64,
    viewport_y0: f64,
    viewport_x1: f64,
    viewport_y1: f64,
    start_points: Option<&[f64]>,
    config: StreamlineConfig,
) -> Result<NclStreamResult, NclStreamError> {
    config.validate()?;
    if !viewport_x0.is_finite()
        || !viewport_y0.is_finite()
        || !viewport_x1.is_finite()
        || !viewport_y1.is_finite()
    {
        return Err(NclStreamError::new("viewport bounds must be finite"));
    }
    let vx0 = viewport_x0.min(viewport_x1);
    let vx1 = viewport_x0.max(viewport_x1);
    let vy0 = viewport_y0.min(viewport_y1);
    let vy1 = viewport_y0.max(viewport_y1);
    if vx1 <= vx0 || vy1 <= vy0 {
        return Err(NclStreamError::new(
            "viewport width and height must be positive",
        ));
    }

    if let Some(sp) = start_points {
        if !sp.len().is_multiple_of(2) {
            return Err(NclStreamError::new("start_points must have shape (N, 2)"));
        }
    }

    let grid = RectilinearDisplayGrid::new(
        x_coords,
        y_coords,
        display_grid,
        cell_valid,
        config.cyclic_x,
        config.period_x,
    )?;
    let mut field = VectorField2D::new(u, v, &grid, &config)?;

    // Build ordered computational seed list `(cx, cy)`.
    let mut seeds_compc: Vec<(f64, f64)> = Vec::new();
    let explicit_seeds = start_points.is_some();
    if let Some(sp) = start_points {
        let n_sp = sp.len() / 2;
        seeds_compc.reserve(n_sp);
        for i in 0..n_sp {
            if let Some((cx, cy)) = grid.data_to_compc(sp[i * 2], sp[i * 2 + 1]) {
                seeds_compc.push((cx, cy));
            }
        }
    } else if config.min_distance_px > 0.0 {
        let mut cand_compc = Vec::with_capacity(field.cell_ny * field.cell_nx);
        let mut cand_disp = Vec::with_capacity(field.cell_ny * field.cell_nx * 2);
        for iy in 0..field.cell_ny {
            for ix in 0..field.cell_nx {
                if !field.is_cell_valid(ix, iy) {
                    continue;
                }
                let cx = ix as f64 + 0.5;
                let cy = iy as f64 + 0.5;
                if let Some((dx, dy)) = grid.compc_to_display(cx, cy) {
                    if dx >= vx0 && dx <= vx1 && dy >= vy0 && dy <= vy1 {
                        cand_compc.push((cx, cy));
                        cand_disp.push(dx);
                        cand_disp.push(dy);
                    }
                }
            }
        }
        let (vp_w, vp_h) = normalize_viewport_dims(vx1 - vx0, vy1 - vy0);
        let spacing_frac = config.min_distance_px / vp_w.max(vp_h);
        let kept = thin_display_candidates(&cand_disp, vx0, vy0, vp_w, vp_h, spacing_frac)
            .map_err(|e| NclStreamError::new(e.message))?;
        seeds_compc.reserve(kept.len());
        for idx in kept {
            seeds_compc.push(cand_compc[idx]);
        }
    } else {
        let stride = config.line_start_stride;
        for iy in (0..field.cell_ny).step_by(stride) {
            for ix in (0..field.cell_nx).step_by(stride) {
                if field.is_cell_valid(ix, iy) {
                    seeds_compc.push((ix as f64 + 0.5, iy as f64 + 0.5));
                }
            }
        }
    }

    let vp_w = vx1 - vx0;
    let vp_h = vy1 - vy0;
    let bounds = [vx0, vy0, vx1, vy1];
    let use_crossover = config.min_line_spacing_px > 0.0 && config.crossover_check_count != 0;
    let mut line_hash = if use_crossover {
        Some(LineSpatialHash::new(
            vx0,
            vy0,
            vp_w,
            vp_h,
            config.min_line_spacing_px,
        ))
    } else {
        None
    };

    let arrow_bucket_sep = if config.min_arrow_spacing_px > 0.0 {
        config.min_arrow_spacing_px
    } else {
        config.arrow_cross_sep_factor * config.arrow_length_px
    };
    let mut arrow_hash = ArrowSpatialHash::new(vx0, vy0, vp_w, vp_h, arrow_bucket_sep);

    let mut result = NclStreamResult::default();
    result.curve_offsets.push(0);
    let mut pending_self = if use_crossover {
        Some(PendingSelfHash::new(vp_w, vp_h, config.min_line_spacing_px))
    } else {
        None
    };
    let self_excl = config.self_exclusion_boxes.min(i32::MAX as usize) as i32;
    let self_excl_arc = config.self_exclusion_arc_factor * config.min_line_spacing_px;

    for (cx, cy) in seeds_compc {
        let curve_id = (result.curve_offsets.len() - 1) as u32;
        let seed = if explicit_seeds {
            let Some(seed) = sample_point_state(&grid, &field, &config, cx, cy) else {
                continue;
            };
            if seed.disp_x < vx0 || seed.disp_x > vx1 || seed.disp_y < vy0 || seed.disp_y > vy1 {
                continue;
            }
            if let Some(ref lh) = line_hash {
                if lh.point_collides(
                    seed.disp_x,
                    seed.disp_y,
                    curve_id,
                    0,
                    0.0,
                    self_excl,
                    self_excl_arc,
                    None,
                ) {
                    continue;
                }
            }
            seed
        } else {
            let ix = (cx.floor() as usize).min(field.cell_nx - 1);
            let iy = (cy.floor() as usize).min(field.cell_ny - 1);
            if field.is_cell_visited(ix, iy) {
                continue;
            }
            let Some((dx, dy)) = grid.compc_to_display(cx, cy) else {
                continue;
            };
            if dx < vx0 || dx > vx1 || dy < vy0 || dy > vy1 {
                continue;
            }
            if let Some(ref lh) = line_hash {
                if lh.point_collides_within(
                    dx,
                    dy,
                    config.seed_spacing_factor * config.min_line_spacing_px,
                ) {
                    continue;
                }
            }
            let Some(seed) = sample_point_state(&grid, &field, &config, cx, cy) else {
                continue;
            };
            seed
        };

        if let (Some(lh), Some(pending)) = (line_hash.as_ref(), pending_self.as_mut()) {
            pending.clear();
            pending.insert(
                lh.bucket_coords(seed.disp_x, seed.disp_y),
                seed.disp_x,
                seed.disp_y,
                curve_id,
                0,
                0.0,
            );
        }

        let fwd = if matches!(
            config.integration_direction,
            IntegrationDirection::Both | IntegrationDirection::Forward
        ) {
            trace_half_branch(
                &grid,
                &field,
                &config,
                &seed,
                1.0,
                bounds,
                curve_id,
                line_hash.as_ref(),
                pending_self.as_mut(),
            )
        } else {
            Vec::new()
        };
        let bwd = if matches!(
            config.integration_direction,
            IntegrationDirection::Both | IntegrationDirection::Backward
        ) {
            trace_half_branch(
                &grid,
                &field,
                &config,
                &seed,
                -1.0,
                bounds,
                curve_id,
                line_hash.as_ref(),
                pending_self.as_mut(),
            )
        } else {
            Vec::new()
        };

        let total_pts = bwd.len() + 1 + fwd.len();
        if total_pts < 2 {
            continue;
        }

        let mut poly = Vec::with_capacity(total_pts);
        for pt in bwd.iter().rev() {
            poly.push(*pt);
        }
        poly.push(to_trace_vertex(&seed, 0, 0.0));
        for pt in &fwd {
            poly.push(*pt);
        }

        let mut arc_len = 0.0;
        for win in poly.windows(2) {
            arc_len += fast_hypot(win[1].disp_x - win[0].disp_x, win[1].disp_y - win[0].disp_y);
        }
        let min_curve_len = if !explicit_seeds && use_crossover {
            (config.min_curve_length_factor * config.min_line_spacing_px).max(MIN_CURVE_LEN_PX)
        } else {
            MIN_CURVE_LEN_PX
        };
        if !arc_len.is_finite() || arc_len <= min_curve_len {
            continue;
        }

        if let Some(ref mut lh) = line_hash {
            lh.commit_polyline(
                &poly,
                curve_id,
                config.min_line_spacing_px,
                config.subsample_ratio,
            );
        }
        for pt in &poly {
            field.mark_cell_visited(pt.ix, pt.iy);
            result.data_points.push(pt.data_x);
            result.data_points.push(pt.data_y);
            result.display_points.push(pt.disp_x);
            result.display_points.push(pt.disp_y);
        }
        let curve_idx = result.curve_offsets.len() - 1;
        result.curve_offsets.push(result.data_points.len() / 2);

        place_polyline_arrows(
            &poly,
            curve_idx,
            &config,
            &mut field,
            &mut arrow_hash,
            &mut result,
        );
    }

    Ok(result)
}

/// Build display-space arrowhead vertices from `(A, 4)` `[tip_x, tip_y, cos_ta, sin_ta]` tuples.
///
/// Returns flat vertex buffer of shape `(A, V, 2)`:
/// - `Open` (`"->"`): `V = 3`, `[left_wing, tip, right_wing]`
/// - `Filled` (`"-|>"`): `V = 3`, `[tip, left_wing, right_wing]`
/// - `Swept` (`"swept"`): `V = 4`, `[tip, left_wing, notch, right_wing]`
pub fn build_streamline_arrow_geometry(
    arrow_disp: &[f64],
    head_lengths_px: &[f64],
    style: StreamArrowStyle,
    arrow_half_angle_rad: f64,
    swept_notch_ratio: f64,
) -> Result<Vec<f64>, NclStreamError> {
    if !arrow_disp.len().is_multiple_of(4) {
        return Err(NclStreamError::new("arrow_disp must have shape (A, 4)"));
    }
    let n_arrows = arrow_disp.len() / 4;
    if head_lengths_px.len() != n_arrows {
        return Err(NclStreamError::new(
            "head_lengths_px length must match arrow_disp",
        ));
    }
    if !arrow_half_angle_rad.is_finite()
        || arrow_half_angle_rad <= 0.0
        || arrow_half_angle_rad >= std::f64::consts::FRAC_PI_2
    {
        return Err(NclStreamError::new(
            "arrow_half_angle_rad must be finite and in (0, pi/2)",
        ));
    }
    if !swept_notch_ratio.is_finite() || swept_notch_ratio <= 0.0 || swept_notch_ratio >= 1.0 {
        return Err(NclStreamError::new(
            "swept_notch_ratio must be finite and in (0, 1)",
        ));
    }

    let verts_per_arrow = style.vertices_per_arrow();
    let mut out = Vec::with_capacity(n_arrows * verts_per_arrow * 2);
    let cos_a = arrow_half_angle_rad.cos();
    let sin_a = arrow_half_angle_rad.sin();

    for (i, &len) in head_lengths_px.iter().enumerate() {
        let base = i * 4;
        let tip_x = arrow_disp[base];
        let tip_y = arrow_disp[base + 1];
        let tx = arrow_disp[base + 2];
        let ty = arrow_disp[base + 3];

        if !tip_x.is_finite()
            || !tip_y.is_finite()
            || !tx.is_finite()
            || !ty.is_finite()
            || !len.is_finite()
            || len < 0.0
        {
            out.extend(std::iter::repeat_n(f64::NAN, verts_per_arrow * 2));
            continue;
        }

        let t_norm = fast_hypot(tx, ty);
        if t_norm <= TANGENT_EPS {
            out.extend(std::iter::repeat_n(f64::NAN, verts_per_arrow * 2));
            continue;
        }
        let inv = 1.0 / t_norm;
        let ux = tx * inv;
        let uy = ty * inv;
        let nx = -uy;
        let ny = ux;

        let left_x = tip_x - len * (cos_a * ux + sin_a * nx);
        let left_y = tip_y - len * (cos_a * uy + sin_a * ny);
        let right_x = tip_x - len * (cos_a * ux - sin_a * nx);
        let right_y = tip_y - len * (cos_a * uy - sin_a * ny);

        match style {
            StreamArrowStyle::Open => {
                out.extend_from_slice(&[left_x, left_y, tip_x, tip_y, right_x, right_y]);
            }
            StreamArrowStyle::Filled => {
                out.extend_from_slice(&[tip_x, tip_y, left_x, left_y, right_x, right_y]);
            }
            StreamArrowStyle::Swept => {
                let notch_d = swept_notch_ratio * len * cos_a;
                let notch_x = tip_x - notch_d * ux;
                let notch_y = tip_y - notch_d * uy;
                out.extend_from_slice(&[
                    tip_x, tip_y, left_x, left_y, notch_x, notch_y, right_x, right_y,
                ]);
            }
        }
    }

    Ok(out)
}
