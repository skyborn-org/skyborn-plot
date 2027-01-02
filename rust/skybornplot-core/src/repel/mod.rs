//! Pure-Rust force-directed display-space label repulsion solver and leader-line geometry.

use std::fmt;

pub mod leader;
pub mod solver;

#[cfg(test)]
mod tests;

pub use leader::build_leader_segments;
pub use solver::repel_boxes;

/// Bitmask restricting movement directions along the X and Y axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoveMask(u8);

impl MoveMask {
    /// Disallow movement in all directions (`""`).
    pub const NONE: Self = Self(0);
    /// Allow movement in the `+x` direction only (`"+x"` / `"x+"`).
    pub const POS_X: Self = Self(1 << 0);
    /// Allow movement in the `-x` direction only (`"-x"` / `"x-"`).
    pub const NEG_X: Self = Self(1 << 1);
    /// Allow movement in the `+y` direction only (`"+y"` / `"y+"`).
    pub const POS_Y: Self = Self(1 << 2);
    /// Allow movement in the `-y` direction only (`"-y"` / `"y-"`).
    pub const NEG_Y: Self = Self(1 << 3);
    /// Allow bidirectional movement along X (`"x"`).
    pub const X: Self = Self(Self::POS_X.0 | Self::NEG_X.0);
    /// Allow bidirectional movement along Y (`"y"`).
    pub const Y: Self = Self(Self::POS_Y.0 | Self::NEG_Y.0);
    /// Allow movement in all directions (`"xy"`).
    pub const ALL: Self = Self(Self::X.0 | Self::Y.0);

    /// Parse an `adjustText`-compatible directional constraint string.
    ///
    /// Supported single-axis and two-axis tokens include `""`, `"x"`, `"y"`, `"xy"`, `"yx"`,
    /// `"+x"`, `"-x"`, `"x+"`, `"x-"`, `"+y"`, `"-y"`, `"y+"`, `"y-"`, and unambiguous
    /// combinations such as `"+x-y"`, `"x+y-"`, `"+xy"`, or `"xy+"`.
    pub fn parse(spec: &str) -> Result<Self, RepelError> {
        let trimmed = spec.trim();
        let bits = match trimmed {
            "" => Self::NONE.0,
            "x" => Self::X.0,
            "y" => Self::Y.0,
            "xy" | "yx" => Self::ALL.0,
            "+x" | "x+" => Self::POS_X.0,
            "-x" | "x-" => Self::NEG_X.0,
            "+y" | "y+" => Self::POS_Y.0,
            "-y" | "y-" => Self::NEG_Y.0,
            "+x+y" | "x+y+" | "+y+x" | "y+x+" => Self::POS_X.0 | Self::POS_Y.0,
            "+x-y" | "x+y-" | "-y+x" | "y-x+" => Self::POS_X.0 | Self::NEG_Y.0,
            "-x+y" | "x-y+" | "+y-x" | "y+x-" => Self::NEG_X.0 | Self::POS_Y.0,
            "-x-y" | "x-y-" | "-y-x" | "y-x-" => Self::NEG_X.0 | Self::NEG_Y.0,
            "+xy" | "y+x" => Self::POS_X.0 | Self::Y.0,
            "-xy" | "y-x" => Self::NEG_X.0 | Self::Y.0,
            "xy+" | "+yx" => Self::X.0 | Self::POS_Y.0,
            "xy-" | "-yx" => Self::X.0 | Self::NEG_Y.0,
            "yx+" => Self::Y.0 | Self::POS_X.0,
            "yx-" => Self::Y.0 | Self::NEG_X.0,
            _ => {
                return Err(RepelError::new(format!(
                    "Invalid only_move direction {spec:?}; expected one of '', 'x', 'y', 'xy', '+x', '-x', '+y', '-y', or a valid combination"
                )));
            }
        };
        Ok(Self(bits))
    }

    /// Return the union (bitwise OR) of two movement masks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Return `true` if no direction is permitted.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Return `true` if `+x` movement is permitted.
    #[inline]
    pub const fn allow_pos_x(self) -> bool {
        (self.0 & Self::POS_X.0) != 0
    }

    /// Return `true` if `-x` movement is permitted.
    #[inline]
    pub const fn allow_neg_x(self) -> bool {
        (self.0 & Self::NEG_X.0) != 0
    }

    /// Return `true` if `+y` movement is permitted.
    #[inline]
    pub const fn allow_pos_y(self) -> bool {
        (self.0 & Self::POS_Y.0) != 0
    }

    /// Return `true` if `-y` movement is permitted.
    #[inline]
    pub const fn allow_neg_y(self) -> bool {
        (self.0 & Self::NEG_Y.0) != 0
    }

    /// Return `true` if either `+x` or `-x` movement is permitted.
    #[inline]
    pub const fn allows_x(self) -> bool {
        (self.0 & Self::X.0) != 0
    }

    /// Return `true` if either `+y` or `-y` movement is permitted.
    #[inline]
    pub const fn allows_y(self) -> bool {
        (self.0 & Self::Y.0) != 0
    }

    /// Filter a displacement `(dx, dy)` so disallowed axes or signs become `0.0`.
    #[inline]
    pub fn apply(self, dx: f64, dy: f64) -> (f64, f64) {
        let fx = if dx > 0.0 {
            if self.allow_pos_x() {
                dx
            } else {
                0.0
            }
        } else if dx < 0.0 {
            if self.allow_neg_x() {
                dx
            } else {
                0.0
            }
        } else {
            0.0
        };
        let fy = if dy > 0.0 {
            if self.allow_pos_y() {
                dy
            } else {
                0.0
            }
        } else if dy < 0.0 {
            if self.allow_neg_y() {
                dy
            } else {
                0.0
            }
        } else {
            0.0
        };
        (fx, fy)
    }
}

impl Default for MoveMask {
    fn default() -> Self {
        Self::ALL
    }
}

/// Error returned when a [`repel_boxes`] call receives invalid geometry or configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepelError {
    /// Human-readable description of the validation error.
    pub message: String,
}

impl RepelError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for RepelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RepelError {}

impl From<&str> for RepelError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<String> for RepelError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

/// Validated solver configuration controlling display-pixel label repulsion and leader lines.
///
/// All tunable solver thresholds, damping factors, broadphase cutoffs, and candidate fallback
/// bounds live on this struct so no hidden heuristic constants exist inside the solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepelConfig {
    /// Maximum iterative repulsion steps (`>= 0`).
    pub max_iter: usize,
    /// Repulsive displacement multiplier (`>= 0`).
    pub force_repel: f64,
    /// Gentle anchor-tether spring coefficient applied to non-colliding labels (`>= 0`).
    pub force_pull: f64,
    /// Extra horizontal/vertical clearance added around each label box in display pixels (`>= 0`).
    pub padding_px: f64,
    /// Extra clearance radius added around point obstacles in display pixels (`>= 0`).
    pub point_padding_px: f64,
    /// Horizontal inner margin inside viewport bounds in display pixels (`>= 0`).
    pub xlim_pad_px: f64,
    /// Vertical inner margin inside viewport bounds in display pixels (`>= 0`).
    pub ylim_pad_px: f64,
    /// Minimum anchor-to-box-edge Euclidean distance required to emit a leader line (`>= 0`).
    pub leader_min_dist_px: f64,
    /// Inward trim from the outer label bounding box edge for leader-line endpoints (`>= 0`).
    pub leader_inset_px: f64,
    /// Deterministic PRNG seed for initial radial offsets and tie-breaking.
    pub seed: u64,
    /// Initial horizontal radial kick around anchors when `max_iter > 0` (`>= 0`).
    pub init_offset_x_px: f64,
    /// Initial vertical radial kick around anchors when `max_iter > 0` (`>= 0`).
    pub init_offset_y_px: f64,
    /// Proportional gain applied to overlap penetration depth (`> 0`).
    pub overlap_push_gain: f64,
    /// Constant minimum separation impulse added to active overlaps in display pixels (`>= 0`).
    pub overlap_push_bias_px: f64,
    /// Maximum per-axis displacement allowed per iteration in display pixels (`> 0`).
    pub max_step_px: f64,
    /// Fraction of `max_iter` during which the anchor-tether spring remains active in `(0, 1]`.
    pub spring_decay_frac: f64,
    /// Minimum iterations executed before overlap-free early exit can trigger (`>= 0`).
    pub early_stop_min_iter: usize,
    /// Maximum per-iteration displacement threshold for overlap-free settling in pixels (`>= 0`).
    pub settle_eps_px: f64,
    /// Label count threshold above which spatial-hash broadphase replaces all-pairs scanning (`>= 1`).
    pub broadphase_threshold: usize,
    /// Number of concentric candidate rings tested by the fallback placement pass (`0` disables).
    pub fallback_rings: usize,
    /// Number of angular samples per fallback ring (`>= 1` when `fallback_rings > 0`).
    pub fallback_angles: usize,
    /// Minimum radial distance searched during fallback placement in display pixels (`> 0`).
    pub fallback_min_radius_px: f64,
    /// Maximum radial distance searched during fallback placement in display pixels (`>= min`).
    pub fallback_max_radius_px: f64,
    /// Velocity momentum factor in `[0, 1)` accelerating coherent label expansion.
    pub momentum: f64,
    /// Minimum fraction of `overlap_push_bias_px` retained near the end of solving in `(0, 1]`.
    pub bias_min_frac: f64,
    /// Consecutive non-improving iterations after `early_stop_min_iter` before handing trapped
    /// outliers to fallback (`0` disables stall exit).
    pub stall_patience: usize,
    /// Whether repelled label boxes are clamped inside viewport bounds (`true` by default).
    pub ensure_inside_axes: bool,
    /// Directional movement mask for label-label repulsion (`only_move["text"]`).
    pub move_text: MoveMask,
    /// Directional movement mask for label-obstacle repulsion (`only_move["static"]`).
    pub move_static: MoveMask,
    /// Directional movement mask for initial offset kicks (`only_move["explode"]`).
    pub move_explode: MoveMask,
    /// Directional movement mask for anchor-tether spring pull (`only_move["pull"]`).
    pub move_pull: MoveMask,
}

impl Default for RepelConfig {
    fn default() -> Self {
        Self {
            max_iter: 800,
            force_repel: 1.0,
            force_pull: 0.02,
            padding_px: 0.0,
            point_padding_px: 0.0,
            xlim_pad_px: 0.0,
            ylim_pad_px: 0.0,
            leader_min_dist_px: 0.0,
            leader_inset_px: 1.0,
            seed: 0,
            init_offset_x_px: 12.0,
            init_offset_y_px: 10.0,
            overlap_push_gain: 0.75,
            overlap_push_bias_px: 0.5,
            max_step_px: 14.0,
            spring_decay_frac: 0.125,
            early_stop_min_iter: 10,
            settle_eps_px: 0.15,
            broadphase_threshold: 32,
            fallback_rings: 20,
            fallback_angles: 32,
            fallback_min_radius_px: 12.0,
            fallback_max_radius_px: 240.0,
            momentum: 0.4,
            bias_min_frac: 0.05,
            stall_patience: 20,
            ensure_inside_axes: true,
            move_text: MoveMask::ALL,
            move_static: MoveMask::ALL,
            move_explode: MoveMask::ALL,
            move_pull: MoveMask::ALL,
        }
    }
}

impl RepelConfig {
    /// Validate all numerical bounds and relational constraints on this configuration.
    pub fn validate(&self) -> Result<(), RepelError> {
        let non_neg_checks = [
            (self.force_repel, "force_repel"),
            (self.force_pull, "force_pull"),
            (self.padding_px, "padding_px"),
            (self.point_padding_px, "point_padding_px"),
            (self.xlim_pad_px, "xlim_pad_px"),
            (self.ylim_pad_px, "ylim_pad_px"),
            (self.leader_min_dist_px, "leader_min_dist_px"),
            (self.leader_inset_px, "leader_inset_px"),
            (self.init_offset_x_px, "init_offset_x_px"),
            (self.init_offset_y_px, "init_offset_y_px"),
            (self.overlap_push_bias_px, "overlap_push_bias_px"),
            (self.settle_eps_px, "settle_eps_px"),
        ];
        for (value, name) in non_neg_checks {
            if !value.is_finite() || value < 0.0 {
                return Err(RepelError::new(format!(
                    "{name} must be finite and non-negative"
                )));
            }
        }
        if !self.overlap_push_gain.is_finite() || self.overlap_push_gain <= 0.0 {
            return Err(RepelError::new(
                "overlap_push_gain must be finite and positive",
            ));
        }
        if !self.max_step_px.is_finite() || self.max_step_px <= 0.0 {
            return Err(RepelError::new("max_step_px must be finite and positive"));
        }
        if !self.spring_decay_frac.is_finite()
            || self.spring_decay_frac <= 0.0
            || self.spring_decay_frac > 1.0
        {
            return Err(RepelError::new(
                "spring_decay_frac must be finite and in (0, 1]",
            ));
        }
        if self.broadphase_threshold < 1 {
            return Err(RepelError::new("broadphase_threshold must be >= 1"));
        }
        if self.fallback_rings > 0 {
            if self.fallback_angles < 1 {
                return Err(RepelError::new(
                    "fallback_angles must be >= 1 when fallback_rings > 0",
                ));
            }
            if !self.fallback_min_radius_px.is_finite() || self.fallback_min_radius_px <= 0.0 {
                return Err(RepelError::new(
                    "fallback_min_radius_px must be finite and positive",
                ));
            }
            if !self.fallback_max_radius_px.is_finite()
                || self.fallback_max_radius_px < self.fallback_min_radius_px
            {
                return Err(RepelError::new(
                    "fallback_max_radius_px must be finite and >= fallback_min_radius_px",
                ));
            }
        }
        if !self.momentum.is_finite() || self.momentum < 0.0 || self.momentum >= 1.0 {
            return Err(RepelError::new("momentum must be finite and in [0, 1)"));
        }
        if !self.bias_min_frac.is_finite() || self.bias_min_frac <= 0.0 || self.bias_min_frac > 1.0
        {
            return Err(RepelError::new(
                "bias_min_frac must be finite and in (0, 1]",
            ));
        }
        Ok(())
    }
}

/// Output buffers and convergence summary returned by [`repel_boxes`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RepelResult {
    /// Flat packed `(N, 2)` final label box centers `[cx0, cy0, cx1, cy1, ...]` in display pixels.
    pub positions: Vec<f64>,
    /// Flat packed `(M, 4)` leader-line segments `[ax, ay, bx, by, ...]` in display pixels.
    pub leader_segments: Vec<f64>,
    /// Owning label index `0..N` for each emitted leader line segment (length `M`).
    pub leader_indices: Vec<usize>,
    /// Remaining count of overlapping box-box pairs after solving.
    pub overlaps: usize,
    /// Remaining count of overlapping box-obstacle pairs after solving.
    pub point_overlaps: usize,
    /// Total iterative solver steps executed.
    pub iterations: usize,
}

#[inline]
pub(crate) fn safe_clamp(val: f64, lo: f64, hi: f64) -> f64 {
    if lo >= hi {
        0.5 * (lo + hi)
    } else if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}
