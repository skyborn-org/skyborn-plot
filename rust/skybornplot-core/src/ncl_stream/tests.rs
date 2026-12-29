use std::time::Instant;

use crate::ncl_curly::compute_display_cell_valid;

use super::grid::{
    compute_rectilinear_display_cell_valid, expected_cell_nx, sample_rectilinear_field_array,
    RectilinearDisplayGrid, SeamDetectionConfig,
};
use super::interp::{fbesl, fquad, VectorField2D};
use super::trace::{LineSpatialHash, PendingSelfHash};
use super::{
    build_streamline_arrow_geometry, trace_ncl_streamlines, IntegrationDirection,
    InterpolationMode, StreamArrowStyle, StreamlineConfig,
};

fn build_rectilinear_display_grid(
    x_coords: &[f64],
    y_coords: &[f64],
    bounds: [f64; 4],
    log_y: bool,
    invert_y: bool,
) -> Vec<f64> {
    let [vx0, vy0, vx1, vy1] = bounds;
    let nx = x_coords.len();
    let ny = y_coords.len();
    let x_min = x_coords[0];
    let x_max = x_coords[nx - 1];
    let y_min = if log_y { y_coords[0].ln() } else { y_coords[0] };
    let y_max = if log_y {
        y_coords[ny - 1].ln()
    } else {
        y_coords[ny - 1]
    };

    let mut disp = Vec::with_capacity(ny * nx * 2);
    for &yv in y_coords {
        let yt = if log_y { yv.ln() } else { yv };
        let y_frac = (yt - y_min) / (y_max - y_min);
        let dy = if invert_y {
            vy1 - y_frac * (vy1 - vy0)
        } else {
            vy0 + y_frac * (vy1 - vy0)
        };
        for &xv in x_coords {
            let x_frac = (xv - x_min) / (x_max - x_min);
            let dx = vx0 + x_frac * (vx1 - vx0);
            disp.push(dx);
            disp.push(dy);
        }
    }
    disp
}

#[test]
fn config_validation_rejects_invalid_bounds() {
    let base = StreamlineConfig::default();
    assert!(base.validate().is_ok());

    let mut bad = base;
    bad.step_px = 0.0;
    assert!(bad.validate().is_err());

    bad = base;
    bad.min_line_spacing_px = -1.0;
    assert!(bad.validate().is_err());

    bad = base;
    bad.arrow_half_angle_rad = 2.0;
    assert!(bad.validate().is_err());

    bad = base;
    bad.min_magnitude = Some(5.0);
    bad.max_magnitude = Some(2.0);
    assert!(bad.validate().is_err());

    bad = base;
    bad.boundary_bisect_iters = 25;
    assert!(bad.validate().is_err());

    bad = base;
    bad.line_start_stride = 0;
    assert!(bad.validate().is_err());

    bad = base;
    bad.seed_spacing_factor = 0.9;
    assert!(bad.validate().is_err());

    bad = base;
    bad.min_curve_length_factor = -0.1;
    assert!(bad.validate().is_err());

    bad = base;
    bad.arrow_cross_sep_factor = -0.1;
    assert!(bad.validate().is_err());

    assert!(InterpolationMode::parse("bessel").is_ok());
    assert!(InterpolationMode::parse("linear").is_ok());
    assert!(InterpolationMode::parse("cubic").is_err());
    assert!(IntegrationDirection::parse("both").is_ok());
    assert!(IntegrationDirection::parse("sideways").is_err());
    assert!(StreamArrowStyle::parse("->").is_ok());
    assert!(StreamArrowStyle::parse("-|>").is_ok());
    assert!(StreamArrowStyle::parse("swept").is_ok());
    assert!(StreamArrowStyle::parse("invalid").is_err());
}

#[test]
fn irregular_log_pressure_grid_roundtrip_and_newton_inverse() {
    let x_coords: Vec<f64> = (0..19).map(|i| -90.0 + i as f64 * 10.0).collect();
    let y_coords = vec![
        10.0, 20.0, 30.0, 50.0, 70.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0,
        700.0, 850.0, 925.0, 1000.0,
    ];
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [50.0, 40.0, 650.0, 440.0],
        true,
        true,
    );
    let valid = compute_display_cell_valid(&disp, y_coords.len(), x_coords.len(), false).unwrap();
    let grid =
        RectilinearDisplayGrid::new(&x_coords, &y_coords, &disp, &valid, false, 360.0).unwrap();

    for &p in &[15.0, 125.0, 550.0, 887.5, 999.0] {
        for &lat in &[-75.0, -12.3, 0.0, 42.7, 85.0] {
            let (cx, cy) = grid.data_to_compc(lat, p).unwrap();
            let (rx, ry) = grid.compc_to_data(cx, cy).unwrap();
            assert!((rx - lat).abs() < 1e-10);
            assert!((ry - p).abs() < 1e-10);

            let (dx, dy) = grid.compc_to_display(cx, cy).unwrap();
            let (icx, icy) = grid
                .display_to_compc(
                    dx,
                    dy,
                    (cx.floor() as usize).min(17),
                    (cy.floor() as usize).min(15),
                    12,
                    StreamlineConfig::default().newton_max_cell_step,
                    StreamlineConfig::default().newton_residual_sq_loose,
                )
                .unwrap();
            assert!((icx - cx).abs() < 1e-6);
            assert!((icy - cy).abs() < 1e-6);
        }
    }

    // Coarse fallback when hint is far away.
    let (cx0, cy0) = grid.data_to_compc(55.0, 75.0).unwrap();
    let (dx0, dy0) = grid.compc_to_display(cx0, cy0).unwrap();
    let (icx, icy) = grid
        .display_to_compc(
            dx0,
            dy0,
            0,
            14,
            12,
            StreamlineConfig::default().newton_max_cell_step,
            StreamlineConfig::default().newton_residual_sq_loose,
        )
        .unwrap();
    assert!((icx - cx0).abs() < 1e-5);
    assert!((icy - cy0).abs() < 1e-5);
}

#[test]
fn bessel_quad_and_nan_bilinear_fallback() {
    assert!((fbesl(-1.0, 0.0, 1.0, 2.0, 0.37) - 0.37).abs() < 1e-14);
    assert!((fbesl(1.0, 0.0, 1.0, 4.0, 0.5) - 0.25).abs() < 1e-14);
    assert!((fquad(1.0, 0.0, 1.0, 0.5) - 0.25).abs() < 1e-14);

    // Exact cubic f(t) = t^3 reproduction at dz = 0.25, 0.5, 0.75 using nodes [-1, 0, 1, 2].
    for &dz in &[0.25_f64, 0.5_f64, 0.75_f64] {
        let got = fbesl(-1.0, 0.0, 1.0, 8.0, dz);
        let expected = dz.powi(3);
        assert!(
            (got - expected).abs() < 1e-13,
            "fbesl cubic mismatch at dz={dz}: got={got}, expected={expected}"
        );
    }

    let x_coords = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y_coords = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [0.0, 0.0, 400.0, 400.0],
        false,
        false,
    );
    let valid = vec![true; 16];
    let grid =
        RectilinearDisplayGrid::new(&x_coords, &y_coords, &disp, &valid, false, 360.0).unwrap();

    let mut u = vec![1.0; 25];
    let mut v = vec![0.0; 25];
    // Introduce NaN at outer stencil node (0, 0); interior cell (1, 1) must still interpolate
    // via automatic bilinear fallback using finite nodes around cell (1, 1).
    u[0] = f64::NAN;
    v[0] = f64::NAN;
    let cfg = StreamlineConfig::default();
    let field = VectorField2D::new(&u, &v, &grid, &cfg).unwrap();
    let (du, dv) = field
        .interp_norm_cell(1, 2, 0.5, 1, 0.5, InterpolationMode::Bessel)
        .unwrap();
    assert!((du - 1.0).abs() < 1e-12);
    assert!(dv.abs() < 1e-12);

    // Boundary 9-pt FQUAD / 12-pt FBESL+FQUAD near ix=0, iy=0 when finite.
    u[0] = 1.0;
    v[0] = 0.0;
    let field2 = VectorField2D::new(&u, &v, &grid, &cfg).unwrap();
    let (du2, dv2) = field2
        .interp_norm_cell(0, 1, 0.4, 0, 0.6, InterpolationMode::Bessel)
        .unwrap();
    assert!((du2 - 1.0).abs() < 1e-12);
    assert!(dv2.abs() < 1e-12);
}

#[test]
fn log_pressure_map_direction_false_vs_true() {
    let x_coords: Vec<f64> = (0..13).map(|i| -60.0 + i as f64 * 10.0).collect();
    let y_coords = vec![
        10.0, 20.0, 30.0, 50.0, 70.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0,
        700.0, 850.0, 925.0, 1000.0,
    ];
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [40.0, 30.0, 540.0, 430.0],
        true,
        true,
    );
    let valid = compute_display_cell_valid(&disp, y_coords.len(), x_coords.len(), false).unwrap();
    let n = y_coords.len() * x_coords.len();
    let u = vec![1.0; n];
    let v = vec![1.0; n];

    // With map_direction=false, u=1, v=1 gives exact +45 deg slope in display pixels across 1000..10 hPa.
    let cfg_nomap = StreamlineConfig {
        step_px: 2.0,
        min_line_spacing_px: 14.0,
        map_direction: false,
        ..StreamlineConfig::default()
    };
    let res_nomap = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        40.0,
        30.0,
        540.0,
        430.0,
        Some(&[0.0, 500.0]),
        cfg_nomap,
    )
    .unwrap();
    assert_eq!(res_nomap.curve_offsets.len(), 2);
    let n_pts = res_nomap.curve_offsets[1];
    assert!(n_pts > 20);
    let dx_tot = res_nomap.display_points[(n_pts - 1) * 2] - res_nomap.display_points[0];
    let dy_tot = res_nomap.display_points[(n_pts - 1) * 2 + 1] - res_nomap.display_points[1];
    assert!((dx_tot - dy_tot).abs() < 1e-3);
    // Spans deeply across log-pressure levels (data_y decreasing upward on inverted y axis).
    assert!(res_nomap.data_points[1] > 800.0);
    assert!(res_nomap.data_points[(n_pts - 1) * 2 + 1] < 200.0);

    // With map_direction=true, positive v (+pressure) goes downward in display y on inverted axis!
    let cfg_map = StreamlineConfig {
        step_px: 2.0,
        min_line_spacing_px: 14.0,
        map_direction: true,
        ..StreamlineConfig::default()
    };
    let res_map = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        40.0,
        30.0,
        540.0,
        430.0,
        Some(&[0.0, 500.0]),
        cfg_map,
    )
    .unwrap();
    let m_pts = res_map.curve_offsets[1];
    assert!(m_pts > 10);
    let dy_map = res_map.display_points[(m_pts - 1) * 2 + 1] - res_map.display_points[1];
    assert!(dy_map < 0.0);
}

#[test]
fn crossover_spacing_and_vortex_termination() {
    let nx = 25;
    let ny = 25;
    let x_coords: Vec<f64> = (0..nx).map(|i| -6.0 + i as f64 * 0.5).collect();
    let y_coords: Vec<f64> = (0..ny).map(|j| -6.0 + j as f64 * 0.5).collect();
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [0.0, 0.0, 400.0, 400.0],
        false,
        false,
    );
    let valid = vec![true; (ny - 1) * (nx - 1)];

    let mut u = Vec::with_capacity(ny * nx);
    let mut v = Vec::with_capacity(ny * nx);
    for &y in &y_coords {
        for &x in &x_coords {
            u.push(-y);
            v.push(x);
        }
    }

    let min_spacing = 16.0;
    let cfg = StreamlineConfig {
        step_px: 2.0,
        min_line_spacing_px: min_spacing,
        min_distance_px: 18.0,
        arrow_length_px: 8.0,
        min_arrow_spacing_px: 30.0,
        ..StreamlineConfig::default()
    };
    let res = trace_ncl_streamlines(
        &u, &v, &x_coords, &y_coords, &disp, &valid, 0.0, 0.0, 400.0, 400.0, None, cfg,
    )
    .unwrap();

    let n_curves = res.curve_offsets.len() - 1;
    assert!(n_curves >= 3);
    assert!(!res.arrow_disp.is_empty());

    // Verify no two distinct curves approach closer than min_line_spacing_px (minus tiny discrete tol).
    for c1 in 0..n_curves {
        for c2 in (c1 + 1)..n_curves {
            for p1 in res.curve_offsets[c1]..res.curve_offsets[c1 + 1] {
                let x1 = res.display_points[p1 * 2];
                let y1 = res.display_points[p1 * 2 + 1];
                for p2 in res.curve_offsets[c2]..res.curve_offsets[c2 + 1] {
                    let x2 = res.display_points[p2 * 2];
                    let y2 = res.display_points[p2 * 2 + 1];
                    let d = (x1 - x2).hypot(y1 - y2);
                    assert!(
                        d >= min_spacing - 1e-6,
                        "curves {c1} and {c2} violated min_line_spacing_px: d={d}"
                    );
                }
            }
        }
    }

    // Verify arrow curve indices are valid and arrowheads respect min_arrow_spacing_px.
    let n_arrows = res.arrow_curve_idx.len();
    for &idx in &res.arrow_curve_idx {
        assert!(idx < n_curves);
    }
    for a1 in 0..n_arrows {
        for a2 in (a1 + 1)..n_arrows {
            let d = (res.arrow_disp[a1 * 4] - res.arrow_disp[a2 * 4])
                .hypot(res.arrow_disp[a1 * 4 + 1] - res.arrow_disp[a2 * 4 + 1]);
            assert!(d >= 30.0 - 1e-6, "arrows {a1} and {a2} clumped: d={d}");
        }
    }
}

#[test]
fn seam_cell_blocks_cross_map_streaks_and_polar_guard_stops() {
    let x_coords: Vec<f64> = (0..13).map(|i| i as f64 * 30.0).collect(); // 0..360
    let y_coords: Vec<f64> = (0..9).map(|j| -90.0 + j as f64 * 22.5).collect();
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [0.0, 0.0, 720.0, 360.0],
        false,
        false,
    );
    let nx = x_coords.len();
    let ny = y_coords.len();
    let cell_nx = nx - 1;
    let mut valid = vec![true; (ny - 1) * cell_nx];
    // Mark column ix=5 as an antimeridian seam barrier.
    for iy in 0..(ny - 1) {
        valid[iy * cell_nx + 5] = false;
    }

    let u = vec![10.0; ny * nx];
    let v = vec![0.0; ny * nx];
    let cfg = StreamlineConfig {
        step_px: 3.0,
        min_line_spacing_px: 10.0,
        geographic_cos_lat: true,
        ..StreamlineConfig::default()
    };
    let res = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        0.0,
        0.0,
        720.0,
        360.0,
        Some(&[90.0, 0.0, 90.0, 89.95]),
        cfg,
    )
    .unwrap();
    // Seed at lat=89.95 must be stopped immediately by polar guard; seed at (90, 0) must stop before seam x=150..180!
    assert_eq!(res.curve_offsets.len(), 2);
    for p in 0..res.curve_offsets[1] {
        assert!(res.data_points[p * 2] <= 150.0 + 1e-6);
    }
}

#[test]
fn cyclic_x_wraps_seamlessly_and_samples_rectilinear() {
    let nx = 12;
    let ny = 7;
    let x_coords: Vec<f64> = (0..nx).map(|i| i as f64 * 30.0).collect(); // 0..330, period 360
    let y_coords: Vec<f64> = (0..ny).map(|j| -30.0 + j as f64 * 10.0).collect();
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [0.0, 0.0, 330.0, 180.0],
        false,
        false,
    );
    let valid = vec![true; (ny - 1) * nx];
    let field: Vec<f64> = (0..(ny * nx)).map(|k| (k % nx) as f64).collect();

    let pts = [345.0, 0.0, 15.0, 0.0, 999.0, 999.0];
    let sampled =
        sample_rectilinear_field_array(&field, &x_coords, &y_coords, &pts, true, 360.0).unwrap();
    // At x=345 (halfway between 330 (val=11) and 360=0 (val=0)), bilinear gives 5.5.
    assert!((sampled[0] - 5.5).abs() < 1e-12);
    assert!((sampled[1] - 0.5).abs() < 1e-12);
    assert!(sampled[2].is_nan());

    let _ = disp;
    let _ = valid;
}

#[test]
fn arrow_geometry_shapes_and_symmetry() {
    let arrow_disp = [100.0, 200.0, 1.0, 0.0, 50.0, 60.0, 0.0, 1.0];
    let lengths = [10.0, 8.0];

    let open =
        build_streamline_arrow_geometry(&arrow_disp, &lengths, StreamArrowStyle::Open, 0.5, 0.6)
            .unwrap();
    assert_eq!(open.len(), 2 * 3 * 2);
    // Arrow 0 tip is vertex 1 for Open: [left, tip, right].
    assert!((open[2] - 100.0).abs() < 1e-12);
    assert!((open[3] - 200.0).abs() < 1e-12);
    assert!((open[1] + open[5] - 400.0).abs() < 1e-12);

    let filled =
        build_streamline_arrow_geometry(&arrow_disp, &lengths, StreamArrowStyle::Filled, 0.5, 0.6)
            .unwrap();
    assert_eq!(filled.len(), 2 * 3 * 2);
    // Arrow 0 tip is vertex 0 for Filled: [tip, left, right].
    assert!((filled[0] - 100.0).abs() < 1e-12);
    assert!((filled[1] - 200.0).abs() < 1e-12);

    let swept =
        build_streamline_arrow_geometry(&arrow_disp, &lengths, StreamArrowStyle::Swept, 0.5, 0.6)
            .unwrap();
    assert_eq!(swept.len(), 2 * 4 * 2);
    // Arrow 0: [tip(0), left(1), notch(2), right(3)].
    assert!((swept[0] - 100.0).abs() < 1e-12);
    assert!((swept[4] - (100.0 - 0.6 * 10.0 * 0.5_f64.cos())).abs() < 1e-12);
    assert!((swept[5] - 200.0).abs() < 1e-12);
    assert!(swept[4] > swept[2]);
}

#[test]
fn integration_directions_and_magnitude_limits() {
    let x_coords = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y_coords = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [0.0, 0.0, 200.0, 200.0],
        false,
        false,
    );
    let valid = vec![true; 16];
    let u = vec![2.0; 25];
    let v = vec![0.0; 25];

    let fwd = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        0.0,
        0.0,
        200.0,
        200.0,
        Some(&[2.0, 2.0]),
        StreamlineConfig {
            integration_direction: IntegrationDirection::Forward,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert!((fwd.data_points[0] - 2.0).abs() < 1e-6);
    assert!(fwd.data_points[(fwd.curve_offsets[1] - 1) * 2] > 3.9);

    let bwd = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        0.0,
        0.0,
        200.0,
        200.0,
        Some(&[2.0, 2.0]),
        StreamlineConfig {
            integration_direction: IntegrationDirection::Backward,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    // Reversed upstream->downstream so first point is near x=0 and last is seed x=2.0.
    assert!(bwd.data_points[0] < 0.1);
    assert!((bwd.data_points[(bwd.curve_offsets[1] - 1) * 2] - 2.0).abs() < 1e-6);

    // min_magnitude=5.0 filters out all mag=2.0 nodes cleanly.
    let masked = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        0.0,
        0.0,
        200.0,
        200.0,
        None,
        StreamlineConfig {
            min_magnitude: Some(5.0),
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(masked.curve_offsets, vec![0]);
    assert!(masked.data_points.is_empty());
    assert!(masked.arrow_disp.is_empty());
}

#[test]
fn closed_cyclic_stencil_and_fine_grid_self_exclusion() {
    // Closed cyclic 0..360 grid where node 360 duplicates node 0 (has_open_wrap_cell == false).
    let x_coords = vec![0.0, 90.0, 180.0, 270.0, 360.0];
    let y_coords = vec![0.0, 10.0, 20.0, 30.0, 40.0];
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [0.0, 0.0, 360.0, 160.0],
        false,
        false,
    );
    let valid = vec![true; 4 * 4];
    let grid =
        RectilinearDisplayGrid::new(&x_coords, &y_coords, &disp, &valid, true, 360.0).unwrap();

    // Cosine wave in longitude: smooth periodic field across ix=0 and ix=3 (n - 2).
    let mut u = Vec::with_capacity(25);
    let mut v = Vec::with_capacity(25);
    for _iy in 0..5 {
        for &lon in &x_coords {
            u.push((lon.to_radians()).cos() + 2.0);
            v.push((lon.to_radians()).sin() * 0.5);
        }
    }
    let cfg = StreamlineConfig::default();
    let field = VectorField2D::new(&u, &v, &grid, &cfg).unwrap();
    let (du_left, _) = field
        .interp_norm_cell(0, 1, 0.05, 2, 0.5, InterpolationMode::Bessel)
        .unwrap();
    let (du_right, _) = field
        .interp_norm_cell(3, 4, 0.95, 2, 0.5, InterpolationMode::Bessel)
        .unwrap();
    assert!((du_left - du_right).abs() < 0.08);

    // Fine 180x90 grid where 5 * cell_px (~14 px) < min_line_spacing_px (24 px):
    // self_exclusion_arc_factor prevents premature self-collision on straight streamlines.
    let nx = 180usize;
    let ny = 90usize;
    let fx: Vec<f64> = (0..nx).map(|i| i as f64).collect();
    let fy: Vec<f64> = (0..ny).map(|j| j as f64).collect();
    let fdisp = build_rectilinear_display_grid(&fx, &fy, [0.0, 0.0, 500.0, 250.0], false, false);
    let fvalid = vec![true; (ny - 1) * (nx - 1)];
    let fu = vec![1.0; ny * nx];
    let fv = vec![0.0; ny * nx];
    let fres = trace_ncl_streamlines(
        &fu,
        &fv,
        &fx,
        &fy,
        &fdisp,
        &fvalid,
        0.0,
        0.0,
        500.0,
        250.0,
        Some(&[90.0, 45.0]),
        StreamlineConfig {
            step_px: 2.0,
            min_line_spacing_px: 24.0,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(fres.curve_offsets.len(), 2);
    let n_pts = fres.curve_offsets[1];
    assert!(fres.data_points[0] < 1.0);
    assert!(fres.data_points[(n_pts - 1) * 2] > 178.0);
}

#[test]
fn crossover_check_count_and_anisotropic_arrow_spacing() {
    let x_coords: Vec<f64> = (0..49).map(|i| -90.0 + i as f64 * 3.75).collect();
    let y_coords = vec![
        10.0, 20.0, 30.0, 50.0, 70.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0,
        700.0, 850.0, 925.0, 1000.0,
    ];
    let disp =
        build_rectilinear_display_grid(&x_coords, &y_coords, [0.0, 0.0, 460.0, 384.0], true, true);
    let valid = compute_display_cell_valid(&disp, y_coords.len(), x_coords.len(), false).unwrap();
    let n = y_coords.len() * x_coords.len();
    let u = vec![1.0; n];
    let v = vec![0.0; n];

    // Pure horizontal flow along anisotropic 49x17 grid with arrow_stride=2:
    // default min_arrow_sep_factor=5.0 prevents horizontal boundary clumping.
    let res = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        0.0,
        0.0,
        460.0,
        384.0,
        Some(&[0.0, 100.0]),
        StreamlineConfig {
            arrow_length_px: 8.0,
            arrow_stride: 2,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    let n_arrows = res.arrow_curve_idx.len();
    assert!(n_arrows >= 2);
    for i in 0..n_arrows {
        for j in (i + 1)..n_arrows {
            let d = (res.arrow_disp[i * 4] - res.arrow_disp[j * 4])
                .hypot(res.arrow_disp[i * 4 + 1] - res.arrow_disp[j * 4 + 1]);
            assert!(d >= 5.0 * 8.0 - 1e-6, "arrows clumped: d={d}");
        }
    }

    // crossover_check_count = 0 disables crossover termination; > 1 still checks all intermediate segments.
    let mut cu = vec![1.0; 25];
    let mut cv = vec![0.0; 25];
    for j in 0..5 {
        for i in 0..5 {
            if j >= 2 {
                cu[j * 5 + i] = 0.0;
                cv[j * 5 + i] = 1.0;
            }
        }
    }
    let gx: Vec<f64> = (0..5).map(|i| i as f64).collect();
    let gy: Vec<f64> = (0..5).map(|j| j as f64).collect();
    let gdisp = build_rectilinear_display_grid(&gx, &gy, [0.0, 0.0, 200.0, 200.0], false, false);
    let gvalid = vec![true; 16];

    let no_xo = trace_ncl_streamlines(
        &cu,
        &cv,
        &gx,
        &gy,
        &gdisp,
        &gvalid,
        0.0,
        0.0,
        200.0,
        200.0,
        Some(&[0.5, 1.0, 2.0, 0.5]),
        StreamlineConfig {
            min_line_spacing_px: 20.0,
            crossover_check_count: 0,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(no_xo.curve_offsets.len(), 3);

    let stride_xo = trace_ncl_streamlines(
        &cu,
        &cv,
        &gx,
        &gy,
        &gdisp,
        &gvalid,
        0.0,
        0.0,
        200.0,
        200.0,
        Some(&[0.5, 1.0, 2.0, 0.5]),
        StreamlineConfig {
            min_line_spacing_px: 20.0,
            crossover_check_count: 4,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    let c0_end = stride_xo.curve_offsets[1];
    let c1_start = stride_xo.curve_offsets[1];
    let c1_end = stride_xo.curve_offsets[2];
    for p1 in 0..c0_end {
        for p2 in c1_start..c1_end {
            let d = (stride_xo.display_points[p1 * 2] - stride_xo.display_points[p2 * 2])
                .hypot(stride_xo.display_points[p1 * 2 + 1] - stride_xo.display_points[p2 * 2 + 1]);
            assert!(
                d >= 20.0 - 1e-6,
                "crossover_check_count=4 allowed crossing: d={d}"
            );
        }
    }
}

#[test]
fn seed_hysteresis_stub_filter_and_parallel_arrow_placement() {
    // 25x25 uniform channel flow with tight streamline spacing (6 px) and 6 px arrows:
    // verify seed_spacing_factor + min_curve_length_factor prevent short stubs while
    // arrow_cross_sep_factor allows arrowheads on neighboring parallel curves without clumping.
    let nx = 25usize;
    let ny = 25usize;
    let gx: Vec<f64> = (0..nx).map(|i| i as f64).collect();
    let gy: Vec<f64> = (0..ny).map(|j| j as f64).collect();
    let disp = build_rectilinear_display_grid(&gx, &gy, [0.0, 0.0, 300.0, 200.0], false, false);
    let valid = vec![true; (nx - 1) * (ny - 1)];
    let mut u = Vec::with_capacity(nx * ny);
    let mut v = Vec::with_capacity(nx * ny);
    for &yv in &gy {
        for &xv in &gx {
            let x = xv / 24.0;
            let y = (yv - 12.0) / 12.0;
            u.push(4.0);
            v.push(1.2 * (x * std::f64::consts::PI).sin() * y.cos());
        }
    }

    let min_line_spacing_px = 6.0;
    let arrow_length_px = 6.0;
    let config = StreamlineConfig {
        step_px: 2.0,
        min_line_spacing_px,
        arrow_length_px,
        line_start_stride: 1,
        arrow_stride: 2,
        seed_spacing_factor: 1.5,
        min_curve_length_factor: 1.5,
        arrow_cross_sep_factor: 2.2,
        min_arrow_sep_factor: 4.0,
        ..StreamlineConfig::default()
    };
    let res = trace_ncl_streamlines(
        &u, &v, &gx, &gy, &disp, &valid, 0.0, 0.0, 300.0, 200.0, None, config,
    )
    .unwrap();

    let n_curves = res.curve_offsets.len() - 1;
    assert!(
        n_curves >= 10,
        "expected dense parallel streamlines, got {n_curves}"
    );
    let min_expected_len = config.min_curve_length_factor * min_line_spacing_px;
    for c in 0..n_curves {
        let s = res.curve_offsets[c];
        let e = res.curve_offsets[c + 1];
        let mut arc = 0.0;
        for idx in (s + 1)..e {
            arc += (res.display_points[idx * 2] - res.display_points[(idx - 1) * 2])
                .hypot(res.display_points[idx * 2 + 1] - res.display_points[(idx - 1) * 2 + 1]);
        }
        assert!(
            arc > min_expected_len,
            "curve {c} is an unfiltered short stub: arc={arc:.2}"
        );
    }

    let n_arrows = res.arrow_curve_idx.len();
    assert!(
        n_arrows >= 20,
        "expected rich arrowheads across parallel curves, got {n_arrows}"
    );
    let min_arrow_dist = config.arrow_cross_sep_factor * arrow_length_px;
    for i in 0..n_arrows {
        for j in (i + 1)..n_arrows {
            let d = (res.arrow_disp[i * 4] - res.arrow_disp[j * 4])
                .hypot(res.arrow_disp[i * 4 + 1] - res.arrow_disp[j * 4 + 1]);
            assert!(
                d >= min_arrow_dist - 1e-6,
                "arrowheads violated cross separation: d={d:.2} < {min_arrow_dist:.2}"
            );
        }
    }
}

#[test]
fn map_direction_false_raw_tangent_suppresses_weak_noise_and_is_scale_invariant() {
    // 1. Verify fused Bessel weights match exact fbesl/fquad reference on a non-trivial cubic field.
    let nx = 6usize;
    let ny = 6usize;
    let gx: Vec<f64> = (0..nx).map(|i| i as f64).collect();
    let gy: Vec<f64> = (0..ny).map(|j| j as f64).collect();
    let disp = build_rectilinear_display_grid(&gx, &gy, [0.0, 0.0, 100.0, 100.0], false, false);
    let valid = vec![true; (nx - 1) * (ny - 1)];
    let grid = RectilinearDisplayGrid::new(&gx, &gy, &disp, &valid, false, 360.0).unwrap();

    let mut u_cubic = vec![0.0; nx * ny];
    let mut v_cubic = vec![0.0; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let x = ix as f64;
            let y = iy as f64;
            u_cubic[iy * nx + ix] = 1.5 + 0.2 * x - 0.1 * x * x + 0.05 * x * x * x + 0.3 * y;
            v_cubic[iy * nx + ix] = -0.8 + 0.4 * y + 0.06 * y * y * y - 0.15 * x;
        }
    }
    let cfg_def = StreamlineConfig::default();
    let field_c = VectorField2D::new(&u_cubic, &v_cubic, &grid, &cfg_def).unwrap();
    let sx = 0.37;
    let sy = 0.61;
    let sample = field_c
        .interp_norm_and_raw_cell(2, 3, sx, 2, sy, InterpolationMode::Bessel)
        .unwrap();
    assert!(sample.raw_scale > 0.0 && sample.raw_scale <= 1.0 + 1e-12);
    assert!(sample.duv > 0.5 && sample.duv <= 1.0);
    let max_mag = u_cubic
        .iter()
        .zip(v_cubic.iter())
        .map(|(&ux, &vy)| ux.hypot(vy))
        .fold(0.0_f64, f64::max);
    let mut row_us = [0.0_f64; 4];
    let mut row_vs = [0.0_f64; 4];
    for ry in 0..4 {
        let iy = 1 + ry;
        let idx = |ix: usize| iy * nx + ix;
        row_us[ry] = fbesl(
            u_cubic[idx(1)] / max_mag,
            u_cubic[idx(2)] / max_mag,
            u_cubic[idx(3)] / max_mag,
            u_cubic[idx(4)] / max_mag,
            sx,
        );
        row_vs[ry] = fbesl(
            v_cubic[idx(1)] / max_mag,
            v_cubic[idx(2)] / max_mag,
            v_cubic[idx(3)] / max_mag,
            v_cubic[idx(4)] / max_mag,
            sx,
        );
    }
    let exp_us = fbesl(row_us[0], row_us[1], row_us[2], row_us[3], sy);
    let exp_vs = fbesl(row_vs[0], row_vs[1], row_vs[2], row_vs[3], sy);
    assert!((sample.u_scaled - exp_us).abs() < 1e-14);
    assert!((sample.v_scaled - exp_vs).abs() < 1e-14);

    // Also verify quadratic boundary stencil parity at left (ix = 0) and right (ix = 4) boundaries.
    let sample_l = field_c
        .interp_norm_and_raw_cell(0, 1, 0.3, 2, sy, InterpolationMode::Bessel)
        .unwrap();
    let sample_r = field_c
        .interp_norm_and_raw_cell(4, 5, 0.4, 2, sy, InterpolationMode::Bessel)
        .unwrap();
    let mut row_ql_s = [0.0_f64; 4];
    let mut row_qr_s = [0.0_f64; 4];
    for ry in 0..4 {
        let iy = 1 + ry;
        let scal_u = |ix: usize| u_cubic[iy * nx + ix] / max_mag;
        row_ql_s[ry] = fquad(scal_u(0), scal_u(1), scal_u(2), 0.3 - 1.0);
        row_qr_s[ry] = fquad(scal_u(3), scal_u(4), scal_u(5), 0.4);
    }
    assert!(
        (sample_l.u_scaled - fbesl(row_ql_s[0], row_ql_s[1], row_ql_s[2], row_ql_s[3], sy)).abs()
            < 1e-14
    );
    assert!(
        (sample_r.u_scaled - fbesl(row_qr_s[0], row_qr_s[1], row_qr_s[2], row_qr_s[3], sy)).abs()
            < 1e-14
    );

    // Verify 2-point linear stencil when n == 2.
    let gx2 = [0.0, 1.0];
    let gy2 = [0.0, 1.0];
    let disp2 = build_rectilinear_display_grid(&gx2, &gy2, [0.0, 0.0, 10.0, 10.0], false, false);
    let grid2 = RectilinearDisplayGrid::new(&gx2, &gy2, &disp2, &[true], false, 360.0).unwrap();
    let f2 = VectorField2D::new(
        &[1.0, 3.0, 1.0, 3.0],
        &[0.0, 0.0, 0.0, 0.0],
        &grid2,
        &cfg_def,
    )
    .unwrap();
    let s2 = f2
        .interp_norm_and_raw_cell(0, 1, 0.25, 0, 0.5, InterpolationMode::Bessel)
        .unwrap();
    assert!((s2.duv - 1.0).abs() < 1e-14);
    assert!((s2.u_scaled - 1.5 / 3.0).abs() < 1e-14);
    assert!(s2.v_scaled.abs() < 1e-14);

    // 2. Weak opposing noise node adjacent to strong upward flow under map_direction=false:
    // raw-vector tangent stays strongly upward (ty > 0.9) instead of being pulled by unit-inflated noise.
    let mut u_noise = vec![0.0; nx * ny];
    let mut v_noise = vec![2.0; nx * ny];
    u_noise[2 * nx + 3] = 0.02;
    v_noise[2 * nx + 3] = -0.02;
    let res_noise = trace_ncl_streamlines(
        &u_noise,
        &v_noise,
        &gx,
        &gy,
        &disp,
        &valid,
        0.0,
        0.0,
        100.0,
        100.0,
        Some(&[2.5, 2.0]),
        StreamlineConfig {
            step_px: 2.0,
            min_line_spacing_px: 0.0,
            map_direction: false,
            integration_direction: IntegrationDirection::Forward,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res_noise.curve_offsets.len(), 2);
    let n_pts = res_noise.curve_offsets[1];
    assert!(n_pts >= 3);
    let dx0 = res_noise.display_points[2] - res_noise.display_points[0];
    let dy0 = res_noise.display_points[3] - res_noise.display_points[1];
    let ty0 = dy0 / dx0.hypot(dy0);
    assert!(
        ty0 > 0.9,
        "weak noise node overly deflected map_direction=false tangent: ty0={ty0}"
    );

    // 3. Scale invariance across extreme scales (1e-200 .. 1e+200) under both map_direction modes.
    let mut u_vort = vec![0.0; nx * ny];
    let mut v_vort = vec![0.0; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let dx = ix as f64 - 2.5;
            let dy = iy as f64 - 2.5;
            u_vort[iy * nx + ix] = -dy + 0.5;
            v_vort[iy * nx + ix] = dx + 0.25;
        }
    }
    for map_dir in [false, true] {
        let cfg = StreamlineConfig {
            step_px: 2.0,
            min_line_spacing_px: 12.0,
            map_direction: map_dir,
            ..StreamlineConfig::default()
        };
        let base = trace_ncl_streamlines(
            &u_vort, &v_vort, &gx, &gy, &disp, &valid, 0.0, 0.0, 100.0, 100.0, None, cfg,
        )
        .unwrap();
        assert!(base.curve_offsets.len() > 2);
        for scale in [1e-200_f64, 1e-18_f64, 1e18_f64, 1e200_f64] {
            let us_arr: Vec<f64> = u_vort.iter().map(|&x| x * scale).collect();
            let vs_arr: Vec<f64> = v_vort.iter().map(|&y| y * scale).collect();
            let scaled = trace_ncl_streamlines(
                &us_arr, &vs_arr, &gx, &gy, &disp, &valid, 0.0, 0.0, 100.0, 100.0, None, cfg,
            )
            .unwrap();
            assert_eq!(scaled.curve_offsets, base.curve_offsets);
            assert_eq!(scaled.display_points.len(), base.display_points.len());
            let max_diff = scaled
                .display_points
                .iter()
                .zip(base.display_points.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-9,
                "scale invariance broken for map_direction={map_dir}, scale={scale:e}: max_diff={max_diff:e}"
            );
        }
    }

    // 4. High dynamic range (1e7 localized peak + 1e-6 background) and meter-scale projected coordinates.
    let mut u_hdr = vec![1e-6; nx * ny];
    let v_hdr = vec![0.0; nx * ny];
    u_hdr[0] = 1e7;
    let gx_m: Vec<f64> = (0..nx).map(|i| i as f64 * 1e6).collect();
    let gy_m: Vec<f64> = (0..ny).map(|j| j as f64 * 1e6).collect();
    let disp_m =
        build_rectilinear_display_grid(&gx_m, &gy_m, [0.0, 0.0, 100.0, 100.0], false, false);
    for map_dir in [false, true] {
        let res_hdr = trace_ncl_streamlines(
            &u_hdr,
            &v_hdr,
            &gx_m,
            &gy_m,
            &disp_m,
            &valid,
            0.0,
            0.0,
            100.0,
            100.0,
            Some(&[3.5e6, 3.5e6]),
            StreamlineConfig {
                step_px: 2.0,
                min_line_spacing_px: 0.0,
                map_direction: map_dir,
                ..StreamlineConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            res_hdr.curve_offsets.len(),
            2,
            "high dynamic range background erased for map_direction={map_dir}"
        );
        assert!(res_hdr.curve_offsets[1] >= 5);
    }

    // 5. Partial NaN, all-zero, and all-NaN safety.
    let mut u_pnan = vec![1.0; nx * ny];
    let mut v_pnan = vec![0.0; nx * ny];
    u_pnan[2 * nx + 2] = f64::NAN;
    v_pnan[3 * nx + 3] = f64::NAN;
    let res_pnan = trace_ncl_streamlines(
        &u_pnan, &v_pnan, &gx, &gy, &disp, &valid, 0.0, 0.0, 100.0, 100.0, None, cfg_def,
    )
    .unwrap();
    assert!(res_pnan.curve_offsets.len() > 1);
    assert!(res_pnan.display_points.iter().all(|v| v.is_finite()));

    let res_zero = trace_ncl_streamlines(
        &vec![0.0; nx * ny],
        &vec![0.0; nx * ny],
        &gx,
        &gy,
        &disp,
        &valid,
        0.0,
        0.0,
        100.0,
        100.0,
        None,
        cfg_def,
    )
    .unwrap();
    assert_eq!(res_zero.curve_offsets.len(), 1);

    let res_nan = trace_ncl_streamlines(
        &vec![f64::NAN; nx * ny],
        &vec![f64::NAN; nx * ny],
        &gx,
        &gy,
        &disp,
        &valid,
        0.0,
        0.0,
        100.0,
        100.0,
        None,
        cfg_def,
    )
    .unwrap();
    assert_eq!(res_nan.curve_offsets.len(), 1);
}

#[test]
fn issue45_fine_grid_multi_cell_step_bisect_seam_and_nonuniform_axis() {
    // 1. Fine 1440x721 grid inside a 500x250 viewport where a single step_px=3.0 spans >8 cells.
    let nx = 1440usize;
    let ny = 721usize;
    let x_coords: Vec<f64> = (0..nx).map(|i| i as f64 * 0.25).collect();
    let y_coords: Vec<f64> = (0..ny).map(|j| -90.0 + j as f64 * 0.25).collect();
    let disp = build_rectilinear_display_grid(
        &x_coords,
        &y_coords,
        [0.0, 0.0, 500.0, 250.0],
        false,
        false,
    );
    let mut valid = vec![true; (ny - 1) * (nx - 1)];
    let u = vec![1.0; ny * nx];
    let v = vec![0.4; ny * nx];
    let cfg = StreamlineConfig {
        step_px: 3.0,
        min_line_spacing_px: 0.0,
        ..StreamlineConfig::default()
    };
    let res = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        0.0,
        0.0,
        500.0,
        250.0,
        Some(&[180.0, 0.0]),
        cfg,
    )
    .unwrap();
    assert_eq!(res.curve_offsets.len(), 2);
    let n_pts = res.curve_offsets[1];
    assert!(n_pts > 50, "fine-grid trace stalled early: n_pts={n_pts}");
    let x_start = res.data_points[0];
    let x_end = res.data_points[(n_pts - 1) * 2];
    assert!(
        x_start < 10.0,
        "backward fine-grid branch stalled at x={x_start}"
    );
    assert!(
        x_end > 345.0,
        "forward fine-grid branch stalled at x={x_end}"
    );

    // 2. Single-column seam barrier at ix=900 (x=225.0..225.25) on the fine grid:
    // multi-cell step must NOT jump across the invalid seam column, and bisect_boundary must
    // converge cleanly to the seam edge without discarding the approach segment.
    let seam_col = 900usize;
    for iy in 0..(ny - 1) {
        valid[iy * (nx - 1) + seam_col] = false;
    }
    let res_seam = trace_ncl_streamlines(
        &u,
        &vec![0.0; ny * nx],
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        0.0,
        0.0,
        500.0,
        250.0,
        Some(&[200.0, 0.0]),
        StreamlineConfig {
            step_px: 3.0,
            min_line_spacing_px: 0.0,
            integration_direction: IntegrationDirection::Forward,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res_seam.curve_offsets.len(), 2);
    let m_pts = res_seam.curve_offsets[1];
    let max_x = (0..m_pts)
        .map(|k| res_seam.data_points[k * 2])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_x <= 225.0 + 1e-4,
        "streamline jumped across fine-grid seam at x=225: max_x={max_x}"
    );
    assert!(
        max_x >= 224.0,
        "bisect_boundary stopped too far short of seam x=225: max_x={max_x}"
    );

    // 3. Non-uniform axis jump y = [0, 1, 2, 3, 4, 5, 1000]: normalized ratio is ~1.0 so ALL cells
    // remain valid, whereas a real projection antimeridian fold is masked false.
    assert!(SeamDetectionConfig::default().validate().is_ok());
    let mut bad_seam_cfg = SeamDetectionConfig::default();
    bad_seam_cfg.seam_ratio_limit = 1.0;
    assert!(bad_seam_cfg.validate().is_err());

    let x_nu = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y_nu = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1000.0];
    let disp_nu =
        build_rectilinear_display_grid(&x_nu, &y_nu, [0.0, 0.0, 400.0, 500.0], false, false);
    let valid_nu =
        compute_rectilinear_display_cell_valid(&disp_nu, &x_nu, &y_nu, false, 360.0).unwrap();
    assert_eq!(valid_nu.len(), (y_nu.len() - 1) * (x_nu.len() - 1));
    assert!(
        valid_nu.iter().all(|&ok| ok),
        "legitimate non-uniform y jump [0..5, 1000] was falsely masked as a seam"
    );

    // Real antimeridian seam jump on a regular longitude grid must still be masked false.
    let lon: Vec<f64> = (0..13).map(|i| i as f64 * 30.0).collect();
    let lat: Vec<f64> = (0..5).map(|j| -40.0 + j as f64 * 20.0).collect();
    let mut disp_seam = Vec::with_capacity(lat.len() * lon.len() * 2);
    for (iy, _) in lat.iter().enumerate() {
        let dy = iy as f64 * 40.0;
        for (ix, _) in lon.iter().enumerate() {
            // Wrap display x back from 360 -> 0 at ix >= 6 (antimeridian cut).
            let dx = if ix < 6 {
                180.0 + ix as f64 * 30.0
            } else {
                (ix - 6) as f64 * 30.0
            };
            disp_seam.push(dx);
            disp_seam.push(dy);
        }
    }
    let valid_fold =
        compute_rectilinear_display_cell_valid(&disp_seam, &lon, &lat, false, 360.0).unwrap();
    let cnx = lon.len() - 1;
    for iy in 0..(lat.len() - 1) {
        assert!(
            !valid_fold[iy * cnx + 5],
            "antimeridian seam column ix=5 was not masked at row {iy}"
        );
        assert!(valid_fold[iy * cnx + 2]);
        assert!(valid_fold[iy * cnx + 8]);
    }
}

#[test]
fn issue47_bessel_sidelobe_coupled_duv_weighted_scale_and_column_jacobian() {
    let nx = 6usize;
    let ny = 6usize;
    let gx: Vec<f64> = (0..nx).map(|i| i as f64).collect();
    let gy: Vec<f64> = (0..ny).map(|j| j as f64).collect();
    let disp = build_rectilinear_display_grid(&gx, &gy, [0.0, 0.0, 200.0, 200.0], false, false);
    let valid = vec![true; (ny - 1) * (nx - 1)];
    let grid = RectilinearDisplayGrid::new(&gx, &gy, &disp, &valid, false, 360.0).unwrap();
    let cfg = StreamlineConfig::default();

    // 1. 1e7 outer spike at ix=1 adjacent to uniform +1e-6 background in cell ix=2:
    //    - At sx=0.0, weighted raw_scale must NOT be inflated by the zero-weight outer spike.
    //    - At sx=0.5, Bessel negative sidelobe must NOT reverse sign (monotone bilinear fallback).
    let mut u_spike = vec![1e-6; ny * nx];
    let v_spike = vec![0.0; ny * nx];
    for iy in 0..ny {
        u_spike[iy * nx + 1] = 1e7;
    }
    let field_spike = VectorField2D::new(&u_spike, &v_spike, &grid, &cfg).unwrap();
    let s_edge = field_spike
        .interp_norm_and_raw_cell(2, 3, 0.0, 2, 0.5, InterpolationMode::Bessel)
        .unwrap();
    assert!(
        s_edge.raw_scale < 1e-10,
        "zero-weight outer 1e7 node inflated raw_scale={:e}",
        s_edge.raw_scale
    );
    assert!(s_edge.u_scaled > 0.0);

    let s_mid = field_spike
        .interp_norm_and_raw_cell(2, 3, 0.5, 2, 0.5, InterpolationMode::Bessel)
        .unwrap();
    assert!(
        s_mid.u_scaled > 0.0,
        "Bessel negative sidelobe reversed flow: u_scaled={:e}",
        s_mid.u_scaled
    );
    assert!(s_mid.duv > 0.99);

    // 2. Strong +10 flow adjacent to tiny -1e-4 opposing node:
    //    coupled duv must stay ~1.0 at midpoint (no phantom duv=0 wall), while a true opposing
    //    (+1, -1) stagnation crossing yields duv == 0.0.
    let mut u_opp = vec![10.0; ny * nx];
    let v_opp = vec![0.0; ny * nx];
    for iy in 0..ny {
        u_opp[iy * nx + 3] = -1e-4;
    }
    let field_opp = VectorField2D::new(&u_opp, &v_opp, &grid, &cfg).unwrap();
    let s_opp = field_opp
        .interp_norm_and_raw_cell(2, 3, 0.5, 2, 0.5, InterpolationMode::Linear)
        .unwrap();
    assert!(
        s_opp.duv > 0.99,
        "tiny opposing node triggered phantom duv wall: duv={}",
        s_opp.duv
    );

    let mut u_stag = vec![1.0; ny * nx];
    let v_stag = vec![0.0; ny * nx];
    for iy in 0..ny {
        for ix in 3..nx {
            u_stag[iy * nx + ix] = -1.0;
        }
    }
    let field_stag = VectorField2D::new(&u_stag, &v_stag, &grid, &cfg).unwrap();
    let s_stag = field_stag
        .interp_norm_and_raw_cell(2, 3, 0.5, 2, 0.5, InterpolationMode::Linear)
        .unwrap();
    assert!(
        s_stag.duv < 1e-14,
        "true stagnation point did not yield duv=0: duv={}",
        s_stag.duv
    );

    // 3. Column-wise Jacobian scale: pure vertical flow on [0, 1e-6] x [0, 1e7] (1e13 aspect ratio)
    //    under map_direction=true must trace cleanly across the full vertical domain.
    let x_tiny: Vec<f64> = (0..nx).map(|i| i as f64 * 2e-7).collect();
    let y_huge: Vec<f64> = (0..ny).map(|j| j as f64 * 2e6).collect();
    let disp_aniso =
        build_rectilinear_display_grid(&x_tiny, &y_huge, [0.0, 0.0, 200.0, 200.0], false, false);
    let u_vert = vec![0.0; ny * nx];
    let v_vert = vec![1.0; ny * nx];
    let res_vert = trace_ncl_streamlines(
        &u_vert,
        &v_vert,
        &x_tiny,
        &y_huge,
        &disp_aniso,
        &valid,
        0.0,
        0.0,
        200.0,
        200.0,
        Some(&[5e-7, 5e6]),
        StreamlineConfig {
            step_px: 2.0,
            min_line_spacing_px: 0.0,
            map_direction: true,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res_vert.curve_offsets.len(), 2);
    let n_pts = res_vert.curve_offsets[1];
    assert!(
        n_pts > 40,
        "extreme aspect ratio vertical flow stalled: n_pts={n_pts}"
    );
    assert!(res_vert.data_points[1] < 2e5);
    assert!(res_vert.data_points[(n_pts - 1) * 2 + 1] > 9.8e6);

    // 4. Issue #47a MRE: 8x8 uniform u=1 with spike column u[:, 1]=25.0 under Bessel mode.
    //    Negative outer Bessel weights in cell x in [2, 3] undershoot us into (0, 0.5) near the
    //    cell flanks; monotone undershoot fallback must keep duv >= 0.25 so streamlines seeded at
    //    both x=0.5 and x=2.5 integrate smoothly eastward past x > 6.5 without stalling.
    let nx8 = 8usize;
    let ny8 = 8usize;
    let x8: Vec<f64> = (0..nx8).map(|i| i as f64).collect();
    let y8: Vec<f64> = (0..ny8).map(|j| j as f64).collect();
    let disp8 = build_rectilinear_display_grid(&x8, &y8, [0.0, 0.0, 280.0, 280.0], false, false);
    let valid8 = vec![true; (ny8 - 1) * (nx8 - 1)];
    let mut u8 = vec![1.0; ny8 * nx8];
    let v8 = vec![0.0; ny8 * nx8];
    for iy in 0..ny8 {
        u8[iy * nx8 + 1] = 25.0;
    }
    for &start_x in &[0.5_f64, 2.5_f64] {
        let res_jet = trace_ncl_streamlines(
            &u8,
            &v8,
            &x8,
            &y8,
            &disp8,
            &valid8,
            0.0,
            0.0,
            280.0,
            280.0,
            Some(&[start_x, 3.5]),
            StreamlineConfig {
                step_px: 2.0,
                min_line_spacing_px: 0.0,
                interpolation: InterpolationMode::Bessel,
                integration_direction: IntegrationDirection::Forward,
                ..StreamlineConfig::default()
            },
        )
        .unwrap();
        assert_eq!(res_jet.curve_offsets.len(), 2);
        let m_pts = res_jet.curve_offsets[1];
        let x_end = res_jet.data_points[(m_pts - 1) * 2];
        assert!(
            x_end > 6.5,
            "Issue #47a Bessel undershoot stalled streamline from start_x={start_x}: x_end={x_end:.4} (pts={m_pts})"
        );
    }
}

#[test]
fn issue48_vortex_self_crossover_per_cell_arrow_cap_and_tight_curve_tangent() {
    // 1. 4-cell vortex (3x3 nodes = 2x2 cells): must terminate cleanly around one revolution
    //    via arc-length self-collision instead of overdrawing ~709 deg.
    let x3 = vec![-1.0, 0.0, 1.0];
    let y3 = vec![-1.0, 0.0, 1.0];
    let disp3 = build_rectilinear_display_grid(&x3, &y3, [0.0, 0.0, 200.0, 200.0], false, false);
    let valid3 = vec![true; 4];
    let mut u3 = Vec::with_capacity(9);
    let mut v3 = Vec::with_capacity(9);
    for &y in &y3 {
        for &x in &x3 {
            u3.push(-y);
            v3.push(x);
        }
    }
    let res_v4 = trace_ncl_streamlines(
        &u3,
        &v3,
        &x3,
        &y3,
        &disp3,
        &valid3,
        0.0,
        0.0,
        200.0,
        200.0,
        Some(&[0.6, 0.0]),
        StreamlineConfig {
            step_px: 2.0,
            min_line_spacing_px: 10.0,
            integration_direction: IntegrationDirection::Forward,
            interpolation: InterpolationMode::Linear,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res_v4.curve_offsets.len(), 2);
    let n_v4 = res_v4.curve_offsets[1];
    let mut arc_v4 = 0.0;
    for k in 1..n_v4 {
        arc_v4 += (res_v4.display_points[k * 2] - res_v4.display_points[(k - 1) * 2])
            .hypot(res_v4.display_points[k * 2 + 1] - res_v4.display_points[(k - 1) * 2 + 1]);
    }
    // Circle of radius 60 px has circumference ~377 px; must stop near 1 loop (not 2 loops ~754 px).
    assert!(
        arc_v4 < 430.0,
        "4-cell vortex overdrew multiple revolutions: arc={arc_v4:.1} px (pts={n_v4})"
    );

    // 2. 1-cell vortex (2x2 nodes = 1x1 cell): must terminate well below max_steps_per_direction.
    let x2 = vec![-1.0, 1.0];
    let y2 = vec![-1.0, 1.0];
    let disp2 = build_rectilinear_display_grid(&x2, &y2, [0.0, 0.0, 200.0, 200.0], false, false);
    let valid2 = vec![true; 1];
    let u2 = vec![1.0, 1.0, -1.0, -1.0];
    let v2 = vec![-1.0, 1.0, -1.0, 1.0];
    let res_v1 = trace_ncl_streamlines(
        &u2,
        &v2,
        &x2,
        &y2,
        &disp2,
        &valid2,
        0.0,
        0.0,
        200.0,
        200.0,
        Some(&[0.5, 0.0]),
        StreamlineConfig {
            step_px: 2.0,
            min_line_spacing_px: 10.0,
            arrow_length_px: 16.0,
            min_arrow_spacing_px: 30.0,
            integration_direction: IntegrationDirection::Forward,
            interpolation: InterpolationMode::Linear,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res_v1.curve_offsets.len(), 2);
    let n_v1 = res_v1.curve_offsets[1];
    let mut arc_v1 = 0.0;
    for k in 1..n_v1 {
        arc_v1 += (res_v1.display_points[k * 2] - res_v1.display_points[(k - 1) * 2])
            .hypot(res_v1.display_points[k * 2 + 1] - res_v1.display_points[(k - 1) * 2 + 1]);
    }
    // Circle of radius 50 px has circumference ~314 px; duv slowdown gives small steps but
    // arc-length self-collision must still terminate around 1 loop well below 4096 steps.
    assert!(
        arc_v1 < 400.0 && n_v1 < 2500,
        "1-cell vortex spun excessively without self-collision termination: arc_v1={arc_v1:.1} px, n_v1={n_v1}"
    );

    // 3. Per-cell cap removed when min_arrow_spacing_px > 0: a single-cell 400 px straight line
    //    must emit multiple arrowheads spaced by min_arrow_spacing_px instead of capping at 1.
    let disp_wide =
        build_rectilinear_display_grid(&x2, &y2, [0.0, 0.0, 400.0, 100.0], false, false);
    let res_arrows = trace_ncl_streamlines(
        &[1.0, 1.0, 1.0, 1.0],
        &[0.0, 0.0, 0.0, 0.0],
        &x2,
        &y2,
        &disp_wide,
        &valid2,
        0.0,
        0.0,
        400.0,
        100.0,
        Some(&[-0.9, 0.0]),
        StreamlineConfig {
            step_px: 2.0,
            min_line_spacing_px: 0.0,
            arrow_length_px: 8.0,
            min_arrow_spacing_px: 40.0,
            integration_direction: IntegrationDirection::Forward,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    let n_arrows = res_arrows.arrow_curve_idx.len();
    assert!(
        n_arrows >= 6,
        "min_arrow_spacing_px was capped per cell: got only {n_arrows} arrows in 380 px cell"
    );

    // 4. Tight-curve arrowhead chord alignment: on a tight radius-20 px vortex with
    //    arrow_length_px=120 px (half-length 60 px spans ~172 deg of arc), emitted arrowheads
    //    must still align with local counter-clockwise tangent (-y, x) instead of being
    //    deflected by a long backward chord.
    let res_tight = trace_ncl_streamlines(
        &u2,
        &v2,
        &x2,
        &y2,
        &disp2,
        &valid2,
        0.0,
        0.0,
        200.0,
        200.0,
        Some(&[0.20, 0.0]),
        StreamlineConfig {
            step_px: 10.0,
            min_step_factor: 0.0,
            min_line_spacing_px: 10.0,
            arrow_length_px: 120.0,
            min_arrow_spacing_px: 20.0,
            integration_direction: IntegrationDirection::Forward,
            interpolation: InterpolationMode::Linear,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert!(!res_tight.arrow_curve_idx.is_empty());
    for a in 0..res_tight.arrow_curve_idx.len() {
        let ax = res_tight.arrow_data[a * 2];
        let ay = res_tight.arrow_data[a * 2 + 1];
        let tx = res_tight.arrow_disp[a * 4 + 2];
        let ty = res_tight.arrow_disp[a * 4 + 3];
        // Local tangent of (-y, x) is proportional to (-ay, ax).
        let flow_mag = (-ay).hypot(ax);
        if flow_mag > 1e-6 {
            let dot = (tx * (-ay) + ty * ax) / flow_mag;
            assert!(
                dot > 0.5,
                "tight-curve arrowhead {a} misaligned with local tangent: dot={dot:.3}"
            );
        }
    }
}

#[test]
fn issue49_closed_cyclic_cell_nx_and_wrap_neighbor() {
    // Closed cyclic 0..360 grid (nx=5, ny=4): has_open_wrap_cell == false => cell_nx = nx - 1 = 4.
    let x_closed = vec![0.0, 90.0, 180.0, 270.0, 360.0];
    let y_coords = vec![0.0, 10.0, 20.0, 30.0];
    let disp_closed = build_rectilinear_display_grid(
        &x_closed,
        &y_coords,
        [0.0, 0.0, 360.0, 120.0],
        false,
        false,
    );

    // Closed cyclic rejects (ny - 1, nx) = 3 * 5 and accepts (ny - 1, nx - 1) = 3 * 4.
    assert!(RectilinearDisplayGrid::new(
        &x_closed,
        &y_coords,
        &disp_closed,
        &vec![true; 3 * 5],
        true,
        360.0,
    )
    .is_err());

    let valid_closed =
        compute_rectilinear_display_cell_valid(&disp_closed, &x_closed, &y_coords, true, 360.0)
            .unwrap();
    assert_eq!(valid_closed.len(), 3 * 4);
    assert!(valid_closed.iter().all(|&ok| ok));

    let grid_closed = RectilinearDisplayGrid::new(
        &x_closed,
        &y_coords,
        &disp_closed,
        &valid_closed,
        true,
        360.0,
    )
    .unwrap();
    assert_eq!(grid_closed.cell_nx, 4);

    // Open cyclic 0..270 (period 360, nx=4): has_open_wrap_cell == true => cell_nx = nx = 4.
    let x_open = vec![0.0, 90.0, 180.0, 270.0];
    let disp_open =
        build_rectilinear_display_grid(&x_open, &y_coords, [0.0, 0.0, 270.0, 120.0], false, false);
    assert!(RectilinearDisplayGrid::new(
        &x_open,
        &y_coords,
        &disp_open,
        &vec![true; 3 * 3],
        true,
        360.0,
    )
    .is_err());
    let valid_open =
        compute_rectilinear_display_cell_valid(&disp_open, &x_open, &y_coords, true, 360.0)
            .unwrap();
    assert_eq!(valid_open.len(), 3 * 4);
    // On a flat PlateCarree grid, wrap cell ix=3 (270 -> 0) jumps backward across the map => false.
    for iy in 0..3 {
        assert!(!valid_open[iy * 4 + 3]);
        assert!(valid_open[iy * 4]);
    }

    // Closed cyclic polar ring: western neighbor of ix=0 wraps cleanly to cell_nx - 1 = nx - 2,
    // and auto-seeding produces no phantom duplicate cell at ix = nx - 1.
    let nx_p = 13usize; // 0, 30, ..., 360 (closed!)
    let ny_p = 4usize;
    let lon_p: Vec<f64> = (0..nx_p).map(|i| i as f64 * 30.0).collect();
    let rad_p = vec![1.0, 2.0, 3.0, 4.0];
    let mut disp_p = Vec::with_capacity(ny_p * nx_p * 2);
    for &r in &rad_p {
        for &deg in &lon_p {
            let rad = deg.to_radians();
            disp_p.push(150.0 + r * 30.0 * rad.cos());
            disp_p.push(150.0 + r * 30.0 * rad.sin());
        }
    }
    let valid_p =
        compute_rectilinear_display_cell_valid(&disp_p, &lon_p, &rad_p, true, 360.0).unwrap();
    assert_eq!(valid_p.len(), (ny_p - 1) * (nx_p - 1));
    assert!(valid_p.iter().all(|&ok| ok));

    let grid_p =
        RectilinearDisplayGrid::new(&lon_p, &rad_p, &disp_p, &valid_p, true, 360.0).unwrap();
    // Point at lon=345 deg (in cell ix=11 = cell_nx - 1), inverted with hint at ix=0 (lon=15 deg):
    let (target_dx, target_dy) = grid_p.compc_to_display(11.5, 1.5).unwrap();
    let (icx, icy) = grid_p
        .display_to_compc_local(
            target_dx,
            target_dy,
            0.5,
            1.5,
            12,
            StreamlineConfig::default().newton_max_cell_step,
            StreamlineConfig::default().newton_residual_sq_loose,
        )
        .unwrap();
    assert!((icx - 11.5).abs() < 1e-5, "western wrap failed: icx={icx}");
    assert!((icy - 1.5).abs() < 1e-5, "western wrap failed: icy={icy}");

    // Verify expected_cell_nx single source of truth across closed, open, and non-cyclic axes.
    assert_eq!(expected_cell_nx(&x_closed, true, 360.0), 4);
    assert_eq!(expected_cell_nx(&x_open, true, 360.0), 4);
    assert_eq!(expected_cell_nx(&x_closed, false, 360.0), 4);
    assert_eq!(expected_cell_nx(&x_open, false, 360.0), 3);
}

#[test]
fn compute_rectilinear_display_cell_valid_preserves_nan_bordered_coarse_grid() {
    // 4x4 grid with NaN columns at ix=0 and ix=3: interior column ix=1 (nodes 1 -> 2) has
    // vp_frac == 1.0 > seam_viewport_frac and no finite horizontal neighbors, yet its normalized
    // length equals the global median so all interior cells must remain valid (true).
    let x4 = vec![0.0, 1.0, 2.0, 3.0];
    let y4 = vec![0.0, 1.0, 2.0, 3.0];
    let mut disp = build_rectilinear_display_grid(&x4, &y4, [0.0, 0.0, 300.0, 300.0], false, false);
    for iy in 0..4 {
        for ix in [0usize, 3usize] {
            let base = (iy * 4 + ix) * 2;
            disp[base] = f64::NAN;
            disp[base + 1] = f64::NAN;
        }
    }
    let valid = compute_rectilinear_display_cell_valid(&disp, &x4, &y4, false, 360.0).unwrap();
    assert_eq!(valid.len(), 3 * 3);
    for iy in 0..3 {
        assert!(!valid[iy * 3], "NaN-bordered left cell should be false");
        assert!(
            valid[iy * 3 + 1],
            "normal interior cell (iy={iy}, ix=1) was falsely masked on NaN-bordered 4x4 grid"
        );
        assert!(
            !valid[iy * 3 + 2],
            "NaN-bordered right cell should be false"
        );
    }
}

#[test]
fn step_preserves_continuity_never_hops_1cell_barrier_at_large_span() {
    // nx=200 across a 10 px display viewport with step_px=3.0 => each step spans ~60 cells (> 8).
    // A 1-cell invalid column at ix=100 on a continuous display_grid must halt the streamline
    // right at the barrier rather than hopping across it.
    let nx = 200usize;
    let ny = 10usize;
    let x_coords: Vec<f64> = (0..nx).map(|i| i as f64).collect();
    let y_coords: Vec<f64> = (0..ny).map(|j| j as f64).collect();
    let disp =
        build_rectilinear_display_grid(&x_coords, &y_coords, [0.0, 0.0, 10.0, 10.0], false, false);
    let cell_nx = nx - 1;
    let mut valid = vec![true; (ny - 1) * cell_nx];
    let barrier_ix = 100usize;
    for iy in 0..(ny - 1) {
        valid[iy * cell_nx + barrier_ix] = false;
    }

    let u = vec![1.0; ny * nx];
    let v = vec![0.0; ny * nx];
    let res = trace_ncl_streamlines(
        &u,
        &v,
        &x_coords,
        &y_coords,
        &disp,
        &valid,
        0.0,
        0.0,
        10.0,
        10.0,
        Some(&[70.0, 4.5]),
        StreamlineConfig {
            step_px: 3.0,
            min_line_spacing_px: 0.0,
            integration_direction: IntegrationDirection::Forward,
            ..StreamlineConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res.curve_offsets.len(), 2);
    let n_pts = res.curve_offsets[1];
    let max_x = (0..n_pts)
        .map(|k| res.data_points[k * 2])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_x <= barrier_ix as f64 + 1e-4,
        "large-span step hopped over 1-cell invalid barrier at x={barrier_ix}: max_x={max_x}"
    );
    assert!(
        max_x >= (barrier_ix as f64) - 1.5,
        "streamline stopped too far before barrier x={barrier_ix}: max_x={max_x}"
    );
}

#[test]
fn open_wrap_cell_nx_minus_2_sees_right_wrap_neighbor() {
    // nx=2 open cyclic grid: cell 0 connects col 0 -> 1 (+200 px) and wrap cell 1 connects
    // col 1 -> 0 (-200 px). Both edges reverse and span the viewport, so both must be flagged invalid.
    let x_coords = [0.0_f64, 180.0];
    let y_coords = [0.0_f64, 10.0];
    let display_grid = vec![
        -100.0, 0.0, 100.0, 0.0, // row 0
        -100.0, 10.0, 100.0, 10.0, // row 1
    ];
    let valid =
        compute_rectilinear_display_cell_valid(&display_grid, &x_coords, &y_coords, true, 360.0)
            .unwrap();
    assert_eq!(valid, vec![false, false]);
}

#[test]
fn pending_self_hash_matches_linear_scan_across_buckets_overflow_and_clear() {
    // Exercise flat-grid buckets, out-of-grid overflow buckets, sub-pixel spacing,
    // grid_side == 0 (all overflow), box-seq vs arc-length exclusion, and repeated clear().
    let scenarios: &[(f64, f64, f64, f64, f64)] = &[
        (0.0, 0.0, 400.0, 400.0, 12.0),   // standard flat grid + overflow
        (10.0, 20.0, 100.0, 100.0, 0.5),  // sub-pixel spacing (bucket_size = 1.0 > spacing_px)
        (0.0, 0.0, 5000.0, 5000.0, 10.0), // max_dim / spacing > MAX_FLAT_GRID_SIDE => grid_side == 0
    ];

    for &(ox, oy, vw, vh, spacing_px) in scenarios {
        let lh = LineSpatialHash::new(ox, oy, vw, vh, spacing_px);
        let mut pending = PendingSelfHash::new(vw, vh, spacing_px);

        for cycle in 0..3u32 {
            pending.clear();
            assert!(
                pending.is_overflow_empty(),
                "overflow buckets must be empty after clear() on cycle {cycle}"
            );

            let shift = cycle as f64 * 17.3;
            let pts: Vec<(f64, f64, i32, f64)> = vec![
                (ox + 25.0 + shift, oy + 30.0, 0, 0.0),
                (
                    ox + 25.0 + shift + spacing_px * 0.4,
                    oy + 30.0,
                    1,
                    spacing_px * 0.4,
                ),
                (
                    ox + 25.0 + shift + spacing_px * 1.1,
                    oy + 30.0 + spacing_px * 0.3,
                    2,
                    spacing_px * 1.2,
                ),
                // Out-of-grid negative & far-positive coordinates exercising OverflowBuckets.
                (ox - 45.0 - shift, oy - 35.0, 6, spacing_px * 4.0),
                (
                    ox + vw + 120.0 + shift,
                    oy + vh + 80.0,
                    10,
                    spacing_px * 8.0,
                ),
                (
                    ox + 25.0 + shift + spacing_px * 0.2,
                    oy + 30.0 + spacing_px * 0.1,
                    12,
                    spacing_px * 10.0,
                ),
            ];

            for (i, &(x, y, box_seq, arc_px)) in pts.iter().enumerate() {
                for &(excl_boxes, excl_arc) in &[(5, spacing_px * 2.5), (3, 0.0)] {
                    let indexed = lh.point_collides(
                        x,
                        y,
                        cycle,
                        box_seq,
                        arc_px,
                        excl_boxes,
                        excl_arc,
                        Some(&pending),
                    );
                    let linear = lh.point_collides_linear(
                        x,
                        y,
                        cycle,
                        box_seq,
                        arc_px,
                        excl_boxes,
                        excl_arc,
                        pending.points(),
                    );
                    assert_eq!(
                        indexed, linear,
                        "point_collides mismatch at cycle={cycle}, pt={i}, excl=({excl_boxes}, {excl_arc})"
                    );
                }

                if i > 0 {
                    let (px, py, _, parc) = pts[i - 1];
                    let indexed_seg = lh.segment_collides(
                        px,
                        py,
                        parc,
                        x,
                        y,
                        arc_px,
                        cycle,
                        box_seq,
                        5,
                        spacing_px * 2.5,
                        Some(&pending),
                        spacing_px,
                        0.45,
                    );
                    let linear_seg = lh.segment_collides_linear(
                        px,
                        py,
                        parc,
                        x,
                        y,
                        arc_px,
                        cycle,
                        box_seq,
                        5,
                        spacing_px * 2.5,
                        pending.points(),
                        spacing_px,
                        0.45,
                    );
                    assert_eq!(
                        indexed_seg, linear_seg,
                        "segment_collides mismatch at cycle={cycle}, seg={i}"
                    );
                }

                pending.insert(lh.bucket_coords(x, y), x, y, cycle, box_seq, arc_px);
            }

            // After clearing, queries at previous coordinates must not see stale points.
            pending.clear();
            assert!(pending.is_overflow_empty());
            for &(x, y, _, _) in &pts {
                assert!(!lh.point_collides(x, y, cycle, 999, 1e6, 1, 1.0, Some(&pending)));
            }
        }
    }
}

#[test]
fn pending_self_hash_bit_identical_on_vortex_fine_grid_and_long_bidirectional() {
    let assert_result_bit_identical =
        |label: &str, a: &super::NclStreamResult, b: &super::NclStreamResult| {
            assert_eq!(a.curve_offsets, b.curve_offsets, "{label}: curve_offsets");
            assert_eq!(
                a.arrow_curve_idx, b.arrow_curve_idx,
                "{label}: arrow_curve_idx"
            );
            assert_eq!(
                a.data_points
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                b.data_points
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "{label}: data_points bits"
            );
            assert_eq!(
                a.display_points
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                b.display_points
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "{label}: display_points bits"
            );
            assert_eq!(
                a.arrow_disp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.arrow_disp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: arrow_disp bits"
            );
        };

    // Helper: replay every traced curve through PendingSelfHash vs linear scan and verify exact parity.
    let verify_curves_against_linear =
        |label: &str, res: &super::NclStreamResult, bounds: [f64; 4], cfg: StreamlineConfig| {
            let [vx0, vy0, vx1, vy1] = bounds;
            let lh = LineSpatialHash::new(vx0, vy0, vx1 - vx0, vy1 - vy0, cfg.min_line_spacing_px);
            let mut pending = PendingSelfHash::new(vx1 - vx0, vy1 - vy0, cfg.min_line_spacing_px);
            let self_excl = cfg.self_exclusion_boxes.min(i32::MAX as usize) as i32;
            let self_excl_arc = cfg.self_exclusion_arc_factor * cfg.min_line_spacing_px;
            let n_curves = res.curve_offsets.len().saturating_sub(1);
            assert!(n_curves >= 1, "{label}: expected at least 1 curve");

            for c in 0..n_curves {
                pending.clear();
                let start = res.curve_offsets[c];
                let end = res.curve_offsets[c + 1];
                let mut arc = 0.0;
                for idx in start..end {
                    let x = res.display_points[idx * 2];
                    let y = res.display_points[idx * 2 + 1];
                    let seq = (idx - start) as i32;
                    if idx > start {
                        let px = res.display_points[(idx - 1) * 2];
                        let py = res.display_points[(idx - 1) * 2 + 1];
                        let prev_arc = arc;
                        arc += (x - px).hypot(y - py);
                        let indexed = lh.segment_collides(
                            px,
                            py,
                            prev_arc,
                            x,
                            y,
                            arc,
                            c as u32,
                            seq,
                            self_excl,
                            self_excl_arc,
                            Some(&pending),
                            cfg.min_line_spacing_px,
                            cfg.subsample_ratio,
                        );
                        let linear = lh.segment_collides_linear(
                            px,
                            py,
                            prev_arc,
                            x,
                            y,
                            arc,
                            c as u32,
                            seq,
                            self_excl,
                            self_excl_arc,
                            pending.points(),
                            cfg.min_line_spacing_px,
                            cfg.subsample_ratio,
                        );
                        assert_eq!(
                            indexed, linear,
                            "{label}: curve {c} vertex {idx} indexed != linear"
                        );
                    }
                    pending.insert(lh.bucket_coords(x, y), x, y, c as u32, seq, arc);
                }
            }
        };

    // 1. Tight inward-spiraling vortex where self-crossover triggers frequently.
    {
        let nx = 33usize;
        let ny = 33usize;
        let gx: Vec<f64> = (0..nx).map(|i| -8.0 + i as f64 * 0.5).collect();
        let gy: Vec<f64> = (0..ny).map(|j| -8.0 + j as f64 * 0.5).collect();
        let bounds = [0.0, 0.0, 480.0, 480.0];
        let disp = build_rectilinear_display_grid(&gx, &gy, bounds, false, false);
        let valid = vec![true; (ny - 1) * (nx - 1)];
        let mut u = Vec::with_capacity(ny * nx);
        let mut v = Vec::with_capacity(ny * nx);
        for &y in &gy {
            for &x in &gx {
                u.push(-y - 0.12 * x);
                v.push(x - 0.12 * y);
            }
        }
        let cfg = StreamlineConfig {
            step_px: 2.0,
            min_line_spacing_px: 12.0,
            integration_direction: IntegrationDirection::Both,
            ..StreamlineConfig::default()
        };
        let r1 = trace_ncl_streamlines(
            &u, &v, &gx, &gy, &disp, &valid, 0.0, 0.0, 480.0, 480.0, None, cfg,
        )
        .unwrap();
        let r2 = trace_ncl_streamlines(
            &u, &v, &gx, &gy, &disp, &valid, 0.0, 0.0, 480.0, 480.0, None, cfg,
        )
        .unwrap();
        assert_result_bit_identical("vortex", &r1, &r2);
        verify_curves_against_linear("vortex", &r1, bounds, cfg);
    }

    // 2. Fine 180x90 grid where self_exclusion_arc_factor is active across meandering flow.
    {
        let nx = 180usize;
        let ny = 90usize;
        let gx: Vec<f64> = (0..nx).map(|i| i as f64).collect();
        let gy: Vec<f64> = (0..ny).map(|j| j as f64).collect();
        let bounds = [0.0, 0.0, 540.0, 270.0];
        let disp = build_rectilinear_display_grid(&gx, &gy, bounds, false, false);
        let valid = vec![true; (ny - 1) * (nx - 1)];
        let mut u = Vec::with_capacity(ny * nx);
        let mut v = Vec::with_capacity(ny * nx);
        for &y in &gy {
            for &x in &gx {
                u.push(2.0 + 0.5 * (y * 0.08).cos());
                v.push(0.9 * (x * 0.07).sin());
            }
        }
        let cfg = StreamlineConfig {
            step_px: 1.5,
            min_line_spacing_px: 20.0,
            line_start_stride: 10,
            ..StreamlineConfig::default()
        };
        let r1 = trace_ncl_streamlines(
            &u, &v, &gx, &gy, &disp, &valid, 0.0, 0.0, 540.0, 270.0, None, cfg,
        )
        .unwrap();
        let r2 = trace_ncl_streamlines(
            &u, &v, &gx, &gy, &disp, &valid, 0.0, 0.0, 540.0, 270.0, None, cfg,
        )
        .unwrap();
        assert_result_bit_identical("fine_grid", &r1, &r2);
        verify_curves_against_linear("fine_grid", &r1, bounds, cfg);
    }

    // 3. Long bidirectional curve reaching > 1,500 vertices across a wide gently-spiraling vortex.
    {
        let nx = 65usize;
        let ny = 65usize;
        let gx: Vec<f64> = (0..nx).map(|i| -32.0 + i as f64).collect();
        let gy: Vec<f64> = (0..ny).map(|j| -32.0 + j as f64).collect();
        let bounds = [0.0, 0.0, 1200.0, 1200.0];
        let disp = build_rectilinear_display_grid(&gx, &gy, bounds, false, false);
        let valid = vec![true; (ny - 1) * (nx - 1)];
        let mut u = Vec::with_capacity(ny * nx);
        let mut v = Vec::with_capacity(ny * nx);
        for &y in &gy {
            for &x in &gx {
                u.push(-y - 0.05 * x);
                v.push(x - 0.05 * y);
            }
        }
        let cfg = StreamlineConfig {
            step_px: 1.5,
            min_line_spacing_px: 10.0,
            max_steps_per_direction: 4096,
            integration_direction: IntegrationDirection::Both,
            ..StreamlineConfig::default()
        };
        let r1 = trace_ncl_streamlines(
            &u,
            &v,
            &gx,
            &gy,
            &disp,
            &valid,
            0.0,
            0.0,
            1200.0,
            1200.0,
            Some(&[18.0, 0.0]),
            cfg,
        )
        .unwrap();
        let r2 = trace_ncl_streamlines(
            &u,
            &v,
            &gx,
            &gy,
            &disp,
            &valid,
            0.0,
            0.0,
            1200.0,
            1200.0,
            Some(&[18.0, 0.0]),
            cfg,
        )
        .unwrap();
        assert_result_bit_identical("long_bidirectional", &r1, &r2);
        let n_pts = r1.curve_offsets[1];
        assert!(
            n_pts > 1500,
            "expected long bidirectional streamline (> 1500 pts), got {n_pts}"
        );
        verify_curves_against_linear("long_bidirectional", &r1, bounds, cfg);
    }
}

#[test]
fn pending_self_hash_outperforms_linear_scan_on_long_streamline() {
    // Construct a 4,096-vertex bidirectional Archimedean spiral (2,048 forward + 2,048 backward)
    // with segment lengths > 0.5 * spacing_px so segment_collides exercises interior sub-samples.
    let spacing_px = 10.0;
    let subsample_ratio = 0.45;
    let self_excl_boxes = 5;
    let self_excl_arc = 2.5 * spacing_px;
    let vp = 2000.0;
    let lh = LineSpatialHash::new(0.0, 0.0, vp, vp, spacing_px);

    let half_n = 2048usize;
    let build_branch = |sign: f64| -> Vec<(f64, f64, i32, f64)> {
        let mut pts = Vec::with_capacity(half_n);
        let mut theta = 0.0_f64;
        let mut arc = 0.0_f64;
        let mut prev_x = 1000.0;
        let mut prev_y = 1000.0;
        for k in 1..=half_n {
            let r = 80.0 + 0.18 * (k as f64) * spacing_px;
            let dtheta = (spacing_px * 0.9) / r;
            theta += sign * dtheta;
            let x = 1000.0 + r * theta.cos();
            let y = 1000.0 + r * theta.sin();
            arc += sign * (x - prev_x).hypot(y - prev_y);
            pts.push((x, y, (sign as i32) * (k as i32), arc));
            prev_x = x;
            prev_y = y;
        }
        pts
    };
    let fwd = build_branch(1.0);
    let bwd = build_branch(-1.0);

    // Run indexed PendingSelfHash pass.
    let mut pending_indexed = PendingSelfHash::new(vp, vp, spacing_px);
    let t_idx_start = Instant::now();
    pending_indexed.insert(lh.bucket_coords(1000.0, 1000.0), 1000.0, 1000.0, 0, 0, 0.0);
    let mut indexed_hits = 0usize;
    for branch in [&fwd, &bwd] {
        let mut prev_x = 1000.0;
        let mut prev_y = 1000.0;
        let mut prev_arc = 0.0;
        for &(x, y, seq, arc) in branch {
            if lh.segment_collides(
                prev_x,
                prev_y,
                prev_arc,
                x,
                y,
                arc,
                0,
                seq,
                self_excl_boxes,
                self_excl_arc,
                Some(&pending_indexed),
                spacing_px,
                subsample_ratio,
            ) {
                indexed_hits += 1;
            }
            pending_indexed.insert(lh.bucket_coords(x, y), x, y, 0, seq, arc);
            prev_x = x;
            prev_y = y;
            prev_arc = arc;
        }
    }
    let indexed_elapsed = t_idx_start.elapsed();

    // Run baseline linear-scan pass over the exact same vertex sequence.
    let linear_pts = pending_indexed.points();
    let t_lin_start = Instant::now();
    let mut linear_hits = 0usize;
    let mut prefix_len = 1usize; // starts with seed
    for branch in [&fwd, &bwd] {
        let mut prev_x = 1000.0;
        let mut prev_y = 1000.0;
        let mut prev_arc = 0.0;
        for &(x, y, seq, arc) in branch {
            if lh.segment_collides_linear(
                prev_x,
                prev_y,
                prev_arc,
                x,
                y,
                arc,
                0,
                seq,
                self_excl_boxes,
                self_excl_arc,
                &linear_pts[..prefix_len],
                spacing_px,
                subsample_ratio,
            ) {
                linear_hits += 1;
            }
            prefix_len += 1;
            prev_x = x;
            prev_y = y;
            prev_arc = arc;
        }
    }
    let linear_elapsed = t_lin_start.elapsed();

    assert_eq!(
        indexed_hits, linear_hits,
        "indexed and linear self-collision hit counts must match exactly"
    );
    assert!(
        indexed_elapsed < linear_elapsed,
        "expected PendingSelfHash ({indexed_elapsed:?}) to beat linear scan ({linear_elapsed:?})"
    );
}
