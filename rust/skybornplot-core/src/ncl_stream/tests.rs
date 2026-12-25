use crate::ncl_curly::compute_display_cell_valid;

use super::grid::{sample_rectilinear_field_array, RectilinearDisplayGrid};
use super::interp::{fbesl, fquad, VectorField2D};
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
    let valid = vec![true; 4 * 5];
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
    let ((du, dv), (us, vs), raw_scale) = field_c
        .interp_norm_and_raw_cell(2, 3, sx, 2, sy, InterpolationMode::Bessel)
        .unwrap();
    assert!(raw_scale > 0.0 && raw_scale <= 1.0 + 1e-12);
    let max_mag = u_cubic
        .iter()
        .zip(v_cubic.iter())
        .map(|(&ux, &vy)| ux.hypot(vy))
        .fold(0.0_f64, f64::max);
    let mut row_un = [0.0_f64; 4];
    let mut row_vn = [0.0_f64; 4];
    let mut row_us = [0.0_f64; 4];
    let mut row_vs = [0.0_f64; 4];
    for ry in 0..4 {
        let iy = 1 + ry;
        let idx = |ix: usize| iy * nx + ix;
        let norm_at = |ix: usize| {
            let m = u_cubic[idx(ix)].hypot(v_cubic[idx(ix)]);
            (u_cubic[idx(ix)] / m, v_cubic[idx(ix)] / m)
        };
        let (un0, vn0) = norm_at(1);
        let (un1, vn1) = norm_at(2);
        let (un2, vn2) = norm_at(3);
        let (un3, vn3) = norm_at(4);
        row_un[ry] = fbesl(un0, un1, un2, un3, sx);
        row_vn[ry] = fbesl(vn0, vn1, vn2, vn3, sx);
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
    let exp_du = fbesl(row_un[0], row_un[1], row_un[2], row_un[3], sy);
    let exp_dv = fbesl(row_vn[0], row_vn[1], row_vn[2], row_vn[3], sy);
    let exp_us = fbesl(row_us[0], row_us[1], row_us[2], row_us[3], sy);
    let exp_vs = fbesl(row_vs[0], row_vs[1], row_vs[2], row_vs[3], sy);
    assert!((du - exp_du).abs() < 1e-14);
    assert!((dv - exp_dv).abs() < 1e-14);
    assert!((us - exp_us).abs() < 1e-14);
    assert!((vs - exp_vs).abs() < 1e-14);

    // Also verify quadratic boundary stencil parity at left (ix = 0) and right (ix = 4) boundaries.
    let ((du_l, _), (us_l, _), _) = field_c
        .interp_norm_and_raw_cell(0, 1, 0.3, 2, sy, InterpolationMode::Bessel)
        .unwrap();
    let ((du_r, _), (us_r, _), _) = field_c
        .interp_norm_and_raw_cell(4, 5, 0.4, 2, sy, InterpolationMode::Bessel)
        .unwrap();
    let mut row_ql_n = [0.0_f64; 4];
    let mut row_ql_s = [0.0_f64; 4];
    let mut row_qr_n = [0.0_f64; 4];
    let mut row_qr_s = [0.0_f64; 4];
    for ry in 0..4 {
        let iy = 1 + ry;
        let norm_u = |ix: usize| {
            let k = iy * nx + ix;
            u_cubic[k] / u_cubic[k].hypot(v_cubic[k])
        };
        let scal_u = |ix: usize| u_cubic[iy * nx + ix] / max_mag;
        row_ql_n[ry] = fquad(norm_u(0), norm_u(1), norm_u(2), 0.3 - 1.0);
        row_ql_s[ry] = fquad(scal_u(0), scal_u(1), scal_u(2), 0.3 - 1.0);
        row_qr_n[ry] = fquad(norm_u(3), norm_u(4), norm_u(5), 0.4);
        row_qr_s[ry] = fquad(scal_u(3), scal_u(4), scal_u(5), 0.4);
    }
    assert!((du_l - fbesl(row_ql_n[0], row_ql_n[1], row_ql_n[2], row_ql_n[3], sy)).abs() < 1e-14);
    assert!((us_l - fbesl(row_ql_s[0], row_ql_s[1], row_ql_s[2], row_ql_s[3], sy)).abs() < 1e-14);
    assert!((du_r - fbesl(row_qr_n[0], row_qr_n[1], row_qr_n[2], row_qr_n[3], sy)).abs() < 1e-14);
    assert!((us_r - fbesl(row_qr_s[0], row_qr_s[1], row_qr_s[2], row_qr_s[3], sy)).abs() < 1e-14);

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
    let ((du2, dv2), (us2, _), _) = f2
        .interp_norm_and_raw_cell(0, 1, 0.25, 0, 0.5, InterpolationMode::Bessel)
        .unwrap();
    assert!((du2 - 1.0).abs() < 1e-14 && dv2.abs() < 1e-14);
    assert!((us2 - 1.5 / 3.0).abs() < 1e-14);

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
