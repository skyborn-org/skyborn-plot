use super::trace::{reverse_xy_in_place, trace_step_budget};
use super::*;

fn make_uniform_flow_fixture(
    ny: usize,
    nx: usize,
    u_fn: impl Fn(f64, f64) -> (f64, f64),
    map_fn: impl Fn(f64, f64) -> (f64, f64),
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>) {
    let mut u = Vec::with_capacity(ny * nx);
    let mut v = Vec::with_capacity(ny * nx);
    let mut display_grid = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            let x = ix as f64;
            let y = iy as f64;
            let (ux, vy) = u_fn(x, y);
            let (dx, dy) = map_fn(x, y);
            u.push(ux);
            v.push(vy);
            display_grid.push(dx);
            display_grid.push(dy);
        }
    }
    let cell_valid = compute_display_cell_valid(&display_grid, ny, nx, false).unwrap();
    (u, v, display_grid, cell_valid)
}

#[test]
fn test_sample_grid_field_and_array_parity() {
    let ny = 4;
    let nx = 5;
    let mut field = vec![0.0; ny * nx];
    for iy in 0..ny {
        for ix in 0..nx {
            field[iy * nx + ix] = (ix as f64) * 2.0 + (iy as f64) * 10.0;
        }
    }
    field[2 * nx + 3] = f64::NAN;

    // Interior point: (1.5, 0.5) => x=1.5*2 + y=0.5*10 = 8.0
    let s = sample_grid_field(&field, ny, nx, 0.0, 0.0, 1.0, 1.0, 1.5, 0.5, false).unwrap();
    assert!((s.unwrap() - 8.0).abs() < 1e-12);

    // Right-top boundary point: (4.0, 3.0) => 4*2 + 3*10 = 38.0
    let edge = sample_grid_field(&field, ny, nx, 0.0, 0.0, 1.0, 1.0, 4.0, 3.0, false).unwrap();
    assert!((edge.unwrap() - 38.0).abs() < 1e-12);

    // Out of bounds and NaN-touching cell
    assert!(
        sample_grid_field(&field, ny, nx, 0.0, 0.0, 1.0, 1.0, -0.1, 0.5, false)
            .unwrap()
            .is_none()
    );
    assert!(
        sample_grid_field(&field, ny, nx, 0.0, 0.0, 1.0, 1.0, 2.5, 1.5, false)
            .unwrap()
            .is_none()
    );

    // Large batch exercises Rayon parallel path and matches scalar calls
    let mut pts = Vec::with_capacity(2500 * 2);
    for i in 0..2500 {
        let t = i as f64 / 2499.0;
        pts.push(-0.2 + t * 4.4);
        pts.push(-0.2 + t * 3.4);
    }
    let arr = sample_grid_field_array(&field, ny, nx, 0.0, 0.0, 1.0, 1.0, &pts, false).unwrap();
    assert_eq!(arr.len(), 2500);
    for i in 0..2500 {
        let expected = sample_grid_field(
            &field,
            ny,
            nx,
            0.0,
            0.0,
            1.0,
            1.0,
            pts[i * 2],
            pts[i * 2 + 1],
            false,
        )
        .unwrap();
        match expected {
            Some(val) => assert!((arr[i] - val).abs() < 1e-14),
            None => assert!(arr[i].is_nan()),
        }
    }
}

#[test]
fn test_compute_display_cell_valid_seam_and_nan() {
    let ny = 4;
    let nx = 5;
    let mut display_grid = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            // Inject a huge antimeridian seam jump at ix >= 3
            let px = if ix >= 3 {
                (ix as f64) * 10.0 + 500.0
            } else {
                (ix as f64) * 10.0
            };
            let py = (iy as f64) * 10.0;
            display_grid.push(px);
            display_grid.push(py);
        }
    }
    // Inject a NaN at (iy=0, ix=0)
    display_grid[0] = f64::NAN;

    let valid = compute_display_cell_valid(&display_grid, ny, nx, false).unwrap();
    assert_eq!(valid.len(), (ny - 1) * (nx - 1));
    // (0, 0) touches NaN
    assert!(!valid[0]);
    // (1, 0) is clean
    assert!(valid[1 * (nx - 1)]);
    // (iy, 2) spans ix=2 -> ix=3 seam jump
    for iy in 0..(ny - 1) {
        assert!(!valid[iy * (nx - 1) + 2]);
        assert!(valid[iy * (nx - 1) + 3]);
    }
}

#[test]
fn test_sample_display_grid_jacobian_and_parallel() {
    let ny = 4;
    let nx = 4;
    let mut display_grid = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            // Linear affine map: dx = 100 + 20*x + 5*y, dy = 50 - 3*x + 15*y
            let x = ix as f64 * 2.0;
            let y = iy as f64 * 3.0;
            display_grid.push(100.0 + 20.0 * x + 5.0 * y);
            display_grid.push(50.0 - 3.0 * x + 15.0 * y);
        }
    }
    let cell_valid = compute_display_cell_valid(&display_grid, ny, nx, false).unwrap();

    let mut pts = Vec::with_capacity(2200 * 2);
    for i in 0..2200 {
        let f = i as f64 / 2199.0;
        pts.push(0.5 + f * 5.0);
        pts.push(0.5 + f * 8.0);
    }
    pts[0] = -1.0; // out of bounds

    let res = sample_display_grid(
        &display_grid,
        ny,
        nx,
        &cell_valid,
        0.0,
        0.0,
        2.0,
        3.0,
        &pts,
        true,
        false,
    )
    .unwrap();
    assert!(!res.valid[0]);
    assert!(res.display_points[0].is_nan());
    let jacs = res.jacobians.as_ref().unwrap();
    assert!(jacs[0].is_nan());

    for i in 1..2200 {
        assert!(res.valid[i]);
        let x = pts[i * 2];
        let y = pts[i * 2 + 1];
        assert!((res.display_points[i * 2] - (100.0 + 20.0 * x + 5.0 * y)).abs() < 1e-11);
        assert!((res.display_points[i * 2 + 1] - (50.0 - 3.0 * x + 15.0 * y)).abs() < 1e-11);
        assert!((jacs[i * 4] - 20.0).abs() < 1e-11);
        assert!((jacs[i * 4 + 1] - 5.0).abs() < 1e-11);
        assert!((jacs[i * 4 + 2] - (-3.0)).abs() < 1e-11);
        assert!((jacs[i * 4 + 3] - 15.0).abs() < 1e-11);
    }
}

#[test]
fn test_thin_candidates_exact_scan_order_parity() {
    // Deterministic pseudo-random cloud plus NaNs and exact duplicates
    let mut pts = Vec::new();
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    for i in 0..500 {
        if i == 7 || i == 111 {
            pts.push(f64::NAN);
            pts.push(0.5);
            continue;
        }
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = ((seed >> 33) as f64) / ((1u64 << 31) as f64);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let y = ((seed >> 33) as f64) / ((1u64 << 31) as f64);
        pts.push(x);
        pts.push(y);
    }

    let spacing = 0.08;
    let selected = thin_mapped_candidates(&pts, spacing).unwrap();

    // Brute-force O(N^2) reference oracle in exact scan order
    let n = pts.len() / 2;
    let mut culled = vec![false; n];
    let mut oracle = Vec::new();
    let spacing_sq = spacing * spacing;
    for i in 0..n {
        if culled[i] || !pts[i * 2].is_finite() || !pts[i * 2 + 1].is_finite() {
            continue;
        }
        oracle.push(i);
        for j in (i + 1)..n {
            if culled[j] || !pts[j * 2].is_finite() || !pts[j * 2 + 1].is_finite() {
                continue;
            }
            let dx = pts[i * 2] - pts[j * 2];
            let dy = pts[i * 2 + 1] - pts[j * 2 + 1];
            if dx * dx + dy * dy < spacing_sq {
                culled[j] = true;
            }
        }
    }
    assert_eq!(selected, oracle);

    // Verify thin_display_candidates viewport normalization matches thin_mapped_candidates
    let disp: Vec<f64> = pts
        .chunks_exact(2)
        .flat_map(|p| [10.0 + p[0] * 200.0, 20.0 + p[1] * 100.0])
        .collect();
    let selected_disp =
        thin_display_candidates(&disp, 10.0, 20.0, 200.0, 100.0, spacing).unwrap();
    assert_eq!(selected_disp, oracle);
}

#[test]
fn test_generate_cell_candidates_parity() {
    let corners = vec![
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, // cell 0
        2.0, 0.0, 3.0, 0.0, 3.0, 1.0, 2.0, 1.0, // cell 1 (invalid mapped)
    ];
    let mapped_corners = vec![
        0.0, 0.0, 0.05, 0.0, 0.05, 0.02, 0.0, 0.02, // ceil(0.05/0.03)=2, ceil(0.02/0.03)=1
        0.1, 0.0, f64::NAN, 0.0, 0.2, 0.1, 0.1, 0.1, // invalid corner
    ];
    let source_points = vec![0.5, 0.5, 2.5, 0.5];
    let res = generate_cell_candidates(&corners, &mapped_corners, &source_points, 0.03).unwrap();
    assert_eq!(res.source_positions, vec![0, 0, 1]);
    assert!((res.candidate_points[0] - 0.25).abs() < 1e-12);
    assert!((res.candidate_points[1] - 0.5).abs() < 1e-12);
    assert!((res.candidate_points[2] - 0.75).abs() < 1e-12);
    assert!((res.candidate_points[3] - 0.5).abs() < 1e-12);
    assert!((res.candidate_points[4] - 2.5).abs() < 1e-12);
    assert!((res.candidate_points[5] - 0.5).abs() < 1e-12);
}

#[test]
fn test_validate_display_curve_thresholds() {
    // Straight horizontal line
    let straight = vec![0.0, 0.0, 10.0, 0.0, 20.0, 0.0];
    assert!(validate_display_curve(&straight, 100.0, 100.0).unwrap());

    // Jump exceeding 0.35 * viewport_diag
    let jumped = vec![0.0, 0.0, 60.0, 0.0];
    assert!(!validate_display_curve(&jumped, 100.0, 100.0).unwrap());

    // Sharp turn > 52 degrees
    let sharp = vec![0.0, 0.0, 10.0, 0.0, 10.0, 10.0];
    assert!(!validate_display_curve(&sharp, 500.0, 500.0).unwrap());

    // S-curve with sign change and total_turn > 70 deg
    let s_curve = vec![
        0.0, 0.0, 10.0, 0.0, 17.0, 7.0, 27.0, 7.0,
    ];
    assert!(!validate_display_curve(&s_curve, 500.0, 500.0).unwrap());
}

#[test]
fn test_arrow_geometry_builders() {
    let display_points = vec![
        0.0, 0.0, 10.0, 0.0, 20.0, 0.0, // curve 0: horizontal right
        0.0, 0.0, // curve 1: too short (1 point)
        5.0, 5.0, 5.0, 15.0, // curve 2: vertical up
    ];
    let curve_offsets = vec![0, 3, 4, 6];
    let head_lengths = vec![4.0, 4.0, 6.0];
    let head_widths = vec![2.0, 2.0, 4.0];

    let open = build_open_arrow_segments(
        &display_points,
        &curve_offsets,
        &head_lengths,
        &head_widths,
    )
    .unwrap();
    assert_eq!(open.source_positions, vec![0, 2]);
    // Curve 0 open head: base at (16, 0), normal=(0, 1) -> left=(16, 1), tip=(20, 0), right=(16, -1)
    assert!((open.vertices[0] - 16.0).abs() < 1e-12);
    assert!((open.vertices[1] - 1.0).abs() < 1e-12);
    assert!((open.vertices[2] - 20.0).abs() < 1e-12);
    assert!((open.vertices[3] - 0.0).abs() < 1e-12);
    assert!((open.vertices[4] - 16.0).abs() < 1e-12);
    assert!((open.vertices[5] - (-1.0)).abs() < 1e-12);

    let filled = build_filled_arrow_polygons(
        &display_points,
        &curve_offsets,
        &head_lengths,
        &head_widths,
    )
    .unwrap();
    assert_eq!(filled.source_positions, vec![0, 2]);
    // Curve 0 filled head: tip=(20, 0), left=(16, 1), right=(16, -1)
    assert!((filled.vertices[0] - 20.0).abs() < 1e-12);
    assert!((filled.vertices[1] - 0.0).abs() < 1e-12);
    assert!((filled.vertices[2] - 16.0).abs() < 1e-12);
    assert!((filled.vertices[3] - 1.0).abs() < 1e-12);
    assert!((filled.vertices[4] - 16.0).abs() < 1e-12);
    assert!((filled.vertices[5] - (-1.0)).abs() < 1e-12);
}

#[test]
fn test_trace_ncl_direction_and_batch_parity() {
    let ny = 15;
    let nx = 15;
    // Rotational vortex around (7, 7) mapped to display [0..1400, 0..1400]
    let (u, v, display_grid, cell_valid) = make_uniform_flow_fixture(
        ny,
        nx,
        |x, y| (-(y - 7.0), x - 7.0),
        |x, y| (x * 100.0, y * 100.0),
    );

    let single = trace_ncl_direction(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        1.0,
        1.0,
        7.0,
        3.0,
        30.0,
        1.0,
        3.0,
        10.0,
        0.0,
        0.0,
        1400.0,
        1400.0,
        512,
        true,
        false,
    )
    .unwrap()
    .unwrap();
    let n_pts = single.curve.len() / 2;
    assert!(n_pts >= 4);
    assert_eq!(single.display_curve.as_ref().unwrap().len(), single.curve.len());

    // Batch trace 16 centers across all three anchor modes and verify exact match with sequential single-branch calls
    let mut centers = Vec::new();
    let mut lengths = Vec::new();
    for iy in 2..6 {
        for ix in 2..6 {
            centers.push(ix as f64 * 2.0);
            centers.push(iy as f64 * 2.0);
            lengths.push(28.0);
        }
    }
    // Add one out-of-bounds center to verify valid_indices preserves alignment
    centers.push(99.0);
    centers.push(99.0);
    lengths.push(28.0);

    for anchor in [TraceAnchor::Center, TraceAnchor::Tail, TraceAnchor::Head] {
        let batch = trace_ncl_glyphs_batch(
            &u,
            &v,
            &display_grid,
            &cell_valid,
            ny,
            nx,
            0.0,
            0.0,
            1.0,
            1.0,
            &centers,
            &lengths,
            anchor,
            3.0,
            10.0,
            0.0,
            0.0,
            1400.0,
            1400.0,
            false,
        )
        .unwrap();

        assert!(!batch.valid_indices.is_empty());
        assert!(!batch.valid_indices.contains(&16));
        assert_eq!(batch.curve_offsets.len(), batch.valid_indices.len() + 1);
        assert_eq!(
            *batch.curve_offsets.last().unwrap() * 2,
            batch.data_points.len()
        );
        assert_eq!(batch.display_points.len(), batch.data_points.len());

        // Check exact stitch parity against trace_ncl_direction for the first valid glyph
        let first_idx = batch.valid_indices[0];
        let sx = centers[first_idx * 2];
        let sy = centers[first_idx * 2 + 1];
        let start = batch.curve_offsets[0] * 2;
        let end = batch.curve_offsets[1] * 2;
        let got_curve = &batch.data_points[start..end];

        match anchor {
            TraceAnchor::Tail => {
                let fwd = trace_ncl_direction(
                    &u,
                    &v,
                    &display_grid,
                    &cell_valid,
                    ny,
                    nx,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    sx,
                    sy,
                    lengths[first_idx],
                    1.0,
                    3.0,
                    10.0,
                    0.0,
                    0.0,
                    1400.0,
                    1400.0,
                    trace_step_budget(lengths[first_idx]),
                    true,
                    false,
                )
                .unwrap()
                .unwrap();
                assert_eq!(got_curve, fwd.curve.as_slice());
            }
            TraceAnchor::Head => {
                let mut bwd = trace_ncl_direction(
                    &u,
                    &v,
                    &display_grid,
                    &cell_valid,
                    ny,
                    nx,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    sx,
                    sy,
                    lengths[first_idx],
                    -1.0,
                    3.0,
                    10.0,
                    0.0,
                    0.0,
                    1400.0,
                    1400.0,
                    trace_step_budget(lengths[first_idx]),
                    true,
                    false,
                )
                .unwrap()
                .unwrap();
                reverse_xy_in_place(&mut bwd.curve);
                assert_eq!(got_curve, bwd.curve.as_slice());
            }
            TraceAnchor::Center => {
                // Seed center point must appear along the stitched curve
                let has_seed = got_curve
                    .chunks_exact(2)
                    .any(|p| (p[0] - sx).abs() < 1e-12 && (p[1] - sy).abs() < 1e-12);
                assert!(has_seed);
            }
        }
    }
}

#[test]
fn test_trace_ncl_glyphs_batch_truncation_count() {
    let ny = 10;
    let nx = 10;
    let (u, v, display_grid, cell_valid) = make_uniform_flow_fixture(
        ny,
        nx,
        |_x, _y| (1.0, 0.0),
        |x, y| (x * 1000.0, y * 1000.0),
    );
    // With 1/3 backward correction, steady-state net step is ~(2/3)*step_px.
    // Using step_px=0.36 gives net step ~0.24 > 0.2, so 4096 steps reach ~983 px < 2000.0.
    let batch = trace_ncl_glyphs_batch(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        1.0,
        1.0,
        &[0.5, 4.5],
        &[2000.0],
        TraceAnchor::Tail,
        0.36,
        1.0,
        0.0,
        0.0,
        9000.0,
        9000.0,
        false,
    )
    .unwrap();
    assert!(batch.truncated_count >= 1);
    assert_eq!(batch.valid_indices, vec![0]);
    assert_eq!(batch.curve_offsets[1], 4097);
}

#[test]
fn test_trace_viewport_clipping_and_edge_cases() {
    let ny = 6;
    let nx = 6;
    let (u, v, display_grid, cell_valid) = make_uniform_flow_fixture(
        ny,
        nx,
        |_x, _y| (1.0, 0.0),
        |x, y| (x * 100.0, y * 100.0),
    );
    // Viewport right boundary at x=250.0, starting at x=2.0 (display 200.0)
    let clipped = trace_ncl_direction(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        1.0,
        1.0,
        2.0,
        2.0,
        200.0,
        1.0,
        20.0,
        1.0,
        0.0,
        0.0,
        250.0,
        500.0,
        512,
        true,
        false,
    )
    .unwrap()
    .unwrap();
    let disp = clipped.display_curve.unwrap();
    let last_x = disp[disp.len() - 2];
    assert!((last_x - 250.0).abs() < 1e-11);

    // 1xN grid returns None gracefully
    let tiny = trace_ncl_direction(
        &[1.0, 1.0],
        &[0.0, 0.0],
        &[0.0, 0.0, 1.0, 0.0],
        &[],
        1,
        2,
        0.0,
        0.0,
        1.0,
        1.0,
        0.5,
        0.0,
        10.0,
        1.0,
        2.0,
        1.0,
        0.0,
        0.0,
        10.0,
        10.0,
        64,
        false,
        false,
    )
    .unwrap();
    assert!(tiny.is_none());
}

#[test]
fn test_parallel_thresholds_thin_cells_valid_and_arrows() {
    // 1) compute_display_cell_valid above PARALLEL_CELL_VALID_THRESHOLD (70x70 = 4761 cells)
    let ny = 70;
    let nx = 70;
    let mut display_grid = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            display_grid.push(ix as f64 * 5.0);
            display_grid.push(iy as f64 * 5.0);
        }
    }
    let valid = compute_display_cell_valid(&display_grid, ny, nx, false).unwrap();
    assert_eq!(valid.len(), (ny - 1) * (nx - 1));
    assert!(valid.iter().all(|&v| v));

    // 2) thin_mapped_candidates above PARALLEL_THIN_THRESHOLD (17000 points)
    let n_thin = 17_000usize;
    let mut pts = Vec::with_capacity(n_thin * 2);
    let mut seed: u64 = 0xCAFE_BABE_1234_5678;
    for _ in 0..n_thin {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = ((seed >> 33) as f64) / ((1u64 << 31) as f64);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let y = ((seed >> 33) as f64) / ((1u64 << 31) as f64);
        pts.push(x);
        pts.push(y);
    }
    let selected = thin_mapped_candidates(&pts, 0.04).unwrap();
    assert!(!selected.is_empty());
    // Verify all selected pairs respect spacing >= 0.04 and remain strictly increasing
    for w in selected.windows(2) {
        assert!(w[0] < w[1]);
    }
    for i in 0..selected.len().min(200) {
        for j in (i + 1)..selected.len().min(200) {
            let a = selected[i];
            let b = selected[j];
            let dx = pts[a * 2] - pts[b * 2];
            let dy = pts[a * 2 + 1] - pts[b * 2 + 1];
            assert!(dx * dx + dy * dy >= 0.04 * 0.04 - 1e-15);
        }
    }

    // 3) generate_cell_candidates above PARALLEL_CELL_CANDIDATE_THRESHOLD (4200 cells)
    let n_cells = 4200usize;
    let mut corners = Vec::with_capacity(n_cells * 8);
    let mut mapped_corners = Vec::with_capacity(n_cells * 8);
    let mut source_points = Vec::with_capacity(n_cells * 2);
    for c in 0..n_cells {
        let x0 = c as f64;
        corners.extend_from_slice(&[x0, 0.0, x0 + 1.0, 0.0, x0 + 1.0, 1.0, x0, 1.0]);
        mapped_corners.extend_from_slice(&[0.0, 0.0, 0.04, 0.0, 0.04, 0.02, 0.0, 0.02]);
        source_points.extend_from_slice(&[x0 + 0.5, 0.5]);
    }
    let cand = generate_cell_candidates(&corners, &mapped_corners, &source_points, 0.03).unwrap();
    assert_eq!(cand.source_positions.len(), n_cells * 2);
    assert_eq!(cand.candidate_points.len(), n_cells * 4);

    // 4) build_open_arrow_segments & build_filled_arrow_polygons above PARALLEL_ARROW_THRESHOLD (600 curves)
    let n_curves = 600usize;
    let mut curve_pts = Vec::with_capacity(n_curves * 4);
    let mut offsets = Vec::with_capacity(n_curves + 1);
    offsets.push(0);
    for c in 0..n_curves {
        curve_pts.extend_from_slice(&[0.0, c as f64, 10.0, c as f64]);
        offsets.push((c + 1) * 2);
    }
    let hl = vec![4.0; n_curves];
    let hw = vec![2.0; n_curves];
    let open = build_open_arrow_segments(&curve_pts, &offsets, &hl, &hw).unwrap();
    let filled = build_filled_arrow_polygons(&curve_pts, &offsets, &hl, &hw).unwrap();
    assert_eq!(open.source_positions.len(), n_curves);
    assert_eq!(filled.source_positions.len(), n_curves);
}

#[test]
fn test_bug3_compute_display_cell_valid_anisotropic_and_log_pressure() {
    // 1) Anisotropic grid: aspect ratio > 12 (360 lon x 17 pressure levels, dx=2 px, dy=30 px)
    let ny = 17;
    let nx = 360;
    let mut disp_aniso = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            disp_aniso.push(ix as f64 * 2.0);
            disp_aniso.push(iy as f64 * 30.0);
        }
    }
    let valid_aniso = compute_display_cell_valid(&disp_aniso, ny, nx, false).unwrap();
    assert_eq!(valid_aniso.len(), (ny - 1) * (nx - 1));
    assert!(
        valid_aniso.iter().all(|&v| v),
        "anisotropic 360x17 grid must keep all cells valid"
    );

    // 2) Log-pressure profile: uniform pressure [10..1000] mapped through log10 y-axis (1000->10 hPa)
    let ny_p = 17;
    let nx_lat = 37;
    let mut disp_log = Vec::with_capacity(ny_p * nx_lat * 2);
    for iy in 0..ny_p {
        let p = 10.0 + (990.0 * iy as f64) / ((ny_p - 1) as f64);
        // Inverted log axis: 1000 hPa at y=0 px, 10 hPa at y=400 px
        let py = 400.0 * (3.0 - p.log10()) / 2.0;
        for ix in 0..nx_lat {
            let px = 600.0 * (ix as f64) / ((nx_lat - 1) as f64);
            disp_log.push(px);
            disp_log.push(py);
        }
    }
    let valid_log = compute_display_cell_valid(&disp_log, ny_p, nx_lat, false).unwrap();
    assert!(
        valid_log.iter().all(|&v| v),
        "log-pressure profile must keep upper levels down to 10 hPa valid"
    );

    // 3) Extreme 3-decade log-pressure profile [1..1000] hPa with 37 uniform levels
    let ny_37 = 37;
    let nx_37 = 37;
    let mut disp_log3 = Vec::with_capacity(ny_37 * nx_37 * 2);
    for iy in 0..ny_37 {
        let p = 1.0 + (999.0 * iy as f64) / ((ny_37 - 1) as f64);
        let py = 450.0 * (3.0 - p.log10()) / 3.0;
        for ix in 0..nx_37 {
            disp_log3.push(ix as f64 * 15.0);
            disp_log3.push(py);
        }
    }
    let valid_log3 = compute_display_cell_valid(&disp_log3, ny_37, nx_37, false).unwrap();
    assert!(
        valid_log3.iter().all(|&v| v),
        "3-decade log-pressure profile must keep all cells valid"
    );

    // 4) 3x3 antimeridian wrap (50% of horizontal edges wrap backwards across projection)
    let mut disp_wrap = Vec::with_capacity(3 * 3 * 2);
    for iy in 0..3 {
        let py = iy as f64 * 2.0;
        for px in [498.0, 500.0, 2.0] {
            disp_wrap.push(px);
            disp_wrap.push(py);
        }
    }
    let valid_wrap = compute_display_cell_valid(&disp_wrap, 3, 3, false).unwrap();
    assert_eq!(valid_wrap, vec![true, false, true, false]);
}

#[test]
fn test_bug10_out_of_viewport_starts_rejected_without_stubs() {
    let ny = 10;
    let nx = 10;
    let (u, v, display_grid, cell_valid) = make_uniform_flow_fixture(
        ny,
        nx,
        |_x, _y| (1.0, 0.0),
        |x, y| (x * 100.0, y * 100.0),
    );

    // Viewport covers x in [300, 600], y in [300, 600].
    // Seed at (1.0, 4.5) -> display (100, 450) is outside viewport stepping RIGHT toward it.
    let stub = trace_ncl_direction(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        4.5,
        40.0,
        1.0,
        5.0,
        1.0,
        300.0,
        300.0,
        600.0,
        600.0,
        64,
        true,
        false,
    )
    .unwrap();
    assert!(stub.is_none(), "out-of-viewport start must not emit 1-step stub");

    // Seed just outside left boundary (2.98 -> display 298) stepping INTO viewport must also be rejected.
    let crossing_in = trace_ncl_direction(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        1.0,
        1.0,
        2.98,
        4.5,
        40.0,
        1.0,
        5.0,
        1.0,
        300.0,
        300.0,
        600.0,
        600.0,
        64,
        true,
        false,
    )
    .unwrap();
    assert!(crossing_in.is_none());

    // Batch with mixed out-of-viewport and in-viewport centers keeps only in-viewport centers.
    let centers = vec![
        1.0, 4.5, // outside left
        8.0, 4.5, // outside right
        4.5, 1.0, // outside bottom
        4.5, 4.5, // inside
    ];
    let lengths = vec![40.0; 4];
    let batch = trace_ncl_glyphs_batch(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        1.0,
        1.0,
        &centers,
        &lengths,
        TraceAnchor::Center,
        5.0,
        1.0,
        300.0,
        300.0,
        600.0,
        600.0,
        false,
    )
    .unwrap();
    assert_eq!(batch.valid_indices, vec![3]);
}

#[test]
fn test_bug16_grid_and_arrow_parameter_guards() {
    let field = vec![10.0, 20.0, 30.0, 40.0];
    // dx/dy = inf, NaN, 0.0, negative must return None / NaN instead of field[0, 0]
    for (dx, dy) in [
        (f64::INFINITY, 1.0),
        (1.0, f64::INFINITY),
        (f64::NAN, 1.0),
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, -2.0),
    ] {
        assert!(
            sample_grid_field(&field, 2, 2, 0.0, 0.0, dx, dy, 0.5, 0.5, false)
                .unwrap()
                .is_none()
        );
        let arr =
            sample_grid_field_array(&field, 2, 2, 0.0, 0.0, dx, dy, &[0.5, 0.5], false).unwrap();
        assert!(arr[0].is_nan());
    }

    // Arrows with head_width_px <= 0 / NaN or head_length_px <= 0 / NaN must be skipped
    let pts = vec![0.0, 0.0, 10.0, 0.0, 20.0, 0.0];
    let offsets = vec![0, 3];
    for (hl, hw) in [
        (4.0, 0.0),
        (4.0, -2.0),
        (4.0, f64::NAN),
        (4.0, f64::INFINITY),
        (0.0, 2.0),
        (-4.0, 2.0),
        (f64::NAN, 2.0),
    ] {
        let open = build_open_arrow_segments(&pts, &offsets, &[hl], &[hw]).unwrap();
        assert!(open.source_positions.is_empty());
        assert!(open.vertices.is_empty());
        let filled = build_filled_arrow_polygons(&pts, &offsets, &[hl], &[hw]).unwrap();
        assert!(filled.source_positions.is_empty());
        assert!(filled.vertices.is_empty());
    }
}

#[test]
fn test_p1_6_thinning_online_spatial_hash_overflow_and_tiny_spacing_parity() {
    // Cloud with out-of-[0,1] negative and large coordinates to exercise flat-grid + overflow boundary
    let mut pts = Vec::new();
    let mut seed: u64 = 0xDEAD_BEEF_1357_2468;
    for _ in 0..400 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = -0.5 + 2.0 * (((seed >> 33) as f64) / ((1u64 << 31) as f64));
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let y = -0.5 + 2.0 * (((seed >> 33) as f64) / ((1u64 << 31) as f64));
        pts.push(x);
        pts.push(y);
    }

    for spacing in [0.12, 0.002] {
        let selected = thin_mapped_candidates(&pts, spacing).unwrap();
        let n = pts.len() / 2;
        let mut culled = vec![false; n];
        let mut oracle = Vec::new();
        let spacing_sq = spacing * spacing;
        for i in 0..n {
            if culled[i] {
                continue;
            }
            oracle.push(i);
            for j in (i + 1)..n {
                if culled[j] {
                    continue;
                }
                let dx = pts[i * 2] - pts[j * 2];
                let dy = pts[i * 2 + 1] - pts[j * 2 + 1];
                if dx * dx + dy * dy < spacing_sq {
                    culled[j] = true;
                }
            }
        }
        assert_eq!(selected, oracle, "mismatch for spacing={spacing}");
    }
}

#[test]
fn test_p0_4_stipple_linear_row_interp_matches_bilinear_reference() {
    // Non-rectangular twisted quad with varied subdivisions (1x1, 3x5, 12x12, invalid)
    let corners = vec![
        0.0, 0.0, 2.0, 0.5, 2.5, 3.0, -0.5, 2.0, // cell 0: 3x5
        10.0, 10.0, 11.0, 10.2, 11.3, 11.1, 10.1, 11.0, // cell 1: 1x1
    ];
    let mapped_corners = vec![
        0.0, 0.0, 0.08, 0.0, 0.08, 0.14, 0.0, 0.14, // ceil(0.08/0.03)=3, ceil(0.14/0.03)=5
        0.0, 0.0, 0.01, 0.0, 0.01, 0.01, 0.0, 0.01, // 1x1
    ];
    let source_points = vec![1.0, 1.0, 10.5, 10.5];
    let res = generate_cell_candidates(&corners, &mapped_corners, &source_points, 0.03).unwrap();
    assert_eq!(res.source_positions.len(), 3 * 5 + 1);

    // Compare each point against exact bilinear weights
    let c0 = &corners[0..8];
    let mut k = 0usize;
    for row in 0..5 {
        let vv = (row as f64 + 0.5) / 5.0;
        for col in 0..3 {
            let uu = (col as f64 + 0.5) / 3.0;
            let ex = (1.0 - uu) * (1.0 - vv) * c0[0]
                + uu * (1.0 - vv) * c0[2]
                + uu * vv * c0[4]
                + (1.0 - uu) * vv * c0[6];
            let ey = (1.0 - uu) * (1.0 - vv) * c0[1]
                + uu * (1.0 - vv) * c0[3]
                + uu * vv * c0[5]
                + (1.0 - uu) * vv * c0[7];
            assert!((res.candidate_points[k * 2] - ex).abs() < 1e-14);
            assert!((res.candidate_points[k * 2 + 1] - ey).abs() < 1e-14);
            assert_eq!(res.source_positions[k], 0);
            k += 1;
        }
    }
    // Cell 1 (1x1) centroid
    assert!((res.candidate_points[k * 2] - 0.25 * (10.0 + 11.0 + 11.3 + 10.1)).abs() < 1e-14);
    assert!((res.candidate_points[k * 2 + 1] - 0.25 * (10.0 + 10.2 + 11.1 + 11.0)).abs() < 1e-14);
    assert_eq!(res.source_positions[k], 1);
}

#[test]
fn test_cyclic_x_sampling_cell_valid_and_polar_ring_trace() {
    // 1) Scalar field sampling wraps x periodically mod nx while keeping y bounded.
    let ny = 3;
    let nx = 4;
    // x = [0, 10, 20, 30], period = 40
    let field = vec![
        10.0, 20.0, 30.0, 40.0, // y=0
        110.0, 120.0, 130.0, 140.0, // y=1
        210.0, 220.0, 230.0, 240.0, // y=2
    ];
    // At x = 35.0 (halfway between col 3 = 40 and col 0 = 10), y = 0.0 -> 25.0
    let wrap_val =
        sample_grid_field(&field, ny, nx, 0.0, 0.0, 10.0, 1.0, 35.0, 0.0, true).unwrap();
    assert!((wrap_val.unwrap() - 25.0).abs() < 1e-12);
    // Negative and past-period coordinates wrap identically
    let neg_val =
        sample_grid_field(&field, ny, nx, 0.0, 0.0, 10.0, 1.0, -5.0, 0.0, true).unwrap();
    assert!((neg_val.unwrap() - 25.0).abs() < 1e-12);
    let arr = sample_grid_field_array(
        &field,
        ny,
        nx,
        0.0,
        0.0,
        10.0,
        1.0,
        &[35.0, 0.0, -5.0, 1.0, 45.0, 2.0, 5.0, 2.5],
        true,
    )
    .unwrap();
    assert!((arr[0] - 25.0).abs() < 1e-12);
    assert!((arr[1] - 125.0).abs() < 1e-12);
    assert!((arr[2] - 215.0).abs() < 1e-12);
    assert!(arr[3].is_nan());

    // 2) Continuous polar ring (36 longitudes x 5 latitudes, open-periodic 0..350):
    //    compute_display_cell_valid(..., true) keeps ALL (ny-1)*nx cells valid, including wrap col 35->0.
    let p_ny = 5;
    let p_nx = 36;
    let dx_deg = 10.0;
    let dy_deg = 5.0;
    let mut u = Vec::with_capacity(p_ny * p_nx);
    let mut v = Vec::with_capacity(p_ny * p_nx);
    let mut polar_disp = Vec::with_capacity(p_ny * p_nx * 2);
    for iy in 0..p_ny {
        let r = 200.0 - iy as f64 * 25.0; // concentric circles centered at (500, 500)
        for ix in 0..p_nx {
            let theta = (ix as f64 * dx_deg).to_radians();
            u.push(10.0);
            v.push(0.0);
            polar_disp.push(500.0 + r * theta.cos());
            polar_disp.push(500.0 + r * theta.sin());
        }
    }
    let polar_valid = compute_display_cell_valid(&polar_disp, p_ny, p_nx, true).unwrap();
    assert_eq!(polar_valid.len(), (p_ny - 1) * p_nx);
    assert!(
        polar_valid.iter().all(|&ok| ok),
        "continuous polar ring must mark all cells including wrap seam valid"
    );

    // Sample display grid inside wrap cell (x=355, y=10)
    let sampled = sample_display_grid(
        &polar_disp,
        p_ny,
        p_nx,
        &polar_valid,
        0.0,
        0.0,
        dx_deg,
        dy_deg,
        &[355.0, 10.0],
        true,
        true,
    )
    .unwrap();
    assert!(sampled.valid[0]);
    assert!(sampled.jacobians.is_some());

    // Trace a glyph centered right on the wrap boundary x=358 deg; it must cross 360 -> 0 cleanly.
    let traced = trace_ncl_glyphs_batch(
        &u,
        &v,
        &polar_disp,
        &polar_valid,
        p_ny,
        p_nx,
        0.0,
        0.0,
        dx_deg,
        dy_deg,
        &[358.0, 10.0],
        &[40.0],
        TraceAnchor::Center,
        3.0,
        10.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        true,
    )
    .unwrap();
    assert_eq!(traced.valid_indices, vec![0]);
    let n_pts = traced.curve_offsets[1];
    assert!(n_pts >= 4);
    let min_x = traced.data_points[..n_pts * 2]
        .iter()
        .step_by(2)
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_x = traced.data_points[..n_pts * 2]
        .iter()
        .step_by(2)
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(min_x < 360.0 && max_x > 360.0);

    // 3) Split-seam Cartesian display grid (0..350 mapped linearly to x=0..3500):
    //    wrap column nx-1 -> 0 must fail SEAM_RATIO_LIMIT with cell_valid == false.
    let mut split_disp = Vec::with_capacity(p_ny * p_nx * 2);
    for iy in 0..p_ny {
        for ix in 0..p_nx {
            split_disp.push(ix as f64 * 20.0);
            split_disp.push(iy as f64 * 20.0);
        }
    }
    let split_valid = compute_display_cell_valid(&split_disp, p_ny, p_nx, true).unwrap();
    for iy in 0..(p_ny - 1) {
        for ix in 0..(p_nx - 1) {
            assert!(split_valid[iy * p_nx + ix]);
        }
        assert!(
            !split_valid[iy * p_nx + (p_nx - 1)],
            "split-seam wrap cell must be invalid"
        );
    }

    // 4) Step display-distance jump guard across wrap even if cell_valid is forced true.
    let forced_valid = vec![true; (p_ny - 1) * p_nx];
    let guarded = trace_ncl_direction(
        &u,
        &v,
        &split_disp,
        &forced_valid,
        p_ny,
        p_nx,
        0.0,
        0.0,
        dx_deg,
        dy_deg,
        348.0,
        10.0,
        80.0,
        1.0,
        3.0,
        10.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        128,
        true,
        true,
    )
    .unwrap();
    if let Some(res) = guarded {
        let disp = res.display_curve.unwrap();
        for w in disp.chunks_exact(2).collect::<Vec<_>>().windows(2) {
            let jump = ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt();
            assert!(jump <= 12.0, "wrap jump guard failed: jump={jump}");
        }
    }
}
