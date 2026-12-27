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

    // Verify thin_display_candidates uses isotropic max(width, height) scaling by default
    let disp_iso: Vec<f64> = pts
        .chunks_exact(2)
        .flat_map(|p| [10.0 + p[0] * 200.0, 20.0 + p[1] * 200.0])
        .collect();
    let selected_iso =
        thin_display_candidates(&disp_iso, 10.0, 20.0, 200.0, 100.0, spacing).unwrap();
    assert_eq!(selected_iso, oracle);

    // Verify legacy anisotropic mode stays available via explicit isotropic=false
    let disp_legacy: Vec<f64> = pts
        .chunks_exact(2)
        .flat_map(|p| [10.0 + p[0] * 200.0, 20.0 + p[1] * 100.0])
        .collect();
    let selected_legacy =
        thin_display_candidates_with_aspect(&disp_legacy, 10.0, 20.0, 200.0, 100.0, spacing, false)
            .unwrap();
    assert_eq!(selected_legacy, oracle);
}

#[test]
fn test_generate_cell_candidates_parity() {
    let corners = vec![
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, // cell 0
        2.0, 0.0, 3.0, 0.0, 3.0, 1.0, 2.0, 1.0, // cell 1 (invalid mapped)
    ];
    let mapped_corners = vec![
        0.0,
        0.0,
        0.05,
        0.0,
        0.05,
        0.02,
        0.0,
        0.02, // ceil(0.05/0.03)=2, ceil(0.02/0.03)=1
        0.1,
        0.0,
        f64::NAN,
        0.0,
        0.2,
        0.1,
        0.1,
        0.1, // invalid corner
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
    let s_curve = vec![0.0, 0.0, 10.0, 0.0, 17.0, 7.0, 27.0, 7.0];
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

    let open =
        build_open_arrow_segments(&display_points, &curve_offsets, &head_lengths, &head_widths)
            .unwrap();
    assert_eq!(open.source_positions, vec![0, 2]);
    // Curve 0 open head: base at (16, 0), normal=(0, 1) -> left=(16, 1), tip=(20, 0), right=(16, -1)
    assert!((open.vertices[0] - 16.0).abs() < 1e-12);
    assert!((open.vertices[1] - 1.0).abs() < 1e-12);
    assert!((open.vertices[2] - 20.0).abs() < 1e-12);
    assert!((open.vertices[3] - 0.0).abs() < 1e-12);
    assert!((open.vertices[4] - 16.0).abs() < 1e-12);
    assert!((open.vertices[5] - (-1.0)).abs() < 1e-12);

    let filled =
        build_filled_arrow_polygons(&display_points, &curve_offsets, &head_lengths, &head_widths)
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
    )
    .unwrap()
    .unwrap();
    let n_pts = single.curve.len() / 2;
    assert!(n_pts >= 4);
    assert_eq!(
        single.display_curve.as_ref().unwrap().len(),
        single.curve.len()
    );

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
    let (u, v, display_grid, cell_valid) =
        make_uniform_flow_fixture(ny, nx, |_x, _y| (1.0, 0.0), |x, y| (x * 1000.0, y * 1000.0));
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
    let (u, v, display_grid, cell_valid) =
        make_uniform_flow_fixture(ny, nx, |_x, _y| (1.0, 0.0), |x, y| (x * 100.0, y * 100.0));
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
    let (u, v, display_grid, cell_valid) =
        make_uniform_flow_fixture(ny, nx, |_x, _y| (1.0, 0.0), |x, y| (x * 100.0, y * 100.0));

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
    )
    .unwrap();
    assert!(
        stub.is_none(),
        "out-of-viewport start must not emit 1-step stub"
    );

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
    let wrap_val = sample_grid_field(&field, ny, nx, 0.0, 0.0, 10.0, 1.0, 35.0, 0.0, true).unwrap();
    assert!((wrap_val.unwrap() - 25.0).abs() < 1e-12);
    // Negative and past-period coordinates wrap identically
    let neg_val = sample_grid_field(&field, ny, nx, 0.0, 0.0, 10.0, 1.0, -5.0, 0.0, true).unwrap();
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
    let traced = trace_ncl_glyphs_batch_with_config(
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
        super::TraceControlConfig {
            cyclic_x: true,
            ..super::TraceControlConfig::default()
        },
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
    let guarded = trace_ncl_direction_with_config(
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
        super::TraceControlConfig {
            cyclic_x: true,
            ..super::TraceControlConfig::default()
        },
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

#[test]
fn test_filter_non_overlapping_curves_crossing_parallel_and_shadowing() {
    // Viewport [0, 100] x [0, 100], min_clearance_frac = 0.05 (5 px)
    // Curve 0: (10, 50) -> (90, 50) [horizontal]
    // Curve 1: (50, 10) -> (50, 90) [crossing X-segment -> must be culled]
    // Curve 2: (10, 53) -> (90, 53) [3 px away < 5 px -> must be culled]
    // Curve 3: (10, 60) -> (90, 60) [10 px away > 5 px -> must be kept]
    // Curve 4: (50, 58) -> (50, 90) [crosses curve 3 -> must be culled]
    // Curve 5: (48, 10) -> (48, 40) [within 2 px of culled curve 1, >= 10 px from curve 0 & 3 -> must be kept]
    let display_points = vec![
        10.0, 50.0, 90.0, 50.0, // 0
        50.0, 10.0, 50.0, 90.0, // 1
        10.0, 53.0, 90.0, 53.0, // 2
        10.0, 60.0, 90.0, 60.0, // 3
        50.0, 58.0, 50.0, 90.0, // 4
        48.0, 10.0, 48.0, 40.0, // 5
    ];
    let offsets = vec![0, 2, 4, 6, 8, 10, 12];

    let kept =
        filter_non_overlapping_curves(&display_points, &offsets, 0.0, 0.0, 100.0, 100.0, 0.05)
            .unwrap();
    assert_eq!(kept, vec![0, 3, 5]);

    // Zero clearance disables culling and keeps all curves in scan order
    let kept_all =
        filter_non_overlapping_curves(&display_points, &offsets, 0.0, 0.0, 100.0, 100.0, 0.0)
            .unwrap();
    assert_eq!(kept_all, vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn test_filter_non_overlapping_curves_matches_bruteforce_oracle() {
    use super::collision::segment_segment_dist_sq;

    // Deterministic multi-segment curves including negative/outside coordinates and long diagonals
    let mut display_points = Vec::new();
    let mut offsets = vec![0usize];
    let mut seed: u64 = 0xCAFE_BABE_1029_3847;
    let mut next_unit = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f64) / ((1u64 << 31) as f64)
    };

    for idx in 0..180 {
        let n_pts = if idx % 15 == 0 { 2 } else { 4 };
        let mut x = -30.0 + 260.0 * next_unit();
        let mut y = -20.0 + 240.0 * next_unit();
        let span = if idx % 15 == 0 { 180.0 } else { 18.0 };
        let angle = next_unit() * std::f64::consts::TAU;
        let step_x = angle.cos() * span;
        let step_y = angle.sin() * span;
        for _ in 0..n_pts {
            display_points.push(x);
            display_points.push(y);
            x += step_x;
            y += step_y;
        }
        offsets.push(display_points.len() / 2);
    }

    let vx0 = 10.0;
    let vy0 = 20.0;
    let vw = 200.0;
    let vh = 180.0;

    for clearance in [0.06, 0.002] {
        let selected =
            filter_non_overlapping_curves(&display_points, &offsets, vx0, vy0, vw, vh, clearance)
                .unwrap();

        let clearance_sq = clearance * clearance;
        let n_curves = offsets.len() - 1;
        let mut oracle = Vec::new();
        for ci in 0..n_curves {
            let s_i = offsets[ci];
            let e_i = offsets[ci + 1];
            let mut collides = false;
            'outer: for &cj in &oracle {
                let s_j = offsets[cj];
                let e_j = offsets[cj + 1];
                for pi in s_i..(e_i - 1) {
                    let ax0 = (display_points[pi * 2] - vx0) / vw;
                    let ay0 = (display_points[pi * 2 + 1] - vy0) / vh;
                    let ax1 = (display_points[(pi + 1) * 2] - vx0) / vw;
                    let ay1 = (display_points[(pi + 1) * 2 + 1] - vy0) / vh;
                    for pj in s_j..(e_j - 1) {
                        let bx0 = (display_points[pj * 2] - vx0) / vw;
                        let by0 = (display_points[pj * 2 + 1] - vy0) / vh;
                        let bx1 = (display_points[(pj + 1) * 2] - vx0) / vw;
                        let by1 = (display_points[(pj + 1) * 2 + 1] - vy0) / vh;
                        if segment_segment_dist_sq(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1)
                            < clearance_sq
                        {
                            collides = true;
                            break 'outer;
                        }
                    }
                }
            }
            if !collides {
                oracle.push(ci);
            }
        }
        assert_eq!(selected, oracle, "mismatch for clearance={clearance}");
    }
}

#[test]
fn test_filter_non_overlapping_curves_validation_and_degenerate_inputs() {
    assert!(
        filter_non_overlapping_curves(&[0.0, 0.0, 1.0], &[0, 1], 0.0, 0.0, 10.0, 10.0, 0.02)
            .is_err()
    );
    assert!(filter_non_overlapping_curves(&[], &[0], 0.0, 0.0, 10.0, 10.0, -0.01).is_err());
    assert!(filter_non_overlapping_curves(&[], &[0], 0.0, 0.0, 10.0, 10.0, f64::NAN).is_err());
    assert!(filter_non_overlapping_curves(&[], &[0], 0.0, 0.0, 10.0, 10.0, f64::INFINITY).is_err());
    assert!(filter_non_overlapping_curves(&[], &[], 0.0, 0.0, 10.0, 10.0, 0.02).is_err());
    assert!(filter_non_overlapping_curves(
        &[0.0, 0.0, 1.0, 1.0],
        &[0, 3],
        0.0,
        0.0,
        10.0,
        10.0,
        0.02
    )
    .is_err());
    // Invalid / non-positive viewport bounds must return Err rather than coercing to 1.0.
    assert!(filter_non_overlapping_curves(
        &[0.0, 0.0, 1.0, 1.0],
        &[0, 2],
        0.0,
        0.0,
        f64::NAN,
        10.0,
        0.05
    )
    .is_err());
    assert!(filter_non_overlapping_curves(&[], &[0], 0.0, 0.0, 0.0, 10.0, 0.05).is_err());
    assert!(generate_pattern_candidates(
        &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        0.0,
        0.0,
        0.0,
        -5.0,
        0.05,
        PatternMode::Hex,
        PatternConfig::default()
    )
    .is_err());

    // Empty curves, single-point curve, and NaN curve are skipped safely
    let pts = vec![
        1.0,
        1.0, // curve 0: 1 point (skipped)
        2.0,
        2.0,
        f64::NAN,
        3.0, // curve 1: non-finite (skipped)
        4.0,
        4.0,
        8.0,
        4.0, // curve 2: valid
    ];
    let offsets = vec![0, 1, 3, 5];
    let kept = filter_non_overlapping_curves(&pts, &offsets, 0.0, 0.0, 10.0, 10.0, 0.05).unwrap();
    assert_eq!(kept, vec![2]);
}

fn curve_from_headings(headings_deg: &[f64], step_len: f64) -> Vec<f64> {
    let mut coords = Vec::with_capacity((headings_deg.len() + 1) * 2);
    let mut x = 0.0;
    let mut y = 0.0;
    coords.push(x);
    coords.push(y);
    for &deg in headings_deg {
        let rad = deg.to_radians();
        x += step_len * rad.cos();
        y += step_len * rad.sin();
        coords.push(x);
        coords.push(y);
    }
    coords
}

#[test]
fn test_validate_display_curve_tightened_thresholds() {
    // 1. Single-step turn > 36 deg rejected by default, accepted when relaxed to 45 deg
    let step_kink = curve_from_headings(&[0.0, 42.0], 10.0);
    assert!(!validate_display_curve(&step_kink, 500.0, 500.0).unwrap());
    let relaxed_step = CurveValidationConfig {
        max_step_turn_deg: 45.0,
        ..CurveValidationConfig::default()
    };
    assert!(validate_display_curve_with_config(&step_kink, 500.0, 500.0, relaxed_step).unwrap());

    // 2. Cumulative monotonic turn > 95 deg rejected by default, accepted at 110 deg
    let monotonic_hook = curve_from_headings(&[0.0, 35.0, 70.0, 105.0], 10.0);
    assert!(!validate_display_curve(&monotonic_hook, 500.0, 500.0).unwrap());
    let relaxed_total = CurveValidationConfig {
        max_total_turn_deg: 110.0,
        max_tortuosity: 1.30,
        ..CurveValidationConfig::default()
    };
    assert!(
        validate_display_curve_with_config(&monotonic_hook, 500.0, 500.0, relaxed_total).unwrap()
    );

    // 3. Minor-side inflection > 10 deg (S-bend [+12, -12, -12], total=36 <= 45) rejected
    let s_minor_over = curve_from_headings(&[0.0, 12.0, 0.0, -12.0], 10.0);
    assert!(!validate_display_curve(&s_minor_over, 500.0, 500.0).unwrap());

    // Mild S-bend within minor <= 10 deg and total <= 45 deg accepted
    let s_mild = curve_from_headings(&[0.0, 8.0, 0.0], 10.0);
    assert!(validate_display_curve(&s_mild, 500.0, 500.0).unwrap());

    // 4. Inflection with minor_turn=6 (> 2 deg) and total_turn=48 (> 45 deg) rejected
    let s_total_over = curve_from_headings(&[0.0, 21.0, 42.0, 36.0], 10.0);
    assert!(!validate_display_curve(&s_total_over, 500.0, 500.0).unwrap());

    // 5. Smooth C-curve with 0.5 deg wobble (minor <= 2 deg, total=54.5 <= 95) preserved
    let smooth_c = curve_from_headings(&[0.0, 18.0, 36.0, 54.0, 53.5], 10.0);
    assert!(validate_display_curve(&smooth_c, 500.0, 500.0).unwrap());

    // 6. Quarter-circle arc with total_turn=90 <= 95 but tortuosity ~1.195 > 1.18 rejected
    let tortuous_arc = curve_from_headings(&[0.0, 30.0, 60.0, 90.0], 10.0);
    assert!(!validate_display_curve(&tortuous_arc, 500.0, 500.0).unwrap());

    // 7. Invalid config thresholds return descriptive errors
    for bad in [
        CurveValidationConfig {
            max_step_turn_deg: 0.0,
            ..CurveValidationConfig::default()
        },
        CurveValidationConfig {
            max_tortuosity: 0.95,
            ..CurveValidationConfig::default()
        },
        CurveValidationConfig {
            max_inflection_minor_turn_deg: -1.0,
            ..CurveValidationConfig::default()
        },
        CurveValidationConfig {
            max_total_turn_deg: f64::NAN,
            ..CurveValidationConfig::default()
        },
    ] {
        assert!(validate_display_curve_with_config(&smooth_c, 500.0, 500.0, bad).is_err());
    }
    assert!(trace_ncl_direction_with_config(
        &[1.0; 4],
        &[0.0; 4],
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        &[true],
        2,
        2,
        0.0,
        0.0,
        1.0,
        1.0,
        0.5,
        0.5,
        10.0,
        1.0,
        2.0,
        1.0,
        0.0,
        0.0,
        1.0,
        1.0,
        16,
        false,
        TraceControlConfig {
            min_speed_ratio: 1.0,
            ..TraceControlConfig::default()
        },
    )
    .is_err());
}

#[test]
fn test_stagnation_cutoff_stops_cleanly_at_sink_and_source() {
    let ny = 41;
    let nx = 41;
    let x_origin = -10.0;
    let y_origin = -10.0;
    let dx = 0.5;
    let dy = 0.5;
    let sink_uv = |x: f64, y: f64| -> (f64, f64) {
        let e = (-(x * x + y * y) / 18.0).exp();
        (-x * e, -y * e)
    };
    let (u, v, display_grid, cell_valid) = make_uniform_flow_fixture(
        ny,
        nx,
        |ix, iy| sink_uv(x_origin + ix * dx, y_origin + iy * dy),
        |ix, iy| {
            (
                (x_origin + ix * dx + 10.0) * 50.0,
                (y_origin + iy * dy + 10.0) * 50.0,
            )
        },
    );

    // Forward trace into the convergence sink at (0, 0)
    let sx = -1.2;
    let sy = 0.2;
    let (u0, v0) = sink_uv(sx, sy);
    let seed_speed = fast_hypot(u0, v0);
    let traced = trace_ncl_direction(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        sx,
        sy,
        180.0,
        1.0,
        3.0,
        1.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        512,
        true,
    )
    .unwrap()
    .unwrap();
    let end_x = traced.curve[traced.curve.len() - 2];
    let end_y = traced.curve[traced.curve.len() - 1];
    assert!(
        end_x < 0.0,
        "trace must stop before crossing sink (end_x={end_x})"
    );
    let (ue, ve) = sink_uv(end_x, end_y);
    let end_speed = fast_hypot(ue, ve);
    assert!(end_speed / seed_speed >= DEFAULT_MIN_SPEED_RATIO - 1e-4);
    assert!(
        validate_display_curve(traced.display_curve.as_ref().unwrap(), 1000.0, 1000.0).unwrap()
    );

    // Disabling min_speed_ratio (0.0) lets the trace advance closer to the sink
    let no_ratio = TraceControlConfig {
        min_speed_ratio: 0.0,
        ..TraceControlConfig::default()
    };
    let closer = trace_ncl_direction_with_config(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        sx,
        sy,
        180.0,
        1.0,
        3.0,
        1.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        512,
        true,
        no_ratio,
    )
    .unwrap()
    .unwrap();
    let closer_end_x = closer.curve[closer.curve.len() - 2];
    assert!(
        closer_end_x > end_x,
        "min_speed_ratio=0 should step closer to (0,0)"
    );

    // Backward trace into a divergence source must likewise stop before crossing (0, 0)
    let src_u: Vec<f64> = u.iter().map(|val| -val).collect();
    let src_v: Vec<f64> = v.iter().map(|val| -val).collect();
    let src_traced = trace_ncl_direction(
        &src_u,
        &src_v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        1.2,
        -0.2,
        180.0,
        -1.0,
        3.0,
        1.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        512,
        true,
    )
    .unwrap()
    .unwrap();
    let src_end_x = src_traced.curve[src_traced.curve.len() - 2];
    assert!(
        src_end_x > 0.0,
        "backward trace into source must not cross (0, 0) (src_end_x={src_end_x})"
    );
}

#[test]
fn test_multipole_divergent_potential_flow_no_wormy_glyphs() {
    let ny = 41;
    let nx = 61;
    let interior_poles = [
        (18.0_f64, 22.0_f64, -1.0_f64, 6.0_f64),
        (30.0, 17.0, 0.95, 5.5),
        (42.0, 23.0, -0.85, 6.0),
        (12.0, 11.0, 0.75, 5.5),
        (48.0, 12.0, 0.8, 5.5),
    ];
    let (u, v, display_grid, cell_valid) = make_uniform_flow_fixture(
        ny,
        nx,
        |x, y| {
            let mut ux = 0.0;
            let mut vy = 0.0;
            for &(px, py, amp, sig) in &interior_poles {
                let ddx = x - px;
                let ddy = y - py;
                let g = amp * (-0.5 * (ddx * ddx + ddy * ddy) / (sig * sig)).exp();
                ux += -g * ddx / (sig * sig);
                vy += -g * ddy / (sig * sig);
            }
            (ux * 100.0, vy * 100.0)
        },
        |x, y| (x * 20.0, y * 20.0),
    );
    let mut centers = Vec::new();
    let mut lengths = Vec::new();
    for iy in 2..ny - 2 {
        for ix in 2..nx - 2 {
            if ix % 2 == 0 && iy % 2 == 0 {
                centers.push(ix as f64);
                centers.push(iy as f64);
                lengths.push(70.0);
            }
        }
    }
    // Explicit near-singularity seeds right next to source/sink centers
    for (sx, sy) in [(18.35, 22.15), (29.65, 17.2), (30.25, 16.75), (41.7, 23.2)] {
        centers.push(sx);
        centers.push(sy);
        lengths.push(75.0);
    }

    let vw = (nx - 1) as f64 * 20.0;
    let vh = (ny - 1) as f64 * 20.0;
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
            1.0,
            0.0,
            0.0,
            vw,
            vh,
        )
        .unwrap();
        assert!(!batch.valid_indices.is_empty());
        // Near-singularity seeds at the end must still produce clean glyphs via fallback/truncation
        let total_centers = centers.len() / 2;
        for near_idx in (total_centers - 4)..total_centers {
            assert!(
                batch.valid_indices.contains(&near_idx),
                "near-singularity seed {near_idx} dropped for anchor={anchor:?}"
            );
        }
        for w in batch.curve_offsets.windows(2) {
            let seg = &batch.display_points[w[0] * 2..w[1] * 2];
            assert!(
                validate_display_curve(seg, vw, vh).unwrap(),
                "rendered glyph violated tightened curve bounds"
            );
        }
    }
}

#[test]
fn test_rotational_cyclone_smooth_curvature_preserved() {
    let ny = 41;
    let nx = 41;
    let (u, v, display_grid, cell_valid) = make_uniform_flow_fixture(
        ny,
        nx,
        |x, y| {
            let dx = x - 20.0;
            let dy = y - 20.0;
            let e = (-(dx * dx + dy * dy) / 36.0).exp();
            (-dy * e, dx * e)
        },
        |x, y| (x * 20.0, y * 20.0),
    );
    let mut centers = Vec::new();
    let mut lengths = Vec::new();
    for iy in (6..35).step_by(3) {
        for ix in (6..35).step_by(3) {
            if ix == 20 && iy == 20 {
                continue;
            }
            centers.push(ix as f64);
            centers.push(iy as f64);
            lengths.push(60.0);
        }
    }
    let vw = 800.0;
    let vh = 800.0;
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
        3.0,
        1.0,
        0.0,
        0.0,
        vw,
        vh,
    )
    .unwrap();
    assert_eq!(batch.valid_indices.len(), centers.len() / 2);

    let mut max_turn_seen = 0.0_f64;
    for w in batch.curve_offsets.windows(2) {
        let seg = &batch.display_points[w[0] * 2..w[1] * 2];
        assert!(validate_display_curve(seg, vw, vh).unwrap());
        let n_pts = seg.len() / 2;
        if n_pts >= 3 {
            let mut tot = 0.0;
            for i in 0..(n_pts - 2) {
                let dx0 = seg[(i + 1) * 2] - seg[i * 2];
                let dy0 = seg[(i + 1) * 2 + 1] - seg[i * 2 + 1];
                let dx1 = seg[(i + 2) * 2] - seg[(i + 1) * 2];
                let dy1 = seg[(i + 2) * 2 + 1] - seg[(i + 1) * 2 + 1];
                let n0 = fast_hypot(dx0, dy0);
                let n1 = fast_hypot(dx1, dy1);
                if n0 > 1e-6 && n1 > 1e-6 {
                    let dot = ((dx0 * dx1 + dy0 * dy1) / (n0 * n1)).clamp(-1.0, 1.0);
                    tot += dot.acos() * (180.0 / std::f64::consts::PI);
                }
            }
            if tot > max_turn_seen {
                max_turn_seen = tot;
            }
        }
    }
    assert!(
        max_turn_seen > 20.0,
        "smooth cyclone curvature should remain >= 20 deg, got {max_turn_seen}"
    );
}

#[test]
fn test_thin_display_candidates_isotropic_symmetry() {
    let spacing = 0.05;
    let mut pts_wide = Vec::new();
    let mut pts_tall = Vec::new();
    for iy in 0..30 {
        for ix in 0..30 {
            let x = ix as f64 * 10.0 + 5.0;
            let y = iy as f64 * 10.0 + 5.0;
            pts_wide.push(x);
            pts_wide.push(y);
            // Transpose coordinates for the 1:3 tall viewport.
            pts_tall.push(y);
            pts_tall.push(x);
        }
    }
    let kept_wide = thin_display_candidates(&pts_wide, 0.0, 0.0, 300.0, 100.0, spacing).unwrap();
    let kept_tall = thin_display_candidates(&pts_tall, 0.0, 0.0, 100.0, 300.0, spacing).unwrap();
    assert_eq!(kept_wide, kept_tall);

    // Nearest horizontal and vertical spacing in pixels must both be >= 0.05 * 300 = 15 px.
    let min_dist_px = spacing * 300.0 - 1e-9;
    for i in 0..kept_wide.len() {
        let ax = pts_wide[kept_wide[i] * 2];
        let ay = pts_wide[kept_wide[i] * 2 + 1];
        for j in (i + 1)..kept_wide.len() {
            let bx = pts_wide[kept_wide[j] * 2];
            let by = pts_wide[kept_wide[j] * 2 + 1];
            assert!(fast_hypot(ax - bx, ay - by) >= min_dist_px);
        }
    }
}

fn make_single_unit_quad(x0: f64, y0: f64, x1: f64, y1: f64) -> (Vec<f64>, Vec<f64>) {
    let c = vec![x0, y0, x1, y0, x1, y1, x0, y1];
    (c.clone(), c)
}

#[test]
fn test_generate_pattern_ncl_matches_sfnorm_formula() {
    let vw = 300.0;
    let vh = 100.0;
    let (corners, disp) = make_single_unit_quad(0.0, 0.0, vw, vh);
    let spacing = 0.05;
    let span = vw.max(vh);

    for angle_deg in [45.0_f64, 30.0_f64] {
        let res = generate_pattern_candidates(
            &corners,
            &disp,
            0.0,
            0.0,
            vw,
            vh,
            spacing,
            PatternMode::Ncl,
            PatternConfig {
                angle_deg: Some(angle_deg),
                ..PatternConfig::default()
            },
        )
        .unwrap();
        assert!(!res.candidate_points.is_empty());
        let rad = angle_deg.to_radians();
        let xco = rad.cos();
        let yco = rad.sin();
        let mut expected = Vec::new();
        for jsp in -40..=40 {
            let spj = jsp as f64 * spacing;
            for isp in -40..=40 {
                let dfb = isp as f64 * spacing;
                let u = xco * dfb + yco * spj;
                let v = yco * dfb - xco * spj;
                if u >= -1e-9 && u <= 1.0 + 1e-9 && v >= -1e-9 && v <= (vh / vw) + 1e-9 {
                    expected.push((u * span, v * span));
                }
            }
        }
        assert_eq!(res.source_positions.len(), expected.len());
        let got: Vec<(f64, f64)> = res
            .candidate_points
            .chunks_exact(2)
            .map(|p| (p[0], p[1]))
            .collect();
        for g in &got {
            let min_err = expected
                .iter()
                .map(|e| (g.0 - e.0).abs().max((g.1 - e.1).abs()))
                .fold(f64::INFINITY, f64::min);
            assert!(min_err < 1e-11, "max coord err {min_err} for point {g:?}");
        }
    }
}

#[test]
fn test_generate_pattern_hex_geometry_and_rotation() {
    let vw = 300.0;
    let vh = 200.0;
    let (corners, disp) = make_single_unit_quad(0.0, 0.0, vw, vh);
    let spacing = 0.08;
    let a_px = spacing * vw;
    let dy_px = 0.866_025_403_784_438_6 * a_px;

    let res = generate_pattern_candidates(
        &corners,
        &disp,
        0.0,
        0.0,
        vw,
        vh,
        spacing,
        PatternMode::Hex,
        PatternConfig::default(),
    )
    .unwrap();
    let pts: Vec<(f64, f64)> = res
        .candidate_points
        .chunks_exact(2)
        .map(|p| (p[0], p[1]))
        .collect();
    assert!(pts.len() > 20);

    // Every interior dot should have 6 equidistant neighbors at distance a_px.
    let mut interior_checked = 0usize;
    for &(px, py) in &pts {
        if px > 1.5 * a_px && px < vw - 1.5 * a_px && py > 1.5 * dy_px && py < vh - 1.5 * dy_px {
            let mut nn_count = 0usize;
            for &(qx, qy) in &pts {
                let d = fast_hypot(px - qx, py - qy);
                if d > 1e-6 && (d - a_px).abs() < 1e-9 {
                    nn_count += 1;
                }
            }
            assert_eq!(nn_count, 6);
            interior_checked += 1;
        }
    }
    assert!(interior_checked > 0);

    // Check exact row pitch and odd-row half shift.
    let mut rows: Vec<f64> = pts.iter().map(|p| p.1).collect();
    rows.sort_by(|a, b| a.total_cmp(b));
    rows.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    assert!(rows.len() >= 3);
    assert!((rows[1] - rows[0] - dy_px).abs() < 1e-9);
    let r0_x0 = pts
        .iter()
        .filter(|p| (p.1 - rows[0]).abs() < 1e-9)
        .map(|p| p.0)
        .fold(f64::INFINITY, f64::min);
    let r1_x0 = pts
        .iter()
        .filter(|p| (p.1 - rows[1]).abs() < 1e-9)
        .map(|p| p.0)
        .fold(f64::INFINITY, f64::min);
    let phase = (r1_x0 - r0_x0).rem_euclid(a_px);
    assert!((phase - 0.5 * a_px).abs() < 1e-9);

    // Rotated hex lattice must still preserve minimum neighbor spacing a_px.
    let res_rot = generate_pattern_candidates(
        &corners,
        &disp,
        0.0,
        0.0,
        vw,
        vh,
        spacing,
        PatternMode::Hex,
        PatternConfig {
            angle_deg: Some(15.0),
            ..PatternConfig::default()
        },
    )
    .unwrap();
    let rpts: Vec<(f64, f64)> = res_rot
        .candidate_points
        .chunks_exact(2)
        .map(|p| (p[0], p[1]))
        .collect();
    assert!(rpts.len() > 20);
    for i in 0..rpts.len() {
        for j in (i + 1)..rpts.len() {
            assert!(fast_hypot(rpts[i].0 - rpts[j].0, rpts[i].1 - rpts[j].1) >= a_px - 1e-9);
        }
    }
}

#[test]
fn test_generate_pattern_poisson_determinism_and_min_distance() {
    let vw = 300.0;
    let vh = 100.0;
    let (corners, disp) = make_single_unit_quad(0.0, 0.0, vw, vh);
    let spacing = 0.05;
    let min_px = spacing * vw.max(vh) - 1e-9;

    let run1 = generate_pattern_candidates(
        &corners,
        &disp,
        0.0,
        0.0,
        vw,
        vh,
        spacing,
        PatternMode::Poisson,
        PatternConfig {
            seed: 123,
            ..PatternConfig::default()
        },
    )
    .unwrap();
    let run2 = generate_pattern_candidates(
        &corners,
        &disp,
        0.0,
        0.0,
        vw,
        vh,
        spacing,
        PatternMode::Poisson,
        PatternConfig {
            seed: 123,
            ..PatternConfig::default()
        },
    )
    .unwrap();
    let run3 = generate_pattern_candidates(
        &corners,
        &disp,
        0.0,
        0.0,
        vw,
        vh,
        spacing,
        PatternMode::Poisson,
        PatternConfig {
            seed: 456,
            ..PatternConfig::default()
        },
    )
    .unwrap();

    assert_eq!(run1, run2);
    assert_ne!(run1.candidate_points, run3.candidate_points);

    let pts: Vec<(f64, f64)> = run1
        .candidate_points
        .chunks_exact(2)
        .map(|p| (p[0], p[1]))
        .collect();
    assert!(pts.len() > 20);
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            assert!(fast_hypot(pts[i].0 - pts[j].0, pts[i].1 - pts[j].1) >= min_px);
        }
    }
}

#[test]
fn test_thin_hexbin_permutation_invariant_and_parallel_parity() {
    let mut seed: u64 = 0xCAFE_BABE_1234_5678;
    let mut next_u01 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let n = 400;
    let mut pts = Vec::with_capacity(n * 2);
    let mut prio = Vec::with_capacity(n);
    for _ in 0..n {
        pts.push(next_u01() * 300.0);
        pts.push(next_u01() * 100.0);
        prio.push(next_u01());
    }

    let base_idx = thin_display_candidates_ordered(
        &pts,
        0.0,
        0.0,
        300.0,
        100.0,
        0.06,
        ThinMethod::Hexbin,
        Some(&prio),
        DEFAULT_THIN_SEED,
        true,
        HexBinConfig::default(),
    )
    .unwrap();
    let base_coords: Vec<(f64, f64)> = base_idx
        .iter()
        .map(|&i| (pts[i * 2], pts[i * 2 + 1]))
        .collect();

    // Verify 3 random permutations produce the exact same retained coordinate sequence.
    let mut perm: Vec<usize> = (0..n).collect();
    let mut perm_seed: u64 = 0x1357_9BDF_2468_ACE0;
    for round in 0..3 {
        for i in (1..n).rev() {
            perm_seed = perm_seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407 ^ round);
            let j = (perm_seed as usize) % (i + 1);
            perm.swap(i, j);
        }
        let shuf_pts: Vec<f64> = perm
            .iter()
            .flat_map(|&i| [pts[i * 2], pts[i * 2 + 1]])
            .collect();
        let shuf_prio: Vec<f64> = perm.iter().map(|&i| prio[i]).collect();
        let shuf_idx = thin_display_candidates_ordered(
            &shuf_pts,
            0.0,
            0.0,
            300.0,
            100.0,
            0.06,
            ThinMethod::Hexbin,
            Some(&shuf_prio),
            DEFAULT_THIN_SEED,
            true,
            HexBinConfig::default(),
        )
        .unwrap();
        let shuf_coords: Vec<(f64, f64)> = shuf_idx
            .iter()
            .map(|&i| (shuf_pts[i * 2], shuf_pts[i * 2 + 1]))
            .collect();
        assert_eq!(shuf_coords, base_coords);
    }

    // Parallel path (>= 16,384 points) must be permutation-invariant too.
    let big_n = 18_000;
    let mut big_pts = Vec::with_capacity(big_n * 2);
    for _ in 0..big_n {
        big_pts.push(next_u01() * 600.0);
        big_pts.push(next_u01() * 200.0);
    }
    let big_a = thin_display_candidates_ordered(
        &big_pts,
        0.0,
        0.0,
        600.0,
        200.0,
        0.05,
        ThinMethod::Hexbin,
        None,
        DEFAULT_THIN_SEED,
        true,
        HexBinConfig::default(),
    )
    .unwrap();
    let rev_pts: Vec<f64> = (0..big_n)
        .rev()
        .flat_map(|i| [big_pts[i * 2], big_pts[i * 2 + 1]])
        .collect();
    let big_b = thin_display_candidates_ordered(
        &rev_pts,
        0.0,
        0.0,
        600.0,
        200.0,
        0.05,
        ThinMethod::Hexbin,
        None,
        DEFAULT_THIN_SEED,
        true,
        HexBinConfig::default(),
    )
    .unwrap();
    let coords_a: Vec<(f64, f64)> = big_a
        .iter()
        .map(|&i| (big_pts[i * 2], big_pts[i * 2 + 1]))
        .collect();
    let coords_b: Vec<(f64, f64)> = big_b
        .iter()
        .map(|&i| (rev_pts[i * 2], rev_pts[i * 2 + 1]))
        .collect();
    assert_eq!(coords_a, coords_b);
}

#[test]
fn test_thin_priority_and_poisson_ordering() {
    let pts = vec![
        10.0, 10.0, // low priority (0)
        11.0, 10.0, // NaN priority (1)
        12.0, 10.0, // highest priority (2)
        100.0, 10.0, // tie pair A (3)
        101.0, 10.0, // tie pair B (4)
    ];
    let prio = vec![1.0, f64::NAN, 5.0, 2.0, 2.0];
    let kept = thin_display_candidates_ordered(
        &pts,
        0.0,
        0.0,
        200.0,
        100.0,
        0.1,
        ThinMethod::Greedy,
        Some(&prio),
        DEFAULT_THIN_SEED,
        true,
        HexBinConfig::default(),
    )
    .unwrap();
    assert_eq!(kept, vec![2, 3]);

    // Poisson hash-shuffled ordering is deterministic for a fixed seed and changes with seed.
    let mut grid = Vec::new();
    for y in 0..20 {
        for x in 0..20 {
            grid.push(x as f64 * 10.0);
            grid.push(y as f64 * 10.0);
        }
    }
    let p1 = thin_display_candidates_ordered(
        &grid,
        0.0,
        0.0,
        200.0,
        200.0,
        0.12,
        ThinMethod::Poisson,
        None,
        42,
        true,
        HexBinConfig::default(),
    )
    .unwrap();
    let p2 = thin_display_candidates_ordered(
        &grid,
        0.0,
        0.0,
        200.0,
        200.0,
        0.12,
        ThinMethod::Poisson,
        None,
        42,
        true,
        HexBinConfig::default(),
    )
    .unwrap();
    let p3 = thin_display_candidates_ordered(
        &grid,
        0.0,
        0.0,
        200.0,
        200.0,
        0.12,
        ThinMethod::Poisson,
        None,
        99,
        true,
        HexBinConfig::default(),
    )
    .unwrap();
    assert_eq!(p1, p2);
    assert_ne!(p1, p3);
}

#[test]
fn test_pattern_bilinear_inversion_seam_guard_and_budget_error() {
    // Non-affine trapezoid (CCW) mapped to data [0..10] x [0..5]
    let data_ccw = vec![0.0, 0.0, 10.0, 0.0, 10.0, 5.0, 0.0, 5.0];
    let disp_ccw = vec![0.0, 0.0, 200.0, 0.0, 160.0, 100.0, 40.0, 100.0];
    let res_ccw = generate_pattern_candidates(
        &data_ccw,
        &disp_ccw,
        0.0,
        0.0,
        200.0,
        100.0,
        0.1,
        PatternMode::Hex,
        PatternConfig::default(),
    )
    .unwrap();
    assert!(!res_ccw.candidate_points.is_empty());
    for pair in res_ccw.candidate_points.chunks_exact(2) {
        assert!((0.0..=10.0).contains(&pair[0]) && (0.0..=5.0).contains(&pair[1]));
    }

    // Reversed (CW) winding produces identical clipped coverage bounds.
    let data_cw = vec![0.0, 0.0, 0.0, 5.0, 10.0, 5.0, 10.0, 0.0];
    let disp_cw = vec![0.0, 0.0, 40.0, 100.0, 160.0, 100.0, 200.0, 0.0];
    let res_cw = generate_pattern_candidates(
        &data_cw,
        &disp_cw,
        0.0,
        0.0,
        200.0,
        100.0,
        0.1,
        PatternMode::Hex,
        PatternConfig::default(),
    )
    .unwrap();
    assert_eq!(
        res_cw.source_positions.len(),
        res_ccw.source_positions.len()
    );

    // Seam-torn quad among 4 small quads must be dropped.
    let mut corners = Vec::new();
    let mut disp = Vec::new();
    for i in 0..4 {
        let x0 = i as f64 * 10.0;
        corners.extend_from_slice(&[x0, 0.0, x0 + 10.0, 0.0, x0 + 10.0, 10.0, x0, 10.0]);
        disp.extend_from_slice(&[x0, 0.0, x0 + 10.0, 0.0, x0 + 10.0, 10.0, x0, 10.0]);
    }
    // Seam-torn cell 4 spanning full width of a 400 px viewport.
    corners.extend_from_slice(&[350.0, 0.0, 10.0, 0.0, 10.0, 10.0, 350.0, 10.0]);
    disp.extend_from_slice(&[0.0, 0.0, 390.0, 0.0, 390.0, 10.0, 0.0, 10.0]);
    let seam_res = generate_pattern_candidates(
        &corners,
        &disp,
        0.0,
        0.0,
        400.0,
        100.0,
        0.02,
        PatternMode::Hex,
        PatternConfig::default(),
    )
    .unwrap();
    assert!(!seam_res.source_positions.is_empty());
    assert!(seam_res.source_positions.iter().all(|&idx| idx != 4));

    // Tiny spacing violating max_candidates must return an error instead of OOMing.
    let err = generate_pattern_candidates(
        &data_ccw,
        &disp_ccw,
        0.0,
        0.0,
        200.0,
        100.0,
        0.01,
        PatternMode::Hex,
        PatternConfig {
            max_candidates: 10,
            ..PatternConfig::default()
        },
    );
    assert!(err.is_err());

    // Vertical trapezoid (e3 // e2, a_coef == 0, e3 != 0) must solve the linear term in v.
    let vtrap_data = vec![0.0, 0.0, 10.0, 0.0, 10.0, 5.0, 0.0, 5.0];
    let vtrap_disp = vec![0.0, 0.0, 200.0, 20.0, 200.0, 80.0, 0.0, 100.0];
    let vtrap_res = generate_pattern_candidates(
        &vtrap_data,
        &vtrap_disp,
        0.0,
        0.0,
        200.0,
        100.0,
        0.05,
        PatternMode::Hex,
        PatternConfig::default(),
    )
    .unwrap();
    assert!(!vtrap_res.candidate_points.is_empty());
    // Verify exact bilinear round-trip: data -> (u, v) -> display matches hex lattice y-rows.
    let dy_px = 0.866_025_403_784_438_6 * (0.05 * 200.0);
    for pair in vtrap_res.candidate_points.chunks_exact(2) {
        let u = pair[0] / 10.0;
        let v = pair[1] / 5.0;
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
        let disp_y = (1.0 - u) * (1.0 - v) * vtrap_disp[1]
            + u * (1.0 - v) * vtrap_disp[3]
            + u * v * vtrap_disp[5]
            + (1.0 - u) * v * vtrap_disp[7];
        let row_rem = (disp_y / dy_px) - (disp_y / dy_px).round();
        assert!(
            row_rem.abs() < 1e-10,
            "vertical trapezoid round-trip err {row_rem}"
        );
    }

    // Concave quad (reflex vertex at d1) must not leak dots into the exterior cutout below d1-d2.
    let concave_data = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let concave_disp = vec![0.0, 0.0, 20.0, 20.0, 200.0, 0.0, 0.0, 200.0];
    let concave_res = generate_pattern_candidates(
        &concave_data,
        &concave_disp,
        0.0,
        0.0,
        200.0,
        200.0,
        0.025,
        PatternMode::Hex,
        PatternConfig::default(),
    )
    .unwrap();
    for pair in concave_res.candidate_points.chunks_exact(2) {
        let u = pair[0];
        let v = pair[1];
        let disp_x = (1.0 - u) * (1.0 - v) * concave_disp[0]
            + u * (1.0 - v) * concave_disp[2]
            + u * v * concave_disp[4]
            + (1.0 - u) * v * concave_disp[6];
        let disp_y = (1.0 - u) * (1.0 - v) * concave_disp[1]
            + u * (1.0 - v) * concave_disp[3]
            + u * v * concave_disp[5]
            + (1.0 - u) * v * concave_disp[7];
        // Exterior cutout sits below edge d1=(20,20) -- d2=(200,0) when disp_x > 20.
        if disp_x > 20.0 {
            let edge_y = 20.0 * (200.0 - disp_x) / 180.0;
            assert!(
                disp_y >= edge_y - 1e-6,
                "leaked exterior point ({disp_x}, {disp_y})"
            );
        }
    }

    // Concave quad (reflex vertex at d3) and bowtie quad must likewise satisfy exact unit UV bounds.
    let concave_d3_disp = vec![0.0, 0.0, 200.0, 0.0, 0.0, 200.0, 20.0, 20.0];
    let bowtie_disp = vec![0.0, 0.0, 200.0, 200.0, 200.0, 0.0, 0.0, 200.0];
    for disp_quad in [concave_d3_disp, bowtie_disp] {
        let qres = generate_pattern_candidates(
            &concave_data,
            &disp_quad,
            0.0,
            0.0,
            200.0,
            200.0,
            0.04,
            PatternMode::Hex,
            PatternConfig::default(),
        )
        .unwrap();
        for pair in qres.candidate_points.chunks_exact(2) {
            let (u, v) = (pair[0], pair[1]);
            assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
        }
    }
}

#[test]
fn test_geographic_cos_lat_metric_polar_cutoff_and_validation() {
    // PlateCarree lon in [0, 20] (dx=1), lat in [50, 90] (dy=1), mapped 20 px/deg.
    let ny = 41;
    let nx = 21;
    let x_origin = 0.0;
    let y_origin = 50.0;
    let dx = 1.0;
    let dy = 1.0;
    let mut u = Vec::with_capacity(ny * nx);
    let mut v = Vec::with_capacity(ny * nx);
    let mut display_grid = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        let lat = y_origin + iy as f64 * dy;
        for ix in 0..nx {
            let lon = x_origin + ix as f64 * dx;
            u.push(5.0);
            v.push(5.0);
            display_grid.push(lon * 20.0);
            display_grid.push((lat - y_origin) * 20.0);
        }
    }
    let cell_valid = compute_display_cell_valid(&display_grid, ny, nx, false).unwrap();

    // At lat=60 deg (cos=0.5), geographic_cos_lat=false gives slope 1.0 while true gives slope ~0.5 (u_eff=2*u).
    let plain = trace_ncl_direction_with_config(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        5.0,
        60.0,
        40.0,
        1.0,
        4.0,
        1.0,
        0.0,
        0.0,
        400.0,
        800.0,
        64,
        true,
        TraceControlConfig::default(),
    )
    .unwrap()
    .unwrap();
    let geo_cfg = TraceControlConfig {
        geographic_cos_lat: true,
        polar_lat_limit_deg: 89.5,
        ..TraceControlConfig::default()
    };
    let geo = trace_ncl_direction_with_config(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        5.0,
        60.0,
        40.0,
        1.0,
        4.0,
        1.0,
        0.0,
        0.0,
        400.0,
        800.0,
        64,
        true,
        geo_cfg,
    )
    .unwrap()
    .unwrap();
    let plain_disp = plain.display_curve.unwrap();
    let geo_disp = geo.display_curve.unwrap();
    let plain_ratio = (plain_disp[2] - plain_disp[0]) / (plain_disp[3] - plain_disp[1]);
    let geo_ratio = (geo_disp[2] - geo_disp[0]) / (geo_disp[3] - geo_disp[1]);
    assert!(
        (plain_ratio - 1.0).abs() < 1e-6,
        "expected plain dx/dy ~ 1.0, got {plain_ratio}"
    );
    assert!(
        (geo_ratio - 2.0).abs() < 0.05,
        "expected geographic cos(60) dx/dy ~ 2.0, got {geo_ratio}"
    );

    // Batch tracer applies the same geographic metric and rejects seeds at |lat| >= polar_lat_limit_deg.
    let batch = trace_ncl_glyphs_batch_with_config(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        &[5.0, 60.0, 5.0, 89.5, 5.0, 89.8],
        &[30.0, 30.0, 30.0],
        TraceAnchor::Tail,
        4.0,
        1.0,
        0.0,
        0.0,
        400.0,
        800.0,
        geo_cfg,
    )
    .unwrap();
    assert_eq!(batch.valid_indices, vec![0]);

    // Near-pole trace starting at lat=88.5 heading north stops strictly below polar_lat_limit_deg=89.5.
    let near_pole = trace_ncl_direction_with_config(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        5.0,
        88.5,
        80.0,
        1.0,
        3.0,
        1.0,
        0.0,
        0.0,
        400.0,
        800.0,
        64,
        false,
        geo_cfg,
    )
    .unwrap()
    .unwrap();
    for pair in near_pole.curve.chunks_exact(2) {
        assert!(
            pair[1] < 89.5,
            "trace crossed polar_lat_limit_deg=89.5 at lat={}",
            pair[1]
        );
    }

    // Physical speed_sq (not u_eff^2 + v^2) governs min_speed_ratio stagnation cutoff.
    // Start at lat=75 (cos~0.2588) with (u=0, v=10, speed=10), dropping northward to (u=2, v=0.1, speed~2.0 < 0.25*10)
    // where u_eff ~ 7.7 > 2.5 would falsely pass if speed_sq used u_eff.
    let mut u_stag = Vec::with_capacity(ny * nx);
    let mut v_stag = Vec::with_capacity(ny * nx);
    for iy in 0..ny {
        let lat = y_origin + iy as f64 * dy;
        let t = ((lat - 75.0) / 3.0).clamp(0.0, 1.0);
        for _ix in 0..nx {
            u_stag.push(2.0 * t);
            v_stag.push(10.0 * (1.0 - t) + 0.1 * t);
        }
    }
    let stag_traced = trace_ncl_direction_with_config(
        &u_stag,
        &v_stag,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        x_origin,
        y_origin,
        dx,
        dy,
        5.0,
        75.0,
        200.0,
        1.0,
        3.0,
        1.0,
        0.0,
        0.0,
        400.0,
        800.0,
        128,
        false,
        TraceControlConfig {
            geographic_cos_lat: true,
            polar_lat_limit_deg: 89.5,
            min_speed_ratio: 0.25,
            max_step_field_turn_deg: 90.0,
            ..TraceControlConfig::default()
        },
    )
    .unwrap()
    .unwrap();
    let final_lat = stag_traced.curve[stag_traced.curve.len() - 1];
    assert!(
        final_lat < 78.0,
        "physical min_speed_ratio must stop trace before low-speed zone at lat=78 (got {final_lat})"
    );

    // Invalid polar_lat_limit_deg values must be rejected with Err.
    for bad_limit in [0.0, -5.0, 90.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_cfg = TraceControlConfig {
            geographic_cos_lat: true,
            polar_lat_limit_deg: bad_limit,
            ..TraceControlConfig::default()
        };
        assert!(trace_ncl_direction_with_config(
            &u,
            &v,
            &display_grid,
            &cell_valid,
            ny,
            nx,
            x_origin,
            y_origin,
            dx,
            dy,
            5.0,
            60.0,
            20.0,
            1.0,
            3.0,
            1.0,
            0.0,
            0.0,
            400.0,
            800.0,
            32,
            false,
            bad_cfg,
        )
        .is_err());
        assert!(trace_ncl_glyphs_batch_with_config(
            &u,
            &v,
            &display_grid,
            &cell_valid,
            ny,
            nx,
            x_origin,
            y_origin,
            dx,
            dy,
            &[5.0, 60.0],
            &[20.0],
            TraceAnchor::Center,
            3.0,
            1.0,
            0.0,
            0.0,
            400.0,
            800.0,
            bad_cfg,
        )
        .is_err());
    }
}

#[test]
fn test_scale_invariant_jacobian_and_velocity_floors() {
    // 1) Huge coordinate span (dx=dy=4e8, display span=1000 px => j00=j11=2.5e-7, det=6.25e-14 << 1e-12).
    let ny = 11;
    let nx = 11;
    let step_coord = 4.0e8;
    let mut u = vec![1.0; ny * nx];
    let mut v = vec![0.5; ny * nx];
    let mut display_grid = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            display_grid.push(ix as f64 * 100.0);
            display_grid.push(iy as f64 * 100.0);
        }
    }
    let cell_valid = compute_display_cell_valid(&display_grid, ny, nx, false).unwrap();

    let sampled = sample_display_grid(
        &display_grid,
        ny,
        nx,
        &cell_valid,
        0.0,
        0.0,
        step_coord,
        step_coord,
        &[5.0 * step_coord, 5.0 * step_coord],
        true,
        false,
    )
    .unwrap();
    assert!(sampled.valid[0]);
    let jac = sampled.jacobians.unwrap();
    assert!((jac[0] - 2.5e-7).abs() < 1e-18);
    assert!((jac[3] - 2.5e-7).abs() < 1e-18);

    let traced_large = trace_ncl_direction(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        step_coord,
        step_coord,
        5.0 * step_coord,
        5.0 * step_coord,
        80.0,
        1.0,
        5.0,
        1.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        64,
        true,
    )
    .unwrap();
    assert!(
        traced_large.is_some(),
        "scale-invariant Jacobian floor must trace large-coordinate projected grids"
    );

    // 2) Tiny velocity field (u=v=1e-14) must trace cleanly instead of hitting hardcoded 1e-12 floor.
    u.fill(1.0e-14);
    v.fill(1.0e-14);
    let traced_tiny = trace_ncl_direction(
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
        5.0,
        5.0,
        60.0,
        1.0,
        5.0,
        1.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        64,
        true,
    )
    .unwrap();
    assert!(
        traced_tiny.is_some(),
        "scale-invariant tangent norm floor must trace tiny-magnitude vector fields"
    );

    // 3) Truly singular Jacobian (rank-1 map: display_y == display_x, det == 0) must still be rejected.
    let mut singular_disp = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            let s = (ix + iy) as f64 * 50.0;
            singular_disp.push(s);
            singular_disp.push(s);
        }
    }
    let singular_valid = vec![true; (ny - 1) * (nx - 1)];
    let sampled_sing = sample_display_grid(
        &singular_disp,
        ny,
        nx,
        &singular_valid,
        0.0,
        0.0,
        1.0,
        1.0,
        &[5.0, 5.0],
        true,
        false,
    )
    .unwrap();
    assert!(!sampled_sing.valid[0]);
    let traced_sing = trace_ncl_direction(
        &vec![1.0; ny * nx],
        &vec![0.0; ny * nx],
        &singular_disp,
        &singular_valid,
        ny,
        nx,
        0.0,
        0.0,
        1.0,
        1.0,
        5.0,
        5.0,
        60.0,
        1.0,
        5.0,
        1.0,
        0.0,
        0.0,
        1000.0,
        1000.0,
        64,
        false,
    )
    .unwrap();
    assert!(traced_sing.is_none());
}

#[test]
fn test_scalar_param_validation_and_empty_display_grid() {
    let u = vec![1.0; 9];
    let v = vec![0.0; 9];
    let mut disp = Vec::with_capacity(18);
    for iy in 0..3 {
        for ix in 0..3 {
            disp.push(ix as f64 * 20.0);
            disp.push(iy as f64 * 20.0);
        }
    }
    let cv = vec![true; 4];

    for bad_step in [0.0, -2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(trace_ncl_direction(
            &u, &v, &disp, &cv, 3, 3, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 20.0, 1.0, bad_step, 1.0, 0.0,
            0.0, 40.0, 40.0, 32, false,
        )
        .is_err());
        assert!(trace_ncl_glyphs_batch(
            &u,
            &v,
            &disp,
            &cv,
            3,
            3,
            0.0,
            0.0,
            1.0,
            1.0,
            &[1.0, 1.0],
            &[20.0],
            TraceAnchor::Center,
            bad_step,
            1.0,
            0.0,
            0.0,
            40.0,
            40.0,
        )
        .is_err());
    }

    let pts = vec![10.0, 10.0, 20.0, 20.0];
    for bad_spacing in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(thin_mapped_candidates(&pts, bad_spacing).is_err());
        assert!(thin_display_candidates(&pts, 0.0, 0.0, 100.0, 100.0, bad_spacing).is_err());
        assert!(thin_display_candidates_with_aspect(
            &pts,
            0.0,
            0.0,
            100.0,
            100.0,
            bad_spacing,
            false
        )
        .is_err());
        assert!(thin_display_candidates_ordered(
            &pts,
            0.0,
            0.0,
            100.0,
            100.0,
            bad_spacing,
            ThinMethod::Greedy,
            None,
            DEFAULT_THIN_SEED,
            true,
            HexBinConfig::default(),
        )
        .is_err());
    }

    for (vx0, vy0, vw, vh) in [
        (0.0, 0.0, 0.0, 100.0),
        (0.0, 0.0, -10.0, 100.0),
        (0.0, 0.0, f64::NAN, 100.0),
        (0.0, 0.0, f64::INFINITY, 100.0),
        (0.0, 0.0, 100.0, 0.0),
        (0.0, 0.0, 100.0, -5.0),
        (0.0, 0.0, 100.0, f64::NAN),
        (0.0, 0.0, 100.0, f64::INFINITY),
        (f64::NAN, 0.0, 100.0, 100.0),
        (0.0, f64::INFINITY, 100.0, 100.0),
    ] {
        assert!(thin_display_candidates(&pts, vx0, vy0, vw, vh, 0.05).is_err());
        assert!(thin_display_candidates_with_aspect(&pts, vx0, vy0, vw, vh, 0.05, false).is_err());
        assert!(thin_display_candidates_ordered(
            &pts,
            vx0,
            vy0,
            vw,
            vh,
            0.05,
            ThinMethod::Hexbin,
            None,
            DEFAULT_THIN_SEED,
            true,
            HexBinConfig::default(),
        )
        .is_err());
    }

    // Zero-dimension display_grid must return Err without underflow.
    assert!(
        sample_display_grid(&[], 2, 0, &[], 0.0, 0.0, 1.0, 1.0, &[0.5, 0.5], true, false).is_err()
    );
    assert!(
        sample_display_grid(&[], 0, 2, &[], 0.0, 0.0, 1.0, 1.0, &[0.5, 0.5], true, false).is_err()
    );
}

#[test]
fn test_anisotropic_axis_rescaling_jacobian_conditioning() {
    // Strongly anisotropic axes: dx = 2e-7, dy = 2e6 mapped to display [0, 200] x [0, 200]
    // over 10 cells (20 px per cell): j00 = 1e8, j11 = 1e-5, det = 1e3, c1*c2 = 1e3.
    // A naive max(c1^2, c2^2) floor (= 1e16 * 1e-12 = 1e4 > det) falsely rejected every cell.
    let ny = 11;
    let nx = 11;
    let dx = 2.0e-7;
    let dy = 2.0e6;
    let u = vec![1.0e-7; ny * nx];
    let v = vec![1.0e6; ny * nx];
    let mut display_grid = Vec::with_capacity(ny * nx * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            display_grid.push(ix as f64 * 20.0);
            display_grid.push(iy as f64 * 20.0);
        }
    }
    let cell_valid = compute_display_cell_valid(&display_grid, ny, nx, false).unwrap();

    let center_x = 5.0 * dx;
    let center_y = 5.0 * dy;
    let sampled = sample_display_grid(
        &display_grid,
        ny,
        nx,
        &cell_valid,
        0.0,
        0.0,
        dx,
        dy,
        &[center_x, center_y],
        true,
        false,
    )
    .unwrap();
    assert!(
        sampled.valid[0],
        "anisotropic Jacobian must pass column-norm-product conditioning"
    );
    let jac = sampled.jacobians.unwrap();
    assert!((jac[0] - 20.0 / dx).abs() / (20.0 / dx) < 1e-12);
    assert!((jac[3] - 20.0 / dy).abs() / (20.0 / dy) < 1e-12);

    let traced = trace_ncl_direction(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        dx,
        dy,
        center_x,
        center_y,
        40.0,
        1.0,
        4.0,
        1.0,
        0.0,
        0.0,
        200.0,
        200.0,
        64,
        true,
    )
    .unwrap();
    assert!(
        traced.is_some(),
        "trace_ncl_direction must succeed on strongly anisotropic grid"
    );

    let batch = trace_ncl_glyphs_batch(
        &u,
        &v,
        &display_grid,
        &cell_valid,
        ny,
        nx,
        0.0,
        0.0,
        dx,
        dy,
        &[center_x, center_y],
        &[40.0],
        TraceAnchor::Center,
        4.0,
        1.0,
        0.0,
        0.0,
        200.0,
        200.0,
    )
    .unwrap();
    assert_eq!(batch.valid_indices, vec![0]);
    assert!(batch.curve_offsets[1] >= 3);
}
