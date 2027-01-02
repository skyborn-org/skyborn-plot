//! Unit tests for the force-directed label repulsion solver and leader-line geometry.

use super::{build_leader_segments, repel_boxes, MoveMask, RepelConfig};

#[test]
fn test_repel_dense_cmip6_cluster_zero_overlaps_and_in_bounds() {
    let n = 35usize;
    let mut anchors = Vec::with_capacity(n * 2);
    let mut sizes = Vec::with_capacity(n * 2);
    for i in 0..n {
        let frac = i as f64 / n as f64;
        let ax = 240.0 + 90.0 * (frac - 0.5) + 12.0 * (i as f64 * 1.7).sin();
        let ay = 200.0 + 70.0 * (frac - 0.5) + 10.0 * (i as f64 * 2.3).cos();
        anchors.push(ax);
        anchors.push(ay);
        sizes.push(46.0 + ((i % 4) as f64) * 6.0);
        sizes.push(14.0);
    }

    let viewport = [40.0, 30.0, 560.0, 420.0];
    let config = RepelConfig {
        padding_px: 2.5,
        point_padding_px: 5.0,
        xlim_pad_px: 4.0,
        ylim_pad_px: 4.0,
        leader_min_dist_px: 6.0,
        ..RepelConfig::default()
    };

    let res =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &config).expect("valid inputs");
    assert_eq!(res.overlaps, 0);
    assert_eq!(res.point_overlaps, 0);
    assert_eq!(res.positions.len(), n * 2);

    for i in 0..n {
        let px = res.positions[i * 2];
        let py = res.positions[i * 2 + 1];
        let hw = 0.5 * sizes[i * 2] + config.padding_px;
        let hh = 0.5 * sizes[i * 2 + 1] + config.padding_px;
        assert!(px - hw >= viewport[0] + config.xlim_pad_px - 1e-9);
        assert!(px + hw <= viewport[2] - config.xlim_pad_px + 1e-9);
        assert!(py - hh >= viewport[1] + config.ylim_pad_px - 1e-9);
        assert!(py + hh <= viewport[3] - config.ylim_pad_px + 1e-9);
    }
}

#[test]
fn test_repel_coincident_anchors_separate_deterministically() {
    let n = 12usize;
    let anchors = [300.0, 220.0].repeat(n);
    let sizes = [40.0, 14.0].repeat(n);
    let viewport = [20.0, 20.0, 580.0, 420.0];
    let cfg_seed0 = RepelConfig {
        padding_px: 2.0,
        point_padding_px: 4.0,
        seed: 0,
        ..RepelConfig::default()
    };
    let cfg_seed99 = RepelConfig {
        seed: 99,
        ..cfg_seed0
    };

    let r0_a =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_seed0).expect("seed 0 a");
    let r0_b =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_seed0).expect("seed 0 b");
    let r99 =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_seed99).expect("seed 99");

    assert_eq!(r0_a.overlaps, 0);
    assert_eq!(r0_a.point_overlaps, 0);
    assert_eq!(r0_a.positions, r0_b.positions);
    assert_eq!(r99.overlaps, 0);
    assert_ne!(r0_a.positions, r99.positions);
}

#[test]
fn test_repel_broadphase_and_oversized_box_safe_clamp() {
    let n = 64usize;
    let mut anchors = Vec::with_capacity(n * 2);
    let mut sizes = Vec::with_capacity(n * 2);
    for i in 0..n {
        let col = (i % 8) as f64;
        let row = (i / 8) as f64;
        anchors.push(80.0 + col * 52.0);
        anchors.push(70.0 + row * 38.0);
        if i == 0 {
            // Wider than available viewport span to exercise safe_clamp centering.
            sizes.push(640.0);
            sizes.push(14.0);
        } else {
            sizes.push(36.0);
            sizes.push(12.0);
        }
    }
    let viewport = [20.0, 20.0, 520.0, 420.0];
    let cfg_bp = RepelConfig {
        broadphase_threshold: 4,
        padding_px: 2.0,
        point_padding_px: 3.0,
        max_iter: 400,
        ..RepelConfig::default()
    };
    let cfg_pw = RepelConfig {
        broadphase_threshold: 1000,
        ..cfg_bp
    };

    let res_bp =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_bp).expect("broadphase");
    let res_pw =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_pw).expect("pairwise");

    assert!(res_bp.positions.iter().all(|v| v.is_finite()));
    assert!(res_pw.positions.iter().all(|v| v.is_finite()));
    // Oversized label 0 should be safely centered horizontally rather than panicking.
    assert!((res_bp.positions[0] - 270.0).abs() < 1e-6);

    // Homogeneous grid without oversized label should solve to exact zero overlaps under both paths.
    sizes[0] = 36.0;
    let clean_bp =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_bp).expect("clean bp");
    let clean_pw =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_pw).expect("clean pw");
    assert_eq!(clean_bp.overlaps, 0);
    assert_eq!(clean_pw.overlaps, 0);
    assert_eq!(clean_bp.point_overlaps, 0);
    assert_eq!(clean_pw.point_overlaps, 0);
}

#[test]
fn test_repel_edge_cases_and_validation() {
    let viewport = [0.0, 0.0, 200.0, 200.0];
    let cfg = RepelConfig::default();

    let empty = repel_boxes(&[], &[], &[], None, viewport, &cfg).expect("empty ok");
    assert!(empty.positions.is_empty());
    assert!(empty.leader_segments.is_empty());
    assert_eq!(empty.overlaps, 0);

    let single = repel_boxes(&[100.0, 100.0], &[40.0, 14.0], &[], None, viewport, &cfg)
        .expect("single without obstacles ok");
    assert!((single.positions[0] - 100.0).abs() < 1e-9);
    assert!((single.positions[1] - 100.0).abs() < 1e-9);
    assert!(single.leader_segments.is_empty() || cfg.leader_min_dist_px == 0.0);

    let zero_iter = repel_boxes(
        &[100.0, 100.0, 105.0, 100.0],
        &[40.0, 14.0, 40.0, 14.0],
        &[],
        None,
        viewport,
        &RepelConfig { max_iter: 0, ..cfg },
    )
    .expect("zero iter ok");
    assert_eq!(zero_iter.iterations, 0);
    assert_eq!(zero_iter.overlaps, 1);

    assert!(repel_boxes(&[f64::NAN, 10.0], &[10.0, 10.0], &[], None, viewport, &cfg).is_err());
    assert!(repel_boxes(&[10.0, 10.0], &[-1.0, 10.0], &[], None, viewport, &cfg).is_err());
    assert!(repel_boxes(
        &[10.0, 10.0],
        &[10.0, 10.0],
        &[],
        None,
        [10.0, 0.0, 10.0, 20.0],
        &cfg
    )
    .is_err());
    assert!(repel_boxes(
        &[10.0, 10.0],
        &[10.0, 10.0],
        &[],
        Some(&[50.0, 10.0, 40.0, 20.0]),
        viewport,
        &cfg
    )
    .is_err());
}

#[test]
fn test_leader_segments_clip_to_box_border_and_respect_min_distance() {
    let anchors = [100.0, 100.0, 200.0, 200.0];
    let positions = [150.0, 100.0, 202.0, 200.0];
    let box_sizes = [40.0, 20.0, 40.0, 20.0];
    let cfg = RepelConfig {
        leader_min_dist_px: 10.0,
        leader_inset_px: 1.0,
        ..RepelConfig::default()
    };

    let (segs, indices) = build_leader_segments(&anchors, &positions, &box_sizes, &cfg);
    assert_eq!(indices, vec![0]);
    assert_eq!(segs.len(), 4);
    assert!((segs[0] - 100.0).abs() < 1e-12);
    assert!((segs[1] - 100.0).abs() < 1e-12);
    // Label 0 center is at 150 with half-width 20 and inset 1 -> left edge at 131.
    assert!((segs[2] - 131.0).abs() < 1e-12);
    assert!((segs[3] - 100.0).abs() < 1e-12);
}

#[test]
fn test_repel_overflow_buckets_with_negative_and_out_of_bounds_obstacles() {
    let n = 24usize;
    let mut anchors = Vec::with_capacity(n * 2);
    let mut sizes = Vec::with_capacity(n * 2);
    for i in 0..n {
        anchors.push(-40.0 + ((i % 6) as f64) * 32.0);
        anchors.push(-30.0 + ((i / 6) as f64) * 30.0);
        sizes.push(30.0);
        sizes.push(12.0);
    }
    // Obstacles include negative coordinates and points far beyond viewport bounds,
    // exercising OverflowBuckets::push / get / clear / set_head across iterations.
    let mut obstacles = anchors.clone();
    obstacles.extend_from_slice(&[-500.0, -400.0, 1200.0, 950.0, 10.0, 10.0]);
    let viewport = [-60.0, -50.0, 260.0, 220.0];
    let cfg = RepelConfig {
        broadphase_threshold: 4,
        padding_px: 2.0,
        point_padding_px: 3.0,
        max_iter: 400,
        ..RepelConfig::default()
    };

    let res = repel_boxes(&anchors, &sizes, &obstacles, None, viewport, &cfg).expect("overflow ok");
    assert_eq!(res.overlaps, 0);
    assert_eq!(res.point_overlaps, 0);
}

#[test]
fn test_repel_obstacle_boxes_avoidance_pairwise_and_broadphase() {
    let anchors = [200.0, 200.0, 210.0, 205.0, 220.0, 195.0, 230.0, 200.0];
    let sizes = [44.0, 14.0].repeat(4);
    // Large central obstacle box (e.g. a Legend or Patch) covering the anchors.
    let obstacle_boxes = [160.0, 175.0, 270.0, 225.0];
    let viewport = [20.0, 20.0, 560.0, 420.0];

    for bp_thresh in [1000usize, 1usize] {
        let cfg = RepelConfig {
            padding_px: 2.0,
            broadphase_threshold: bp_thresh,
            ..RepelConfig::default()
        };
        let res = repel_boxes(&anchors, &sizes, &[], Some(&obstacle_boxes), viewport, &cfg)
            .expect("box obstacles ok");
        assert_eq!(res.overlaps, 0);
        assert_eq!(res.point_overlaps, 0);
        for i in 0..4 {
            let cx = res.positions[i * 2];
            let cy = res.positions[i * 2 + 1];
            let hw = 0.5 * sizes[i * 2] + cfg.padding_px;
            let hh = 0.5 * sizes[i * 2 + 1] + cfg.padding_px;
            let clear_x =
                cx + hw <= obstacle_boxes[0] + 1e-6 || cx - hw >= obstacle_boxes[2] - 1e-6;
            let clear_y =
                cy + hh <= obstacle_boxes[1] + 1e-6 || cy - hh >= obstacle_boxes[3] - 1e-6;
            assert!(
                clear_x || clear_y,
                "label {i} at ({cx}, {cy}) overlaps obstacle box"
            );
        }
    }
}

#[test]
fn test_move_mask_parsing_and_directional_constraints() {
    assert_eq!(MoveMask::parse("").expect("empty"), MoveMask::NONE);
    assert_eq!(MoveMask::parse("x").expect("x"), MoveMask::X);
    assert_eq!(MoveMask::parse("y").expect("y"), MoveMask::Y);
    assert_eq!(MoveMask::parse("xy").expect("xy"), MoveMask::ALL);
    assert_eq!(MoveMask::parse("+x").expect("+x"), MoveMask::POS_X);
    assert_eq!(MoveMask::parse("-x").expect("-x"), MoveMask::NEG_X);
    assert_eq!(MoveMask::parse("+y").expect("+y"), MoveMask::POS_Y);
    assert_eq!(MoveMask::parse("-y").expect("-y"), MoveMask::NEG_Y);
    assert!(MoveMask::parse("z").is_err());
    assert!(MoveMask::parse("++x").is_err());

    // Vertical-only movement must preserve anchor x exactly across iterations and fallback.
    let n = 6usize;
    let anchors: Vec<f64> = (0..n)
        .flat_map(|i| [250.0 + (i as f64) * 2.0, 200.0])
        .collect();
    let sizes = [40.0, 14.0].repeat(n);
    let viewport = [20.0, 20.0, 500.0, 420.0];
    let cfg_y = RepelConfig {
        padding_px: 2.0,
        point_padding_px: 3.0,
        move_text: MoveMask::Y,
        move_static: MoveMask::Y,
        move_explode: MoveMask::Y,
        move_pull: MoveMask::Y,
        ..RepelConfig::default()
    };
    let res_y = repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_y).expect("y only");
    assert_eq!(res_y.overlaps, 0);
    assert_eq!(res_y.point_overlaps, 0);
    for i in 0..n {
        assert!((res_y.positions[i * 2] - anchors[i * 2]).abs() < 1e-9);
    }

    // Positive-y-only movement must keep all labels at or above their anchor y.
    let cfg_pos_y = RepelConfig {
        padding_px: 2.0,
        point_padding_px: 3.0,
        move_text: MoveMask::POS_Y,
        move_static: MoveMask::POS_Y,
        move_explode: MoveMask::POS_Y,
        move_pull: MoveMask::POS_Y,
        ..RepelConfig::default()
    };
    let res_py =
        repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg_pos_y).expect("+y only");
    assert_eq!(res_py.overlaps, 0);
    for i in 0..n {
        assert!((res_py.positions[i * 2] - anchors[i * 2]).abs() < 1e-9);
        assert!(res_py.positions[i * 2 + 1] >= anchors[i * 2 + 1] - 1e-9);
    }
}

#[test]
fn test_ensure_inside_axes_false_allows_settling_outside_viewport() {
    // Tight viewport right around edge anchors so crowded labels must spill outside.
    let anchors = [105.0, 105.0, 106.0, 105.0, 107.0, 105.0, 105.0, 106.0];
    let sizes = [50.0, 18.0].repeat(4);
    let viewport = [100.0, 100.0, 160.0, 130.0];
    let cfg = RepelConfig {
        padding_px: 2.0,
        point_padding_px: 4.0,
        ensure_inside_axes: false,
        ..RepelConfig::default()
    };
    let res = repel_boxes(&anchors, &sizes, &anchors, None, viewport, &cfg)
        .expect("ensure_inside_axes=false ok");
    assert_eq!(res.overlaps, 0);
    assert_eq!(res.point_overlaps, 0);
    let any_outside = (0..4).any(|i| {
        let cx = res.positions[i * 2];
        let cy = res.positions[i * 2 + 1];
        let hw = 0.5 * sizes[i * 2] + cfg.padding_px;
        let hh = 0.5 * sizes[i * 2 + 1] + cfg.padding_px;
        cx - hw < viewport[0]
            || cx + hw > viewport[2]
            || cy - hh < viewport[1]
            || cy + hh > viewport[3]
    });
    assert!(
        any_outside,
        "expected at least one label outside tight viewport"
    );
}

#[test]
fn test_overflow_buckets_relocate_preserves_probe_chains() {
    use crate::common::spatial_hash::{OverflowBuckets, EMPTY};

    let mut ob = OverflowBuckets::new();
    // Insert > 32 keys so capacity grows and multiple keys share linear probe chains.
    for i in 0..48i64 {
        assert_eq!(ob.push(i * 3, i * 5 - 10, i as u32), EMPTY);
    }
    // Remove every even key cleanly via set_head(..., EMPTY) and verify every odd key stays reachable.
    for i in (0..48i64).step_by(2) {
        ob.set_head(i * 3, i * 5 - 10, EMPTY);
    }
    for i in 0..48i64 {
        let got = ob.get(i * 3, i * 5 - 10);
        if i % 2 == 0 {
            assert_eq!(got, EMPTY);
        } else {
            assert_eq!(got, i as u32);
        }
    }
    // Re-inserting deleted keys must work cleanly without duplicates.
    for i in (0..48i64).step_by(2) {
        assert_eq!(ob.push(i * 3, i * 5 - 10, (i + 100) as u32), EMPTY);
        assert_eq!(ob.get(i * 3, i * 5 - 10), (i + 100) as u32);
    }
}

fn brute_force_obstacle_overlaps(
    positions: &[f64],
    box_sizes: &[f64],
    obstacles: &[f64],
    obstacle_boxes: &[f64],
    padding_px: f64,
    point_padding_px: f64,
) -> usize {
    let n = positions.len() / 2;
    let p_obs = obstacles.len() / 2;
    let k_box_obs = obstacle_boxes.len() / 4;
    let mut count = 0usize;
    for i in 0..n {
        let ax = positions[i * 2];
        let ay = positions[i * 2 + 1];
        let ahw = 0.5 * box_sizes[i * 2] + padding_px;
        let ahh = 0.5 * box_sizes[i * 2 + 1] + padding_px;
        for k in 0..p_obs {
            let bx = obstacles[k * 2];
            let by = obstacles[k * 2 + 1];
            if (ahw + point_padding_px) - (ax - bx).abs() > 0.0
                && (ahh + point_padding_px) - (ay - by).abs() > 0.0
            {
                count += 1;
            }
        }
        for k in 0..k_box_obs {
            let base = k * 4;
            let bx0 = obstacle_boxes[base];
            let by0 = obstacle_boxes[base + 1];
            let bx1 = obstacle_boxes[base + 2];
            let by1 = obstacle_boxes[base + 3];
            let bx = 0.5 * (bx0 + bx1);
            let by = 0.5 * (by0 + by1);
            let bhw = 0.5 * (bx1 - bx0);
            let bhh = 0.5 * (by1 - by0);
            if (ahw + bhw) - (ax - bx).abs() > 0.0 && (ahh + bhh) - (ay - by).abs() > 0.0 {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn test_repel_size_partitioned_obstacles_correctness_and_determinism() {
    let viewport = [20.0, 20.0, 880.0, 620.0];
    let n = 24usize;
    let mut anchors = Vec::with_capacity(n * 2);
    let mut sizes = Vec::with_capacity(n * 2);
    for i in 0..n {
        let col = (i % 6) as f64;
        let row = (i / 6) as f64;
        anchors.push(130.0 + col * 115.0);
        anchors.push(110.0 + row * 120.0);
        sizes.push(40.0 + ((i % 3) as f64) * 6.0);
        sizes.push(14.0);
    }

    // Mix many point obstacles (including all anchors + background scatter).
    let mut obstacles = anchors.clone();
    for k in 0..100usize {
        let gx = (k % 10) as f64;
        let gy = (k / 10) as f64;
        obstacles.push(65.0 + gx * 82.0);
        obstacles.push(55.0 + gy * 56.0);
    }

    // Mix small box obstacles (half-extents <= small_limit) and 4 large legend/patch boxes.
    let obstacle_boxes = [
        // Small boxes (e.g. markers/line segments): 16x10 and 20x12 px.
        122.0, 105.0, 138.0, 115.0, 240.0, 225.0, 260.0, 237.0, 360.0, 345.0, 376.0, 355.0, 480.0,
        110.0, 496.0, 120.0, // Large legend/patch boxes: 200x110, 240x140, 180x90, 220x120.
        50.0, 450.0, 250.0, 560.0, 590.0, 430.0, 830.0, 570.0, 310.0, 180.0, 490.0, 270.0, 620.0,
        60.0, 840.0, 180.0,
    ];

    // Exercise pairwise (1000), small-broadphase + linear-large (8), and dual-broadphase (2).
    for bp_thresh in [1000usize, 8usize, 2usize] {
        let cfg = RepelConfig {
            padding_px: 2.0,
            point_padding_px: 3.5,
            broadphase_threshold: bp_thresh,
            ..RepelConfig::default()
        };
        let res_a = repel_boxes(
            &anchors,
            &sizes,
            &obstacles,
            Some(&obstacle_boxes),
            viewport,
            &cfg,
        )
        .expect("mixed obstacle solve a");
        let res_b = repel_boxes(
            &anchors,
            &sizes,
            &obstacles,
            Some(&obstacle_boxes),
            viewport,
            &cfg,
        )
        .expect("mixed obstacle solve b");

        assert_eq!(res_a, res_b, "repeated runs must be deterministic");
        assert_eq!(res_a.overlaps, 0, "bp_thresh={bp_thresh} box overlaps");
        assert_eq!(
            res_a.point_overlaps, 0,
            "bp_thresh={bp_thresh} obstacle overlaps"
        );
        let expected_overlaps = brute_force_obstacle_overlaps(
            &res_a.positions,
            &sizes,
            &obstacles,
            &obstacle_boxes,
            cfg.padding_px,
            cfg.point_padding_px,
        );
        assert_eq!(res_a.point_overlaps, expected_overlaps);

        // Verify exact non-zero point_overlaps counting with max_iter=0 against brute-force AABB.
        let cfg_zero = RepelConfig { max_iter: 0, ..cfg };
        let res_zero = repel_boxes(
            &anchors,
            &sizes,
            &obstacles,
            Some(&obstacle_boxes),
            viewport,
            &cfg_zero,
        )
        .expect("zero iter mixed obstacles");
        let expected_zero = brute_force_obstacle_overlaps(
            &res_zero.positions,
            &sizes,
            &obstacles,
            &obstacle_boxes,
            cfg_zero.padding_px,
            cfg_zero.point_padding_px,
        );
        assert!(expected_zero > 0);
        assert_eq!(
            res_zero.point_overlaps, expected_zero,
            "bp_thresh={bp_thresh} non-zero overlap count mismatch"
        );
    }
}

#[test]
fn test_repel_obstacle_tier_edge_cases_all_large_and_boundary_margin() {
    let viewport = [0.0, 0.0, 600.0, 400.0];

    // All-large obstacles (zero point obstacles, zero small box obstacles) with both linear and
    // spatial-indexed large tiers.
    let anchors = [150.0, 150.0, 300.0, 200.0, 450.0, 250.0];
    let sizes = [36.0, 14.0].repeat(3);
    let large_boxes = [
        80.0, 100.0, 240.0, 210.0, 230.0, 150.0, 390.0, 260.0, 380.0, 200.0, 540.0, 310.0,
    ];
    for bp_thresh in [10usize, 1usize] {
        let cfg = RepelConfig {
            padding_px: 2.0,
            broadphase_threshold: bp_thresh,
            ..RepelConfig::default()
        };
        let res = repel_boxes(&anchors, &sizes, &[], Some(&large_boxes), viewport, &cfg)
            .expect("all-large obstacles ok");
        assert_eq!(res.overlaps, 0);
        assert_eq!(res.point_overlaps, 0);
        assert_eq!(
            res.point_overlaps,
            brute_force_obstacle_overlaps(
                &res.positions,
                &sizes,
                &[],
                &large_boxes,
                cfg.padding_px,
                cfg.point_padding_px,
            )
        );
    }

    // Boundary obstacle placed within settle_eps_px of a label's anchor box edge under
    // broadphase_threshold=1 so small_cell and large_cell must include settle_eps_px.
    let boundary_anchors = [200.0, 200.0];
    let boundary_sizes = [40.0, 20.0];
    // Label half-width = 22.0, half-height = 12.0; obstacle box starts at x = 222.05 (gap 0.05 < settle_eps_px=0.5).
    let boundary_box = [222.05, 190.0, 380.0, 280.0];
    let cfg_boundary = RepelConfig {
        padding_px: 2.0,
        settle_eps_px: 0.5,
        broadphase_threshold: 1,
        ..RepelConfig::default()
    };
    let res_boundary = repel_boxes(
        &boundary_anchors,
        &boundary_sizes,
        &[],
        Some(&boundary_box),
        viewport,
        &cfg_boundary,
    )
    .expect("boundary obstacle ok");
    assert_eq!(res_boundary.overlaps, 0);
    assert_eq!(res_boundary.point_overlaps, 0);
}
