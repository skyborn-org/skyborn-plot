//! Unit tests for Pure-Rust inverse projections, HEALPix indexing, and geographic grid samplers.

use super::{
    ang2pix_nest, ang2pix_ring, build_cell_edge_rgba, pix2ang_nest, pix2ang_ring,
    rasterize_lonlat_grid, rasterize_projected, values_to_rgba, BuiltinProjection, GeoGridSampler,
    HealpixOrdering, HealpixSampler, InverseProjection, RasterConfig, RectilinearSampler,
    ReducedGaussianSampler, SamplingMode,
};

const WGS84_A: f64 = 6378137.0;
const WGS84_F: f64 = 1.0 / 298.257223563;

fn wgs84_e() -> f64 {
    (WGS84_F * (2.0 - WGS84_F)).sqrt()
}

#[test]
fn test_healpix_ring_and_nested_bitexact_roundtrip() {
    for nside in [1u64, 2, 4, 8, 16, 32] {
        let npix = 12 * nside * nside;
        for pix in 0..npix {
            let (lon_r, lat_r) = pix2ang_ring(nside, pix).expect("pix2ang_ring");
            let back_r = ang2pix_ring(nside, lon_r, lat_r).expect("ang2pix_ring");
            assert_eq!(back_r, pix, "ring mismatch for nside={nside}, pix={pix}");

            let (lon_n, lat_n) = pix2ang_nest(nside, pix).expect("pix2ang_nest");
            let back_n = ang2pix_nest(nside, lon_n, lat_n).expect("ang2pix_nest");
            assert_eq!(back_n, pix, "nest mismatch for nside={nside}, pix={pix}");
        }
    }

    // High-resolution strided + cap/pole/cap-boundary verification up to nside=1024.
    for nside in [64u64, 256, 1024] {
        let npix = 12 * nside * nside;
        let step = (npix / 257).max(1);
        let mut samples: Vec<u64> = (0..npix).step_by(step as usize).collect();
        let ncap = 2 * nside * (nside - 1);
        samples.extend([0, 1, 3, ncap.saturating_sub(1), ncap, npix / 2, npix - 1]);
        for pix in samples {
            let (lon_r, lat_r) = pix2ang_ring(nside, pix).expect("high nside ring");
            assert_eq!(ang2pix_ring(nside, lon_r, lat_r).expect("back r"), pix);
            let (lon_n, lat_n) = pix2ang_nest(nside, pix).expect("high nside nest");
            assert_eq!(ang2pix_nest(nside, lon_n, lat_n).expect("back n"), pix);
        }
        assert!(ang2pix_ring(nside, 45.0, 89.9999).expect("north pole") < 4);
        assert!(ang2pix_ring(nside, 215.0, -89.9999).expect("south pole") >= npix - 4);
    }

    // Reject non-power-of-two for nested ordering while accepting it for ring ordering.
    assert!(ang2pix_nest(3, 10.0, 20.0).is_err());
    assert!(ang2pix_ring(3, 10.0, 20.0).is_ok());
}

#[test]
fn test_builtin_projections_accuracy_and_domain_masks() {
    let cfg = RasterConfig::default();
    let e = wgs84_e();

    // 1. PlateCarree (central_longitude = 15)
    let pc = BuiltinProjection::from_name("plate_carree", &[15.0]).expect("pc");
    let (lon, lat) = pc.inverse(-15.0, 15.0, &cfg).expect("in bounds");
    assert!((lon - 0.0).abs() < 1e-12 && (lat - 15.0).abs() < 1e-12);
    assert!(pc.inverse(0.0, 91.0, &cfg).is_none());

    // 2. Mercator (exact Cartopy forward sample point: lon=120, lat=45, lon0=10)
    let merc =
        BuiltinProjection::from_name("mercator", &[10.0, 1.0, WGS84_A, e, 0.0, 0.0]).expect("merc");
    let (lon, lat) = merc
        .inverse(12245143.9873, 5591295.9186, &cfg)
        .expect("merc inv");
    assert!((lon - 120.0).abs() < 1e-5 && (lat - 45.0).abs() < 1e-5);

    // 3. NorthPolarStereo (lon0=20, lat_ts=71 -> lon=0, lat=15)
    let nps = BuiltinProjection::from_name(
        "north_polar_stereo",
        &[20.0, WGS84_A, e, 1.0, 71.0, 0.0, 0.0],
    )
    .expect("nps");
    let (lon, lat) = nps
        .inverse(-3251344.7237, -8932996.2113, &cfg)
        .expect("nps inv");
    assert!((lon - 0.0).abs() < 1e-5 && (lat - 15.0).abs() < 1e-5);

    // 4. SouthPolarStereo (lon0=-30, no lat_ts -> lon=0, lat=15)
    let sps = BuiltinProjection::from_name(
        "south_polar_stereo",
        &[-30.0, WGS84_A, e, 1.0, f64::NAN, 0.0, 0.0],
    )
    .expect("sps");
    let (lon, lat) = sps
        .inverse(8269999.6732, 14324059.6125, &cfg)
        .expect("sps inv");
    assert!((lon - 0.0).abs() < 1e-5 && (lat - 15.0).abs() < 1e-5);

    // 5. LambertConformal (lon0=-96, lat0=39, lat1=33, lat2=45 -> lon=0, lat=15)
    let lcc = BuiltinProjection::from_name(
        "lambert_conformal",
        &[-96.0, 39.0, 33.0, 45.0, WGS84_A, e, 0.0, 0.0],
    )
    .expect("lcc");
    let (lon, lat) = lcc
        .inverse(9184082.3518, 2638864.3341, &cfg)
        .expect("lcc inv");
    assert!((lon - 0.0).abs() < 1e-5 && (lat - 15.0).abs() < 1e-5);

    // 6. Robinson (lon0=180 -> lon=120, lat=45)
    let rob = BuiltinProjection::from_name("robinson", &[180.0, WGS84_A, 0.0, 0.0]).expect("rob");
    let (lon, lat) = rob
        .inverse(-5080209.284, 4805073.6467, &cfg)
        .expect("rob inv");
    assert!((lon - 120.0).abs() < 1e-4 && (lat - 45.0).abs() < 1e-4);
    assert!(rob.inverse(1.8e7, 0.0, &cfg).is_none());
    assert!(rob.inverse(0.0, 9.0e6, &cfg).is_none());

    // 7. Mollweide (lon0=0 -> lon=120, lat=45)
    let moll = BuiltinProjection::from_name("mollweide", &[0.0, WGS84_A, 0.0, 0.0]).expect("moll");
    let (lon, lat) = moll
        .inverse(9692429.8035, 5340244.9115, &cfg)
        .expect("moll inv");
    assert!((lon - 120.0).abs() < 1e-4 && (lat - 45.0).abs() < 1e-4);
    assert!(moll.inverse(1.9e7, 0.0, &cfg).is_none());

    // 8. Orthographic (lon0=110, lat0=30 -> lon=120, lat=45)
    let ortho =
        BuiltinProjection::from_name("orthographic", &[110.0, 30.0, WGS84_A, 0.0, 0.0, 0.0])
            .expect("ortho");
    let (lon, lat) = ortho
        .inverse(783157.4356, 1685042.0266, &cfg)
        .expect("ortho inv");
    assert!((lon - 120.0).abs() < 1e-4 && (lat - 45.0).abs() < 1e-4);
    assert!(ortho.inverse(7.0e6, 0.0, &cfg).is_none());
}

#[test]
fn test_rectilinear_sampler_wrapping_nonuniform_and_nan() {
    let mut cfg = RasterConfig::default();
    let lon = [0.0, 90.0, 180.0, 270.0];
    let lat = [60.0, 20.0, -30.0]; // descending & non-uniform
    let mut vals = vec![
        1.0,
        2.0,
        3.0,
        4.0, // lat=60
        10.0,
        20.0,
        30.0,
        40.0, // lat=20
        100.0,
        f64::NAN,
        300.0,
        400.0, // lat=-30
    ];
    let sampler = RectilinearSampler::new(&lon, &lat, &vals, &cfg).expect("rectilinear");
    // Antimeridian wrap: -179 deg wraps to +181 deg -> nearest is 180 (col 2), lat=22 -> lat 20 (row 1).
    let (v, cid) = sampler.sample(-179.0, 22.0, &cfg);
    assert_eq!(v, 30.0);
    assert_eq!(cid, 6);
    // NaN transparency
    let (v_nan, cid_nan) = sampler.sample(90.0, -30.0, &cfg);
    assert!(v_nan.is_nan() && cid_nan == -1);

    // Bilinear interpolation across cyclic seam between lon=270 (40.0) and lon=360/0 (10.0)
    cfg.sampling = SamplingMode::Bilinear;
    vals[9] = 200.0;
    let sampler_lin = RectilinearSampler::new(&lon, &lat, &vals, &cfg).expect("rectilinear lin");
    let (v_seam, _) = sampler_lin.sample(315.0, 20.0, &cfg);
    assert!((v_seam - 25.0).abs() < 1e-12);
}

#[test]
fn test_reduced_gaussian_asymmetric_rings_and_rasterize_helpers() {
    let cfg = RasterConfig::default();
    let pl = [4usize, 8, 6];
    let latitudes = [60.0, 0.0, -60.0];
    let mut values = Vec::new();
    for &c in &pl {
        for j in 0..c {
            values.push((c * 10 + j) as f64);
        }
    }
    let sampler =
        ReducedGaussianSampler::new(&values, &pl, &latitudes, 0.0, 360.0).expect("reduced_gg");
    let (v0, _) = sampler.sample(0.0, 58.0, &cfg);
    assert_eq!(v0, 40.0);
    let (v1, _) = sampler.sample(45.0, 0.0, &cfg);
    assert_eq!(v1, 81.0);

    // Rasterize with cell IDs + build_cell_edge_rgba + values_to_rgba
    let hp_vals: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let hp = HealpixSampler::new(&hp_vals, 1, HealpixOrdering::Ring).expect("hp1");
    let pc = BuiltinProjection::from_name("plate_carree", &[0.0]).expect("pc");
    let out = rasterize_projected(&pc, &hp, 16, 8, [-180.0, -90.0, 180.0, 90.0], true, &cfg)
        .expect("rasterize");
    assert_eq!(out.values.len(), 128);
    let cids = out.cell_ids.as_ref().expect("cell_ids");
    let edges = build_cell_edge_rgba(cids, 16, 8, [0, 0, 0, 255], &cfg).expect("edges");
    assert!(edges.chunks_exact(4).any(|px| px == [0, 0, 0, 255]));
    assert!(edges.chunks_exact(4).any(|px| px == [0, 0, 0, 0]));

    let lut = [0u8, 0, 255, 255, 255, 0, 0, 255];
    let rgba = values_to_rgba(&out.values, 0.0, 11.0, &lut, 1.0, &cfg).expect("rgba");
    assert_eq!(rgba.len(), 128 * 4);

    let grid_out = rasterize_lonlat_grid(&hp, &[0.0, f64::NAN], &[0.0, 0.0], 2, 1, true, &cfg)
        .expect("lonlat grid");
    assert!(grid_out.values[0].is_finite());
    assert!(grid_out.values[1].is_nan());
}

#[test]
fn test_projection_edge_cases_noncyclic_and_parallel_rgba() {
    let mut cfg = RasterConfig::default();
    let e = wgs84_e();

    // 1. Ellipsoidal Orthographic: reject exterior points beyond ellipsoidal limb while keeping interior
    let ortho_ellip =
        BuiltinProjection::from_name("orthographic", &[10.0, 0.0, WGS84_A, e, 0.0, 0.0])
            .expect("ortho_ellip");
    assert!(ortho_ellip
        .inverse(0.05 * WGS84_A, 0.997 * WGS84_A, &cfg)
        .is_none());
    let (olon, olat) = ortho_ellip.inverse(0.0, 0.0, &cfg).expect("ortho center");
    assert!((olon - 10.0).abs() < 1e-8 && olat.abs() < 1e-8);

    // 2. PolarStereographic with |lat_ts| == 90.0 falls back to polar formula without division by zero
    let nps90 = BuiltinProjection::from_name(
        "north_polar_stereo",
        &[20.0, WGS84_A, e, 1.0, 90.0, 0.0, 0.0],
    )
    .expect("nps90");
    let (_, nlat) = nps90.inverse(0.0, 0.0, &cfg).expect("nps90 pole");
    assert!((nlat - 90.0).abs() < 1e-8);

    let sps90 = BuiltinProjection::from_name(
        "south_polar_stereo",
        &[-20.0, WGS84_A, e, 1.0, -90.0, 0.0, 0.0],
    )
    .expect("sps90");
    let (_, slat) = sps90.inverse(0.0, 0.0, &cfg).expect("sps90 pole");
    assert!((slat + 90.0).abs() < 1e-8);

    // 3. Southern hemisphere & single-standard-parallel LambertConformal at center
    let lcc_south = BuiltinProjection::from_name(
        "lambert_conformal",
        &[135.0, -25.0, -18.0, -36.0, WGS84_A, e, 0.0, 0.0],
    )
    .expect("lcc_south");
    let (slon_c, slat_c) = lcc_south.inverse(0.0, 0.0, &cfg).expect("lcc_south center");
    assert!((slon_c - 135.0).abs() < 1e-6 && (slat_c + 25.0).abs() < 1e-6);

    let lcc_1sp = BuiltinProjection::from_name(
        "lambert_conformal",
        &[-100.0, 40.0, 45.0, 45.0, WGS84_A, e, 0.0, 0.0],
    )
    .expect("lcc_1sp");
    let (lon_1sp, lat_1sp) = lcc_1sp.inverse(0.0, 0.0, &cfg).expect("lcc_1sp center");
    assert!((lon_1sp + 100.0).abs() < 1e-6 && (lat_1sp - 40.0).abs() < 1e-6);

    // 4. Mercator with lat_ts = 30 deg -> k_0
    let phi_ts = 30.0_f64.to_radians();
    let s = e * phi_ts.sin();
    let k0 = phi_ts.cos() / (1.0 - s * s).sqrt();
    let merc_ts =
        BuiltinProjection::from_name("mercator", &[0.0, k0, WGS84_A, e, 0.0, 0.0]).expect("merc");
    let x_45 = k0 * WGS84_A * 45.0_f64.to_radians();
    let (mlon, mlat) = merc_ts.inverse(x_45, 0.0, &cfg).expect("merc ts");
    assert!((mlon - 45.0).abs() < 1e-6 && mlat.abs() < 1e-6);

    // 5. RectilinearSampler with cyclic_x = false: symmetric half-cell padding for Nearest, strict for Bilinear
    cfg.cyclic_x = false;
    cfg.sampling = SamplingMode::Nearest;
    let lon_nc = [10.0, 20.0, 30.0];
    let lat_nc = [-10.0, 0.0, 10.0];
    let vals_nc: Vec<f64> = (1..=9).map(|v| v as f64).collect();
    let s_nc = RectilinearSampler::new(&lon_nc, &lat_nc, &vals_nc, &cfg).expect("noncyclic");
    assert_eq!(s_nc.sample(6.0, 0.0, &cfg).0, 4.0);
    assert!(s_nc.sample(4.0, 0.0, &cfg).0.is_nan());
    assert!(s_nc.sample(36.0, 0.0, &cfg).0.is_nan());

    cfg.sampling = SamplingMode::Bilinear;
    let s_nc_lin = RectilinearSampler::new(&lon_nc, &lat_nc, &vals_nc, &cfg).expect("nc lin");
    assert!(s_nc_lin.sample(9.5, 0.0, &cfg).0.is_nan());
    assert!((s_nc_lin.sample(15.0, 0.0, &cfg).0 - 4.5).abs() < 1e-12);

    // 6. Parallel values_to_rgba path (>= 16384 pixels)
    let big_vals: Vec<f64> = (0..32_768)
        .map(|i| {
            if i % 97 == 0 {
                f64::NAN
            } else {
                (i % 100) as f64
            }
        })
        .collect();
    let lut = [0u8, 0, 255, 255, 255, 0, 0, 255];
    let big_rgba = values_to_rgba(&big_vals, 0.0, 99.0, &lut, 0.5, &cfg).expect("big rgba");
    assert_eq!(big_rgba.len(), 32_768 * 4);
    assert_eq!(big_rgba[3], 0);
    assert!(big_rgba[7] > 0);

    // 7. HEALPix i64::MAX overflow guard
    assert!(ang2pix_ring(1u64 << 30, 0.0, 0.0).is_err());
    assert!(pix2ang_nest(1u64 << 30, 0).is_err());
}
