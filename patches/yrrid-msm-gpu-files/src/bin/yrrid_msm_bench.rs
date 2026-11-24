include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../msm/bls377_msm_io.rs"
));

use blst_msm::*;
use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let log_n: u32 = env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let batches: usize = env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    let trials: u32 = env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let check = env::var("CHECK").map(|s| s != "0").unwrap_or(true);
    let npoints = 1usize << log_n;
    assert!(
        npoints % 65536 == 0,
        "Yrrid requires point count divisible by 65536 (min 2^16)"
    );
    assert_eq!(batches, 1, "cross-check dump is batch=1");

    eprintln!(
        "[yrrid] BLS12-377 G1  n=2^{}={}  batches={}  trials={}",
        log_n, npoints, batches, trials
    );

    let load_path = env::var("MSM_LOAD").ok().map(PathBuf::from);
    let (points, scalars, expected) = if let Some(p) = load_path {
        load_instance(&p)
    } else {
        let (pts, sc) = generate_fixed(npoints);
        let exp = VariableBaseMSM::multi_scalar_mul(
            pts.as_slice(),
            unsafe { std::mem::transmute::<&[_], &[BigInteger256]>(sc.as_slice()) },
        )
        .into_affine();
        (pts, sc, exp)
    };
    assert_eq!(points.len(), npoints);
    eprintln!("generated points/scalars");
    let mut context = multi_scalar_mult_init(points.as_slice());
    eprintln!("preprocess done");

    let scalars_t = unsafe { std::mem::transmute::<&[_], &[BigInteger256]>(scalars.as_slice()) };
    let mut results = multi_scalar_mult(&mut context, points.as_slice(), scalars_t);
    eprintln!("warmup MSM done");

    let got = results[0].into_affine();
    println!("result {}", affine_hex(&got));
    if check {
        if got != expected {
            eprintln!("YRRID_MISMATCH expected {}", affine_hex(&expected));
            std::process::exit(1);
        }
        eprintln!("yrrid_vs_expected,OK");
    }

    let t0 = Instant::now();
    for _ in 0..trials {
        results = multi_scalar_mult(&mut context, points.as_slice(), scalars_t);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / trials as f64;
    println!("yrrid,{},{},{:.6},{:.6}", log_n, batches, ms, ms / batches as f64);
    let _ = results;
}
