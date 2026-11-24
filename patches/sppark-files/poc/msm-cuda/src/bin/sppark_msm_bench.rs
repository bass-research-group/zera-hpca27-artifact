include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../msm/bls377_msm_io.rs"
));

use msm_cuda::*;
use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let log_n: u32 = env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let trials: u32 = env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let check = env::var("CHECK").map(|s| s != "0").unwrap_or(true);
    let npoints = 1usize << log_n;
    eprintln!(
        "[sppark] BLS12-377 G1  n=2^{}={}  trials={}",
        log_n, npoints, trials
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
    let scalars_t = unsafe { std::mem::transmute::<&[_], &[BigInteger256]>(scalars.as_slice()) };

    let mut got = multi_scalar_mult_arkworks(points.as_slice(), scalars_t);
    eprintln!("warmup MSM done");

    let aff = got.into_affine();
    println!("result {}", affine_hex(&aff));
    if check {
        if aff != expected {
            eprintln!("SPPARK_MISMATCH expected {}", affine_hex(&expected));
            std::process::exit(1);
        }
        eprintln!("sppark_vs_expected,OK");
    }

    let t0 = Instant::now();
    for _ in 0..trials {
        got = multi_scalar_mult_arkworks(points.as_slice(), scalars_t);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / trials as f64;
    println!("sppark,{},1,{:.6},{:.6}", log_n, ms, ms);
    let _ = got;
}
