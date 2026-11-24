// "sppark CPU" MSM column (BLS12-377 G1, Weierstrass): the CPU MSM available in the
// sppark msm-cuda PoC setup, i.e. arkworks ark-ec 0.3 VariableBaseMSM::multi_scalar_mul
// with the "parallel" feature (rayon, all cores; set RAYON_NUM_THREADS to limit).
// This is the call sppark_msm_bench.rs uses as its CPU reference; the paper's values
// (170.1 / 358.1 / 723.5 ms at 2^18..2^20) are believed to be this timing.
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../msm/bls377_msm_io.rs"
));

use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let log_n: u32 = env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let trials: u32 = env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let npoints = 1usize << log_n;
    eprintln!("[sppark-cpu / arkworks] BLS12-377 G1  n=2^{}={}  trials={}", log_n, npoints, trials);

    let (points, scalars) = if let Some(p) = env::var("MSM_LOAD").ok().map(PathBuf::from) {
        let (pts, sc, _) = load_instance(&p);
        (pts, sc)
    } else {
        generate_fixed(npoints)
    };
    assert_eq!(points.len(), npoints);
    let scalars_t = unsafe { std::mem::transmute::<&[_], &[BigInteger256]>(scalars.as_slice()) };

    let mut got = VariableBaseMSM::multi_scalar_mul(points.as_slice(), scalars_t); // warm-up
    println!("result {}", affine_hex(&got.into_affine()));

    let t0 = Instant::now();
    for _ in 0..trials {
        got = VariableBaseMSM::multi_scalar_mul(points.as_slice(), scalars_t);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / trials as f64;
    println!("sppark,{},1,{:.6},{:.6}", log_n, ms, ms);
    let _ = got;
}
