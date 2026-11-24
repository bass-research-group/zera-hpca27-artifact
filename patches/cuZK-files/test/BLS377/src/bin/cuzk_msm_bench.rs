#[cfg(feature = "bls12_381")]
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../msm/bls381_msm_io.rs"
));
#[cfg(not(feature = "bls12_381"))]
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../msm/bls377_msm_io.rs"
));

use blst_msm::*;
use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn as_bigint(scalars: &[Fr]) -> &[BigInteger256] {
    unsafe { std::mem::transmute(scalars) }
}

fn main() {
    let log_n: usize = env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let trials: u32 = env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let n = 1usize << log_n;
    let dump_path = env::var("MSM_DUMP").ok().map(PathBuf::from);
    let load_path = env::var("MSM_LOAD").ok().map(PathBuf::from);
    let check = env::var("CHECK").ok().map(|s| s != "0").unwrap_or(true);

    if let Some(p) = dump_path {
        dump_instance(&p, n);
        return;
    }

    #[cfg(feature = "bls12_381")]
    println!("[cuzk] BLS12-381 G1  n=2^{}={}  trials={}", log_n, n, trials);
    #[cfg(not(feature = "bls12_381"))]
    println!("[cuzk] BLS12-377 G1  n=2^{}={}  trials={}", log_n, n, trials);

    let (points, scalars, expected) = if let Some(p) = load_path {
        load_instance(&p)
    } else {
        let (pts, sc) = generate_unique(n);
        let exp = if check {
            VariableBaseMSM::multi_scalar_mul(pts.as_slice(), as_bigint(&sc)).into_affine()
        } else {
            G1Affine::new(Fq::from(0u64), Fq::from(0u64), true)
        };
        (pts, sc, exp)
    };
    assert_eq!(points.len(), n);

    let t_init = Instant::now();
    let mut context = multi_scalar_mult_init(points.as_slice());
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
    println!("cuzk_init,{:.6}", init_ms);

    let scalars_bi = as_bigint(&scalars);
    for _ in 0..3 {
        let _ = multi_scalar_mult(&mut context, points.as_slice(), scalars_bi);
    }
    println!("warmup MSM done");

    let start = Instant::now();
    let mut last = None;
    for _ in 0..trials {
        last = Some(multi_scalar_mult(&mut context, points.as_slice(), scalars_bi));
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(trials);
    println!("cuzk,{},1,{:.6}", log_n, ms);
    println!("cuzk_oneshot,{:.6}", init_ms + ms);

    let gpu = last.unwrap()[0].into_affine();
    println!("result {}", affine_hex(&gpu));
    if check {
        if gpu != expected {
            eprintln!("CUZK_MISMATCH expected {}", affine_hex(&expected));
            std::process::exit(1);
        }
        println!("match expected: yes");
    }
}
