use ark_bls12_381::{Fr, G1Affine, G1Projective};
use ark_ec::msm::VariableBaseMSM;
use ark_ec::ProjectiveCurve;
use ark_ff::{BigInteger256, PrimeField};
use ark_std::UniformRand;
use msm_cuda::*;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use std::env;
use std::time::Instant;

fn affine_hex(p: &G1Affine) -> String {
    let mut s = String::new();
    for x in p.x.into_repr().as_ref() {
        s.push_str(&format!("{:016x}", x));
    }
    s.push('_');
    for y in p.y.into_repr().as_ref() {
        s.push_str(&format!("{:016x}", y));
    }
    s
}

fn main() {
    let log_n: u32 = env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let trials: u32 = env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let check = env::var("CHECK").map(|s| s != "0").unwrap_or(log_n <= 16);
    let npoints = 1usize << log_n;
    eprintln!(
        "[sppark] BLS12-381 G1  n=2^{}={}  trials={}",
        log_n, npoints, trials
    );

    let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
    let points = G1Projective::batch_normalization_into_affine(
        &(0..npoints)
            .map(|_| G1Projective::rand(&mut rng))
            .collect::<Vec<_>>(),
    );
    let scalars: Vec<Fr> = (0..npoints).map(|_| Fr::rand(&mut rng)).collect();
    let scalars_t = unsafe { std::mem::transmute::<&[_], &[BigInteger256]>(scalars.as_slice()) };

    let mut got = multi_scalar_mult_arkworks(points.as_slice(), scalars_t);
    eprintln!("warmup MSM done");
    let aff = got.into_affine();
    println!("result {}", affine_hex(&aff));
    if check {
        let expected = VariableBaseMSM::multi_scalar_mul(points.as_slice(), scalars_t).into_affine();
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
