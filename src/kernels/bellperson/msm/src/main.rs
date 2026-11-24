use blstrs::{G1Affine, G1Projective, Scalar};
use ec_gpu_gen::multiexp::MultiexpKernel;
use ec_gpu_gen::rust_gpu_tools::Device;
use ff::{Field, PrimeField};
use group::{Curve, Group};
use rand::thread_rng;
use std::env;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let log_n: u32 = env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let trials: u32 = env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let n = 1usize << log_n;
    eprintln!("[bellperson] BLS12-381 G1 GPU MSM n=2^{}={} trials={}", log_n, n, trials);

    let mut rng = thread_rng();
    let bases: Vec<G1Affine> = (0..n)
        .map(|_| G1Projective::random(&mut rng).to_affine())
        .collect();
    let exponents: Vec<_> = (0..n)
        .map(|_| Scalar::random(&mut rng).to_repr())
        .collect();
    let bases = Arc::new(bases);
    let exponents = Arc::new(exponents);

    let devices = Device::all();
    if devices.is_empty() {
        eprintln!("no GPU");
        std::process::exit(1);
    }
    let programs = devices
        .iter()
        .map(|device| ec_gpu_gen::program!(device))
        .collect::<Result<Vec<_>, _>>()
        .expect("programs");
    let mut kern = MultiexpKernel::<G1Affine>::create(programs, &devices)
        .expect("create multiexp kernel");
    let worker = ec_gpu_gen::threadpool::Worker::new();

    kern.multiexp(&worker, bases.clone(), exponents.clone(), 0)
        .expect("warmup");

    let t0 = Instant::now();
    let mut acc = G1Projective::identity();
    for _ in 0..trials {
        acc = kern
            .multiexp(&worker, bases.clone(), exponents.clone(), 0)
            .expect("msm");
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(trials);
    let _ = acc.to_affine();
    println!("bellperson,{},1,{:.6},{:.6}", log_n, ms, ms);
}
