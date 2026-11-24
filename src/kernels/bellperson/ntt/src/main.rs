use blstrs::Scalar;
use ec_gpu_gen::fft::FftKernel;
use ec_gpu_gen::rust_gpu_tools::Device;
use ff::{Field, PrimeField};
use std::env;
use std::time::Instant;

fn omega(log_n: u32) -> Scalar {
    Scalar::ROOT_OF_UNITY.pow_vartime([1u64 << (Scalar::S - log_n)])
}

fn main() {
    let log_n: u32 = env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(18);
    let batch: usize = env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let trials: u32 = env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(20);
    let n = 1usize << log_n;
    eprintln!(
        "[bellperson] BLS12-381 Fr GPU FFT  n=2^{}={}  batch={}  trials={}",
        log_n, n, batch, trials
    );

    let devices = Device::all();
    if devices.is_empty() {
        eprintln!("no GPU devices");
        std::process::exit(1);
    }
    let programs = devices
        .iter()
        .map(|device| ec_gpu_gen::program!(device))
        .collect::<Result<Vec<_>, _>>()
        .expect("create programs");
    let mut kern = FftKernel::<Scalar>::create(programs).expect("fft kernel");

    let mut rng = rand::thread_rng();
    let mut polys: Vec<Vec<Scalar>> = (0..batch)
        .map(|_| (0..n).map(|_| Scalar::random(&mut rng)).collect())
        .collect();
    let w = omega(log_n);
    let omegas: Vec<Scalar> = vec![w; batch];
    let logs: Vec<u32> = vec![log_n; batch];

    let mut refs: Vec<&mut [Scalar]> = polys.iter_mut().map(|p| p.as_mut_slice()).collect();
    kern.radix_fft_many(&mut refs, &omegas, &logs)
        .expect("warmup fft");

    let t0 = Instant::now();
    for _ in 0..trials {
        let mut refs: Vec<&mut [Scalar]> = polys.iter_mut().map(|p| p.as_mut_slice()).collect();
        kern.radix_fft_many(&mut refs, &omegas, &logs)
            .expect("fft");
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(trials);
    println!("bellperson,{},{},{:.6},{:.6}", log_n, batch, ms, ms / batch as f64);
}
