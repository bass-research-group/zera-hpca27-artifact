// Writes the shared BLS12-377 MSM inputs read by tab_msm.sh (msm_n<k>_unique.bin):
// 2^k points and scalars from ChaCha20 with a fixed seed, so every run
// produces the same files. Expected points are stored only for k <= 16
// (DUMP_EXPECTED=1 forces them); larger sizes are cross-checked by comparing
// the implementations' results instead.
//
//   msm_gen_inputs <out_dir> <k> [k ...]
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../msm/bls377_msm_io.rs"
));

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <out_dir> <log_n> [log_n ...]", args[0]);
        std::process::exit(1);
    }
    let dir = Path::new(&args[1]);
    std::fs::create_dir_all(dir).unwrap();
    for k in &args[2..] {
        let k: u32 = k.parse().expect("log_n");
        dump_instance(&dir.join(format!("msm_n{}_unique.bin", k)), 1usize << k);
    }
    // load_instance and generate_fixed are used by the benchmark binaries.
    let _ = (load_instance as fn(&Path) -> _, generate_fixed as fn(usize) -> _);
}
