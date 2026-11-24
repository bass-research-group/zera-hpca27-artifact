use ark_bls12_377::{Fq, Fr, G1Affine};
use ark_ec::msm::VariableBaseMSM;
use ark_ec::{AffineCurve, ProjectiveCurve};
use ark_ff::{BigInteger256, BigInteger384, PrimeField};
use ark_std::UniformRand;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"B377MSM1";

fn write_u64s(w: &mut impl Write, limbs: &[u64]) {
    for &x in limbs {
        w.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn read_u64s<const N: usize>(r: &mut impl Read) -> [u64; N] {
    let mut out = [0u64; N];
    for i in 0..N {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).unwrap();
        out[i] = u64::from_le_bytes(b);
    }
    out
}

fn fq_from_limbs(limbs: [u64; 6]) -> Fq {
    Fq::from_repr(BigInteger384(limbs)).expect("invalid Fq")
}

fn fr_from_limbs(limbs: [u64; 4]) -> Fr {
    Fr::from_repr(BigInteger256(limbs)).expect("invalid Fr")
}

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

fn generate_unique(n: usize) -> (Vec<G1Affine>, Vec<Fr>) {
    let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
    let points = <ark_bls12_377::G1Projective as ProjectiveCurve>::batch_normalization_into_affine(
        &(0..n)
            .map(|_| ark_bls12_377::G1Projective::rand(&mut rng))
            .collect::<Vec<_>>(),
    );
    let scalars = (0..n).map(|_| Fr::rand(&mut rng)).collect();
    (points, scalars)
}

// Kept so Yrrid/sppark benches still compile; no longer tiles a tiny point set.
fn generate_fixed(n: usize) -> (Vec<G1Affine>, Vec<Fr>) {
    generate_unique(n)
}

fn dump_instance(path: &Path, n: usize) {
    let (points, scalars) = generate_unique(n);
    let with_expected = std::env::var("DUMP_EXPECTED")
        .map(|s| s != "0")
        .unwrap_or(n <= (1 << 16));
    let expected = if with_expected {
        VariableBaseMSM::multi_scalar_mul(
            points.as_slice(),
            unsafe { std::mem::transmute::<&[Fr], &[BigInteger256]>(scalars.as_slice()) },
        )
        .into_affine()
    } else {
        G1Affine::new(Fq::from(0u64), Fq::from(0u64), true)
    };
    let mut f = File::create(path).unwrap();
    f.write_all(MAGIC).unwrap();
    f.write_all(&(n as u64).to_le_bytes()).unwrap();
    for p in &points {
        write_u64s(&mut f, p.x.into_repr().as_ref());
        write_u64s(&mut f, p.y.into_repr().as_ref());
    }
    for s in &scalars {
        write_u64s(&mut f, s.into_repr().as_ref());
    }
    write_u64s(&mut f, expected.x.into_repr().as_ref());
    write_u64s(&mut f, expected.y.into_repr().as_ref());
    println!("dumped {} points to {}", n, path.display());
    println!("expected {}", affine_hex(&expected));
}

fn load_instance(path: &Path) -> (Vec<G1Affine>, Vec<Fr>, G1Affine) {
    let mut f = File::open(path).unwrap();
    let mut mag = [0u8; 8];
    f.read_exact(&mut mag).unwrap();
    assert_eq!(&mag, MAGIC, "bad MSM dump magic");
    let mut nb = [0u8; 8];
    f.read_exact(&mut nb).unwrap();
    let n = u64::from_le_bytes(nb) as usize;
    let mut points = Vec::with_capacity(n);
    for _ in 0..n {
        let x = fq_from_limbs(read_u64s(&mut f));
        let y = fq_from_limbs(read_u64s(&mut f));
        points.push(G1Affine::new(x, y, false));
    }
    let mut scalars = Vec::with_capacity(n);
    for _ in 0..n {
        scalars.push(fr_from_limbs(read_u64s(&mut f)));
    }
    let ex = fq_from_limbs(read_u64s(&mut f));
    let ey = fq_from_limbs(read_u64s(&mut f));
    let expected = G1Affine::new(ex, ey, false);
    (points, scalars, expected)
}
