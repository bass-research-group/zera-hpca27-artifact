fn main() {
    use blstrs::{Fp, G1Affine};
    use ec_gpu_gen::SourceBuilder;
    let source_builder = SourceBuilder::new().add_multiexp::<G1Affine, Fp>();
    ec_gpu_gen::generate(&source_builder);
}
