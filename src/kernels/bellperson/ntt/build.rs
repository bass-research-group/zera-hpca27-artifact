fn main() {
    use blstrs::Scalar;
    use ec_gpu_gen::SourceBuilder;
    let source_builder = SourceBuilder::new().add_fft::<Scalar>();
    ec_gpu_gen::generate(&source_builder);
}
