//! Ed448 benchmarks.

use criterion::{Criterion, criterion_group, criterion_main};
use ed448_rs::ed448::{
    self, PUBLIC_KEY_LENGTH, SECRET_KEY_LENGTH, SIGNATURE_LENGTH, SigningKey, VerifyingKey,
};
use std::hint::black_box;

fn seed() -> [u8; SECRET_KEY_LENGTH] {
    core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
}

fn bench_ed448(c: &mut Criterion) {
    let seed = seed();
    let msg32 = [0x42u8; 32];
    let msg1k = [0x17u8; 1024];
    let ctx: &[u8] = &[];

    let mut sk_out = [0u8; SECRET_KEY_LENGTH];
    let mut pk = [0u8; PUBLIC_KEY_LENGTH];
    ed448::keygen(&seed, &mut sk_out, &mut pk);
    let sk = SigningKey::from_bytes(&seed);
    let mut sig = [0u8; SIGNATURE_LENGTH];
    sk.sign(&msg32, ctx, &mut sig).unwrap();
    let vk = VerifyingKey::from_bytes(&pk).unwrap();

    let mut g = c.benchmark_group("ed448");

    g.bench_function("keygen", |b| {
        let mut sk_out = [0u8; SECRET_KEY_LENGTH];
        let mut pk_out = [0u8; PUBLIC_KEY_LENGTH];
        b.iter(|| {
            ed448::keygen(black_box(&seed), &mut sk_out, &mut pk_out);
            black_box(&pk_out);
        })
    });

    g.bench_function("SigningKey::from_bytes", |b| {
        b.iter(|| black_box(SigningKey::from_bytes(black_box(&seed))))
    });

    g.bench_function("SigningKey::sign/32B", |b| {
        let mut out = [0u8; SIGNATURE_LENGTH];
        b.iter(|| {
            sk.sign(black_box(&msg32), ctx, &mut out).unwrap();
            black_box(&out);
        })
    });

    g.bench_function("SigningKey::sign/1KiB", |b| {
        let mut out = [0u8; SIGNATURE_LENGTH];
        b.iter(|| {
            sk.sign(black_box(&msg1k), ctx, &mut out).unwrap();
            black_box(&out);
        })
    });

    g.bench_function("sign/32B", |b| {
        let mut out = [0u8; SIGNATURE_LENGTH];
        b.iter(|| {
            ed448::sign(black_box(&seed), black_box(&msg32), ctx, &mut out).unwrap();
            black_box(&out);
        })
    });

    g.bench_function("sign_ph/32B", |b| {
        let mut out = [0u8; SIGNATURE_LENGTH];
        b.iter(|| {
            ed448::sign_ph(black_box(&seed), black_box(&msg32), ctx, &mut out).unwrap();
            black_box(&out);
        })
    });

    g.bench_function("VerifyingKey::from_bytes", |b| {
        b.iter(|| black_box(VerifyingKey::from_bytes(black_box(&pk)).is_ok()))
    });

    g.bench_function("VerifyingKey::verify/32B", |b| {
        b.iter(|| black_box(vk.verify(black_box(&msg32), ctx, black_box(&sig)).is_ok()))
    });

    g.bench_function("verify/32B", |b| {
        b.iter(|| {
            black_box(
                ed448::verify(black_box(&pk), black_box(&msg32), ctx, black_box(&sig)).is_ok(),
            )
        })
    });

    g.finish();
}

criterion_group!(benches, bench_ed448);
criterion_main!(benches);
