//! DHKEM(X448, HKDF-SHA512) and primitive benchmarks.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use ed448_rs::hazmat;
use ed448_rs::x448_kem::{
    self, ENCAPSULATED_KEY_LENGTH, PUBLIC_KEY_LENGTH, SECRET_KEY_LENGTH, SHARED_SECRET_LENGTH,
};
use std::hint::black_box;

fn pattern<const N: usize>(mul: u8, add: u8) -> [u8; N] {
    core::array::from_fn(|i| (i as u8).wrapping_mul(mul).wrapping_add(add))
}

fn bench_kem(c: &mut Criterion) {
    let ikm_r: [u8; 56] = pattern(29, 3);
    let ikm_e: [u8; 56] = pattern(53, 7);

    let mut sk_r = [0u8; SECRET_KEY_LENGTH];
    let mut pk_r = [0u8; PUBLIC_KEY_LENGTH];
    x448_kem::keygen(&ikm_r, &mut sk_r, &mut pk_r).unwrap();
    let mut ss = [0u8; SHARED_SECRET_LENGTH];
    let mut enc = [0u8; ENCAPSULATED_KEY_LENGTH];
    x448_kem::encap(&pk_r, &ikm_e, &mut ss, &mut enc).unwrap();

    let mut g = c.benchmark_group("x448_kem");

    g.bench_function("keygen", |b| {
        let mut sk = [0u8; SECRET_KEY_LENGTH];
        let mut pk = [0u8; PUBLIC_KEY_LENGTH];
        b.iter(|| {
            x448_kem::keygen(black_box(&ikm_r), &mut sk, &mut pk).unwrap();
            black_box(&pk);
        })
    });

    g.bench_function("encap", |b| {
        let mut ss = [0u8; SHARED_SECRET_LENGTH];
        let mut enc = [0u8; ENCAPSULATED_KEY_LENGTH];
        b.iter(|| {
            x448_kem::encap(black_box(&pk_r), black_box(&ikm_e), &mut ss, &mut enc).unwrap();
            black_box((&ss, &enc));
        })
    });

    g.bench_function("decap", |b| {
        let mut ss = [0u8; SHARED_SECRET_LENGTH];
        b.iter(|| {
            x448_kem::decap(black_box(&enc), black_box(&sk_r), &mut ss).unwrap();
            black_box(&ss);
        })
    });

    g.finish();
}

fn bench_primitives(c: &mut Criterion) {
    let scalar: [u8; 56] = pattern(17, 1);
    let mut u = [0u8; 56];
    hazmat::x448_base(&pattern::<56>(91, 5), &mut u);

    let mut g = c.benchmark_group("x448");
    g.bench_function("x448", |b| {
        let mut out = [0u8; 56];
        b.iter(|| {
            hazmat::x448(black_box(&scalar), black_box(&u), &mut out);
            black_box(&out);
        })
    });
    g.bench_function("x448_base", |b| {
        let mut out = [0u8; 56];
        b.iter(|| {
            hazmat::x448_base(black_box(&scalar), &mut out);
            black_box(&out);
        })
    });
    g.finish();

    let data: [u8; 1024] = pattern(13, 9);
    let mut g = c.benchmark_group("hash");
    g.throughput(Throughput::Bytes(data.len() as u64));
    g.bench_function("shake256/1KiB->64B", |b| {
        let mut out = [0u8; 64];
        b.iter(|| {
            hazmat::shake256(&[black_box(&data[..])], &mut out);
            black_box(&out);
        })
    });
    g.bench_function("sha512/1KiB", |b| {
        let mut out = [0u8; 64];
        b.iter(|| {
            hazmat::sha512(&[black_box(&data[..])], &mut out);
            black_box(&out);
        })
    });
    g.finish();
}

criterion_group!(benches, bench_kem, bench_primitives);
criterion_main!(benches);
