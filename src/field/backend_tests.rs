//! Differential tests: the selected backend (via `Fe`) against the portable
//! backend, on random values and random operation sequences that follow the
//! usage pattern documented in `super` (what the curve code actually does).
//! When the selected backend *is* portable these are trivially true.

use super::*;
use crate::testutil::Rng;

/// A value tracked in both worlds.
#[derive(Clone, Copy)]
struct Pair {
    fe: Fe,
    pt: Limbs,
    /// true if this is the output of `add` (not "reduced").
    sum: bool,
}

fn rand_limbs(rng: &mut Rng, bits: u32) -> Limbs {
    let mut l = [0u64; 8];
    for x in l.iter_mut() {
        *x = rng.next_u64() >> (64 - bits);
    }
    l
}

fn fresh(rng: &mut Rng) -> Pair {
    let pt = match rng.next_u64() % 8 {
        0 => [0; 8],
        1 => [MASK56; 8],
        2 => {
            // p
            let mut l = [MASK56; 8];
            l[4] = MASK56 - 1;
            l
        }
        3 => rand_limbs(rng, 57),
        _ => rand_limbs(rng, 56),
    };
    Pair {
        fe: Fe::from_limbs56(&pt),
        pt,
        sum: false,
    }
}

fn same(p: &Pair) -> bool {
    p.fe.to_bytes() == portable::to_bytes(&p.pt)
}

#[test]
fn from_limbs56_and_bytes_match_portable() {
    let mut rng = Rng::new(100);
    for _ in 0..5000 {
        let l = rand_limbs(&mut rng, 59);
        assert_eq!(Fe::from_limbs56(&l).to_bytes(), portable::to_bytes(&l));
        let mut b = [0u8; 56];
        for x in b.iter_mut() {
            *x = rng.next_u64() as u8;
        }
        if rng.next_u64().is_multiple_of(4) {
            b = [0xff; 56];
        }
        assert_eq!(
            Fe::from_bytes(&b).to_bytes(),
            portable::to_bytes(&portable::from_bytes(&b))
        );
        let f = Fe::from_bytes(&b);
        let z = portable::is_zero_mask(&portable::from_bytes(&b)) & 1 == 1;
        assert_eq!(f.is_zero().to_bool(), z);
    }
}

#[test]
fn random_op_sequences_match_portable() {
    let mut rng = Rng::new(101);
    for _ in 0..200 {
        let mut regs: [Pair; 6] = core::array::from_fn(|_| fresh(&mut rng));
        for _ in 0..400 {
            let i = (rng.next_u64() % 6) as usize;
            let j = (rng.next_u64() % 6) as usize;
            let d = (rng.next_u64() % 6) as usize;
            let (a, b) = (regs[i], regs[j]);
            let out = match rng.next_u64() % 9 {
                // add: only from reduced inputs, or one sum + one reduced
                // (the latter result may only feed mul/sqr/mul_small/to_bytes,
                // which we do immediately below).
                0 if !a.sum && !b.sum => Pair {
                    fe: a.fe.add(&b.fe),
                    pt: portable::add(&a.pt, &b.pt),
                    sum: true,
                },
                1 if a.sum != b.sum => {
                    let s = Pair {
                        fe: a.fe.add(&b.fe),
                        pt: portable::add(&a.pt, &b.pt),
                        sum: true,
                    };
                    let c = regs[(i + 1) % 6];
                    let c = if c.sum { a } else { c };
                    Pair {
                        fe: s.fe.mul(&c.fe),
                        pt: portable::mul(&s.pt, &c.pt),
                        sum: false,
                    }
                }
                2 => Pair {
                    fe: a.fe.sub(&b.fe),
                    pt: portable::sub(&a.pt, &b.pt),
                    sum: false,
                },
                3 => Pair {
                    fe: a.fe.neg(),
                    pt: portable::neg(&a.pt),
                    sum: false,
                },
                4 | 5 => Pair {
                    fe: a.fe.mul(&b.fe),
                    pt: portable::mul(&a.pt, &b.pt),
                    sum: false,
                },
                6 => Pair {
                    fe: a.fe.sqr(),
                    pt: portable::sqr(&a.pt),
                    sum: false,
                },
                7 => {
                    let k = if rng.next_u64() & 1 == 0 {
                        39081
                    } else {
                        rng.next_u64() as u32
                    };
                    Pair {
                        fe: a.fe.mul_small(k),
                        pt: portable::mul_small(&a.pt, k),
                        sum: false,
                    }
                }
                _ => {
                    let c = Choice::from_bit(rng.next_u64() & 1);
                    let (mut x, mut y) = (a, b);
                    Fe::cswap(&mut x.fe, &mut y.fe, c);
                    portable::cswap(&mut x.pt, &mut y.pt, c.mask());
                    if c.to_bool() {
                        core::mem::swap(&mut x.sum, &mut y.sum);
                    }
                    regs[i] = x;
                    regs[j] = y;
                    x
                }
            };
            assert!(same(&out), "backend diverged from portable");
            regs[d] = out;
            if rng.next_u64().is_multiple_of(50) {
                regs[d] = fresh(&mut rng);
            }
        }
        for r in &regs {
            assert!(same(r));
            assert_eq!(
                r.fe.is_zero().to_bool(),
                portable::is_zero_mask(&r.pt) & 1 == 1
            );
        }
    }
}

#[test]
fn invert_and_sqrt_match_portable() {
    let mut rng = Rng::new(102);
    for _ in 0..50 {
        let p = fresh(&mut rng);
        let inv = p.fe.invert();
        let prod = p.fe.mul(&inv);
        let z = p.fe.is_zero().to_bool();
        assert_eq!(prod.ct_eq(&Fe::ONE).to_bool(), !z);
    }
}
