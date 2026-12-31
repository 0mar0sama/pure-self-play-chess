//! Small self-contained RNG (SplitMix64 seeding + xoshiro256**).
//!
//! Python uses `random.Random` for move sampling and numpy's Dirichlet
//! (seeded from that RNG) for root noise. The exact random stream cannot
//! match Python's; the distributions are identical (uniform sampling with
//! the same weights, Dirichlet(alpha) root noise). This is a stream
//! difference, not a recipe difference: same distributions, different
//! draws. Flagged in README.

pub struct Rng {
    state: [u64; 4],
    normal_spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        let mut next = move || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Rng {
            state: [next(), next(), next(), next()],
            normal_spare: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let result = (s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in (0, 1] (never 0, for log/pow).
    fn next_f64_open(&mut self) -> f64 {
        1.0 - self.next_f64()
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn normal(&mut self) -> f64 {
        if let Some(v) = self.normal_spare.take() {
            return v;
        }
        // Box-Muller.
        let u1 = self.next_f64_open();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.normal_spare = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Gamma(alpha, 1) sample, Marsaglia-Tsang (with alpha<1 boost).
    pub fn gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let u = self.next_f64_open();
            return self.gamma(alpha + 1.0) * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.next_f64_open();
            if u < 1.0 - 0.0331 * x.powi(4) {
                return d * v;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Dirichlet(alpha) sample of length n (sums to 1), like numpy's.
    pub fn dirichlet(&mut self, alpha: f64, n: usize) -> Vec<f64> {
        let mut samples: Vec<f64> = (0..n).map(|_| self.gamma(alpha)).collect();
        let sum: f64 = samples.iter().sum();
        if sum > 0.0 {
            for s in &mut samples {
                *s /= sum;
            }
        } else if n > 0 {
            // Practically impossible; keep a valid distribution.
            for s in &mut samples {
                *s = 1.0 / n as f64;
            }
        }
        samples
    }

    /// Weighted choice, mirroring random.choices(weights=...) semantics.
    pub fn weighted_choice(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut pick = self.next_f64() * total;
        for (i, w) in weights.iter().enumerate() {
            pick -= w;
            if pick < 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirichlet_sums_to_one_and_mean_matches_alpha() {
        let mut rng = Rng::new(42);
        let n = 35;
        let trials = 4000;
        let mut mean = vec![0.0f64; n];
        for _ in 0..trials {
            let d = rng.dirichlet(0.3, n);
            let sum: f64 = d.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "sum {sum}");
            assert!(d.iter().all(|v| *v >= 0.0));
            for (m, v) in mean.iter_mut().zip(&d) {
                *m += v / trials as f64;
            }
        }
        // E[each] = 1/n; alpha=0.3 is sparse, allow generous tolerance.
        for m in mean {
            assert!((m - 1.0 / n as f64).abs() < 0.01, "mean {m}");
        }
    }

    #[test]
    fn gamma_mean_matches_alpha() {
        let mut rng = Rng::new(7);
        let trials = 20000;
        let mean: f64 = (0..trials).map(|_| rng.gamma(0.3)).sum::<f64>() / trials as f64;
        assert!((mean - 0.3).abs() < 0.02, "gamma mean {mean}");
    }

    #[test]
    fn weighted_choice_respects_weights() {
        let mut rng = Rng::new(1);
        let mut counts = [0usize; 3];
        for _ in 0..10000 {
            counts[rng.weighted_choice(&[0.5, 0.3, 0.2])] += 1;
        }
        assert!((counts[0] as f64 / 10000.0 - 0.5).abs() < 0.03);
        assert!((counts[2] as f64 / 10000.0 - 0.2).abs() < 0.03);
    }
}
