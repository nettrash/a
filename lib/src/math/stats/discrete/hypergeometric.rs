//! The hypergeometric distribution.

use core::marker::PhantomData;

use super::least;
use crate::math::special::Real;
use crate::math::special::dd::Dd;
use crate::math::special::gamma::kernels::expm1_of_dd;
use crate::math::stats::kernel::{exp, norm_isf, norm_quantile, prod};
use crate::math::stats::kernel_c::{
    COUNT_MAX, LN_2PI, SERIES_VARIANCE, count, dev0, ell, entropy_series, entropy_sum, guess,
    ln_of, ln1p, ratio, stirling, wide,
};
use crate::math::stats::{Discrete, Moments};

/// The hypergeometric distribution of the number of successes in `n` draws without replacement
/// from a population of `N` of which `K` are successes: on
/// `k = max(0, n + K − N), …, min(n, K)`, with the probabilities
/// `C(K, k) C(N − K, n − k)/C(N, n)`.
///
/// The parameters are integers, so the float type `T` of the probabilities is named with the
/// type (or comes from the use of a result): `Hypergeometric::<f64>::new(50, 5, 10)`.
///
/// A probability is in Loader's saddle-point form in double-double (see
/// [`Binomial`](super::Binomial)): with the four cells `k`, `K − k`, `n − k`, `N − K − n + k` of
/// the table and its margins, `e^E` where `E` is the `L` of the margins less `L(N)` and the `L`
/// of the cells, less the deviances of the cells about their expectations, which all are
/// `±(Kn − kN)/N`, an exact integer over `N`. So it holds for populations up to `2⁵³`.
///
/// The distribution functions are sums of probabilities, by the ratios of neighbours in
/// double-double from one probability: the tail on the side of `k` away from the mode is summed
/// outwards until its terms no longer count, and the other tail is its complement. A call costs
/// one probability and up to about ten standard deviations of terms (`10σ ≤ 2.5√N`), a few
/// nanoseconds each, with no cap: a tenth of a millisecond at `σ = 500`, some 30 ms at
/// `σ = 5·10⁵`, and a second at `σ = 1.6·10⁷` (a population of `4·10¹⁵`, half of it successes
/// and half of it drawn).
///
/// # Examples
///
/// ```
/// use a::math::stats::{Discrete, Hypergeometric, Moments};
///
/// // Ten draws from 50, of which 5 are marked.
/// let h = Hypergeometric::<f64>::new(50, 5, 10).unwrap();
/// assert!((h.pmf(1) - 0.43133719722856767).abs() < 1e-15);
/// assert!((h.cdf(1) - 0.7418999792331363).abs() < 1e-15);
/// assert!((h.cdf(1) + h.sf(1) - 1.0).abs() < 1e-15);
/// assert_eq!(h.quantile(0.5), Some(1));
/// assert_eq!(h.mean(), 1.0);
/// assert_eq!(h.pmf(6), 0.0);
/// // A population of 10¹⁵.
/// let big = Hypergeometric::<f64>::new(1_000_000_000_000_000, 400_000_000_000_000, 1_000_000);
/// assert!((big.unwrap().pmf(400_000) - 8.143373053507736e-4).abs() < 1e-18);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hypergeometric<T> {
    population: u64,
    successes: u64,
    draws: u64,
    float: PhantomData<T>,
}

impl<T: Real> Hypergeometric<T> {
    /// The distribution of the successes in `draws` draws from a population of `population` with
    /// `successes` successes, or `None` unless `successes ≤ population`,
    /// `draws ≤ population` and `population ≤ 2⁵³`.
    ///
    /// ```
    /// use a::math::stats::Hypergeometric;
    ///
    /// assert!(Hypergeometric::<f64>::new(50, 5, 10).is_some());
    /// assert!(Hypergeometric::<f64>::new(50, 51, 10).is_none());
    /// assert!(Hypergeometric::<f64>::new(50, 5, 51).is_none());
    /// ```
    pub fn new(population: u64, successes: u64, draws: u64) -> Option<Self> {
        (population <= COUNT_MAX && successes <= population && draws <= population).then_some(
            Self {
                population,
                successes,
                draws,
                float: PhantomData,
            },
        )
    }

    /// The size `N` of the population.
    ///
    /// ```
    /// use a::math::stats::Hypergeometric;
    ///
    /// assert_eq!(Hypergeometric::<f64>::new(50, 5, 10).unwrap().population(), 50);
    /// ```
    pub fn population(&self) -> u64 {
        self.population
    }

    /// The number `K` of successes in the population.
    ///
    /// ```
    /// use a::math::stats::Hypergeometric;
    ///
    /// assert_eq!(Hypergeometric::<f64>::new(50, 5, 10).unwrap().successes(), 5);
    /// ```
    pub fn successes(&self) -> u64 {
        self.successes
    }

    /// The number `n` of draws.
    ///
    /// ```
    /// use a::math::stats::Hypergeometric;
    ///
    /// assert_eq!(Hypergeometric::<f64>::new(50, 5, 10).unwrap().draws(), 10);
    /// ```
    pub fn draws(&self) -> u64 {
        self.draws
    }

    /// `(N, K, n)`.
    #[inline]
    fn parts(&self) -> (u64, u64, u64) {
        (self.population, self.successes, self.draws)
    }

    /// The ends of the support.
    #[inline]
    fn support(&self) -> (i64, i64) {
        let (nn, kk, n) = self.parts();
        ((n + kk).saturating_sub(nn) as i64, n.min(kk) as i64)
    }

    /// The mode `⌊(n + 1)(K + 1)/(N + 2)⌋`.
    #[inline]
    fn mode(&self) -> i64 {
        let (nn, kk, n) = self.parts();
        let (lo, hi) = self.support();
        let m = (n as u128 + 1) * (kk as u128 + 1) / (nn as u128 + 2);
        (m as i64).clamp(lo, hi)
    }

    /// The logarithm of the probability of a `k` of the support, which has more than one point.
    fn ln_pmf_dd(&self, k: u64) -> Dd {
        let (nn, kk, n) = self.parts();
        let (m, rest) = (nn - kk, nn - n);
        // The cells of the table.
        let cells = [k, kk - k, n - k, rest + k - kk];
        let nd = count(nn);
        // The expected cells Kn/N, K(N − n)/N, (N − K)n/N, (N − K)(N − n)/N, and the deviation
        // d = (Kn − kN)/N of the first, which is that of the last and the negative of the others'.
        let expected = |a: u64, b: u64| wide(a as u128 * b as u128).div(nd);
        let x = [
            expected(kk, n),
            expected(kk, rest),
            expected(m, n),
            expected(m, rest),
        ];
        let (pos, neg) = (kk as u128 * n as u128, k as u128 * nn as u128);
        let d = if pos >= neg {
            wide(pos - neg).div(nd)
        } else {
            wide(neg - pos).div(nd).neg()
        };
        let mut e = Dd::new(0.0);
        for (i, (&c, &x)) in cells.iter().zip(&x).enumerate() {
            let d = if i == 0 || i == 3 { d } else { d.neg() };
            e = e.sub(dev0(c as f64, x, d));
        }
        // The L of the margins less that of N and of the cells.
        if let Some(i) = cells.iter().position(|&c| c == 0) {
            // An empty cell: the cells beside it are their margins, and what is left is the
            // other margin of each side and the cell opposite, o = r + c − N.
            let (r, c) = [(m, rest), (m, n), (kk, rest), (kk, n)][i];
            let o = cells[3 - i];
            let pair = ell(count(r)).add(ell(count(c))).sub(ell(nd));
            if o == 0 {
                return e.add(pair);
            }
            // rc/(No) = 1 + (N − r)(N − c)/(No): near 1 where the probability is.
            let t = wide((nn - r) as u128 * (nn - c) as u128).div(prod(nn as f64, o as f64));
            let s = stirling(count(r))
                .add(stirling(count(c)))
                .sub(stirling(nd))
                .sub(stirling(count(o)));
            return e.add(ln1p(t).mul_f64(0.5)).add(s);
        }
        let mut l = ln_of(count(kk))
            .add(ln_of(count(m)))
            .add(ln_of(count(n)))
            .add(ln_of(count(rest)))
            .sub(ln_of(nd))
            .sub(LN_2PI);
        let mut s = stirling(count(kk))
            .add(stirling(count(m)))
            .add(stirling(count(n)))
            .add(stirling(count(rest)))
            .sub(stirling(nd));
        for c in cells {
            l = l.sub(ln_of(count(c)));
            s = s.sub(stirling(count(c)));
        }
        e.add(l.mul_f64(0.5)).add(s)
    }

    /// `p(k + 1)/p(k) = (K − k)(n − k)/((k + 1)(N − K − n + k + 1))`.
    #[inline]
    fn up(&self, k: i64) -> Dd {
        let (nn, kk, n) = self.parts();
        let k = k as u64;
        prod((kk - k) as f64, (n - k) as f64)
            .div(prod((k + 1) as f64, (nn + k + 1 - kk - n) as f64))
    }

    /// `p(k − 1)/p(k) = k(N − K − n + k)/((K − k + 1)(n − k + 1))`.
    #[inline]
    fn down(&self, k: i64) -> Dd {
        let (nn, kk, n) = self.parts();
        let k = k as u64;
        prod(k as f64, (nn + k - kk - n) as f64).div(prod((kk - k + 1) as f64, (n - k + 1) as f64))
    }

    /// The logarithm of `P(X ≥ k)` (`upwards`) or of `P(X ≤ k)`, for a `k` of the support on
    /// that side of the mode: `ln p(k)` and the logarithm of the sum of the ratios outwards,
    /// which fall, up to the end of the support or to where what is left, bounded by the
    /// geometric series of the last ratio, is below `2⁻⁶⁴` of the sum.
    fn ln_tail(&self, k: i64, upwards: bool) -> Dd {
        let (lo, hi) = self.support();
        let mut sum = Dd::new(1.0);
        let mut term = Dd::new(1.0);
        let mut j = k;
        while if upwards { j < hi } else { j > lo } {
            let r = if upwards { self.up(j) } else { self.down(j) };
            term = term.mul(r);
            sum = sum.add(term);
            j += if upwards { 1 } else { -1 };
            if r.hi < 1.0 && term.hi < (1.0 - r.hi) * 5.4e-20 * sum.hi {
                break;
            }
        }
        self.ln_pmf_dd(k as u64).add(ln_of(sum))
    }

    #[inline]
    fn cdf_f64(&self, k: i64) -> f64 {
        let (lo, hi) = self.support();
        if k < lo {
            0.0
        } else if k >= hi {
            1.0
        } else if k < self.mode() {
            exp(self.ln_tail(k, false))
        } else {
            complement(self.ln_tail(k + 1, true))
        }
    }

    #[inline]
    fn sf_f64(&self, k: i64) -> f64 {
        let (lo, hi) = self.support();
        if k < lo {
            1.0
        } else if k >= hi {
            0.0
        } else if k < self.mode() {
            complement(self.ln_tail(k, false))
        } else {
            exp(self.ln_tail(k + 1, true))
        }
    }

    /// The mean `nK/N` and the variance `nK(N − K)(N − n)/(N²(N − 1))`, for `N ≥ 2`.
    #[inline]
    fn mean_variance(&self) -> (Dd, Dd) {
        let (nn, kk, n) = self.parts();
        let nd = count(nn);
        let mean = wide(n as u128 * kk as u128).div(nd);
        let v = mean
            .mul(wide((nn - kk) as u128 * (nn - n) as u128))
            .div(nd.mul(count(nn - 1)));
        (mean, v)
    }

    /// The probability of the upper of the two points of a support of two.
    #[inline]
    fn upper(&self) -> Dd {
        self.mean_variance().0.add_f64(-(self.support().0 as f64))
    }

    /// The skewness, for a positive variance:
    /// `(N − 2K)(N − 2n)√(N − 1)/((N − 2)√(nK(N − K)(N − n)))`, and that of a Bernoulli trial
    /// where the support has two points (which is every case of `N ≤ 3`).
    #[inline]
    fn skewness_f64(&self) -> f64 {
        let (nn, kk, n) = self.parts();
        let (lo, hi) = self.support();
        if hi - lo == 1 {
            let p = self.upper();
            let q = p.neg().add_f64(1.0);
            return ratio(q.sub(p), p.mul(q).sqrt());
        }
        let signed = |a: i64| {
            let v = count(a.unsigned_abs());
            if a < 0 { v.neg() } else { v }
        };
        let num = signed(nn as i64 - 2 * kk as i64)
            .mul(signed(nn as i64 - 2 * n as i64))
            .mul(count(nn - 1).sqrt());
        let den = wide(n as u128 * kk as u128)
            .mul(wide((nn - kk) as u128 * (nn - n) as u128))
            .sqrt()
            .mul(count(nn - 2));
        ratio(num, den)
    }

    /// The excess kurtosis, for a positive variance:
    /// `((N − 1)N²(N(N + 1) − 6K(N − K) − 6n(N − n)) + 6nK(N − K)(N − n)(5N − 6))` over
    /// `nK(N − K)(N − n)(N − 2)(N − 3)`, and that of a Bernoulli trial where the support has two
    /// points.
    #[inline]
    fn kurtosis_f64(&self) -> f64 {
        let (nn, kk, n) = self.parts();
        let (lo, hi) = self.support();
        if hi - lo == 1 {
            let p = self.upper();
            let v = p.mul(p.neg().add_f64(1.0));
            return ratio(v.mul_f64(-6.0).add_f64(1.0), v);
        }
        // N(N + 1) − 6K(N − K) − 6n(N − n), an exact integer.
        let a = nn as i128 * (nn as i128 + 1)
            - 6 * (kk as i128 * (nn - kk) as i128)
            - 6 * (n as i128 * (nn - n) as i128);
        let ad = wide(a.unsigned_abs());
        let ad = if a < 0 { ad.neg() } else { ad };
        let nd = count(nn);
        let prod4 = wide(n as u128 * kk as u128).mul(wide((nn - kk) as u128 * (nn - n) as u128));
        let num = count(nn - 1)
            .mul(nd)
            .mul(nd)
            .mul(ad)
            .add(prod4.mul(wide(6 * (5 * nn as u128 - 6))));
        let den = prod4.mul(count(nn - 2)).mul(count(nn - 3));
        ratio(num, den)
    }

    /// A first guess of a quantile from the normal one `z`.
    #[inline]
    fn guess(&self, z: f64) -> i64 {
        let (lo, hi) = self.support();
        let (m, v) = self.mean_variance();
        guess(m.hi, v.hi.sqrt(), self.skewness_f64(), z, lo, hi)
    }
}

/// `1 − e^v` of the logarithm `v ≤ 0` of a tail.
#[inline]
fn complement(v: Dd) -> f64 {
    if v.hi < -50.0 {
        // 1 − e^(−50) is 1 to the last bit.
        1.0
    } else {
        -expm1_of_dd(v).value()
    }
}

impl<T: Real> Discrete<T> for Hypergeometric<T> {
    fn pmf(&self, k: i64) -> T {
        let (lo, hi) = self.support();
        T::from_f64(if k < lo || k > hi {
            0.0
        } else if lo == hi {
            1.0
        } else {
            exp(self.ln_pmf_dd(k as u64))
        })
    }

    fn ln_pmf(&self, k: i64) -> T {
        let (lo, hi) = self.support();
        T::from_f64(if k < lo || k > hi {
            f64::NEG_INFINITY
        } else if lo == hi {
            0.0
        } else {
            self.ln_pmf_dd(k as u64).value()
        })
    }

    /// The sum of the probabilities up to `k`, or the complement of the sum of those above.
    fn cdf(&self, k: i64) -> T {
        T::from_f64(self.cdf_f64(k))
    }

    /// The sum of the probabilities above `k`, or the complement of the sum of those up to it.
    fn sf(&self, k: i64) -> T {
        T::from_f64(self.sf_f64(k))
    }

    fn quantile(&self, p: T) -> Option<i64> {
        let p = p.to_f64();
        if !(0.0..=1.0).contains(&p) {
            return None;
        }
        let (lo, hi) = self.support();
        if p == 0.0 || p == 1.0 || lo == hi {
            // The ends of the support.
            return Some(if p == 0.0 { lo } else { hi });
        }
        let reached = |k: i64| T::from_f64(self.cdf_f64(k)).to_f64() >= p;
        least(lo, hi, self.guess(norm_quantile(p).value()), reached)
    }

    fn isf(&self, q: T) -> Option<i64> {
        let q = q.to_f64();
        if !(0.0..=1.0).contains(&q) {
            return None;
        }
        let (lo, hi) = self.support();
        if q == 0.0 || q == 1.0 || lo == hi {
            return Some(if q == 1.0 { lo } else { hi });
        }
        let reached = |k: i64| T::from_f64(self.sf_f64(k)).to_f64() <= q;
        least(lo, hi, self.guess(norm_isf(q).value()), reached)
    }
}

impl<T: Real> Moments<T> for Hypergeometric<T> {
    /// `nK/N`.
    fn mean(&self) -> T {
        let (nn, kk, n) = self.parts();
        T::from_f64(if nn == 0 {
            0.0
        } else {
            wide(n as u128 * kk as u128).div(count(nn)).value()
        })
    }

    /// `nK(N − K)(N − n)/(N²(N − 1))`.
    fn variance(&self) -> T {
        T::from_f64(if self.population < 2 {
            0.0
        } else {
            self.mean_variance().1.value()
        })
    }

    /// `(N − 2K)(N − 2n)√(N − 1)/((N − 2)√(nK(N − K)(N − n)))`; NaN where the variance is 0.
    fn skewness(&self) -> T {
        let (lo, hi) = self.support();
        if lo == hi {
            return T::NAN;
        }
        T::from_f64(self.skewness_f64())
    }

    /// The excess kurtosis,
    /// `((N − 1)N²(N(N + 1) − 6K(N − K) − 6n(N − n)) + 6nK(N − K)(N − n)(5N − 6))` over
    /// `nK(N − K)(N − n)(N − 2)(N − 3)`; NaN where the variance is 0.
    fn kurtosis(&self) -> T {
        let (lo, hi) = self.support();
        if lo == hi {
            return T::NAN;
        }
        T::from_f64(self.kurtosis_f64())
    }

    /// `−Σ p ln p`: the sum itself, in double-double, from the ratios of neighbouring
    /// probabilities outwards from the mode, below a variance of `2.5·10⁵`; from there the
    /// Edgeworth series of [`Binomial`](super::Binomial)'s entropy.
    fn entropy(&self) -> T {
        let (lo, hi) = self.support();
        if lo == hi {
            return T::ZERO;
        }
        let v = self.mean_variance().1;
        if v.hi >= SERIES_VARIANCE {
            return T::from_f64(entropy_series(v, self.skewness_f64(), self.kurtosis_f64()));
        }
        T::from_f64(entropy_sum(
            self.mode(),
            lo,
            hi,
            |k| self.up(k),
            |k| self.down(k),
            u64::MAX,
        ))
    }
}

use crate::math::random::Rng;
use crate::math::stats::{Sample, sampler_d};

/// A draw is that of the problem's smallest form (the rarer kind counted among the smaller of
/// the sample and what it leaves, the two exchanged so that the first is the smaller), mapped
/// back at the end:
///
/// * a mean below 10 there: inversion (HIN), one uniform number and about a mean of steps;
/// * from 10: HRUA of Stadlober (1990), the ratio of uniforms, two uniform numbers a trial and a
///   bounded number of trials, for every population up to `2⁵³`.
///
/// Nothing is drawn where all the probability is at one point. The draws of a seed are the same
/// on every platform: see [`Sample`].
///
/// # Examples
///
/// ```
/// use a::math::random::Xoshiro256;
/// use a::math::stats::{Hypergeometric, Sample};
///
/// let mut rng = Xoshiro256::new(11);
/// // Thirteen cards from a deck: the hearts among them.
/// let hearts = Hypergeometric::<f64>::new(52, 13, 13).unwrap();
/// let mean = (0..10_000).map(|_| hearts.sample(&mut rng)).sum::<i64>() as f64 / 1e4;
/// assert!((mean - 3.25).abs() < 0.06);
/// // A population of 2⁵³, half of it marked and half of it drawn.
/// let big = Hypergeometric::<f64>::new(1 << 53, 1 << 52, 1 << 52).unwrap();
/// let k = big.sample(&mut rng);
/// assert!((k - (1i64 << 51)).abs() < 1 << 30);
/// ```
impl<T: Real> Sample for Hypergeometric<T> {
    type Value = i64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i64 {
        sampler_d::hypergeometric(rng, self.population, self.successes, self.draws)
    }
}
