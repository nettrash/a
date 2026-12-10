//! The real branches of the Lambert W function.
//!
//! Near the branch point `−1/e` both branches are polynomials in `p = √(2(1 + e·x))` (`p ≥ 0` for
//! `W₀`, `p ≤ 0` for `W₋₁`), with `1 + e·x` computed without the cancellation (`e` as a
//! double-double), for `|p| ≤ 0.66` (`x ≤ −0.29`); `W₋₁` goes on to `x = −0.2` with a polynomial
//! in `s = √(2(−ln(−x) − 1))`, `s = √(−2 ln(1 − q))` a double-double from `q = 1 + e·x` as one.
//! These pieces are full precision (each polynomial's first two terms a double-double, the
//! argument's low part through the slope). Elsewhere a starting value good to
//! `3·10⁻⁷` (a polynomial in `p` or in `s`, or the asymptotic series in `ln |x|`) and
//! one step of Halley's iteration, with the residual `w eʷ − x` from a double-double `eʷ`, give
//! full precision; for `W₀` past 3 to `ln x = 40` a starting value good to `6.1·10⁻¹⁰` (one of
//! twenty polynomials of degree 7 in `ln x`, picked by a table index, not a branch) and one step
//! of Newton's iteration, with the same residual; for `|w| > 40`, where `eʷ` would leave the
//! range, one step of Fritsch's iteration of the fourth order instead. The polynomials are
//! minimax fits (Remez exchange, mpmath) made for this crate, those of `W₀` past 3 Chebyshev
//! interpolants (mpmath at 40 digits).
//!
//! The tables are printed by `zeta/gen_lambert.py` (with `zeta/gen_fit.py`).

use super::dd::Dd;
use super::zeta::util::{
    exp_parts, horner, ln_dd, mla_exact, poly_tail, residual, scale, two_prod, two_sum,
};
use super::{Real, via};
use core::f64::consts::LN_2;

// The fits: `Σ c[k] (t − t₀)ᵏ` of the variable `t` of the piece, `c[0] + C_LO` for the pieces of
// full precision.
// BRANCH_MID: [-0.3, 0.3] about 0, degree 16, error 4.59e-18 (f64 coefficients 1.83e-17)
const BRANCH_MID: [f64; 17] = [
    -1.0,
    0.9999999999999998,
    -0.3333333333333338,
    0.1527777777779156,
    -0.07962962962956947,
    0.04450231479342748,
    -0.02598471487283059,
    0.015635634020265073,
    -0.009616892428821891,
    0.006014488471830462,
    -0.00381127541061019,
    0.0024420181460291152,
    -0.0015775083620373032,
    0.0010128399260394443,
    -0.000664354441044343,
    0.0005249233054953356,
    -0.0003442079224192346,
];
const BRANCH_MID_LO: f64 = 4.608392740013044e-19;
// BRANCH_W0: [0.3, 0.66] about 0.48, degree 12, error 2.08e-18 (f64 coefficients 2.75e-17)
const BRANCH_W0: [f64; 13] = [
    -0.5832440099410049,
    0.7592146152985498,
    -0.1888948072723319,
    0.06457176542498401,
    -0.025103625938531646,
    0.010466233976472106,
    -0.004559621161779536,
    0.0020472656938001956,
    -0.0009396696863855495,
    0.00043848291945426914,
    -0.00020740300608587317,
    0.00010162895077935559,
    -4.87071055773107e-05,
];
const BRANCH_W0_LO: f64 = -1.429652323156203e-17;
// BRANCH_WM1: [-0.66, -0.3] about -0.48, degree 15, error 5.95e-18 (f64 coefficients 8.44e-17)
const BRANCH_WM1: [f64; 16] = [
    -1.5795054225452714,
    1.4786307733688389,
    -0.747022717443019,
    0.5192309180438657,
    -0.4102754709737119,
    0.3474974018302341,
    -0.3074380113644367,
    0.28025585811364306,
    -0.26110767365846993,
    0.24733979274134887,
    -0.23742452244022832,
    0.23027961577459163,
    -0.22357898805313553,
    0.2202665464273163,
    -0.25099759808137445,
    0.2508195104561635,
];
const BRANCH_WM1_LO: f64 = -9.327895861046486e-17;
// FULL_S1: [0.6, 1.12] about 0.86, degree 10, error 2.2e-19 (f64 coefficients 6.73e-17)
const FULL_S1: [f64; 11] = [
    -2.122300768247625,
    -1.6262830003607813,
    -0.39031771878023297,
    -0.017124056749405894,
    0.0024605002220446414,
    -0.00028446227338455135,
    1.61867763260239e-05,
    3.4962257006851617e-06,
    -1.520552241856099e-06,
    3.3371289227313196e-07,
    -4.583932324133027e-08,
];
const FULL_S1_LO: f64 = 1.2778411446116097e-16;
// INIT_S4: [6.0, 12.0] about 9.0, degree 6, error 1.43e-8 (f64 coefficients 1.43e-8)
const INIT_S4: [f64; 7] = [
    -45.313607851235055,
    -9.203098983493122,
    -0.49019234468227396,
    -0.0006078168883626883,
    4.091956599447591e-05,
    -3.155171139159026e-06,
    2.4889692026786947e-07,
];
/// `W₀(eᴸ)` on the pieces `[1 + 2k, 3 + 2k]` of `L`, `k = 0, …, 19`: Chebyshev interpolants of
/// degree 7 in `L − (2 + 2k)` (mpmath at 40 digits), relative error at most 6.08e-10.
const INIT_W0: [[f64; 8]; 20] = [
    [
        1.55714559990379,
        0.608938967348694,
        0.04656210275553058,
        -0.005018420195047549,
        0.0002806526737304533,
        4.660809259485991e-05,
        -1.833882389823686e-05,
        2.861119203115262e-06,
    ],
    [
        2.9262710628943065,
        0.7453054095402668,
        0.024173718495571955,
        -0.002536476399365413,
        0.00024563487155284075,
        -1.8499965962769276e-05,
        2.794626858361433e-07,
        2.304481251588943e-07,
    ],
    [
        4.496664173006436,
        0.8180714759818901,
        0.013538259878253928,
        -0.0011939078252711911,
        0.00010671616589331947,
        -9.059616498280612e-06,
        6.811162340650504e-07,
        -3.733831109069518e-08,
    ],
    [
        6.178865346299191,
        0.8607022207887645,
        0.008350477843001882,
        -0.0006134370733423662,
        4.732668120712267e-05,
        -3.6421981518728647e-06,
        2.7315201563447547e-07,
        -1.8903631686511022e-08,
    ],
    [
        7.9294200950163045,
        0.8880106446603431,
        0.005568544234176389,
        -0.0003459065770511559,
        2.297829929819059e-05,
        -1.5547716568763852e-06,
        1.054386053176168e-07,
        -6.917253010778767e-09,
    ],
    [
        9.72527212851871,
        0.9067622725077398,
        0.003941366404052225,
        -0.0002107259872068453,
        1.2179424871454657e-05,
        -7.251497374999647e-07,
        4.379850352796126e-08,
        -2.609363811801758e-09,
    ],
    [
        11.553050486516295,
        0.9203380882540217,
        0.0029202420558469265,
        -0.00013655612834540649,
        6.952411701031104e-06,
        -3.671867787806415e-07,
        1.979911185118994e-08,
        -1.0641721741741658e-09,
    ],
    [
        13.404415809319731,
        0.9305768444040016,
        0.002242492235818852,
        -9.297939984300393e-05,
        4.218486180474697e-06,
        -1.9948214057416397e-07,
        9.668067751721565e-09,
        -4.701343573598203e-10,
    ],
    [
        15.273857305867068,
        0.9385517532073101,
        0.0017719327002677309,
        -6.589748755408658e-05,
        2.691664011902019e-06,
        -1.1497995981146491e-07,
        5.046960868385922e-09,
        -2.2325871672137746e-10,
    ],
    [
        17.157561046215516,
        0.9449265241375358,
        0.0014330225306207062,
        -4.826787143473144e-05,
        1.7907549777255463e-06,
        -6.965759036819325e-08,
        2.789352771526006e-09,
        -1.1292522243925758e-10,
    ],
    [
        19.05278662936825,
        0.9501316191867599,
        0.0011814199768540193,
        -3.6338980219798556e-05,
        1.2339499775518929e-06,
        -4.401848443661615e-08,
        1.6187205847649775e-09,
        -6.032487761406925e-11,
    ],
    [
        20.957503266602195,
        0.9544574814422998,
        0.0009898301515949002,
        -2.7999877866850706e-05,
        8.760016572737347e-07,
        -2.8837106384018758e-08,
        9.796306154489632e-10,
        -3.3787955330469604e-11,
    ],
    [
        22.870166702842653,
        0.9581067022929124,
        0.0008407618141429328,
        -2.2005945650853434e-05,
        6.379971485990854e-07,
        -1.9487427276707633e-08,
        6.147905878106472e-10,
        -1.9720819133794728e-11,
    ],
    [
        24.7895767283872,
        0.9612246447263606,
        0.0007226141687832806,
        -1.759327665055066e-05,
        4.7506303695846254e-07,
        -1.3529362330051572e-08,
        3.9824201727992746e-10,
        -1.1933222440073313e-11,
    ],
    [
        26.71478292038105,
        0.9639181730965458,
        0.0006274616830595648,
        -1.4276417968531666e-05,
        3.6064986783355314e-07,
        -9.617577558310482e-09,
        2.652445371593836e-10,
        -7.454076330417274e-12,
    ],
    [
        28.645020380649083,
        0.9662675219257817,
        0.0005497482811712155,
        -1.1737366944290811e-05,
        2.7849460995701307e-07,
        -6.98089489524393e-09,
        1.8106116358184003e-10,
        -4.789197588278545e-12,
    ],
    [
        30.57966476220771,
        0.9683340527035382,
        0.000485489876324426,
        -9.762181550621364e-06,
        2.183257524034646e-07,
        -5.161792154826854e-09,
        1.2632958656840985e-10,
        -3.15526191826043e-12,
    ],
    [
        32.51820006539477,
        0.9701654624040379,
        0.00043177196130432944,
        -8.203491143804218e-06,
        1.7347755336907344e-07,
        -3.8804106315920195e-09,
        8.988478492210027e-11,
        -2.1260819208274006e-12,
    ],
    [
        34.46019510707428,
        0.9717993655426758,
        0.00038642425107035744,
        -6.957625517481502e-06,
        1.3951830609770611e-07,
        -2.9608281247435e-09,
        6.509007912074175e-11,
        -1.4619298464684977e-12,
    ],
    [
        36.40528601568949,
        0.9732658106241842,
        0.00034780475256539965,
        -5.950270152468853e-06,
        1.1343695783562933e-07,
        -2.2897134789182315e-09,
        4.789129810906965e-11,
        -1.023855427368692e-12,
    ],
];

// W0_H0: e^(-W0) in p - 0.9299999999999999 on [0.66, 1.2], degree 14, error 1.6e-18 (5.8e-18 in doubles)
const W0_H0: [f64; 15] = [
    1.3163099399854346,
    -0.8174596964760018,
    0.41819807567660033,
    -0.19999534050002513,
    0.09253981084648216,
    -0.042006434816286714,
    0.01883380766259533,
    -0.008372362182436206,
    0.003698742773017077,
    -0.001626366370038711,
    0.0007124896672513301,
    -0.0003108681172478533,
    0.00013548337573261317,
    -6.21050974933371e-05,
    2.687969366591621e-05,
];
const W0_H0_LO: f64 = 5.704773045282556e-17;
// W0_H1: e^(-W0) in p - 1.5 on [1.2, 1.8], degree 14, error 3.1e-19 (7.0e-18 in doubles)
const W0_H1: [f64; 15] = [
    0.956948951938836,
    -0.48402929220397856,
    0.20073362992925453,
    -0.07763843159641397,
    0.029014593827267506,
    -0.010628177305513194,
    0.0038430736574665073,
    -0.0013772119368168228,
    0.0004903207414952515,
    -0.0001737033637826909,
    6.129859930900688e-05,
    -2.154959415296797e-05,
    7.5627967680882074e-06,
    -2.7617178238368657e-06,
    9.62885181403325e-07,
];
const W0_H1_LO: f64 = 2.7587608562232e-17;
// W0_H2: e^(-W0) in p - 2.2 on [1.8, 2.6], degree 14, error 9.6e-19 (9.2e-18 in doubles)
const W0_H2: [f64; 15] = [
    0.6953994304222486,
    -0.2870881982524262,
    0.09674348528308092,
    -0.030335774796957447,
    0.009178981175032668,
    -0.0027199626758552847,
    0.0007951532015020804,
    -0.00023027850625214786,
    6.623266602887903e-05,
    -1.895097153956362e-05,
    5.400277989856025e-06,
    -1.5323890876058446e-06,
    4.341546891612435e-07,
    -1.288375030990173e-07,
    3.623561134183244e-08,
];
const W0_H2_LO: f64 = -2.5250833156841555e-17;
// W0_H3: e^(-W0) in p - 3.05 on [2.6, 3.5], degree 14, error 2.5e-19 (4.2e-18 in doubles)
const W0_H3: [f64; 15] = [
    0.5064668803772329,
    -0.17128588484168147,
    0.047086399493111816,
    -0.012018766237677293,
    0.0029564596721347552,
    -0.0007116193046007458,
    0.00016888377780706183,
    -3.968774528278009e-05,
    9.25976088129758e-06,
    -2.148678698037818e-06,
    4.964582739386325e-07,
    -1.1424073934464334e-07,
    2.6234531881477902e-08,
    -6.25721549925497e-09,
    1.426810631901263e-09,
];
const W0_H3_LO: f64 = 1.761899676110831e-17;
// W0_H4: e^(-W0) in p - 3.905 on [3.5, 4.31], degree 12, error 2.5e-18 (8.6e-18 in doubles)
const W0_H4: [f64; 13] = [
    0.3882364429737525,
    -0.11126150026094,
    0.025831478293602377,
    -0.005558914233946253,
    0.0011516579471328948,
    -0.00023330294148024623,
    4.6576836791866596e-05,
    -9.204340069605163e-06,
    1.8053903398589586e-06,
    -3.5205879939078657e-07,
    6.836086042951256e-08,
    -1.349286453455076e-08,
    2.5988493149540294e-09,
];
const W0_H4_LO: f64 = -8.63218422518658e-18;

// INIT_S2: [1.1, 2.0] about 1.55, degree 5, error 1.52e-9 (f64 coefficients 1.52e-9)
const INIT_S2: [f64; 6] = [
    -3.4353765326215835,
    -2.1864519074748157,
    -0.41960807085685903,
    -0.01156363871350694,
    0.0016223824523724565,
    -0.0002042259167491723,
];
// INIT_S3: [2.0, 6.0] about 4.0, degree 6, error 9.33e-8 (f64 coefficients 9.33e-8)
const INIT_S3: [f64; 7] = [
    -11.436840568778145,
    -4.383260226880436,
    -0.46742268870771264,
    -0.003392807561846929,
    0.00036891578144877953,
    -4.372166899106205e-05,
    5.0741752840534446e-06,
];

/// `e` as a double-double.
const E_HI: f64 = core::f64::consts::E;
const E_LO: f64 = 1.445_646_891_729_250_2e-16;

/// `−1/e` rounded to an `f64` and to an `f32`: both lie below `−1/e`, and both give `−1`, as
/// the argument a caller means by them.
const MINUS_INV_E_F64: f64 = -0.367_879_441_171_442_33;
const MINUS_INV_E_F32: f64 = -0.367_879_450_321_197_5;

fma_fn!(#[cold] fn below_branch(x: f64) -> f64 = below_branch_k);

/// The `W` of an `x` with `1 + e·x < 0`: NaN, but `−1` at `−1/e` rounded.
#[inline(always)]
fn below_branch_k(x: f64) -> f64 {
    if x == MINUS_INV_E_F64 || x == MINUS_INV_E_F32 {
        -1.0
    } else {
        f64::NAN
    }
}

/// `1 + e·x` without the cancellation near `x = −1/e` (to a few units of its last place).
#[inline(always)]
fn branch_q(x: f64) -> f64 {
    residual(-E_HI, x, 1.0) + E_LO * x
}

/// `p = √(2(1 + e·x))` as a double-double `(p, pl)`, from `1 + e·x` as a double-double.
#[inline(always)]
fn branch_p(x: f64) -> (f64, f64) {
    let (m, me) = two_prod(E_HI, x);
    let (s, se) = two_sum(1.0, m);
    let (q, ql) = two_sum(s, se + me + E_LO * x);
    let p = (2.0 * q).sqrt();
    let r = residual(p, p, 2.0 * q) + 2.0 * ql;
    (p, r / (2.0 * p))
}

/// `s = √(−2 ln(1 − q))`, `q = 1 + e·x`, as a double-double: `q` and `1 − q` as double-doubles,
/// `ln` by `ln_dd`.
#[inline(always)]
fn branch_s(x: f64) -> (f64, f64) {
    let (m, me) = two_prod(E_HI, x);
    let (s, se) = two_sum(1.0, m);
    let (q, ql) = two_sum(s, se + me + E_LO * x);
    // 1 − q (exact as a double-double)
    let (v, ve) = two_sum(1.0, -q);
    let vl = ve - ql;
    let (l, ll) = ln_dd(v);
    let s2 = Dd {
        hi: -2.0 * l,
        lo: -2.0 * (ll + vl / v),
    }
    .sqrt();
    (s2.hi, s2.lo)
}

/// `x e^(−W)` from a piece `c` of `e^(−W)` in `p` at `t + tl`, rounded once.
#[inline(always)]
fn w0_piece<const N: usize>(x: f64, t: f64, tl: f64, c: &[f64; N], lo: f64) -> f64 {
    let slope = c[1] + t * (2.0 * c[2] + t * (3.0 * c[3] + t * 4.0 * c[4]));
    let hl = lo + (slope * tl + poly_tail(t, c));
    // x·c₀ exactly (fused, or Dekker's product without a fused multiply-add, where `mla` would
    // round twice: 1.59 ulps at x = 0.7939862750941973), then the small rest.
    mla_exact(x, c[0], x * hl)
}

/// The piece `c` at `t + tl`: `c[0] + lo + c[1] t` as a double-double (`c[1] t` exact), the rest
/// `t² Σ c[k] tᵏ⁻²` in double, and the slope (from four terms) times `tl`, rounded once (with
/// `c[1] t` rounded too, these pieces reached 1.14 ulps).
#[inline(always)]
fn full_dd(t: f64, tl: f64, c: &[f64], lo: f64) -> f64 {
    let slope = c[1] + t * (2.0 * c[2] + t * (3.0 * c[3] + t * 4.0 * c[4]));
    let (p1, p1e) = two_prod(c[1], t);
    let rest = t * t * horner(t, &c[2..]);
    let (h, l) = two_sum(c[0], p1);
    h + (l + (lo + (p1e + (slope * tl + rest))))
}

/// `W₀(x)` for `|x| < 2⁻¹⁰`: its series `Σ (−n)ⁿ⁻¹ xⁿ/n!` to `x⁷`.
#[inline(always)]
fn w0_small(x: f64) -> f64 {
    let c = [
        -1.0,
        1.5,
        -8.0 / 3.0,
        125.0 / 24.0,
        -54.0 / 5.0,
        16807.0 / 720.0,
    ];
    x + x * (x * horner(x, &c))
}

/// One step of Halley's iteration for `w eʷ = x` from `w`.
#[inline(always)]
fn halley(w: f64, x: f64) -> f64 {
    // eʷ as a double-double, so that the residual w eʷ − x is exact to far below its size and
    // the step's only error is the final rounding.
    let (e, el, q) = exp_parts(w);
    let (e, el) = (scale(e, q), scale(el, q));
    let (p, pe) = two_prod(w, e);
    let f = (p - x) + (pe + w * el);
    let w1 = 1.0 + w;
    // w − f/(e w₁ − (w + 2) f/(2w₁)), with one division (the step is below 3·10⁻⁷ of w, so
    // the roundings of its form are far below the final one)
    w - (2.0 * w1) * f / (2.0 * e * (w1 * w1) - (w + 2.0) * f)
}

/// One step of Newton's iteration for `w eʷ = x` from `w` good to `2⁻³⁰` (its error then below
/// `2⁻⁶⁰` relative): the residual `w eʷ − x` from a double-double `eʷ` (`w eʷ − x` exact by
/// Sterbenz's lemma), so that the step's only error is the final rounding.
#[inline(always)]
fn newton(w: f64, x: f64) -> f64 {
    let (e, el, q) = exp_parts(w);
    let (e, el) = (scale(e, q), scale(el, q));
    let (p, pe) = two_prod(w, e);
    let f = (p - x) + (pe + w * el);
    w - f / (e * (1.0 + w))
}

/// One step of Fritsch's iteration for `w eʷ = x` from `w`, given `ln(x/w)` as `l`.
#[inline(always)]
fn fritsch(w: f64, l: f64) -> f64 {
    let z = l - w;
    let w1 = 1.0 + w;
    let q = 2.0 * w1 * (w1 + z * (2.0 / 3.0));
    let e = z / w1 * ((q - z) / (q - 2.0 * z));
    w + w * e
}

/// The asymptotic series `W(eᴸ) ≈ L − l + l/L + …` of `l = ln |L|`.
#[inline(always)]
fn asymptotic(big_l: f64, l: f64) -> f64 {
    let r = 1.0 / big_l;
    let c2 = l * (l - 2.0) * 0.5;
    let c3 = l * (6.0 + l * (-9.0 + 2.0 * l)) * (1.0 / 6.0);
    let c4 = l * (-12.0 + l * (36.0 + l * (-22.0 + 3.0 * l))) * (1.0 / 12.0);
    big_l - l + r * (l + r * (c2 + r * (c3 + r * c4)))
}

fma_entry!(lambert, pub(crate) fn w0_f64(x: f64) -> f64 = w0_f64_k);

/// `W₀(x)` of an `f64`.
#[inline(always)]
pub(crate) fn w0_f64_k(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x <= 3.0 {
        if x.abs() < 1.0 / 1024.0 {
            return if x == 0.0 { x } else { w0_small(x) };
        }
        let q = branch_q(x);
        if q < 0.0 {
            return below_branch(x);
        }
        let p = (2.0 * q).sqrt();
        if p <= 0.66 {
            let (p, pl) = branch_p(x);
            return if p <= 0.3 {
                full_dd(p, pl, &BRANCH_MID, BRANCH_MID_LO)
            } else {
                full_dd(p - 0.48, pl, &BRANCH_W0, BRANCH_W0_LO)
            };
        }
        // W = x e^(−W), e^(−W) a polynomial of full precision in p (a double-double), and the
        // product rounded once.
        let (p, pl) = branch_p(x);
        return if p <= 1.2 {
            w0_piece(x, p - 0.9299999999999999, pl, &W0_H0, W0_H0_LO)
        } else if p <= 1.8 {
            w0_piece(x, p - 1.5, pl, &W0_H1, W0_H1_LO)
        } else if p <= 2.6 {
            w0_piece(x, p - 2.2, pl, &W0_H2, W0_H2_LO)
        } else if p <= 3.5 {
            w0_piece(x, p - 3.05, pl, &W0_H3, W0_H3_LO)
        } else {
            w0_piece(x, p - 3.905, pl, &W0_H4, W0_H4_LO)
        };
    }
    if x == f64::INFINITY {
        return x;
    }
    let big_l = x.ln();
    if big_l <= 40.0 {
        // the piece of L from a table (no branch), good to 6.1·10⁻¹⁰, and one step of Newton's
        let k = (((big_l - 1.0) * 0.5) as usize).min(19);
        let w = horner(big_l - (2.0 + 2.0 * k as f64), &INIT_W0[k]);
        return newton(w, x);
    }
    let w = asymptotic(big_l, big_l.ln());
    fritsch(w, (x / w).ln())
}

/// `e^(−W₀(x))` for the `f32` form on `−1/e ≤ x ≤ 3`: Chebyshev interpolants of degree 13 in
/// `p − (i/2 + 1/4)` on the pieces `[i/2, (i + 1)/2]` of `p = √(2(1 + e·x))`, `i = 0, …, 8`
/// (mpmath at 40 digits), relative error at most 1.2e-15 (an `f32` needs about `2⁻³⁴`).
const W0_F32: [[f64; 14]; 9] = [
    [
        2.1570019922726056,
        -1.8501511470294882,
        1.3174426196609554,
        -0.8802473839981324,
        0.5702594489340618,
        -0.3629112607526718,
        0.22832679245162985,
        -0.14252195515236207,
        0.08845686138884466,
        -0.05466049955677388,
        0.03356572433007509,
        -0.020615721320802,
        0.013757833825946107,
        -0.00841367819773627,
    ],
    [
        1.4782744540853454,
        -0.9898533477260848,
        0.5469688210285829,
        -0.28278285019079286,
        0.1415241169178098,
        -0.06950616850388769,
        0.0337244244736109,
        -0.01622632456513074,
        0.007759716024001021,
        -0.003693674478252125,
        0.0017501712566407172,
        -0.0008277053416911307,
        0.0004103921862889503,
        -0.00019322170459613514,
    ],
    [
        1.0918399752078098,
        -0.6009994442958786,
        0.27176078333573483,
        -0.11471577454716637,
        0.04681494789272567,
        -0.01873284674317704,
        0.007401287604536685,
        -0.0028986109804726213,
        0.0011279474724357412,
        -0.0004367944535770176,
        0.00016843654509554552,
        -6.478306553544923e-05,
        2.5676649786906247e-05,
        -9.829919654178538e-06,
    ],
    [
        0.8473782005073319,
        -0.3965934705695547,
        0.15192457083464805,
        -0.0542301262358875,
        0.01869454861002221,
        -0.006314648194096548,
        0.0021050506453189816,
        -0.0006953554273673219,
        0.00022816834228839,
        -7.449169628583003e-05,
        2.421888445405961e-05,
        -7.850898535919988e-06,
        2.597452552922893e-06,
        -8.379694657456426e-07,
    ],
    [
        0.6812831437818764,
        -0.2776368620772085,
        0.09232747689068059,
        -0.028566038984570167,
        0.008527829530648286,
        -0.0024930572178295494,
        0.0007189998955847507,
        -0.0002054130776368534,
        5.828202200991147e-05,
        -1.6450161516502077e-05,
        4.6235999719643395e-06,
        -1.2954479600313208e-06,
        3.682415609665518e-07,
        -1.0266494446744243e-07,
    ],
    [
        0.5624407374797473,
        -0.20313359207558618,
        0.05971466671467683,
        -0.016310829969802956,
        0.004295380011429527,
        -0.0011071612592120858,
        0.00028142887263513447,
        -7.084616039831707e-05,
        1.7708660570611598e-05,
        -4.402685189818843e-06,
        1.0899113443422369e-06,
        -2.6892471951414817e-07,
        6.70541932799635e-08,
        -1.6460943853725238e-08,
    ],
    [
        0.47400152219922964,
        -0.15380435586002972,
        0.04053156269399191,
        -0.009913292230391993,
        0.0023360147449828406,
        -0.0005385443746294363,
        0.00012239930001828797,
        -2.7543921955694406e-05,
        6.15343912418011e-06,
        -1.3671395668514817e-06,
        3.0242147974265186e-07,
        -6.666967594599252e-08,
        1.4811516118925477e-08,
        -3.2482453499913386e-09,
    ],
    [
        0.40612396375863197,
        -0.11968777103723328,
        0.028591494100381528,
        -0.0063326575391862774,
        0.0013505296305038445,
        -0.0002816669464531055,
        5.7897037126812067e-05,
        -1.1780825430456176e-05,
        2.3794213526743047e-06,
        -4.778765313385012e-07,
        9.554938589794011e-08,
        -1.903768303829892e-08,
        3.8148898908146815e-09,
        -7.56049772081396e-10,
    ],
    [
        0.3527127966321672,
        -0.09524882543484152,
        0.020813687423280925,
        -0.004213178084145402,
        0.000820734213448617,
        -0.00015629731716833132,
        2.932770089095342e-05,
        -5.446547308517927e-06,
        1.0038710587278362e-06,
        -1.8396444691080227e-07,
        3.355999896337641e-08,
        -6.100247866791669e-09,
        1.1135185398517808e-09,
        -2.013063601373128e-10,
    ],
];

fma_entry!(lambert, pub(crate) fn w0_f32(x: f64) -> f64 = w0_f32_k);

/// `W₀(x)` for the `f32` form: on `1/1024 ≤ |x| ≤ 3` (above the branch point) `x·e^(−W)` with
/// `e^(−W)` from `W0_F32` in `p` (`1 + e·x` from the double-double `e`), good to `2⁻⁴⁹`, so that
/// the `f32` rounding is that of the true value but within `2⁻²⁵` ulp of a halfway point;
/// elsewhere `w0_f64`.
#[inline(always)]
pub(crate) fn w0_f32_k(x: f64) -> f64 {
    if !(x <= 3.0 && x.abs() >= 1.0 / 1024.0) {
        return w0_f64(x);
    }
    let q = branch_q(x);
    if q < 0.0 {
        return below_branch(x);
    }
    let p = (2.0 * q).sqrt();
    let i = ((2.0 * p) as usize).min(8);
    x * super::bessel::kernels::estrin(p - (0.25 + 0.5 * i as f64), &W0_F32[i])
}

fma_entry!(lambert, #[inline] pub(crate) fn wm1_f64(x: f64) -> f64 = wm1_f64_k);

/// `W₋₁(x)` of an `f64`.
#[inline(always)]
pub(crate) fn wm1_f64_k(x: f64) -> f64 {
    if x.is_nan() || x >= 0.0 {
        return if x == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        };
    }
    let q = branch_q(x);
    if q < 0.0 {
        return below_branch(x);
    }
    let p = (2.0 * q).sqrt();
    if p <= 0.66 {
        let (p, pl) = branch_p(x);
        return if p <= 0.3 {
            full_dd(-p, -pl, &BRANCH_MID, BRANCH_MID_LO)
        } else {
            full_dd(0.48 - p, -pl, &BRANCH_WM1, BRANCH_WM1_LO)
        };
    }
    // s² = 2(u − 1), u = −ln(−x): from q = 1 + e·x, accurate, near the branch point, else from u.
    let (s, u) = if x <= -0.2 {
        let s2 = -2.0 * (-q).ln_1p();
        let s = s2.sqrt();
        if s <= 1.12 {
            // s as a double-double, from q as one: its rounding would cost 0.6 ulps of W
            let (sh, sl) = branch_s(x);
            return full_dd(sh - 0.86, sl, &FULL_S1, FULL_S1_LO);
        }
        (s, 0.5 * s2 + 1.0)
    } else {
        let u = -(-x).ln();
        ((2.0 * (u - 1.0)).sqrt(), u)
    };
    let w = if s <= 2.0 {
        horner(s - 1.55, &INIT_S2)
    } else if s <= 6.0 {
        horner(s - 4.0, &INIT_S3)
    } else if s <= 12.0 {
        horner(s - 9.0, &INIT_S4)
    } else {
        asymptotic(-u, u.ln())
    };
    if u <= 40.0 {
        halley(w, x)
    } else if u <= 700.0 {
        fritsch(w, (x / w).ln())
    } else {
        // x/w would underflow: ln(x/w) = ln(2¹²⁸ x / w) − 128 ln 2.
        let l = ((x * 2f64.powi(128)) / w).ln() - 128.0 * LN_2;
        fritsch(w, l)
    }
}

/// The principal branch `W₀(x)` of the Lambert W function, the `w ≥ −1` with `w e^w = x`, for
/// `x ≥ −1/e`.
///
/// # Examples
///
/// ```
/// use a::math::special::lambert_w0;
///
/// let w = lambert_w0(1.0f64); // the omega constant
/// assert!((w * w.exp() - 1.0).abs() < 1e-15);
/// assert_eq!(lambert_w0(-1.0f64 / core::f64::consts::E), -1.0);
/// ```
pub fn lambert_w0<T: Real>(x: T) -> T {
    super::via_f32(x, w0_f64, w0_f32)
}

/// The other real branch `W₋₁(x)`, the `w ≤ −1` with `w e^w = x`, for `−1/e ≤ x < 0`.
///
/// # Examples
///
/// ```
/// use a::math::special::lambert_wm1;
///
/// assert!((lambert_wm1(-0.1f64) + 3.577_152_063_957_297).abs() < 1e-14);
/// assert_eq!(lambert_wm1(0.0f64), f64::NEG_INFINITY);
/// ```
pub fn lambert_wm1<T: Real>(x: T) -> T {
    via(x, wm1_f64)
}
