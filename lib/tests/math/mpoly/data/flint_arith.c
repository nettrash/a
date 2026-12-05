/* Reference data for the arithmetic of a::math::mpoly, made with FLINT 3.
 *
 * Every line is one case, its parts separated by '|':
 *
 *   mul|K|ORDER|N|A|B|A*B
 *   div|K|ORDER|N|F|D1;D2;...|Q1;Q2;...|R      (xxx_mpoly_divrem_ideal)
 *   exact|K|ORDER|N|A*B|A|B                    (xxx_mpoly_divides gave 1 and B)
 *   pow|K|ORDER|N|A|k|A^k
 *   der|K|ORDER|N|A|v|dA/dx_v
 *   eval|K|ORDER|N|A|c1,c2,...|A(c1, c2, ...)
 *
 * K is Z (fmpz_mpoly), Q (fmpq_mpoly), P<p> (nmod_mpoly modulo the prime p) or M<p>
 * (fmpz_mod_mpoly modulo the prime p, for degrevlex only); ORDER is lex, deglex or degrevlex; N is the number of
 * variables, the first N of x, y, z, t. The divisors of a division over Z are made to lead with
 * 1, because FLINT divides the coefficients with a remainder where the library takes a term
 * only if the leading coefficient divides it.
 *
 * Build and run with flint_arith.py.
 */
#include <flint/flint.h>
#include <flint/fmpq.h>
#include <flint/fmpq_mpoly.h>
#include <flint/fmpz.h>
#include <flint/fmpz_mod.h>
#include <flint/fmpz_mod_mpoly.h>
#include <flint/fmpz_mpoly.h>
#include <flint/nmod_mpoly.h>
#include <stdio.h>
#include <stdlib.h>

static const char *names[] = {"x", "y", "z", "t"};
static const char *order_names[] = {"lex", "deglex", "degrevlex"};
static const ordering_t orders[] = {ORD_LEX, ORD_DEGLEX, ORD_DEGREVLEX};
static flint_rand_t state;
static char kind[128];
static const char *order_name;
static slong nvars;

/* The shapes of the random operands: terms and the bound of the exponents. */
typedef struct { slong len; ulong bound; flint_bitcnt_t bits; } shape_t;

static void head(const char *what) { printf("%s|%s|%s|%ld|", what, kind, order_name, (long) nvars); }

/* The cases of one kind of coefficients, one order and one number of variables. PRE is the
 * prefix of the FLINT functions, RAND makes a random polynomial of a shape, MONIC makes a
 * polynomial that is not 0 lead with 1 (only where the division needs it), EVAL prints random
 * values and the value of a polynomial at them. */
#define CASES(PRE, CTX, RAND, MONIC, EVAL)                                                    \
    do {                                                                                       \
        PRE##_mpoly_t a, b, c, r, d[3], q[3];                                                  \
        PRE##_mpoly_struct *dp[3], *qp[3];                                                     \
        char *s;                                                                               \
        slong i, k, len;                                                                       \
        PRE##_mpoly_init(a, CTX); PRE##_mpoly_init(b, CTX);                                    \
        PRE##_mpoly_init(c, CTX); PRE##_mpoly_init(r, CTX);                                    \
        for (i = 0; i < 3; i++) {                                                              \
            PRE##_mpoly_init(d[i], CTX); PRE##_mpoly_init(q[i], CTX);                          \
            dp[i] = d[i]; qp[i] = q[i];                                                        \
        }                                                                                      \
        /* Products: sparse of each width of the exponents, then dense. */                     \
        for (k = 0; k < 4; k++) {                                                              \
            static const shape_t sa[] = {{5, 7, 20}, {4, 200, 70}, {4, 40000, 8}, {27, 3, 5}}; \
            static const shape_t sb[] = {{7, 7, 20}, {5, 200, 8}, {4, 40000, 8}, {27, 3, 5}};  \
            RAND(a, sa[k]); RAND(b, sb[k]);                                                    \
            PRE##_mpoly_mul(c, a, b, CTX);                                                     \
            head("mul");                                                                       \
            s = PRE##_mpoly_get_str_pretty(a, names, CTX); printf("%s|", s); flint_free(s);    \
            s = PRE##_mpoly_get_str_pretty(b, names, CTX); printf("%s|", s); flint_free(s);    \
            s = PRE##_mpoly_get_str_pretty(c, names, CTX); printf("%s\n", s); flint_free(s);   \
        }                                                                                      \
        /* Divisions by 1, 2 and 3 divisors, and one of larger exponents. */                   \
        for (k = 0; k < 4; k++) {                                                              \
            static const shape_t sf[] = {{12, 6, 10}, {12, 6, 10}, {14, 5, 10}, {8, 60, 10}};  \
            static const shape_t sd[] = {{3, 3, 6}, {3, 3, 6}, {3, 3, 6}, {3, 20, 6}};         \
            len = k < 3 ? k + 1 : 2;                                                           \
            RAND(a, sf[k]);                                                                    \
            for (i = 0; i < len; i++) {                                                        \
                do { RAND(d[i], sd[k]); } while (PRE##_mpoly_is_zero(d[i], CTX));              \
                MONIC(d[i]);                                                                   \
            }                                                                                  \
            PRE##_mpoly_divrem_ideal(qp, r, a, dp, len, CTX);                                  \
            head("div");                                                                       \
            s = PRE##_mpoly_get_str_pretty(a, names, CTX); printf("%s|", s); flint_free(s);    \
            for (i = 0; i < len; i++) {                                                        \
                s = PRE##_mpoly_get_str_pretty(d[i], names, CTX);                              \
                printf("%s%s", i ? ";" : "", s); flint_free(s);                                \
            }                                                                                  \
            printf("|");                                                                       \
            for (i = 0; i < len; i++) {                                                        \
                s = PRE##_mpoly_get_str_pretty(q[i], names, CTX);                              \
                printf("%s%s", i ? ";" : "", s); flint_free(s);                                \
            }                                                                                  \
            s = PRE##_mpoly_get_str_pretty(r, names, CTX); printf("|%s\n", s); flint_free(s);  \
        }                                                                                      \
        /* An exact quotient, the leading coefficients of any size. */                         \
        {                                                                                      \
            static const shape_t se = {5, 9, 12};                                              \
            do { RAND(a, se); } while (PRE##_mpoly_is_zero(a, CTX));                           \
            RAND(b, se);                                                                       \
            PRE##_mpoly_mul(c, a, b, CTX);                                                     \
            if (!PRE##_mpoly_divides(r, c, a, CTX) || !PRE##_mpoly_equal(r, b, CTX)) abort();  \
            head("exact");                                                                     \
            s = PRE##_mpoly_get_str_pretty(c, names, CTX); printf("%s|", s); flint_free(s);    \
            s = PRE##_mpoly_get_str_pretty(a, names, CTX); printf("%s|", s); flint_free(s);    \
            s = PRE##_mpoly_get_str_pretty(r, names, CTX); printf("%s\n", s); flint_free(s);   \
        }                                                                                      \
        /* A power. */                                                                         \
        {                                                                                      \
            static const shape_t sp = {3, 5, 6};                                               \
            RAND(a, sp);                                                                       \
            if (!PRE##_mpoly_pow_ui(c, a, 5, CTX)) abort();                                    \
            head("pow");                                                                       \
            s = PRE##_mpoly_get_str_pretty(a, names, CTX); printf("%s|5|", s); flint_free(s);  \
            s = PRE##_mpoly_get_str_pretty(c, names, CTX); printf("%s\n", s); flint_free(s);   \
        }                                                                                      \
        /* Derivatives and values. */                                                          \
        for (k = 0; k < 2; k++) {                                                              \
            static const shape_t sv = {9, 12, 30};                                             \
            slong v = n_randint(state, nvars);                                                 \
            RAND(a, sv);                                                                       \
            PRE##_mpoly_derivative(c, a, v, CTX);                                              \
            head("der");                                                                       \
            s = PRE##_mpoly_get_str_pretty(a, names, CTX);                                     \
            printf("%s|%ld|", s, (long) v); flint_free(s);                                     \
            s = PRE##_mpoly_get_str_pretty(c, names, CTX); printf("%s\n", s); flint_free(s);   \
            head("eval");                                                                      \
            s = PRE##_mpoly_get_str_pretty(a, names, CTX); printf("%s|", s); flint_free(s);    \
            EVAL(a);                                                                           \
        }                                                                                      \
        PRE##_mpoly_clear(a, CTX); PRE##_mpoly_clear(b, CTX);                                  \
        PRE##_mpoly_clear(c, CTX); PRE##_mpoly_clear(r, CTX);                                  \
        for (i = 0; i < 3; i++) { PRE##_mpoly_clear(d[i], CTX); PRE##_mpoly_clear(q[i], CTX); }\
    } while (0)

#define NOTHING(P) do { } while (0)

static void integers(void)
{
    fmpz_mpoly_ctx_t ctx;
    fmpz vals[4];
    fmpz *valp[4];
    fmpz_t ev;
    slong j;
    for (j = 0; j < 3; j++) if (order_name == order_names[j]) fmpz_mpoly_ctx_init(ctx, nvars, orders[j]);
    for (j = 0; j < 4; j++) { fmpz_init(vals + j); valp[j] = vals + j; }
    fmpz_init(ev);
#define Z_RAND(P, S) fmpz_mpoly_randtest_bound(P, state, (S).len, (S).bits, (S).bound, ctx)
#define Z_MONIC(P) fmpz_mpoly_set_term_coeff_si(P, 0, 1, ctx)
#define Z_EVAL(P)                                                                             \
    do {                                                                                       \
        for (j = 0; j < nvars; j++) {                                                          \
            fmpz_randtest(vals + j, state, 12);                                                \
            if (j) printf(",");                                                                \
            fmpz_print(vals + j);                                                              \
        }                                                                                      \
        if (!fmpz_mpoly_evaluate_all_fmpz(ev, P, valp, ctx)) abort();                          \
        printf("|"); fmpz_print(ev); printf("\n");                                             \
    } while (0)
    CASES(fmpz, ctx, Z_RAND, Z_MONIC, Z_EVAL);
    for (j = 0; j < 4; j++) fmpz_clear(vals + j);
    fmpz_clear(ev);
    fmpz_mpoly_ctx_clear(ctx);
}

static void rationals(void)
{
    fmpq_mpoly_ctx_t ctx;
    fmpq vals[4];
    fmpq *valp[4];
    fmpq_t ev;
    slong j;
    for (j = 0; j < 3; j++) if (order_name == order_names[j]) fmpq_mpoly_ctx_init(ctx, nvars, orders[j]);
    for (j = 0; j < 4; j++) { fmpq_init(vals + j); valp[j] = vals + j; }
    fmpq_init(ev);
#define Q_RAND(P, S) fmpq_mpoly_randtest_bound(P, state, (S).len, ((S).bits + 1) / 2, (S).bound, ctx)
#define Q_EVAL(P)                                                                             \
    do {                                                                                       \
        for (j = 0; j < nvars; j++) {                                                          \
            fmpq_randtest(vals + j, state, 6);                                                 \
            if (j) printf(",");                                                                \
            fmpq_print(vals + j);                                                              \
        }                                                                                      \
        if (!fmpq_mpoly_evaluate_all_fmpq(ev, P, valp, ctx)) abort();                          \
        printf("|"); fmpq_print(ev); printf("\n");                                             \
    } while (0)
    CASES(fmpq, ctx, Q_RAND, NOTHING, Q_EVAL);
    for (j = 0; j < 4; j++) fmpq_clear(vals + j);
    fmpq_clear(ev);
    fmpq_mpoly_ctx_clear(ctx);
}

static void word_prime(ulong p)
{
    nmod_mpoly_ctx_t ctx;
    ulong vals[4];
    slong j;
    for (j = 0; j < 3; j++) if (order_name == order_names[j]) nmod_mpoly_ctx_init(ctx, nvars, orders[j], p);
#define P_RAND(P, S) nmod_mpoly_randtest_bound(P, state, (S).len, (S).bound, ctx)
#define P_EVAL(P)                                                                             \
    do {                                                                                       \
        for (j = 0; j < nvars; j++) {                                                          \
            vals[j] = n_randint(state, p);                                                     \
            printf("%s%lu", j ? "," : "", vals[j]);                                            \
        }                                                                                      \
        printf("|%lu\n", nmod_mpoly_evaluate_all_ui(P, vals, ctx));                            \
    } while (0)
    CASES(nmod, ctx, P_RAND, NOTHING, P_EVAL);
    nmod_mpoly_ctx_clear(ctx);
}

static void big_prime(const fmpz_t p)
{
    fmpz_mod_mpoly_ctx_t ctx;
    fmpz vals[4];
    fmpz *valp[4];
    fmpz_t ev;
    slong j;
    for (j = 0; j < 3; j++) if (order_name == order_names[j]) fmpz_mod_mpoly_ctx_init(ctx, nvars, orders[j], p);
    for (j = 0; j < 4; j++) { fmpz_init(vals + j); valp[j] = vals + j; }
    fmpz_init(ev);
#define M_RAND(P, S) fmpz_mod_mpoly_randtest_bound(P, state, (S).len, (S).bound, ctx)
#define M_EVAL(P)                                                                             \
    do {                                                                                       \
        for (j = 0; j < nvars; j++) {                                                          \
            fmpz_randm(vals + j, state, p);                                                    \
            if (j) printf(",");                                                                \
            fmpz_print(vals + j);                                                              \
        }                                                                                      \
        fmpz_mod_mpoly_evaluate_all_fmpz(ev, P, valp, ctx);                                    \
        printf("|"); fmpz_print(ev); printf("\n");                                             \
    } while (0)
    CASES(fmpz_mod, ctx, M_RAND, NOTHING, M_EVAL);
    for (j = 0; j < 4; j++) fmpz_clear(vals + j);
    fmpz_clear(ev);
    fmpz_mod_mpoly_ctx_clear(ctx);
}

int main(void)
{
    /* 2^64 - 59, 2^61 - 1 and a small prime, one an order; 2^89 - 1 for one order. */
    static const ulong primes[] = {UWORD(18446744073709551557), UWORD(2305843009213693951), 7};
    fmpz_t big;
    slong o;
    flint_rand_init(state);
    fmpz_init(big);
    fmpz_set_str(big, "618970019642690137449562111", 10);
    for (o = 0; o < 3; o++) {
        order_name = order_names[o];
        nvars = 3;
        sprintf(kind, "Z");
        integers();
        sprintf(kind, "Q");
        rationals();
        nvars = 2 + o;
        sprintf(kind, "P%lu", primes[o]);
        word_prime(primes[o]);
        if (o == 2) {
            nvars = 3;
            sprintf(kind, "M618970019642690137449562111");
            big_prime(big);
        }
    }
    fmpz_clear(big);
    flint_rand_clear(state);
    return 0;
}
