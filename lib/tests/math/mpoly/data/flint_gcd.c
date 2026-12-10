/* Reference data for the greatest common divisors, the resultants, the discriminants and the
 * square-free factorisation of a::math::mpoly, made with FLINT 3.
 *
 * Every line is one case, its parts separated by '|':
 *
 *   gcd|K|ORDER|N|A|B|gcd(A, B)                (xxx_mpoly_gcd)
 *   res|K|ORDER|N|A|B|v|res(A, B) in x_v       (xxx_mpoly_resultant)
 *   disc|K|ORDER|N|A|v|disc(A) in x_v          (xxx_mpoly_discriminant)
 *   sqf|K|ORDER|N|A|c|F1^e1;F2^e2;...          (xxx_mpoly_factor_squarefree: A = c*F1^e1*...)
 *
 * K is Z (fmpz_mpoly), Q (fmpq_mpoly) or P<p> (nmod_mpoly modulo the prime p); ORDER is lex,
 * deglex or degrevlex; N is the number of variables, the first N of x, y, z, t. The operands of
 * a greatest common divisor are products by a common random factor, those of a square-free
 * factorisation products of powers of random factors. A case that FLINT gives no answer to
 * (a resultant in a small characteristic) is left out.
 *
 * Build and run with flint_gcd.py.
 */
#include <flint/flint.h>
#include <flint/fmpq.h>
#include <flint/fmpq_mpoly.h>
#include <flint/fmpq_mpoly_factor.h>
#include <flint/fmpz.h>
#include <flint/fmpz_mpoly.h>
#include <flint/fmpz_mpoly_factor.h>
#include <flint/nmod_mpoly.h>
#include <flint/nmod_mpoly_factor.h>
#include <stdio.h>
#include <stdlib.h>

static const char *names[] = {"x", "y", "z", "t"};
static const char *order_names[] = {"lex", "deglex", "degrevlex"};
static const ordering_t orders[] = {ORD_LEX, ORD_DEGLEX, ORD_DEGREVLEX};
static flint_rand_t state;
static char kind[128];
static const char *order_name;
static slong nvars;
/* Whether the field is a small one, for which the cases of four variables are fewer. */
static int small;

/* The shapes of the random operands: terms, the bound of the exponents, the bits. */
typedef struct { slong len; ulong bound; flint_bitcnt_t bits; } shape_t;

static void head(const char *what) { printf("%s|%s|%s|%ld|", what, kind, order_name, (long) nvars); }

/* The cases of one kind of coefficients, one order and one number of variables. PRE is the
 * prefix of the FLINT functions, RAND makes a random polynomial of a shape, UNIT prints the
 * constant of a factorisation. */
#define CASES(PRE, CTX, RAND, UNIT)                                                           \
    do {                                                                                       \
        PRE##_mpoly_t a, b, c, g, r;                                                           \
        PRE##_mpoly_factor_t f;                                                                \
        char *s;                                                                               \
        slong i, k, v;                                                                         \
        PRE##_mpoly_init(a, CTX); PRE##_mpoly_init(b, CTX); PRE##_mpoly_init(c, CTX);          \
        PRE##_mpoly_init(g, CTX); PRE##_mpoly_init(r, CTX);                                    \
        PRE##_mpoly_factor_init(f, CTX);                                                       \
        /* Greatest common divisors: sparse, of higher degrees, and dense. */                  \
        for (k = 0; k < 3; k++) {                                                              \
            static const shape_t sg[] = {{4, 4, 8}, {3, 12, 40}, {8, 2, 4}};                   \
            static const shape_t sc[] = {{4, 4, 8}, {4, 9, 6}, {8, 2, 4}};                     \
            if (small && nvars > 2 && k > 0) continue;                                         \
            do { RAND(c, sg[k]); } while (PRE##_mpoly_is_zero(c, CTX));                        \
            do { RAND(a, sc[k]); } while (PRE##_mpoly_is_zero(a, CTX));                        \
            do { RAND(b, sc[k]); } while (PRE##_mpoly_is_zero(b, CTX));                        \
            PRE##_mpoly_mul(a, a, c, CTX);                                                     \
            PRE##_mpoly_mul(b, b, c, CTX);                                                     \
            if (!PRE##_mpoly_gcd(g, a, b, CTX)) abort();                                       \
            head("gcd");                                                                       \
            s = PRE##_mpoly_get_str_pretty(a, names, CTX); printf("%s|", s); flint_free(s);    \
            s = PRE##_mpoly_get_str_pretty(b, names, CTX); printf("%s|", s); flint_free(s);    \
            s = PRE##_mpoly_get_str_pretty(g, names, CTX); printf("%s\n", s); flint_free(s);   \
        }                                                                                      \
        /* Resultants and discriminants. */                                                    \
        for (k = 0; k < 2; k++) {                                                              \
            static const shape_t sr[] = {{4, 3, 5}, {5, 2, 12}};                               \
            v = n_randint(state, nvars);                                                       \
            do { RAND(a, sr[k]); } while (PRE##_mpoly_is_zero(a, CTX));                        \
            do { RAND(b, sr[k]); } while (PRE##_mpoly_is_zero(b, CTX));                        \
            if (PRE##_mpoly_resultant(r, a, b, v, CTX)) {                                      \
                head("res");                                                                   \
                s = PRE##_mpoly_get_str_pretty(a, names, CTX); printf("%s|", s); flint_free(s);\
                s = PRE##_mpoly_get_str_pretty(b, names, CTX);                                 \
                printf("%s|%ld|", s, (long) v); flint_free(s);                                 \
                s = PRE##_mpoly_get_str_pretty(r, names, CTX); printf("%s\n", s); flint_free(s);\
            }                                                                                  \
            if (PRE##_mpoly_discriminant(r, a, v, CTX)) {                                      \
                head("disc");                                                                  \
                s = PRE##_mpoly_get_str_pretty(a, names, CTX);                                 \
                printf("%s|%ld|", s, (long) v); flint_free(s);                                 \
                s = PRE##_mpoly_get_str_pretty(r, names, CTX); printf("%s\n", s); flint_free(s);\
            }                                                                                  \
        }                                                                                      \
        /* Square-free factorisations of a*b^2*c^3 and of a*b^2*c^4. */                        \
        for (k = 0; k < 2; k++) {                                                              \
            static const shape_t ss = {2, 2, 4};                                               \
            do { RAND(a, ss); } while (PRE##_mpoly_is_zero(a, CTX));                           \
            do { RAND(b, ss); } while (PRE##_mpoly_is_zero(b, CTX));                           \
            do { RAND(c, ss); } while (PRE##_mpoly_is_zero(c, CTX));                           \
            PRE##_mpoly_pow_ui(b, b, 2, CTX);                                                  \
            PRE##_mpoly_pow_ui(c, c, k ? 4 : 3, CTX);                                          \
            PRE##_mpoly_mul(a, a, b, CTX);                                                     \
            PRE##_mpoly_mul(a, a, c, CTX);                                                     \
            if (!PRE##_mpoly_factor_squarefree(f, a, CTX)) continue;                           \
            head("sqf");                                                                       \
            s = PRE##_mpoly_get_str_pretty(a, names, CTX); printf("%s|", s); flint_free(s);    \
            UNIT(f);                                                                           \
            printf("|");                                                                       \
            for (i = 0; i < PRE##_mpoly_factor_length(f, CTX); i++) {                          \
                PRE##_mpoly_factor_get_base(g, f, i, CTX);                                     \
                s = PRE##_mpoly_get_str_pretty(g, names, CTX);                                 \
                printf("%s%s^%ld", i ? ";" : "", s,                                            \
                       (long) PRE##_mpoly_factor_get_exp_si(f, i, CTX));                       \
                flint_free(s);                                                                 \
            }                                                                                  \
            printf("\n");                                                                      \
        }                                                                                      \
        PRE##_mpoly_clear(a, CTX); PRE##_mpoly_clear(b, CTX); PRE##_mpoly_clear(c, CTX);       \
        PRE##_mpoly_clear(g, CTX); PRE##_mpoly_clear(r, CTX);                                  \
        PRE##_mpoly_factor_clear(f, CTX);                                                      \
    } while (0)

static void integers(void)
{
    fmpz_mpoly_ctx_t ctx;
    slong j;
    for (j = 0; j < 3; j++) if (order_name == order_names[j]) fmpz_mpoly_ctx_init(ctx, nvars, orders[j]);
#define Z_RAND(P, S) fmpz_mpoly_randtest_bound(P, state, (S).len, (S).bits, (S).bound + 1, ctx)
#define Z_UNIT(F) do { fmpz_t u; fmpz_init(u); fmpz_mpoly_factor_get_constant_fmpz(u, F, ctx); \
                       fmpz_print(u); fmpz_clear(u); } while (0)
    CASES(fmpz, ctx, Z_RAND, Z_UNIT);
    fmpz_mpoly_ctx_clear(ctx);
}

static void rationals(void)
{
    fmpq_mpoly_ctx_t ctx;
    slong j;
    for (j = 0; j < 3; j++) if (order_name == order_names[j]) fmpq_mpoly_ctx_init(ctx, nvars, orders[j]);
#define Q_RAND(P, S) fmpq_mpoly_randtest_bound(P, state, (S).len, ((S).bits + 3) / 4, (S).bound + 1, ctx)
#define Q_UNIT(F) do { fmpq_t u; fmpq_init(u); fmpq_mpoly_factor_get_constant_fmpq(u, F, ctx); \
                       fmpq_print(u); fmpq_clear(u); } while (0)
    CASES(fmpq, ctx, Q_RAND, Q_UNIT);
    fmpq_mpoly_ctx_clear(ctx);
}

static void word_prime(ulong p)
{
    nmod_mpoly_ctx_t ctx;
    slong j;
    for (j = 0; j < 3; j++) if (order_name == order_names[j]) nmod_mpoly_ctx_init(ctx, nvars, orders[j], p);
#define P_RAND(P, S) nmod_mpoly_randtest_bound(P, state, (S).len, (S).bound + 1, ctx)
#define P_UNIT(F) flint_printf("%wu", nmod_mpoly_factor_get_constant_ui(F, ctx))
    CASES(nmod, ctx, P_RAND, P_UNIT);
    nmod_mpoly_ctx_clear(ctx);
}

int main(void)
{
    static const ulong primes[] = {UWORD(18446744073709551557), UWORD(2305843009213693951), 7, 3, 2};
    slong o, p;
    flint_rand_init(state);
    for (o = 0; o < 3; o++) {
        order_name = order_names[o];
        for (nvars = 2; nvars <= 4; nvars++) {
            small = 0;
            sprintf(kind, "Z");
            integers();
            if (nvars == 3) {
                sprintf(kind, "Q");
                rationals();
            }
            for (p = 0; p < 5; p++) {
                if ((p + nvars + o) % 2 == 0) continue;
                sprintf(kind, "P%lu", (unsigned long) primes[p]);
                small = primes[p] < 100;
                word_prime(primes[p]);
            }
        }
    }
    flint_rand_clear(state);
    return 0;
}
