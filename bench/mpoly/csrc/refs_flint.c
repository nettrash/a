/* FLINT driver of the mpoly scoreboard: fmpz_mpoly, fmpq_mpoly, nmod_mpoly and fmpz_mod_mpoly
 * behind one set of functions. A context has a kind (0 the integers, 1 the rationals, 2 a prime
 * of one word, 3 a prime of any size); a polynomial is a union of the four types, so a pointer
 * to it is a pointer to the type of the context's kind. Coefficients cross as decimal texts
 * ("-12", "3/4"), exponents as words, one row of the context's variables a term. Building and
 * reading polynomials is never timed; the operations below are what the harness times. */
#include <stdlib.h>
#include <string.h>
#include <flint/flint.h>
#include <flint/thread_support.h>
#include <flint/fmpz.h>
#include <flint/fmpq.h>
#include <flint/fmpz_mpoly.h>
#include <flint/fmpq_mpoly.h>
#include <flint/nmod_mpoly.h>
#include <flint/fmpz_mod_mpoly.h>
#include <flint/fmpz_mpoly_factor.h>
#include <flint/fmpq_mpoly_factor.h>
#include <flint/nmod_mpoly_factor.h>
#include <flint/fmpz_mod_mpoly_factor.h>

typedef struct {
    int kind;
    slong nv;
    union {
        fmpz_mpoly_ctx_t z;
        fmpq_mpoly_ctx_t q;
        nmod_mpoly_ctx_t n;
        fmpz_mod_mpoly_ctx_t f;
    } c;
} mctx;

typedef union {
    fmpz_mpoly_t z;
    fmpq_mpoly_t q;
    nmod_mpoly_t n;
    fmpz_mod_mpoly_t f;
} mpoly;

typedef union {
    fmpz_mpoly_factor_t z;
    fmpq_mpoly_factor_t q;
    nmod_mpoly_factor_t n;
    fmpz_mod_mpoly_factor_t f;
} mfac;

typedef struct {
    fmpz* z;
    fmpz** zp;
    fmpq* q;
    fmpq** qp;
    ulong* n;
    fmpz_t rz;
    fmpq_t rq;
    ulong rn;
} mpoint;

#define SW(c, Z, Q, N, F) \
    switch ((c)->kind) { case 0: Z; break; case 1: Q; break; case 2: N; break; default: F; break; }
/* fn(args) of the four types, the context last */
#define ALL(c, fn, Z, Q, N, F) \
    SW(c, fmpz_mpoly_##fn Z, fmpq_mpoly_##fn Q, nmod_mpoly_##fn N, fmpz_mod_mpoly_##fn F)

int mf_have(void) { return 1; }

const char* mf_version(void) { return FLINT_VERSION; }

mctx* mf_ctx_new(int kind, slong nv, int ord, const char* modulus) {
    flint_set_num_threads(1);
    mctx* c = malloc(sizeof(mctx));
    ordering_t o = ord == 0 ? ORD_LEX : ord == 1 ? ORD_DEGLEX : ORD_DEGREVLEX;
    c->kind = kind;
    c->nv = nv;
    if (kind == 0) fmpz_mpoly_ctx_init(c->c.z, nv, o);
    else if (kind == 1) fmpq_mpoly_ctx_init(c->c.q, nv, o);
    else if (kind == 2) nmod_mpoly_ctx_init(c->c.n, nv, o, strtoull(modulus, NULL, 10));
    else {
        fmpz_t p;
        fmpz_init(p);
        fmpz_set_str(p, modulus, 10);
        fmpz_mod_mpoly_ctx_init(c->c.f, nv, o, p);
        fmpz_clear(p);
    }
    return c;
}

mpoly* mf_new(mctx* c) {
    mpoly* p = malloc(sizeof(mpoly));
    ALL(c, init, (p->z, c->c.z), (p->q, c->c.q), (p->n, c->c.n), (p->f, c->c.f))
    return p;
}

void mf_free(mctx* c, mpoly* p) {
    ALL(c, clear, (p->z, c->c.z), (p->q, c->c.q), (p->n, c->c.n), (p->f, c->c.f))
    free(p);
}

/* p = the sum of the n terms coeffs[i] * x^exps[i*nv ..] */
void mf_set(mctx* c, mpoly* p, slong n, const char* const* coeffs, const ulong* exps) {
    fmpz_t z;
    fmpq_t q;
    fmpz_init(z);
    fmpq_init(q);
    ALL(c, zero, (p->z, c->c.z), (p->q, c->c.q), (p->n, c->c.n), (p->f, c->c.f))
    for (slong i = 0; i < n; i++) {
        const ulong* e = exps + i * c->nv;
        switch (c->kind) {
            case 0: fmpz_set_str(z, coeffs[i], 10); fmpz_mpoly_push_term_fmpz_ui(p->z, z, e, c->c.z); break;
            case 1: fmpq_set_str(q, coeffs[i], 10); fmpq_mpoly_push_term_fmpq_ui(p->q, q, e, c->c.q); break;
            case 2: nmod_mpoly_push_term_ui_ui(p->n, strtoull(coeffs[i], NULL, 10), e, c->c.n); break;
            default: fmpz_set_str(z, coeffs[i], 10); fmpz_mod_mpoly_push_term_fmpz_ui(p->f, z, e, c->c.f); break;
        }
    }
    ALL(c, sort_terms, (p->z, c->c.z), (p->q, c->c.q), (p->n, c->c.n), (p->f, c->c.f))
    ALL(c, combine_like_terms, (p->z, c->c.z), (p->q, c->c.q), (p->n, c->c.n), (p->f, c->c.f))
    fmpz_clear(z);
    fmpq_clear(q);
}

slong mf_len(mctx* c, mpoly* p) {
    slong n = 0;
    SW(c, n = fmpz_mpoly_length(p->z, c->c.z), n = fmpq_mpoly_length(p->q, c->c.q),
       n = nmod_mpoly_length(p->n, c->c.n), n = fmpz_mod_mpoly_length(p->f, c->c.f))
    return n;
}

/* The term i: its exponents into exps, its coefficient as a text to free with mf_str_free. */
char* mf_term(mctx* c, mpoly* p, slong i, ulong* exps) {
    char* s = NULL;
    fmpz_t z;
    fmpq_t q;
    fmpz_init(z);
    fmpq_init(q);
    switch (c->kind) {
        case 0:
            fmpz_mpoly_get_term_exp_ui(exps, p->z, i, c->c.z);
            fmpz_mpoly_get_term_coeff_fmpz(z, p->z, i, c->c.z);
            s = fmpz_get_str(NULL, 10, z);
            break;
        case 1:
            fmpq_mpoly_get_term_exp_ui(exps, p->q, i, c->c.q);
            fmpq_mpoly_get_term_coeff_fmpq(q, p->q, i, c->c.q);
            s = fmpq_get_str(NULL, 10, q);
            break;
        case 2:
            nmod_mpoly_get_term_exp_ui(exps, p->n, i, c->c.n);
            fmpz_set_ui(z, nmod_mpoly_get_term_coeff_ui(p->n, i, c->c.n));
            s = fmpz_get_str(NULL, 10, z);
            break;
        default:
            fmpz_mod_mpoly_get_term_exp_ui(exps, p->f, i, c->c.f);
            fmpz_mod_mpoly_get_term_coeff_fmpz(z, p->f, i, c->c.f);
            s = fmpz_get_str(NULL, 10, z);
            break;
    }
    fmpz_clear(z);
    fmpq_clear(q);
    return s;
}

void mf_str_free(char* s) { flint_free(s); }

/* ---------------------------------------------------------------- the timed operations */

void mf_mul(mctx* c, mpoly* r, mpoly* a, mpoly* b) {
    ALL(c, mul, (r->z, a->z, b->z, c->c.z), (r->q, a->q, b->q, c->c.q), (r->n, a->n, b->n, c->c.n), (r->f, a->f, b->f, c->c.f))
}

/* 1 and q = a / b where b divides a, 0 otherwise */
int mf_divides(mctx* c, mpoly* q, mpoly* a, mpoly* b) {
    int ok = 0;
    SW(c, ok = fmpz_mpoly_divides(q->z, a->z, b->z, c->c.z), ok = fmpq_mpoly_divides(q->q, a->q, b->q, c->c.q),
       ok = nmod_mpoly_divides(q->n, a->n, b->n, c->c.n), ok = fmpz_mod_mpoly_divides(q->f, a->f, b->f, c->c.f))
    return ok;
}

void mf_divrem(mctx* c, mpoly* q, mpoly* r, mpoly* a, mpoly* b) {
    ALL(c, divrem, (q->z, r->z, a->z, b->z, c->c.z), (q->q, r->q, a->q, b->q, c->c.q),
        (q->n, r->n, a->n, b->n, c->c.n), (q->f, r->f, a->f, b->f, c->c.f))
}

/* The division by the n divisors b[0..n], the quotients into q[0..n]. A pointer to the union is
 * a pointer to each of its members. */
void mf_divrem_ideal(mctx* c, mpoly** q, mpoly* r, mpoly* a, mpoly** b, slong n) {
    SW(c, fmpz_mpoly_divrem_ideal((fmpz_mpoly_struct**)q, r->z, a->z, (fmpz_mpoly_struct* const*)b, n, c->c.z),
       fmpq_mpoly_divrem_ideal((fmpq_mpoly_struct**)q, r->q, a->q, (fmpq_mpoly_struct* const*)b, n, c->c.q),
       nmod_mpoly_divrem_ideal((nmod_mpoly_struct**)q, r->n, a->n, (nmod_mpoly_struct* const*)b, n, c->c.n),
       fmpz_mod_mpoly_divrem_ideal((fmpz_mod_mpoly_struct**)q, r->f, a->f, (fmpz_mod_mpoly_struct* const*)b, n, c->c.f))
}

int mf_pow(mctx* c, mpoly* r, mpoly* a, ulong k) {
    int ok = 0;
    SW(c, ok = fmpz_mpoly_pow_ui(r->z, a->z, k, c->c.z), ok = fmpq_mpoly_pow_ui(r->q, a->q, k, c->c.q),
       ok = nmod_mpoly_pow_ui(r->n, a->n, k, c->c.n), ok = fmpz_mod_mpoly_pow_ui(r->f, a->f, k, c->c.f))
    return ok;
}

void mf_derivative(mctx* c, mpoly* r, mpoly* a, slong v) {
    ALL(c, derivative, (r->z, a->z, v, c->c.z), (r->q, a->q, v, c->c.q), (r->n, a->n, v, c->c.n), (r->f, a->f, v, c->c.f))
}

int mf_gcd(mctx* c, mpoly* g, mpoly* a, mpoly* b) {
    int ok = 0;
    SW(c, ok = fmpz_mpoly_gcd(g->z, a->z, b->z, c->c.z), ok = fmpq_mpoly_gcd(g->q, a->q, b->q, c->c.q),
       ok = nmod_mpoly_gcd(g->n, a->n, b->n, c->c.n), ok = fmpz_mod_mpoly_gcd(g->f, a->f, b->f, c->c.f))
    return ok;
}

int mf_resultant(mctx* c, mpoly* r, mpoly* a, mpoly* b, slong v) {
    int ok = 0;
    SW(c, ok = fmpz_mpoly_resultant(r->z, a->z, b->z, v, c->c.z), ok = fmpq_mpoly_resultant(r->q, a->q, b->q, v, c->c.q),
       ok = nmod_mpoly_resultant(r->n, a->n, b->n, v, c->c.n), ok = fmpz_mod_mpoly_resultant(r->f, a->f, b->f, v, c->c.f))
    return ok;
}

int mf_discriminant(mctx* c, mpoly* r, mpoly* a, slong v) {
    int ok = 0;
    SW(c, ok = fmpz_mpoly_discriminant(r->z, a->z, v, c->c.z), ok = fmpq_mpoly_discriminant(r->q, a->q, v, c->c.q),
       ok = nmod_mpoly_discriminant(r->n, a->n, v, c->c.n), ok = fmpz_mod_mpoly_discriminant(r->f, a->f, v, c->c.f))
    return ok;
}

/* ---------------------------------------------------------------- values at a point */

mpoint* mf_point_new(mctx* c, const char* const* vals) {
    mpoint* p = calloc(1, sizeof(mpoint));
    slong nv = c->nv;
    fmpz_init(p->rz);
    fmpq_init(p->rq);
    if (c->kind == 1) {
        p->q = flint_malloc(nv * sizeof(fmpq));
        p->qp = flint_malloc(nv * sizeof(fmpq*));
        for (slong i = 0; i < nv; i++) {
            fmpq_init(p->q + i);
            fmpq_set_str(p->q + i, vals[i], 10);
            p->qp[i] = p->q + i;
        }
    } else if (c->kind == 2) {
        p->n = flint_malloc(nv * sizeof(ulong));
        for (slong i = 0; i < nv; i++) p->n[i] = strtoull(vals[i], NULL, 10);
    } else {
        p->z = flint_malloc(nv * sizeof(fmpz));
        p->zp = flint_malloc(nv * sizeof(fmpz*));
        for (slong i = 0; i < nv; i++) {
            fmpz_init(p->z + i);
            fmpz_set_str(p->z + i, vals[i], 10);
            p->zp[i] = p->z + i;
        }
    }
    return p;
}

/* The value of a at the point, kept in the point. */
void mf_eval(mctx* c, mpoint* p, mpoly* a) {
    SW(c, (void)fmpz_mpoly_evaluate_all_fmpz(p->rz, a->z, p->zp, c->c.z),
       (void)fmpq_mpoly_evaluate_all_fmpq(p->rq, a->q, p->qp, c->c.q),
       p->rn = nmod_mpoly_evaluate_all_ui(a->n, p->n, c->c.n),
       fmpz_mod_mpoly_evaluate_all_fmpz(p->rz, a->f, p->zp, c->c.f))
}

char* mf_point_value(mctx* c, mpoint* p) {
    if (c->kind == 1) return fmpq_get_str(NULL, 10, p->rq);
    if (c->kind == 2) fmpz_set_ui(p->rz, p->rn);
    return fmpz_get_str(NULL, 10, p->rz);
}

/* ---------------------------------------------------------------- square-free factorisation */

mfac* mf_fac_new(mctx* c) {
    mfac* f = malloc(sizeof(mfac));
    ALL(c, factor_init, (f->z, c->c.z), (f->q, c->c.q), (f->n, c->c.n), (f->f, c->c.f))
    return f;
}

int mf_squarefree(mctx* c, mfac* f, mpoly* a) {
    int ok = 0;
    SW(c, ok = fmpz_mpoly_factor_squarefree(f->z, a->z, c->c.z), ok = fmpq_mpoly_factor_squarefree(f->q, a->q, c->c.q),
       ok = nmod_mpoly_factor_squarefree(f->n, a->n, c->c.n), ok = fmpz_mod_mpoly_factor_squarefree(f->f, a->f, c->c.f))
    return ok;
}

slong mf_fac_len(mctx* c, mfac* f) {
    slong n = 0;
    SW(c, n = fmpz_mpoly_factor_length(f->z, c->c.z), n = fmpq_mpoly_factor_length(f->q, c->c.q),
       n = nmod_mpoly_factor_length(f->n, c->c.n), n = fmpz_mod_mpoly_factor_length(f->f, c->c.f))
    return n;
}

/* The factor i into p; its multiplicity. */
slong mf_fac_get(mctx* c, mfac* f, slong i, mpoly* p) {
    slong e = 0;
    SW(c, (fmpz_mpoly_factor_get_base(p->z, f->z, i, c->c.z), e = fmpz_mpoly_factor_get_exp_si(f->z, i, c->c.z)),
       (fmpq_mpoly_factor_get_base(p->q, f->q, i, c->c.q), e = fmpq_mpoly_factor_get_exp_si(f->q, i, c->c.q)),
       (nmod_mpoly_factor_get_base(p->n, f->n, i, c->c.n), e = nmod_mpoly_factor_get_exp_si(f->n, i, c->c.n)),
       (fmpz_mod_mpoly_factor_get_base(p->f, f->f, i, c->c.f), e = fmpz_mod_mpoly_factor_get_exp_si(f->f, i, c->c.f)))
    return e;
}
