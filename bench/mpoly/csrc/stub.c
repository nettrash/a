/* In place of refs_flint.c where FLINT is not found: mf_have() answers 0 and the harness adds
 * no FLINT reference, so none of the other functions is ever called. */
#include <stdlib.h>
int mf_have(void) { return 0; }
const char* mf_version(void) { return ""; }
#define STUB(name) void* name(void) { abort(); }
STUB(mf_ctx_new) STUB(mf_new) STUB(mf_free) STUB(mf_set) STUB(mf_len) STUB(mf_term)
STUB(mf_str_free) STUB(mf_mul) STUB(mf_divides) STUB(mf_divrem) STUB(mf_divrem_ideal)
STUB(mf_pow) STUB(mf_derivative) STUB(mf_gcd) STUB(mf_resultant) STUB(mf_discriminant)
STUB(mf_point_new) STUB(mf_eval) STUB(mf_point_value) STUB(mf_fac_new) STUB(mf_squarefree)
STUB(mf_fac_len) STUB(mf_fac_get)
