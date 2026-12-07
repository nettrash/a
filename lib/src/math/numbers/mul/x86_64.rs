//! The `x86_64` kernels of the multiplication: rows of limb products added into a product, in
//! inline assembly with `mulx`.
//!
//! `mulx` (BMI2: Intel from Haswell, AMD from Excavator and Zen) multiplies `rdx` by a limb into
//! two registers and leaves the flags alone, so the multiplications of a row can sit between the
//! `adc` of its carry chains. A row `r += x * y` adds two terms into each position, the low limb of
//! `x_k y` and the high limb of `x_{k-1} y`, in two chains a step of four positions, as the aarch64
//! kernels do: chain 1 adds the row's limbs from memory to the low limbs (`adc reg, [mem]`), and its
//! carry out of the step is folded into the step's top high limb, which can take it; chain 2 adds
//! the high limbs one position up, and its carry stays in the carry flag for chain 1 of the next
//! step. The loops count with `dec`, which leaves the carry flag alone, and move the pointers with
//! `lea`. A step of four takes 13 registers: `rdx`, the eight halves of the products, the high
//! limb carried in, the two pointers and the count; the steps for the limbs left over reuse one of
//! the eight as their count.
//!
//! With ADX as well (Intel from Broadwell, AMD from Zen) the two chains of a row run side by
//! side, as in GMP's `coreibwl` and `zen` code: `adcx` adds through the carry flag alone and `adox`
//! through the overflow flag alone, so each limb of a row is `mulx`, `adcx` of the high limb below
//! it, `adox` of the row's limb from memory and a store, and neither chain waits for the other
//! (in the kernels above, the two chains of a step of four are one chain of nine additions).
//! Nothing between the limbs may write either flag, so these loops count with `lea` and leave by
//! `jrcxz`, the one jump on zero that reads no flags. A row needs three registers besides the
//! pointers and the counts, so a whole product, the triangle of a square and Montgomery's reduction
//! are each one piece of assembly, with the loop over the rows in it ([`mul_basecase_adx`],
//! [`sqr_triangle_adx`], [`redc_rows_adx`]). The last pass of a square, which doubles the triangle
//! and adds the squares of the limbs, is two chains too: `adcx` of a limb to itself, `adox` of
//! the half of a square ([`sqr_diag_adx`]).
//!
//! Without BMI2, which is looked up once and kept by the standard library, the portable kernels
//! run; with BMI2 and without ADX, the kernels of `mulx` and `adc`, and the last pass of a square
//! in the portable code: that pass is linear in the length.
//!
//! These kernels have been tested for correctness under emulation only; their speed has not been
//! measured.

use core::arch::asm;

#[path = "portable.rs"]
mod portable;

/// Sets the `n` limbs at `r` to the `n` limbs at `x` times `y`, and returns the limb above them:
/// one chain, the low limb of each product plus the high limb of the one below it.
///
/// # Safety
///
/// The CPU must have BMI2; `n >= 1`; the `n` limbs at `x` must be valid for reads and those at `r`
/// for writes, and `r` must be `x` or apart from it.
// Never inlined: the assembly takes 13 of the 14 general registers, which a caller's frame may
// not leave free (one built for a target CPU with BMI2 could inline it otherwise, and the build
// then fails for want of registers).
#[inline(never)]
#[target_feature(enable = "bmi2")]
unsafe fn mul_1_bmi2(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    let carry: u64;
    // SAFETY: the loops read limbs `0..n` of `x` and write limbs `0..n` of `r`, each limb of `x`
    // before the limb of `r` at its position; the asm uses no stack and names every register it
    // writes. `dec`, `lea`, `mov` and `mulx` leave the carry flag as it was.
    unsafe {
        asm!(
            // The count of single steps, `n mod 4`, and of steps of four, `n / 4`, each one more,
            // as each loop is entered at its closing `dec`; then the carry and `hp` cleared.
            "mov {h3}, {n}",
            "and {h3}, 3",
            "inc {h3}",
            "shr {n}, 2",
            "inc {n}",
            "xor {hp:e}, {hp:e}",
            "jmp 3f",
            "2:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "adc {l0}, {hp}",
            "mov qword ptr [{rp}], {l0}",
            "mov {hp}, {h0}",
            "lea {xp}, [{xp} + 8]",
            "lea {rp}, [{rp} + 8]",
            "3:",
            "dec {h3}",
            "jnz 2b",
            "jmp 5f",
            "4:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "mulx {h1}, {l1}, qword ptr [{xp} + 8]",
            "adc {l0}, {hp}",
            "adc {l1}, {h0}",
            "mulx {h2}, {l2}, qword ptr [{xp} + 16]",
            "mulx {hp}, {l3}, qword ptr [{xp} + 24]",
            "adc {l2}, {h1}",
            "adc {l3}, {h2}",
            "mov qword ptr [{rp}], {l0}",
            "mov qword ptr [{rp} + 8], {l1}",
            "mov qword ptr [{rp} + 16], {l2}",
            "mov qword ptr [{rp} + 24], {l3}",
            "lea {xp}, [{xp} + 32]",
            "lea {rp}, [{rp} + 32]",
            "5:",
            "dec {n}",
            "jnz 4b",
            "adc {hp}, 0",
            rp = inout(reg) r => _, xp = inout(reg) x => _, n = inout(reg) n => _,
            in("rdx") y,
            hp = out(reg) carry,
            l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
            h0 = out(reg) _, h1 = out(reg) _, h2 = out(reg) _, h3 = out(reg) _,
            options(nostack),
        );
    }
    carry
}

/// Adds the `n` limbs at `x` times `y` to the `n` limbs at `r`, and returns the limb that carries
/// out of them: two chains a step, as the module documentation describes.
///
/// # Safety
///
/// The CPU must have BMI2; `n >= 1`; the `n` limbs at `x` must be valid for reads and those at `r`
/// for reads and writes, and apart from them.
// Never inlined: the assembly takes 13 of the 14 general registers, which a caller's frame may
// not leave free (one built for a target CPU with BMI2 could inline it otherwise, and the build
// then fails for want of registers).
#[inline(never)]
#[target_feature(enable = "bmi2")]
unsafe fn addmul_1(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    let carry: u64;
    // SAFETY: as in `mul_1`, with limbs `0..n` of `r` read before they are written.
    unsafe {
        asm!(
            "mov {h3}, {n}",
            "and {h3}, 3",
            "inc {h3}",
            "shr {n}, 2",
            "inc {n}",
            "xor {hp:e}, {hp:e}",
            "jmp 3f",
            "2:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "adc {l0}, qword ptr [{rp}]",
            "adc {h0}, 0",
            "add {l0}, {hp}",
            "mov qword ptr [{rp}], {l0}",
            "mov {hp}, {h0}",
            "lea {xp}, [{xp} + 8]",
            "lea {rp}, [{rp} + 8]",
            "3:",
            "dec {h3}",
            "jnz 2b",
            "jmp 5f",
            "4:",
            "mulx {h0}, {l0}, qword ptr [{xp}]",
            "mulx {h1}, {l1}, qword ptr [{xp} + 8]",
            "mulx {h2}, {l2}, qword ptr [{xp} + 16]",
            "mulx {h3}, {l3}, qword ptr [{xp} + 24]",
            "adc {l0}, qword ptr [{rp}]",
            "adc {l1}, qword ptr [{rp} + 8]",
            "adc {l2}, qword ptr [{rp} + 16]",
            "adc {l3}, qword ptr [{rp} + 24]",
            "adc {h3}, 0",
            "add {l0}, {hp}",
            "adc {l1}, {h0}",
            "adc {l2}, {h1}",
            "adc {l3}, {h2}",
            "mov qword ptr [{rp}], {l0}",
            "mov qword ptr [{rp} + 8], {l1}",
            "mov qword ptr [{rp} + 16], {l2}",
            "mov qword ptr [{rp} + 24], {l3}",
            "mov {hp}, {h3}",
            "lea {xp}, [{xp} + 32]",
            "lea {rp}, [{rp} + 32]",
            "5:",
            "dec {n}",
            "jnz 4b",
            "adc {hp}, 0",
            rp = inout(reg) r => _, xp = inout(reg) x => _, n = inout(reg) n => _,
            in("rdx") y,
            hp = out(reg) carry,
            l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
            h0 = out(reg) _, h1 = out(reg) _, h2 = out(reg) _, h3 = out(reg) _,
            options(nostack),
        );
    }
    carry
}

/// Sets the `n` limbs at `r` to the `n` limbs at `x` times `y`, and returns the limb above them:
/// the kernel with BMI2, the portable code without, for the linear steps of Toom's methods.
///
/// # Safety
///
/// `n >= 1`; the `n` limbs at `x` must be valid for reads and those at `r` for writes, and `r`
/// must be `x` or apart from it.
#[inline]
pub(super) unsafe fn mul_1(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    // SAFETY: forwarded; BMI2 is checked before its kernel runs.
    unsafe {
        if bmi2() {
            mul_1_bmi2(r, x, n, y)
        } else {
            portable::mul_1(r, x, n, y)
        }
    }
}

/// Sets the `n` little-endian limbs at `r` to those at `x` times `y`, at any addresses, and returns
/// the limb above them: the kernel with BMI2, whose `mov`s take any address; the portable code,
/// which reads bytes, without.
///
/// # Safety
///
/// As for [`mul_1`], for the `8 n` bytes at each pointer.
#[inline]
pub(crate) unsafe fn mul_1_bytes(r: *mut u8, x: *const u8, n: usize, y: u64) -> u64 {
    // SAFETY: forwarded; BMI2 is checked before its kernel runs, and its pointers are not
    // dereferenced in Rust.
    unsafe {
        if bmi2() {
            mul_1_bmi2(r.cast(), x.cast(), n, y)
        } else {
            portable::mul_1_bytes(r, x, n, y)
        }
    }
}

/// Adds the `n` little-endian limbs at `x` times `y` to those at `r`, at any addresses, and returns
/// the limb that carries out of them: a kernel with BMI2, whose `mov`s and additions from memory
/// take any address; the portable code, which reads bytes, without.
///
/// # Safety
///
/// `n >= 1`; the `8 n` bytes at `x` must be valid for reads and those at `r` for reads and writes,
/// and apart from them.
#[inline]
pub(crate) unsafe fn addmul_1_bytes(r: *mut u8, x: *const u8, n: usize, y: u64) -> u64 {
    // SAFETY: forwarded; BMI2 is checked before its kernel runs, and its pointers are not
    // dereferenced in Rust.
    unsafe {
        if adx() {
            addmul_1_adx(r.cast(), x.cast(), n, y)
        } else if bmi2() {
            addmul_1(r.cast(), x.cast(), n, y)
        } else {
            portable::addmul_1_bytes(r, x, n, y)
        }
    }
}

/// Completes an exact division in place, as the portable code does.
///
/// # Safety
///
/// `n >= 1`; the `n` limbs at `r` must be valid for reads and writes.
#[inline]
pub(super) unsafe fn divexact_finish(r: *mut u64, n: usize) {
    // SAFETY: forwarded.
    unsafe { portable::divexact_finish(r, n) }
}

/// Doubles the `2n` limbs at `r` and adds the squares of the `n` limbs at `x` at the even
/// positions, as the portable code does.
///
/// # Safety
///
/// `n >= 1`; the `2n` limbs at `r` must be valid for reads and writes, the `n` at `x` for reads,
/// apart from them, and the top bit of `r` clear.
#[inline]
pub(super) unsafe fn double_and_add_squares(r: *mut u64, x: *const u64, n: usize) {
    // SAFETY: forwarded.
    unsafe { portable::double_and_add_squares(r, x, n) }
}

/// Whether the CPU has BMI2, which the kernels need: looked up once, by the standard library.
#[inline(always)]
fn bmi2() -> bool {
    !cfg!(a_baseline) && std::is_x86_feature_detected!("bmi2")
}

/// Whether the CPU has BMI2 and ADX, which the kernels of two flags need: looked up once, by the
/// standard library.
#[inline(always)]
pub(in super::super) fn adx() -> bool {
    !cfg!(a_baseline)
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("adx")
}

/// The assembly of one row with ADX: adds (with `"adox"`) or writes (without) the `{len}` limbs
/// at `{xp}` times `rdx` to the `{len}` limbs at `{rp}`, `{len} >= 1`, and leaves the limb that
/// carries out of them in `{hp}` and both pointers past the row. It writes `rcx`, `{n4}`, `{l0}`,
/// `{h0}` and the flags, and keeps `{len}` and `rdx`.
///
/// The limbs left over from steps of four go first, counted in `rcx`; then the steps of four,
/// entered at their closing test. `xor` clears both flags, and nothing after it writes them but
/// `adcx` (the carry flag: the low limb of a product and the high limb of the one below) and
/// `adox` (the overflow flag: the row's limb), until both carries are added to the top high limb,
/// which can take them.
macro_rules! row {
    ($($adox:literal)?) => {
        concat!(
            "mov rcx, {len}\n",
            "mov {n4}, {len}\n",
            "shr {n4}, 2\n",
            "and ecx, 3\n",
            "xor {hp:e}, {hp:e}\n",
            "jrcxz 3f\n",
            "2:\n",
            "mulx {h0}, {l0}, qword ptr [{xp}]\n",
            "adcx {l0}, {hp}\n",
            $(concat!($adox, " {l0}, qword ptr [{rp}]\n"),)?
            "mov qword ptr [{rp}], {l0}\n",
            "mov {hp}, {h0}\n",
            "lea {xp}, [{xp} + 8]\n",
            "lea {rp}, [{rp} + 8]\n",
            "lea rcx, [rcx - 1]\n",
            "jrcxz 3f\n",
            "jmp 2b\n",
            "3:\n",
            "mov rcx, {n4}\n",
            "jmp 6f\n",
            "4:\n",
            "mulx {h0}, {l0}, qword ptr [{xp}]\n",
            "adcx {l0}, {hp}\n",
            $(concat!($adox, " {l0}, qword ptr [{rp}]\n"),)?
            "mov qword ptr [{rp}], {l0}\n",
            "mulx {hp}, {l0}, qword ptr [{xp} + 8]\n",
            "adcx {l0}, {h0}\n",
            $(concat!($adox, " {l0}, qword ptr [{rp} + 8]\n"),)?
            "mov qword ptr [{rp} + 8], {l0}\n",
            "mulx {h0}, {l0}, qword ptr [{xp} + 16]\n",
            "adcx {l0}, {hp}\n",
            $(concat!($adox, " {l0}, qword ptr [{rp} + 16]\n"),)?
            "mov qword ptr [{rp} + 16], {l0}\n",
            "mulx {hp}, {l0}, qword ptr [{xp} + 24]\n",
            "adcx {l0}, {h0}\n",
            $(concat!($adox, " {l0}, qword ptr [{rp} + 24]\n"),)?
            "mov qword ptr [{rp} + 24], {l0}\n",
            "lea {xp}, [{xp} + 32]\n",
            "lea {rp}, [{rp} + 32]\n",
            "lea rcx, [rcx - 1]\n",
            "6:\n",
            "jrcxz 5f\n",
            "jmp 4b\n",
            "5:\n",
            "mov {l0:e}, 0\n",
            "adcx {hp}, {l0}\n",
            "adox {hp}, {l0}\n",
        )
    };
}

/// [`addmul_1`] with ADX: the two chains side by side, as the module documentation describes.
///
/// # Safety
///
/// As for [`addmul_1`], and the CPU must have ADX too.
// Never inlined, as the kernels above are not: the assembly names `rcx` and `rdx` and takes seven
// registers more.
#[inline(never)]
#[target_feature(enable = "bmi2,adx")]
unsafe fn addmul_1_adx(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    let carry: u64;
    // SAFETY: the row reads limbs `0..n` of `x` and `r` and writes limbs `0..n` of `r`, each limb
    // read before it is written; the asm uses no stack and names every register it writes.
    // `lea`, `mov`, `mulx` and `jrcxz` leave the flags as they were.
    unsafe {
        asm!(
            row!("adox"),
            rp = inout(reg) r => _, xp = inout(reg) x => _, len = in(reg) n,
            in("rdx") y, out("rcx") _,
            hp = out(reg) carry,
            n4 = out(reg) _, l0 = out(reg) _, h0 = out(reg) _,
            options(nostack),
        );
    }
    carry
}

/// Sets the `nx + ny` limbs at `r` to the product of the `nx` limbs at `x` and the `ny` at `y`,
/// with ADX: the row of the first limb of `y` written, each row after it added a limb higher, and
/// the limb that carries out of a row written above it.
///
/// # Safety
///
/// The CPU must have BMI2 and ADX; `nx >= 1` and `ny >= 1`; the limbs of `x` and `y` must be
/// valid for reads and those of `r` for writes, and `r` apart from both.
#[inline(never)]
#[target_feature(enable = "bmi2,adx")]
unsafe fn mul_basecase_adx(r: *mut u64, x: *const u64, nx: usize, y: *const u64, ny: usize) {
    // SAFETY: row `j` reads limbs `0..nx` of `x` and limb `j` of `y`, reads (but for the first
    // row) and writes limbs `j..j + nx` of `r`, which the rows before it wrote, and writes limb
    // `j + nx`; the asm uses no stack and names every register it writes. Between two rows the
    // flags are dead, so `sub` and `dec` may write them.
    unsafe {
        asm!(
            "mov rdx, qword ptr [{yp}]",
            row!(),
            "mov qword ptr [{rp}], {hp}",
            "jmp 8f",
            // The next row: both pointers back by the row's length, the row's a limb up.
            "7:",
            "lea {l0}, [{len}*8]",
            "sub {xp}, {l0}",
            "sub {rp}, {l0}",
            "lea {rp}, [{rp} + 8]",
            "lea {yp}, [{yp} + 8]",
            "mov rdx, qword ptr [{yp}]",
            row!("adox"),
            "mov qword ptr [{rp}], {hp}",
            "8:",
            "dec {yc}",
            "jnz 7b",
            rp = inout(reg) r => _, xp = inout(reg) x => _, len = in(reg) nx,
            yp = inout(reg) y => _, yc = inout(reg) ny => _,
            out("rdx") _, out("rcx") _,
            hp = out(reg) _, n4 = out(reg) _, l0 = out(reg) _, h0 = out(reg) _,
            options(nostack),
        );
    }
}

/// Sets limbs `1..2n - 1` of `r` to the sum of the products `x_i x_j B^(i + j)` over `i < j`, the
/// triangle of the square of the `n` limbs at `x`, with ADX: row `i` adds `x_i` times the limbs
/// above it at limb `2i + 1` (the first row writes), and the limb that carries out of it is
/// written at limb `n + i`.
///
/// # Safety
///
/// The CPU must have BMI2 and ADX; `n >= 2`; the limbs of `x` must be valid for reads and the
/// `2n` of `r` for writes, and apart from them.
#[inline(never)]
#[target_feature(enable = "bmi2,adx")]
unsafe fn sqr_triangle_adx(r: *mut u64, x: *const u64, n: usize) {
    // SAFETY: row `i`, of `n - 1 - i` limbs, reads limbs `i..n` of `x`, reads (but for the first
    // row) and writes limbs `2i + 1..n + i` of `r`, which the rows before it wrote, and writes
    // limb `n + i`, below `2n - 1`; the asm uses no stack and names every register it writes.
    // Between two rows the flags are dead, so `sub` and `dec` may write them.
    unsafe {
        asm!(
            "mov rdx, qword ptr [{xp} - 8]",
            row!(),
            "mov qword ptr [{rp}], {hp}",
            "jmp 8f",
            // The next row, a limb shorter: it starts a limb later in `x`, two limbs later in `r`.
            "7:",
            "lea {l0}, [{len}*8]",
            "sub {xp}, {l0}",
            "sub {rp}, {l0}",
            "lea {rp}, [{rp} + 8]",
            "mov rdx, qword ptr [{xp} - 8]",
            row!("adox"),
            "mov qword ptr [{rp}], {hp}",
            "8:",
            "dec {len}",
            "jnz 7b",
            rp = inout(reg) r.add(1) => _, xp = inout(reg) x.add(1) => _,
            len = inout(reg) n - 1 => _,
            out("rdx") _, out("rcx") _,
            hp = out(reg) _, n4 = out(reg) _, l0 = out(reg) _, h0 = out(reg) _,
            options(nostack),
        );
    }
}

/// [`double_and_add_squares`] with ADX: each limb of `r` added to itself through the carry flag,
/// and a half of the square of a limb of `x` added to it through the overflow flag, two limbs of
/// `x` a step.
///
/// # Safety
///
/// As for [`double_and_add_squares`], and the CPU must have BMI2 and ADX.
#[inline(never)]
#[target_feature(enable = "bmi2,adx")]
unsafe fn sqr_diag_adx(r: *mut u64, x: *const u64, n: usize) {
    // SAFETY: the loops read limbs `0..n` of `x` and read and write limbs `0..2n` of `r`; the asm
    // uses no stack and names every register it writes. `and` clears both flags, and `lea`, `mov`,
    // `mulx` and `jrcxz` leave them as they were. The doubled limbs and the squares fit `2n` limbs
    // (the top bit of `r` is clear), so both flags are clear at the end.
    unsafe {
        asm!(
            "mov {c2}, rcx",
            "shr {c2}, 1",
            "and ecx, 1",
            "jrcxz 3f",
            "mov rdx, qword ptr [{xp}]",
            "mulx {hi}, {lo}, rdx",
            "mov {t}, qword ptr [{rp}]",
            "adcx {t}, {t}",
            "adox {t}, {lo}",
            "mov qword ptr [{rp}], {t}",
            "mov {t}, qword ptr [{rp} + 8]",
            "adcx {t}, {t}",
            "adox {t}, {hi}",
            "mov qword ptr [{rp} + 8], {t}",
            "lea {xp}, [{xp} + 8]",
            "lea {rp}, [{rp} + 16]",
            "3:",
            "mov rcx, {c2}",
            "jmp 6f",
            "4:",
            "mov rdx, qword ptr [{xp}]",
            "mulx {hi}, {lo}, rdx",
            "mov {t}, qword ptr [{rp}]",
            "adcx {t}, {t}",
            "adox {t}, {lo}",
            "mov qword ptr [{rp}], {t}",
            "mov {t}, qword ptr [{rp} + 8]",
            "adcx {t}, {t}",
            "adox {t}, {hi}",
            "mov qword ptr [{rp} + 8], {t}",
            "mov rdx, qword ptr [{xp} + 8]",
            "mulx {hi}, {lo}, rdx",
            "mov {t}, qword ptr [{rp} + 16]",
            "adcx {t}, {t}",
            "adox {t}, {lo}",
            "mov qword ptr [{rp} + 16], {t}",
            "mov {t}, qword ptr [{rp} + 24]",
            "adcx {t}, {t}",
            "adox {t}, {hi}",
            "mov qword ptr [{rp} + 24], {t}",
            "lea {xp}, [{xp} + 16]",
            "lea {rp}, [{rp} + 32]",
            "lea rcx, [rcx - 1]",
            "6:",
            "jrcxz 5f",
            "jmp 4b",
            "5:",
            rp = inout(reg) r => _, xp = inout(reg) x => _,
            inout("rcx") n => _, out("rdx") _,
            c2 = out(reg) _, lo = out(reg) _, hi = out(reg) _, t = out(reg) _,
            options(nostack),
        );
    }
}

/// Montgomery's reduction a limb at a time, the rows of REDC with ADX: for each of the `n` low
/// limbs of the `2n` at `u`, from the lowest, adds the `n` limbs at `m` times
/// `q = u_j minv mod B` at limb `j`, which makes limb `j` zero, and writes there the limb that
/// carries out of the row, which belongs at limb `j + n`.
///
/// # Safety
///
/// The CPU must have BMI2 and ADX; `n >= 1`; the `2n` limbs at `u` must be valid for reads and
/// writes and the `n` at `m` for reads, apart from them.
#[inline(never)]
#[target_feature(enable = "bmi2,adx")]
pub(in super::super) unsafe fn redc_rows_adx(u: *mut u64, m: *const u64, n: usize, minv: u64) {
    // SAFETY: row `j` reads limbs `0..n` of `m` and reads and writes limbs `j..j + n` of `u`,
    // below `2n`; the asm uses no stack and names every register it writes. Between two rows the
    // flags are dead, so `imul`, `sub` and `dec` may write them.
    unsafe {
        asm!(
            "7:",
            "mov rdx, qword ptr [{rp}]",
            "imul rdx, {minv}",
            row!("adox"),
            // The carry to the row's first limb, and both pointers back: the next row starts a
            // limb up.
            "lea {l0}, [{len}*8]",
            "sub {xp}, {l0}",
            "sub {rp}, {l0}",
            "mov qword ptr [{rp}], {hp}",
            "lea {rp}, [{rp} + 8]",
            "dec {rows}",
            "jnz 7b",
            rp = inout(reg) u => _, xp = inout(reg) m => _, len = in(reg) n,
            rows = inout(reg) n => _, minv = in(reg) minv,
            out("rdx") _, out("rcx") _,
            hp = out(reg) _, n4 = out(reg) _, l0 = out(reg) _, h0 = out(reg) _,
            options(nostack),
        );
    }
}

/// Sets the `nx + ny` limbs at `r` to the product of the `nx` limbs at `x` and the `ny` at `y`:
/// the portable code without BMI2 and for the smallest shapes, otherwise one row a pass, the
/// rows in one piece of assembly with ADX.
///
/// # Safety
///
/// `nx >= ny >= 1`; the limbs of `x` and `y` must be valid for reads and those of `r` for writes,
/// and `r` apart from both.
#[inline]
pub(super) unsafe fn mul_basecase(r: *mut u64, x: *const u64, nx: usize, y: *const u64, ny: usize) {
    // SAFETY: forwarded; BMI2 is checked before its kernels run, and each row adds into limbs of
    // `r` that the rows before it wrote, and writes the one above them.
    unsafe {
        if !bmi2() || nx <= 3 || (ny == 1 && nx <= 8) {
            portable::mul_basecase(r, x, nx, y, ny);
        } else if adx() {
            mul_basecase_adx(r, x, nx, y, ny);
        } else {
            mul_basecase_bmi2(r, x, nx, y, ny);
        }
    }
}

/// [`mul_basecase`] by the rows of `mulx` and `adc`, one call a row.
///
/// # Safety
///
/// As for [`mul_basecase`], and the CPU must have BMI2.
#[inline]
unsafe fn mul_basecase_bmi2(r: *mut u64, x: *const u64, nx: usize, y: *const u64, ny: usize) {
    // SAFETY: as the caller guarantees; each row adds into limbs of `r` that the rows before it
    // wrote, and writes the one above them.
    unsafe {
        *r.add(nx) = mul_1_bmi2(r, x, nx, *y);
        for j in 1..ny {
            *r.add(nx + j) = addmul_1(r.add(j), x, nx, *y.add(j));
        }
    }
}

/// [`addmul_1_adx`] when the CPU has BMI2 and ADX, [`addmul_1`] when it has BMI2, the portable
/// kernel's otherwise.
///
/// # Safety
///
/// As for [`addmul_1`], but for BMI2.
#[inline]
pub(in super::super) unsafe fn addmul_1_any(r: *mut u64, x: *const u64, n: usize, y: u64) -> u64 {
    // SAFETY: as the caller guarantees, and the features are checked before their kernels run.
    unsafe {
        if adx() {
            addmul_1_adx(r, x, n, y)
        } else if bmi2() {
            addmul_1(r, x, n, y)
        } else {
            portable::addmul_1(r, x, n, y)
        }
    }
}

/// Sets the `2n` limbs at `r` to the square of the `n` limbs at `x`: the products of two
/// different limbs once, by rows, then doubled with the squares added.
///
/// # Safety
///
/// `n >= 1`; the limbs of `x` must be valid for reads and those of `r` for writes, and apart from
/// them.
#[inline]
pub(super) unsafe fn sqr_basecase(r: *mut u64, x: *const u64, n: usize) {
    // SAFETY: as in `portable::sqr_basecase`, whose last passes this shares.
    unsafe {
        if !bmi2() || n <= 3 {
            portable::sqr_basecase(r, x, n);
        } else if adx() {
            sqr_basecase_adx(r, x, n);
        } else {
            sqr_basecase_bmi2(r, x, n);
        }
    }
}

/// [`sqr_basecase`] with ADX: the triangle in one piece of assembly, the last pass in another.
///
/// # Safety
///
/// As for [`sqr_basecase`], `n >= 2`, and the CPU must have BMI2 and ADX.
#[inline]
unsafe fn sqr_basecase_adx(r: *mut u64, x: *const u64, n: usize) {
    // SAFETY: as the caller guarantees: the triangle writes limbs `1..2n - 1`, below `B^(2n - 1)`
    // by half, so the top bit is clear.
    unsafe {
        sqr_triangle_adx(r, x, n);
        *r = 0;
        *r.add(2 * n - 1) = 0;
        sqr_diag_adx(r, x, n);
    }
}

/// [`sqr_basecase`] by the rows of `mulx` and `adc`, one call a row, and the portable last pass.
///
/// # Safety
///
/// As for [`sqr_basecase`], `n >= 2`, and the CPU must have BMI2.
#[inline]
unsafe fn sqr_basecase_bmi2(r: *mut u64, x: *const u64, n: usize) {
    // SAFETY: as in `portable::sqr_basecase`, whose last pass this shares.
    unsafe {
        *r.add(n) = mul_1_bmi2(r.add(1), x.add(1), n - 1, *x);
        for i in 1..n - 1 {
            *r.add(n + i) = addmul_1(r.add(2 * i + 1), x.add(i + 1), n - i - 1, *x.add(i));
        }
        *r = 0;
        *r.add(2 * n - 1) = 0;
        portable::double_and_add_squares(r, x, n);
    }
}

/// Each set of kernels by itself, for the tests: `set` 0 is the portable code, 1 the kernels of
/// BMI2, 2 those of BMI2 and ADX. Each function returns `false`, and does nothing, when the CPU
/// lacks the set (every set but the portable one under `--cfg a_baseline`).
pub(super) mod sets {
    use super::{
        addmul_1_adx, adx, bmi2, mul_1_bmi2, mul_basecase_adx, mul_basecase_bmi2, portable,
        redc_rows_adx, sqr_basecase_adx, sqr_basecase_bmi2,
    };

    /// Whether the CPU has the set.
    fn has(set: u8) -> bool {
        match set {
            0 => true,
            1 => bmi2(),
            2 => adx(),
            _ => false,
        }
    }

    /// `r = x y` for `x.len() >= y.len() >= 1` and `r` of both lengths together.
    pub(in super::super) fn mul_basecase(set: u8, r: &mut [u64], x: &[u64], y: &[u64]) -> bool {
        let (nx, ny) = (x.len(), y.len());
        assert!(nx >= ny && ny >= 1 && r.len() == nx + ny);
        // SAFETY: the limbs of the slices, `r` a unique borrow apart from both; the set is checked.
        unsafe {
            match set {
                _ if !has(set) => return false,
                0 => portable::mul_basecase(r.as_mut_ptr(), x.as_ptr(), nx, y.as_ptr(), ny),
                1 => mul_basecase_bmi2(r.as_mut_ptr(), x.as_ptr(), nx, y.as_ptr(), ny),
                _ => mul_basecase_adx(r.as_mut_ptr(), x.as_ptr(), nx, y.as_ptr(), ny),
            }
        }
        true
    }

    /// `r = x^2` for `x` of at least two limbs and `r` twice as long.
    pub(in super::super) fn sqr_basecase(set: u8, r: &mut [u64], x: &[u64]) -> bool {
        let n = x.len();
        assert!(n >= 2 && r.len() == 2 * n);
        // SAFETY: the limbs of the slices, `r` a unique borrow apart from `x`; the set is checked.
        unsafe {
            match set {
                _ if !has(set) => return false,
                0 => portable::sqr_basecase(r.as_mut_ptr(), x.as_ptr(), n),
                1 => sqr_basecase_bmi2(r.as_mut_ptr(), x.as_ptr(), n),
                _ => sqr_basecase_adx(r.as_mut_ptr(), x.as_ptr(), n),
            }
        }
        true
    }

    /// `r += x y` for `x` as long as `r`, not empty: the limb that carries out.
    pub(in super::super) fn addmul_1(set: u8, r: &mut [u64], x: &[u64], y: u64) -> Option<u64> {
        let n = x.len();
        assert!(n >= 1 && r.len() == n);
        // SAFETY: the limbs of the slices, `r` a unique borrow apart from `x`; the set is checked.
        unsafe {
            match set {
                _ if !has(set) => None,
                0 => Some(portable::addmul_1(r.as_mut_ptr(), x.as_ptr(), n, y)),
                1 => Some(super::addmul_1(r.as_mut_ptr(), x.as_ptr(), n, y)),
                _ => Some(addmul_1_adx(r.as_mut_ptr(), x.as_ptr(), n, y)),
            }
        }
    }

    /// `r = x y` for `x` as long as `r`, not empty: the limb above. Sets 1 and 2 are one kernel.
    pub(in super::super) fn mul_1(set: u8, r: &mut [u64], x: &[u64], y: u64) -> Option<u64> {
        let n = x.len();
        assert!(n >= 1 && r.len() == n);
        // SAFETY: the limbs of the slices, `r` a unique borrow apart from `x`; the set is checked.
        unsafe {
            match set {
                _ if !has(set) => None,
                0 => Some(portable::mul_1(r.as_mut_ptr(), x.as_ptr(), n, y)),
                _ => Some(mul_1_bmi2(r.as_mut_ptr(), x.as_ptr(), n, y)),
            }
        }
    }

    /// The rows of REDC over the `2n` limbs of `u` for the `n >= 1` of `m`: set 0 by the portable
    /// rows, set 2 by the assembly; there is no set 1.
    pub(in super::super) fn redc_rows(set: u8, u: &mut [u64], m: &[u64], minv: u64) -> bool {
        let n = m.len();
        assert!(n >= 1 && u.len() == 2 * n);
        // SAFETY: the limbs of the slices, `u` a unique borrow apart from `m`; the set is checked.
        unsafe {
            match set {
                0 => {
                    let u = u.as_mut_ptr();
                    for j in 0..n {
                        let q = (*u.add(j)).wrapping_mul(minv);
                        *u.add(j) = portable::addmul_1(u.add(j), m.as_ptr(), n, q);
                    }
                }
                2 if has(2) => redc_rows_adx(u.as_mut_ptr(), m.as_ptr(), n, minv),
                _ => return false,
            }
        }
        true
    }
}
