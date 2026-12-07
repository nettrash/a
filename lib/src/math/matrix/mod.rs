//! Matrices: a [`Matrix<T>`] is a rectangular array of elements of the type `T`, which is `f32`,
//! `f64`, [`Complex<f32>`](crate::math::complex::Complex),
//! [`Complex<f64>`](crate::math::complex::Complex), [`Number`](crate::math::numbers::Number),
//! [`Rational`](crate::math::rational::Rational), [`BigFloat`](crate::math::float::BigFloat) or
//! [`BigComplex`](crate::math::float::BigComplex); a [`ModMatrix`] is a matrix over a prime
//! field `GF(p)` with `p < 2^64`, and a [`BitMatrix`] one over `GF(2)`, 64 elements a word.
//!
//! Matrices of `f32` and `f64` and of their complex numbers have LAPACK's decompositions,
//! eigenvalues, singular values and functions of matrices. Matrices of numbers and rationals have
//! exact determinants, ranks, solutions, inverses and null spaces: the determinant by Bareiss's
//! elimination, by its residues modulo primes or by Dixon's p-adic lifting, chosen by the order and
//! the length of the integers, and the products of numbers by Strassen–Winograd's recursion. A
//! `Matrix<Number>` also has its Hermite and Smith normal forms with their unimodular
//! transformations ([`Matrix::hermite_normal_form`], [`Matrix::smith_normal_form`]), and its rows
//! are the bases that [`a::math::lattice`](crate::math::lattice) reduces. [`ModMatrix`] has the PLE
//! decomposition and what rests on it, with Strassen–Winograd's products; [`BitMatrix`] has the
//! products of the method of the Four Russians (M4RM) and Bard's elimination (M4RI).

/// Defines the function `$name` as `$body`, a function of the same arguments marked
/// `#[inline(always)]`, and on x86-64 also as a copy of `$body` compiled for AVX2 and FMA, which
/// runs instead when the processor is found to have both: the loops of `$body` and of what is
/// inlined into it then use vectors of 256 bits, and its fused multiply-adds are instructions
/// rather than calls of the library, with the same results. On other targets `$name` is `$body`.
macro_rules! avx2_fma_copy {
    ($(#[$m:meta])* $vis:vis fn $name:ident<$($g:ident: $bound:path),*>($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $body:ident) => {
        $(#[$m])*
        $vis fn $name<$($g: $bound),*>($($arg: $ty),*) $(-> $ret)? {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn copy<$($g: $bound),*>($($arg: $ty),*) $(-> $ret)? {
                    $body($($arg),*)
                }
                if $crate::math::matrix::x86::avx2_fma() {
                    // SAFETY: the processor has AVX2 and FMA.
                    return unsafe { copy($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident<$g:ident: $bound:path, const $k:ident: usize>($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $body:ident) => {
        $(#[$m])*
        $vis fn $name<$g: $bound, const $k: usize>($($arg: $ty),*) $(-> $ret)? {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn copy<$g: $bound, const $k: usize>($($arg: $ty),*) $(-> $ret)? {
                    $body::<$g, $k>($($arg),*)
                }
                if $crate::math::matrix::x86::avx2_fma() {
                    // SAFETY: the processor has AVX2 and FMA.
                    return unsafe { copy::<$g, $k>($($arg),*) };
                }
            }
            $body::<$g, $k>($($arg),*)
        }
    };
}
pub(crate) use avx2_fma_copy;

/// [`avx2_fma_copy`] for a method of `&self` or `&mut self`, with a constant parameter or none:
/// defines the method `$name` as the method `$body`, marked `#[inline(always)]`, and on x86-64 the
/// method `$copy`, `$body` compiled for AVX2 and FMA, which runs instead on a processor found to
/// have both.
#[cfg(feature = "sparse")]
macro_rules! avx2_fma_method {
    ($(#[$m:meta])* $vis:vis fn $name:ident(&$self:ident $(, $arg:ident: $ty:ty)* $(,)?) $(-> $ret:ty)? = $body:ident, $copy:ident) => {
        $crate::math::matrix::avx2_fma_method! {
            @make $self [&$self] [] [] $(#[$m])* $vis fn $name($($arg: $ty),*) $(-> $ret)? = $body, $copy
        }
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident(&mut $self:ident $(, $arg:ident: $ty:ty)* $(,)?) $(-> $ret:ty)? = $body:ident, $copy:ident) => {
        $crate::math::matrix::avx2_fma_method! {
            @make $self [&mut $self] [] [] $(#[$m])* $vis fn $name($($arg: $ty),*) $(-> $ret)? = $body, $copy
        }
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident<const $k:ident: usize>(&$self:ident $(, $arg:ident: $ty:ty)* $(,)?) $(-> $ret:ty)? = $body:ident, $copy:ident) => {
        $crate::math::matrix::avx2_fma_method! {
            @make $self [&$self] [<const $k: usize>] [::<$k>] $(#[$m])* $vis fn $name($($arg: $ty),*) $(-> $ret)? = $body, $copy
        }
    };
    (@make $self:ident [$($this:tt)*] [$($generics:tt)*] [$($turbofish:tt)*] $(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? = $body:ident, $copy:ident) => {
        $(#[$m])*
        $vis fn $name $($generics)* ($($this)* $(, $arg: $ty)*) $(-> $ret)? {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if $crate::math::matrix::x86::avx2_fma() {
                // SAFETY: the processor has AVX2 and FMA.
                return unsafe { $self.$copy $($turbofish)* ($($arg),*) };
            }
            $self.$body $($turbofish)* ($($arg),*)
        }

        /// The method above compiled for AVX2 and FMA.
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn $copy $($generics)* ($($this)* $(, $arg: $ty)*) $(-> $ret)? {
            $self.$body $($turbofish)* ($($arg),*)
        }
    };
}
#[cfg(feature = "sparse")]
pub(crate) use avx2_fma_method;

/// Defines each function `$name` as `avx2::$name` on a processor found to have AVX2 and FMA and
/// as `base::$name` otherwise: for the files whose kernels are compiled twice on x86-64, in a
/// module of each name.
#[cfg(all(target_arch = "x86_64", not(miri)))]
macro_rules! avx2_fma_choice {
    ($($(#[$m:meta])* $vis:vis fn $name:ident<$g:ident: $bound:path $(, const $k:ident: usize)*>($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?;)*) => {$(
        $(#[$m])*
        #[inline]
        $vis fn $name<$g: $bound $(, const $k: usize)*>($($arg: $ty),*) $(-> $ret)? {
            if $crate::math::matrix::x86::avx2_fma() {
                // SAFETY: the processor has AVX2 and FMA.
                unsafe { avx2::$name::<$g $(, $k)*>($($arg),*) }
            } else {
                base::$name::<$g $(, $k)*>($($arg),*)
            }
        }
    )*};
}
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) use avx2_fma_choice;

mod basic;
#[cfg(feature = "float")]
mod bigfloat;
pub(crate) mod blas;
mod cholesky;
mod eigen;
mod element;
#[cfg(feature = "rational")]
mod exact;
mod functions;
mod gemm;
#[cfg(feature = "numbers")]
mod gf2;
mod hermitian;
pub(crate) mod householder;
mod lu;
#[cfg(feature = "numbers")]
mod modp;
#[cfg(feature = "rational")]
mod normal;
mod ops;
mod properties;
mod qr;
#[cfg(feature = "rational")]
mod rational;
mod schur;
#[cfg(feature = "numbers")]
mod strassen;
mod svd;
mod tridiagonal;
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) mod x86;
/// The eigenvalues of a real symmetric tridiagonal matrix, for the Gaussian rules of
/// `a::math::numerics`, whose Jacobi matrices are tridiagonal to begin with.
pub(crate) use tridiagonal::values as tridiagonal_eigenvalues;

pub use cholesky::Cholesky;
pub(crate) use cholesky::cholesky_in_place;
pub use eigen::{Eigen, HermitianEigen};
pub use element::{Element, Scalar};
#[cfg(feature = "numbers")]
pub use gf2::BitMatrix;
pub use lu::Lu;
#[cfg(feature = "numbers")]
pub use modp::{ModMatrix, ModPle};
pub use properties::Norm;
pub use qr::Qr;
pub use schur::Schur;
pub use svd::Svd;

use core::fmt;
use core::ops::{Index, IndexMut};

/// Makes the kernels of matrices fall back on portable code (`true`) or use what the processor
/// has again (`false`) in the calling thread, for the tests that compare the two, and tells
/// whether the processor has what the kernels chosen when the program runs need. It does nothing,
/// and answers `false`, on targets whose kernels are chosen when the crate is built.
#[doc(hidden)]
pub fn force_portable_kernels(on: bool) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        x86::force_portable(on);
        x86::detected()
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = on;
        false
    }
}

/// A matrix of `rows × cols` elements of the type `T`, held column after column in one vector.
///
/// # Examples
///
/// ```
/// use a::math::matrix::Matrix;
///
/// let a = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0]]);
/// let b = Matrix::identity(2);
/// assert_eq!(&a * &b, a);
/// assert_eq!(a[(1, 0)], 3.0);
/// assert_eq!(a.transpose(), Matrix::from_rows(&[[1.0, 3.0], [2.0, 4.0]]));
/// ```
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Matrix<T> {
    /// The number of rows.
    rows: usize,
    /// The number of columns.
    cols: usize,
    /// The elements, column after column.
    data: Vec<T>,
}

/// The number of elements of a `rows × cols` matrix, which a release build would otherwise let
/// wrap around and leave a matrix of nonempty dimensions with no elements.
///
/// # Panics
///
/// Panics if it overflows `usize`.
#[track_caller]
fn size(rows: usize, cols: usize) -> usize {
    rows.checked_mul(cols)
        .expect("the matrix has more elements than a vector can hold")
}

impl<T> Matrix<T> {
    /// The matrix of `rows × cols` elements given column after column.
    ///
    /// # Panics
    ///
    /// Panics if `data` doesn't hold `rows · cols` elements.
    #[track_caller]
    pub fn from_column_major(rows: usize, cols: usize, data: Vec<T>) -> Self {
        assert_eq!(
            Some(data.len()),
            rows.checked_mul(cols),
            "the data doesn't hold rows × cols elements"
        );
        Matrix { rows, cols, data }
    }

    /// The matrix of `rows × cols` elements given row after row.
    ///
    /// # Panics
    ///
    /// Panics if `data` doesn't hold `rows · cols` elements.
    #[track_caller]
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<T>) -> Self {
        Matrix::from_column_major(cols, rows, data).into_transpose()
    }

    /// The matrix whose element in row `i` and column `j` is `f(i, j)`, computed column after
    /// column.
    ///
    /// # Panics
    ///
    /// Panics if `rows · cols` overflows `usize`.
    #[track_caller]
    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> T) -> Self {
        let mut data = Vec::with_capacity(size(rows, cols));
        for j in 0..cols {
            // A column at a time, from a range whose length is known, so that the vector is not
            // checked for room at each element.
            data.extend((0..rows).map(|i| f(i, j)));
        }
        Matrix { rows, cols, data }
    }

    /// The number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// `(rows, cols)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Whether it has as many rows as columns.
    #[inline]
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Whether it has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The element in row `i` and column `j`, or `None` outside the matrix.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> Option<&T> {
        if i < self.rows && j < self.cols {
            Some(&self.data[i + j * self.rows])
        } else {
            None
        }
    }

    /// The element in row `i` and column `j`, to change, or `None` outside the matrix.
    #[inline]
    pub fn get_mut(&mut self, i: usize, j: usize) -> Option<&mut T> {
        if i < self.rows && j < self.cols {
            Some(&mut self.data[i + j * self.rows])
        } else {
            None
        }
    }

    /// Column `j`.
    ///
    /// # Panics
    ///
    /// Panics if `j` is not below the number of columns.
    #[inline]
    #[track_caller]
    pub fn column(&self, j: usize) -> &[T] {
        assert!(j < self.cols, "the column is outside the matrix");
        &self.data[j * self.rows..(j + 1) * self.rows]
    }

    /// Column `j`, to change.
    ///
    /// # Panics
    ///
    /// Panics if `j` is not below the number of columns.
    #[inline]
    #[track_caller]
    pub fn column_mut(&mut self, j: usize) -> &mut [T] {
        assert!(j < self.cols, "the column is outside the matrix");
        &mut self.data[j * self.rows..(j + 1) * self.rows]
    }

    /// The elements of row `i`, from the left.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not below the number of rows.
    #[track_caller]
    pub fn row(&self, i: usize) -> impl ExactSizeIterator<Item = &T> + '_ {
        assert!(i < self.rows, "the row is outside the matrix");
        (0..self.cols).map(move |j| &self.data[i + j * self.rows])
    }

    /// The elements, column after column.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// The elements, column after column, to change.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// The vector of the elements, column after column.
    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// The matrix of `f` of each element.
    pub fn map<U>(&self, f: impl FnMut(&T) -> U) -> Matrix<U> {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(f).collect(),
        }
    }

    /// The transpose, moving the elements.
    fn into_transpose(self) -> Self {
        let (rows, cols) = (self.rows, self.cols);
        if rows <= 1 || cols <= 1 {
            return Matrix {
                rows: cols,
                cols: rows,
                data: self.data,
            };
        }
        let mut slots: Vec<Option<T>> = self.data.into_iter().map(Some).collect();
        Matrix::from_fn(cols, rows, |i, j| slots[j + i * rows].take().unwrap())
    }
}

impl<T: Clone> Matrix<T> {
    /// The matrix with the given rows.
    ///
    /// # Panics
    ///
    /// Panics if the rows are not all of the same length.
    #[track_caller]
    pub fn from_rows<R: AsRef<[T]>>(rows: &[R]) -> Self {
        let cols = rows.first().map_or(0, |r| r.as_ref().len());
        assert!(
            rows.iter().all(|r| r.as_ref().len() == cols),
            "the rows are not all of the same length"
        );
        Matrix::from_fn(rows.len(), cols, |i, j| rows[i].as_ref()[j].clone())
    }

    /// The matrix with the given columns.
    ///
    /// # Panics
    ///
    /// Panics if the columns are not all of the same length.
    #[track_caller]
    pub fn from_columns<C: AsRef<[T]>>(columns: &[C]) -> Self {
        let rows = columns.first().map_or(0, |c| c.as_ref().len());
        assert!(
            columns.iter().all(|c| c.as_ref().len() == rows),
            "the columns are not all of the same length"
        );
        let data = columns
            .iter()
            .flat_map(|c| c.as_ref().iter().cloned())
            .collect();
        Matrix {
            rows,
            cols: columns.len(),
            data,
        }
    }

    /// The elements of the main diagonal, from the top left.
    pub fn diagonal(&self) -> Vec<T> {
        (0..self.rows.min(self.cols))
            .map(|i| self.data[i + i * self.rows].clone())
            .collect()
    }
}

impl<T: Element> Matrix<T> {
    /// The `rows × cols` matrix of zeros.
    ///
    /// # Panics
    ///
    /// Panics if `rows · cols` overflows `usize`.
    #[track_caller]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        // Filled at once, rather than element by element: for floats the allocator's zeroed
        // pages, which took 1.4 µs for `256 × 256` against 69 by `from_fn`.
        Matrix {
            rows,
            cols,
            data: vec![T::zero(); size(rows, cols)],
        }
    }

    /// The `n × n` identity matrix.
    pub fn identity(n: usize) -> Self {
        Matrix::from_diagonal(&vec![T::one(); n])
    }

    /// The square matrix with `diagonal` on its main diagonal and zeros elsewhere.
    pub fn from_diagonal(diagonal: &[T]) -> Self {
        let n = diagonal.len();
        let mut a = Matrix::zeros(n, n);
        for (i, d) in diagonal.iter().enumerate() {
            a.data[i + i * n] = d.clone();
        }
        a
    }
}

impl<T> Index<(usize, usize)> for Matrix<T> {
    type Output = T;

    /// The element in row `i` and column `j`.
    ///
    /// # Panics
    ///
    /// Panics outside the matrix.
    #[inline]
    #[track_caller]
    fn index(&self, (i, j): (usize, usize)) -> &T {
        assert!(
            i < self.rows && j < self.cols,
            "the index is outside the matrix"
        );
        &self.data[i + j * self.rows]
    }
}

impl<T> IndexMut<(usize, usize)> for Matrix<T> {
    /// The element in row `i` and column `j`, to change.
    ///
    /// # Panics
    ///
    /// Panics outside the matrix.
    #[inline]
    #[track_caller]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut T {
        assert!(
            i < self.rows && j < self.cols,
            "the index is outside the matrix"
        );
        &mut self.data[i + j * self.rows]
    }
}

impl<T: fmt::Display> fmt::Display for Matrix<T> {
    /// Writes the rows on lines of their own, each element as `Display` writes it with the
    /// formatter's precision, right-aligned in its column, the columns two spaces apart.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text: Vec<String> = self
            .data
            .iter()
            .map(|x| match f.precision() {
                Some(p) => format!("{x:.p$}"),
                None => format!("{x}"),
            })
            .collect();
        let widths: Vec<usize> = (0..self.cols)
            .map(|j| {
                let column = &text[j * self.rows..(j + 1) * self.rows];
                column.iter().map(|s| s.chars().count()).max().unwrap_or(0)
            })
            .collect();
        for i in 0..self.rows {
            if i > 0 {
                writeln!(f)?;
            }
            for (j, width) in widths.iter().enumerate() {
                let gap = if j == 0 { "" } else { "  " };
                write!(f, "{gap}{:>width$}", text[i + j * self.rows])?;
            }
        }
        Ok(())
    }
}

impl<T: fmt::Debug> fmt::Debug for Matrix<T> {
    /// Writes the rows as lists: `[[1, 2], [3, 4]]`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries((0..self.rows).map(|i| DebugRow(self, i)))
            .finish()
    }
}

/// A row of a matrix for [`fmt::Debug`].
struct DebugRow<'a, T>(&'a Matrix<T>, usize);

impl<T: fmt::Debug> fmt::Debug for DebugRow<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.0.row(self.1)).finish()
    }
}
