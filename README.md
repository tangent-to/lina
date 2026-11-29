# tangent/lina

Linear algebra for JavaScript in browsers, Node.js and Deno. This
dependency-free package provides the matrix solvers used by Tangent's
statistics, autodiff and differential-equation packages.

Matrices are plain nested row-major arrays (`number[][]`) at the API
boundary; computation runs on flat `Float64Array` storage internally.

## What's in it

- **Factorizations**: `lu` (partial pivoting), `qr` (Householder,
  reduced/full), `cholesky`, `svd` (one-sided Jacobi — high relative
  accuracy), `eigSym` (cyclic Jacobi, symmetric matrices)
- **Generalized eigenproblem**: `eigSymGeneralized` (`A x = λ B x` by
  Cholesky reduction, with a truncated fallback when `B` is singular),
  `invSqrtSym` (truncated inverse square root)
- **Solvers**: `solve` (vector or multi-RHS), `choleskySolve` (vector or
  multi-RHS), `lstsq` (QR-based), `pinvSolve` (minimum-norm, any rank)
- **SVD-derived**: `pinv`, `rank`, `cond`
- **Utilities**: `matmul`, `transpose`, `identity`, `diag`, `norm`
  (fro/1/inf), `trace`, `det`, `inv`, `isPositiveDefinite`

## Install

```bash
npm install @tangent.to/lina     # npm
deno add jsr:@tangent/lina       # Deno / JSR
```

The npm package includes TypeScript declarations, `llms.txt` and
`llms-full.txt`. In a notebook, `await help('solve')` shows the argument
and return types.

## Usage

```javascript
import { cholesky, eigSym, eigSymGeneralized, lstsq, solve, svd } from '@tangent.to/lina';

solve([[2, 1], [1, 3]], [3, 5]);            // [0.8, 1.4]

const { values, vectors } = eigSym(covarianceMatrix);  // PCA in two lines
const { U, s, V } = svd(dataMatrix);

const { x } = lstsq(designMatrix, y);        // OLS coefficients
const L = cholesky(spdMatrix);               // throws if not positive definite

// Discriminant axes: Sb x = λ Sw x, scipy's eigh(Sb, Sw) without the
// hard failure when Sw is rank-deficient
const { values: ratios, vectors: axes, definite } = eigSymGeneralized(Sb, Sw);
```

## Validation against numpy/scipy

`tests_compare-to-scipy/` checks every operation against
`numpy.linalg`/`scipy.linalg` on seeded random matrices — solve/det/inv,
Cholesky (entrywise vs numpy), QR and SVD invariants, singular values and
symmetric eigenvalues vs numpy, the generalized symmetric eigenproblem vs
`scipy.linalg.eigh(A, B)` (eigenvalues, residual and B-orthonormality),
`invSqrtSym` vs `fractional_matrix_power(A, -1/2)`, lstsq, pinv (including
rank-deficient), rank and cond. Agreement is at machine precision (~1e-15).
Requires
[uv](https://docs.astral.sh/uv/) and Node:

```bash
npm run test:scipy
```

## Scope

Dense, double-precision, textbook-modern algorithms sized for the suite's
workloads (covariance algebra, regression, ordination — n up to a few
hundred). Deliberately out of scope: sparse matrices, complex numbers,
general nonsymmetric eigenproblems (until a consumer needs them), and
BLAS-style micro-optimization — wasm kernels belong in tangent/nd when it
lands.

## Performance

lina favors simple, unconditionally-stable algorithms (one-sided Jacobi
SVD, cyclic Jacobi eigensolver) that hit machine precision on the suite's
target sizes. On `solve`/`inv` it is competitive with the mature
`ml-matrix`; on `matmul` and `svd` it is roughly 1.5–2× slower, and on
symmetric eigendecomposition about 5× slower, because those Jacobi methods
trade speed for simplicity. If a consumer ever profiles past this, the fix
is targeted, not a rewrite: swap the symmetric eigensolver for tridiagonal
QL and the SVD for Golub–Reinsch (the JAMA algorithms), and improve
`matmul` cache locality. Until then, correctness and a zero-dependency
footprint win. lina is not a general-purpose matrix library — for the rich
`Matrix` API (elementwise arithmetic, broadcasting, views, nonsymmetric
eigen), use `ml-matrix`; lina is the focused linear-algebra leaf the
tangent suite's own packages build on.

## License

MIT.
