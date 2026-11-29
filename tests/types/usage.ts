// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import {
  cholesky, choleskySolve, cond, det, diag, eigSym, help, identity, inv, isPositiveDefinite,
  lstsq, lu, luFactor, luFactorSolve, matmul, norm, pinv, qr, rank, solve, svd, trace, transpose,
  version,
} from '@tangent.to/lina';

const A = [[4, 1], [1, 3]];
const b = [1, 2];
const x: number[] | number[][] = solve(A, b);
const detA: number = det(A);
const inverse: number[][] = inv(A);
const factor = lu(A);
const U: number[][] = factor.U;
const packed = luFactor(A);
const flat: Float64Array = luFactorSolve(packed, b);
const L: number[][] = cholesky(A);
const cholX: number[] | number[][] = choleskySolve(L, b);
const definite: boolean = isPositiveDefinite(A);
const q: { Q: number[][]; R: number[][] } = qr(A);
const least = lstsq([[1, 0], [0, 1], [1, 1]], [1, 2, 3]);
const leastX: number[] = least.x;
const decomposition = svd(A);
const singular: number[] = decomposition.s;
const inverse2: number[][] = pinv(A);
const r: number = rank(A);
const c: number = cond(A);
const eigen = eigSym(A);
const values: number[] = eigen.values;
const d: number[][] | number[] = diag([1, 2]);
const I: number[][] = identity(2);
const product: number[][] | number[] = matmul(A, A);
const fro: number = norm(A);
const tr: number = trace(A);
const T: number[][] = transpose(A);

const text: Promise<string> = help('solve');
const s: string = version;
// @ts-expect-error: solve takes a matrix and a right-hand side, not three arguments
solve(A, b, b);
export {
  x, detA, inverse, U, flat, cholX, definite, q, leastX, singular, inverse2, r, c, values, d, I,
  product, fro, tr, T, text, s,
};
