/** A deterministic regression problem: y = X·[1, -2, 0.5] + 0.3 + noise. */
export function linearData(n = 200, { noise = 0, seed = 3 } = {}) {
  let s = seed >>> 0;
  const u = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) - 0.5;
  const X = Array.from({ length: n }, () => [u(), u(), u()]);
  const y = X.map((r) => r[0] - 2 * r[1] + 0.5 * r[2] + 0.3 + noise * (u() + u() + u()));
  return { X, y };
}
