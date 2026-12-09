//! Zero-dependency Pure-Rust linear algebra for CTOK manifold construction:
//! - Deterministic SplitMix64 + Box-Muller Gaussian PRNG
//! - Thin QR orthonormalization (re-orthogonalized Modified Gram-Schmidt)
//! - Exact symmetric Jacobi eigensolver (for small Gram / projected matrices)
//! - Randomized SVD basis projection (`randomized_svd_basis`)
//! - Sparse symmetric Shifted-PPMI Randomized Power-Iteration SVD (`sparse_ppmi_svd`)

use std::f64::consts::TAU;

pub struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.max(1e-15)
    }

    #[inline]
    pub fn next_normal_f32(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s as f32;
        }
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare = Some(r * theta.sin());
        (r * theta.cos()) as f32
    }
}

/// Orthonormalize columns of row-major `m x k` matrix `a` in-place via two-pass Modified Gram-Schmidt.
pub fn orthonormalize_cols(a: &mut [f32], m: usize, k: usize) {
    for j in 0..k {
        for _pass in 0..2 {
            for p in 0..j {
                let mut dot = 0.0f64;
                for i in 0..m {
                    dot += (a[i * k + p] as f64) * (a[i * k + j] as f64);
                }
                let d = dot as f32;
                for i in 0..m {
                    a[i * k + j] -= d * a[i * k + p];
                }
            }
        }
        let mut n2 = 0.0f64;
        for i in 0..m {
            let v = a[i * k + j] as f64;
            n2 += v * v;
        }
        let norm = n2.sqrt();
        if norm > 1e-12 {
            let inv = (1.0 / norm) as f32;
            for i in 0..m {
                a[i * k + j] *= inv;
            }
        } else {
            for i in 0..m {
                a[i * k + j] = 0.0;
            }
        }
    }
}

/// Exact symmetric eigendecomposition (`n x n` row-major) using cyclic Jacobi rotations.
/// Returns `(eigenvalues_desc, eigenvectors_row_major)` where column `c` is eigenvector `c`.
pub fn jacobi_sym_eigen(sym: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = sym.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-14 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * n + p] = nrp;
                    a[p * n + r] = nrp;
                    a[r * n + q] = nrq;
                    a[q * n + r] = nrq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-13 {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .partial_cmp(&a[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let evals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let mut evecs = vec![0.0f64; n * n];
    for (new_c, &old_c) in order.iter().enumerate() {
        for r in 0..n {
            evecs[r * n + new_c] = v[r * n + old_c];
        }
    }
    (evals, evecs)
}

/// Fit randomized SVD strictly on active rows `fit_mask` of row-major `n_rows x feat_dim` matrix `x`,
/// then project those rows onto the top `rank` right singular vectors and normalize to unit RMS.
/// Returns `(proj_row_major [n_rows x rank], explained_variance_ratio)`.
pub fn randomized_svd_basis(
    x: &[f32],
    n_rows: usize,
    feat_dim: usize,
    rank: usize,
    fit_mask: &[bool],
    seed: u64,
) -> (Vec<f32>, f32) {
    let active_rows: Vec<usize> = (0..n_rows).filter(|&i| fit_mask[i]).collect();
    let m = active_rows.len();
    let mut proj = vec![0.0f32; n_rows * rank];
    if m == 0 || feat_dim == 0 || rank == 0 {
        return (proj, 0.0);
    }

    // Compute mean across active rows
    let mut mean = vec![0.0f64; feat_dim];
    for &ri in &active_rows {
        let row = &x[ri * feat_dim..(ri + 1) * feat_dim];
        for j in 0..feat_dim {
            mean[j] += row[j] as f64;
        }
    }
    let inv_m = 1.0 / (m as f64);
    for v in &mut mean {
        *v *= inv_m;
    }
    let mean_f32: Vec<f32> = mean.iter().map(|&v| v as f32).collect();

    // Build centered active matrix Xc [m x d]
    let mut xc = vec![0.0f32; m * feat_dim];
    let mut total_var = 0.0f64;
    for (ai, &ri) in active_rows.iter().enumerate() {
        let src = &x[ri * feat_dim..(ri + 1) * feat_dim];
        let dst = &mut xc[ai * feat_dim..(ai + 1) * feat_dim];
        for j in 0..feat_dim {
            let v = src[j] - mean_f32[j];
            dst[j] = v;
            total_var += (v as f64) * (v as f64);
        }
    }

    let k_over = (rank + 12).min(feat_dim).min(m);
    let mut rng = Rng::new(seed);
    let mut omega = vec![0.0f32; feat_dim * k_over];
    for v in &mut omega {
        *v = rng.next_normal_f32();
    }

    // Y = Xc * Omega [m x k_over]
    let mut y = vec![0.0f32; m * k_over];
    for i in 0..m {
        let xr = &xc[i * feat_dim..(i + 1) * feat_dim];
        let yr = &mut y[i * k_over..(i + 1) * k_over];
        for j in 0..feat_dim {
            let xij = xr[j];
            if xij == 0.0 {
                continue;
            }
            let orow = &omega[j * k_over..(j + 1) * k_over];
            for c in 0..k_over {
                yr[c] += xij * orow[c];
            }
        }
    }

    // 2 power iterations: Y = Xc * (Xc^T * qr(Y))
    let mut z = vec![0.0f32; feat_dim * k_over];
    for _ in 0..2 {
        orthonormalize_cols(&mut y, m, k_over);
        z.fill(0.0);
        for i in 0..m {
            let xr = &xc[i * feat_dim..(i + 1) * feat_dim];
            let yr = &y[i * k_over..(i + 1) * k_over];
            for j in 0..feat_dim {
                let xij = xr[j];
                if xij == 0.0 {
                    continue;
                }
                let zr = &mut z[j * k_over..(j + 1) * k_over];
                for c in 0..k_over {
                    zr[c] += xij * yr[c];
                }
            }
        }
        y.fill(0.0);
        for i in 0..m {
            let xr = &xc[i * feat_dim..(i + 1) * feat_dim];
            let yr = &mut y[i * k_over..(i + 1) * k_over];
            for j in 0..feat_dim {
                let xij = xr[j];
                if xij == 0.0 {
                    continue;
                }
                let zr = &z[j * k_over..(j + 1) * k_over];
                for c in 0..k_over {
                    yr[c] += xij * zr[c];
                }
            }
        }
    }
    orthonormalize_cols(&mut y, m, k_over); // Q = Y [m x k_over]

    // B = Q^T * Xc [k_over x feat_dim]
    let mut b = vec![0.0f64; k_over * feat_dim];
    for i in 0..m {
        let qr = &y[i * k_over..(i + 1) * k_over];
        let xr = &xc[i * feat_dim..(i + 1) * feat_dim];
        for c in 0..k_over {
            let qic = qr[c] as f64;
            if qic == 0.0 {
                continue;
            }
            let br = &mut b[c * feat_dim..(c + 1) * feat_dim];
            for j in 0..feat_dim {
                br[j] += qic * (xr[j] as f64);
            }
        }
    }

    // Small Gram matrix G = B * B^T [k_over x k_over]
    let mut g = vec![0.0f64; k_over * k_over];
    for r1 in 0..k_over {
        for r2 in r1..k_over {
            let mut s = 0.0f64;
            let b1 = &b[r1 * feat_dim..(r1 + 1) * feat_dim];
            let b2 = &b[r2 * feat_dim..(r2 + 1) * feat_dim];
            for j in 0..feat_dim {
                s += b1[j] * b2[j];
            }
            g[r1 * k_over + r2] = s;
            g[r2 * k_over + r1] = s;
        }
    }

    let (evals, u_b) = jacobi_sym_eigen(&g, k_over);
    let r_eff = rank.min(k_over);

    // Recover right singular vectors V_top [feat_dim x rank]: v_c = (B^T u_c) / sigma_c
    let mut v_top = vec![0.0f32; feat_dim * rank];
    let mut expl_sum = 0.0f64;
    for c in 0..r_eff {
        let ev = evals[c].max(0.0);
        expl_sum += ev;
        let sigma = ev.sqrt();
        if sigma < 1e-10 {
            continue;
        }
        let inv_s = 1.0 / sigma;
        for j in 0..feat_dim {
            let mut acc = 0.0f64;
            for r in 0..k_over {
                acc += b[r * feat_dim + j] * u_b[r * k_over + c];
            }
            v_top[j * rank + c] = (acc * inv_s) as f32;
        }
    }

    // Project active rows: proj[ri] = xc[ai] * V_top
    let mut sum_sq = 0.0f64;
    for (ai, &ri) in active_rows.iter().enumerate() {
        let xr = &xc[ai * feat_dim..(ai + 1) * feat_dim];
        let pr = &mut proj[ri * rank..(ri + 1) * rank];
        for j in 0..feat_dim {
            let xij = xr[j];
            if xij == 0.0 {
                continue;
            }
            let vr = &v_top[j * rank..(j + 1) * rank];
            for (p, &v) in pr.iter_mut().zip(vr) {
                *p += xij * v;
            }
        }
        for &p in pr.iter() {
            let pv = p as f64;
            sum_sq += pv * pv;
        }
    }

    let rms = ((sum_sq / ((m * rank) as f64)).sqrt() + 1e-8) as f32;
    let inv_rms = 1.0 / rms;
    for &ri in &active_rows {
        let pr = &mut proj[ri * rank..(ri + 1) * rank];
        for p in pr.iter_mut() {
            *p *= inv_rms;
        }
    }

    let expl_var = (expl_sum / total_var.max(1e-12)) as f32;
    (proj, expl_var)
}

/// Randomized Power-Iteration SVD on a sparse symmetric PPMI matrix (`v x v` -> `v x d_sem`).
pub fn sparse_ppmi_svd(v: usize, edges: &[(u32, u32, f32)], d_sem: usize, seed: u64) -> Vec<f32> {
    if v == 0 || d_sem == 0 || edges.is_empty() {
        return vec![0.0f32; v * d_sem];
    }
    let k_over = (d_sem + 8).min(v);
    let mut rng = Rng::new(seed);
    let mut q = vec![0.0f32; v * k_over];
    for x in &mut q {
        *x = rng.next_normal_f32();
    }
    orthonormalize_cols(&mut q, v, k_over);

    let spmm = |mat: &[f32], out: &mut [f32]| {
        out.fill(0.0);
        for &(r, c, val) in edges {
            let rr = (r as usize) * k_over;
            let cc = (c as usize) * k_over;
            for j in 0..k_over {
                out[rr + j] += mat[cc + j] * val;
            }
        }
    };

    let mut z = vec![0.0f32; v * k_over];
    for _ in 0..3 {
        spmm(&q, &mut z);
        std::mem::swap(&mut q, &mut z);
        orthonormalize_cols(&mut q, v, k_over);
    }

    // B = Q^T * (A * Q) [k_over x k_over]
    spmm(&q, &mut z);
    let mut b_mat = vec![0.0f64; k_over * k_over];
    for i in 0..v {
        let qr = &q[i * k_over..(i + 1) * k_over];
        let zr = &z[i * k_over..(i + 1) * k_over];
        for r in 0..k_over {
            let qir = qr[r] as f64;
            if qir == 0.0 {
                continue;
            }
            for c in 0..k_over {
                b_mat[r * k_over + c] += qir * (zr[c] as f64);
            }
        }
    }
    let mut b_sym = vec![0.0f64; k_over * k_over];
    for r in 0..k_over {
        for c in 0..k_over {
            b_sym[r * k_over + c] = 0.5 * (b_mat[r * k_over + c] + b_mat[c * k_over + r]);
        }
    }

    let (evals, evecs) = jacobi_sym_eigen(&b_sym, k_over);
    let mut sub_b = vec![0.0f32; v * d_sem];
    let r_eff = d_sem.min(k_over);
    let sqrt_e: Vec<f64> = (0..r_eff).map(|c| evals[c].max(0.0).sqrt()).collect();

    for i in 0..v {
        let qr = &q[i * k_over..(i + 1) * k_over];
        let out = &mut sub_b[i * d_sem..(i + 1) * d_sem];
        for c in 0..r_eff {
            let mut acc = 0.0f64;
            for r in 0..k_over {
                acc += (qr[r] as f64) * evecs[r * k_over + c];
            }
            out[c] = (acc * sqrt_e[c]) as f32;
        }
    }
    sub_b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_randomized_svd_recovers_low_rank_variance() {
        // Construct rank-2 matrix (40 x 8)
        let n = 40;
        let d = 8;
        let mut x = vec![0.0f32; n * d];
        for i in 0..n {
            let t = (i as f32) * 0.25;
            let a = t.sin();
            let b = t.cos();
            for j in 0..d {
                x[i * d + j] = a * ((j + 1) as f32) + b * (((j % 3) as f32) - 1.0);
            }
        }
        let mask = vec![true; n];
        let (proj, ev) = randomized_svd_basis(&x, n, d, 2, &mask, 42);
        assert_eq!(proj.len(), n * 2);
        assert!(ev > 0.99, "expected >99% variance captured, got {ev}");
    }

    #[test]
    fn test_sparse_ppmi_svd_clusters_blocks() {
        // Two disjoint 6-node cliques -> nodes in same clique should align
        let mut edges = Vec::new();
        for base in [0u32, 6u32] {
            for i in 0..6 {
                for j in 0..6 {
                    if i != j {
                        edges.push((base + i, base + j, 3.0f32));
                    }
                }
            }
        }
        let emb = sparse_ppmi_svd(12, &edges, 4, 777);
        let dot = |a: usize, b: usize| -> f32 {
            let sa = &emb[a * 4..(a + 1) * 4];
            let sb = &emb[b * 4..(b + 1) * 4];
            let d: f32 = sa.iter().zip(sb).map(|(x, y)| x * y).sum();
            let na = sa.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb = sb.iter().map(|x| x * x).sum::<f32>().sqrt();
            d / (na * nb + 1e-8)
        };
        assert!(dot(0, 1) > 0.95);
        assert!(dot(0, 6).abs() < 0.2);
    }
}
