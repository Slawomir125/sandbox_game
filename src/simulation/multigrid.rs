//! Multigrid preconditioner (V-cycle) for the gas pressure solver.
//!
//! System on the grid: (A x)ᵢ = dᵢ·xᵢ + Σ_f k_f·(xᵢ − xⱼ), where dᵢ is the "self"
//! term (compressibility + Dirichlet faces) and k_f ≥ 0 is the face coefficient
//! between neighbouring unknowns. Symmetric, positive definite.
//!
//! Hierarchy: 2×2 aggregation with the Galerkin operator A_c = R·A·P for
//! prolongation by injection (P) and restriction by sum (R = Pᵀ): a coarse face
//! coefficient = sum of the fine faces crossing the boundary of two blocks,
//! d_c = sum of the children's d. Handles variable coefficients (1/ρ) and any
//! domain shape (walls) exactly, with no geometric heuristics. Aggregated
//! operators are "too weak" (~2×), which the coarse grid correction multiplier
//! compensates.
//!
//! Smoothing: red-black Gauss-Seidel (parallel within a colour), red→black
//! before the correction and the reverse after it; the V-cycle is symmetric, so
//! it works as a preconditioner for CG.

use rayon::prelude::*;

/// Levels smaller than this run sequentially (rayon overhead > gain).
const PARALLEL_MIN_CELLS: usize = 16_384;
/// Rows per rayon task in parallel passes.
const ROWS_PER_TASK: usize = 8;

/// Raw pointer for in-place writes from many threads in a red-black half-step.
/// Safety: in the half-step of colour c every cell of colour c is written by
/// exactly one task (its row), and only cells of the other colour are read,
/// which nobody writes in that half-step.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

const PRE_SWEEPS: usize = 2;
const POST_SWEEPS: usize = 2;
const COARSEST_SWEEPS: usize = 40;
const COARSEST_MAX_CELLS: usize = 64;
/// Coarse grid correction multiplier (compensates piecewise-constant aggregation).
pub const COARSE_CORRECTION_SCALE: f32 = 1.6;
/// Number of coarser-level calls per level (1 = V-cycle, 2 = W-cycle).
const CYCLE_GAMMA: usize = 2;

#[derive(Default)]
struct Level {
    w: usize,
    h: usize,
    unk: Vec<bool>,
    /// Self term dᵢ.
    extra: Vec<f32>,
    /// Face coefficient to the neighbour (x+1, y).
    kx: Vec<f32>,
    /// Face coefficient to the neighbour (x, y+1).
    ky: Vec<f32>,
    /// Full diagonal: d + Σ k of adjacent faces.
    diag: Vec<f32>,
    x: Vec<f32>,
    b: Vec<f32>,
    r: Vec<f32>,
    tmp: Vec<f32>,
}

impl Level {
    fn resize(&mut self, w: usize, h: usize) {
        let n = w * h;
        self.w = w;
        self.h = h;
        for v in [&mut self.extra, &mut self.kx, &mut self.ky, &mut self.diag, &mut self.x, &mut self.b, &mut self.r, &mut self.tmp] {
            v.clear();
            v.resize(n, 0.0);
        }
        self.unk.clear();
        self.unk.resize(n, false);
    }

    fn finalize_diag(&mut self) {
        let (w, h) = (self.w, self.h);
        let Level { unk, extra, kx, ky, diag, .. } = self;
        let (unk, extra, kx, ky) = (&*unk, &*extra, &*kx, &*ky);
        diag.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, dg) in row.iter_mut().enumerate() {
                let i = y * w + x;
                if !unk[i] {
                    *dg = 1.0;
                    continue;
                }
                let mut d = extra[i] + kx[i] + ky[i];
                if x > 0 {
                    d += kx[i - 1];
                }
                if y > 0 {
                    d += ky[i - w];
                }
                *dg = d.max(1e-30);
            }
        });
        let _ = h;
    }

    /// Σ k·x of the neighbours of cell i = (x, y) (no division: x, y are given).
    #[inline(always)]
    fn neighbor_sum(&self, xs: &[f32], i: usize, x: usize, y: usize) -> f32 {
        let (w, h) = (self.w, self.h);
        let mut s = 0.0;
        if x + 1 < w {
            s += self.kx[i] * xs[i + 1];
        }
        if x > 0 {
            s += self.kx[i - 1] * xs[i - 1];
        }
        if y + 1 < h {
            s += self.ky[i] * xs[i + w];
        }
        if y > 0 {
            s += self.ky[i - w] * xs[i - w];
        }
        s
    }

    /// Gauss-Seidel half-step for one colour, in place (cells of a colour depend
    /// only on neighbours of the other colour → parallel, in blocks of
    /// ROWS_PER_TASK rows so rayon overhead does not dominate).
    fn gs_color(&mut self, color: usize) {
        let (w, h) = (self.w, self.h);
        let row = |this: &Level, xs: *mut f32, y: usize| {
            let mut x = (color + y) % 2;
            while x < w {
                let i = y * w + x;
                if this.unk[i] {
                    // SAFETY: see `SyncPtr`; neighbours are of the other colour.
                    let xr = unsafe { std::slice::from_raw_parts(xs, w * h) };
                    let v = (this.b[i] + this.neighbor_sum(xr, i, x, y)) / this.diag[i];
                    unsafe { *xs.add(i) = v };
                }
                x += 2;
            }
        };
        let ptr = SyncPtr(self.x.as_mut_ptr());
        let this = &*self;
        if w * h < PARALLEL_MIN_CELLS {
            for y in 0..h {
                row(this, ptr.0, y);
            }
            return;
        }
        (0..h.div_ceil(ROWS_PER_TASK)).into_par_iter().for_each(|blk| {
            let p = ptr;
            for y in blk * ROWS_PER_TASK..((blk + 1) * ROWS_PER_TASK).min(h) {
                row(this, p.0, y);
            }
        });
    }

    fn residual(&mut self) {
        let w = self.w;
        let mut r = std::mem::take(&mut self.r);
        let this = &*self;
        let compute_row = |(y, row): (usize, &mut [f32])| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = y * w + x;
                *o = if this.unk[i] {
                    this.b[i] - (this.diag[i] * this.x[i] - this.neighbor_sum(&this.x, i, x, y))
                } else {
                    0.0
                };
            }
        };
        if w * self.h < PARALLEL_MIN_CELLS {
            r.chunks_mut(w).enumerate().for_each(compute_row);
        } else {
            r.par_chunks_mut(w * ROWS_PER_TASK).enumerate().for_each(|(blk, rows)| {
                for (k, row) in rows.chunks_mut(w).enumerate() {
                    compute_row((blk * ROWS_PER_TASK + k, row));
                }
            });
        }
        self.r = r;
    }
}

#[derive(Default)]
pub struct Multigrid {
    levels: Vec<Level>,
}

/// View of a hierarchy level (for upload to the GPU).
pub struct LevelView<'a> {
    pub w: usize,
    pub h: usize,
    pub unk: &'a [bool],
    pub kx: &'a [f32],
    pub ky: &'a [f32],
    pub diag: &'a [f32],
}

impl Multigrid {
    #[allow(dead_code)] // uploading the hierarchy from the CPU (GPU tests)
    pub fn levels(&self) -> Vec<LevelView<'_>> {
        self.levels
            .iter()
            .map(|l| LevelView { w: l.w, h: l.h, unk: &l.unk, kx: &l.kx, ky: &l.ky, diag: &l.diag })
            .collect()
    }

    /// Builds the hierarchy for a rectangular `w`×`h` domain (local indices
    /// y·w+x). `kx[i]`/`ky[i]`: face coefficients to the +x/+y neighbour (0 when
    /// either side is not an unknown), `extra[i]`: the self term.
    pub fn build(&mut self, w: usize, h: usize, unk: &[bool], extra: &[f64], kx: &[f64], ky: &[f64]) {
        let mut lw = w;
        let mut lh = h;
        let mut li = 0;
        loop {
            if self.levels.len() <= li {
                self.levels.push(Level::default());
            }
            self.levels[li].resize(lw, lh);
            if li == 0 {
                let l = &mut self.levels[0];
                let n = w * h;
                l.unk[..n].copy_from_slice(&unk[..n]);
                l.extra.par_iter_mut().zip(&extra[..n]).for_each(|(o, &v)| *o = v as f32);
                l.kx.par_iter_mut().zip(&kx[..n]).for_each(|(o, &v)| *o = v as f32);
                l.ky.par_iter_mut().zip(&ky[..n]).for_each(|(o, &v)| *o = v as f32);
            } else {
                // Gathering from the children (parallel over coarse rows) in the same summation
                // order as the old scattering, so the result is bit-for-bit identical.
                let (fine, coarse) = self.levels.split_at_mut(li);
                let f = &fine[li - 1];
                let c = &mut coarse[0];
                let Level { unk: cu, extra: ce, kx: ckx, ky: cky, .. } = c;
                cu.par_chunks_mut(lw)
                    .zip(ce.par_chunks_mut(lw))
                    .zip(ckx.par_chunks_mut(lw))
                    .zip(cky.par_chunks_mut(lw))
                    .enumerate()
                    .for_each(|(cy, (((u_row, e_row), kx_row), ky_row))| {
                        for cx in 0..lw {
                            let (mut u, mut e, mut kxs, mut kys) = (false, 0.0f32, 0.0f32, 0.0f32);
                            for fy in 2 * cy..(2 * cy + 2).min(f.h) {
                                for fx in 2 * cx..(2 * cx + 2).min(f.w) {
                                    let fi = fy * f.w + fx;
                                    if !f.unk[fi] {
                                        continue;
                                    }
                                    u = true;
                                    e += f.extra[fi];
                                    if fx + 1 < f.w && f.kx[fi] != 0.0 && fx % 2 == 1 {
                                        kxs += f.kx[fi];
                                    }
                                    if fy + 1 < f.h && f.ky[fi] != 0.0 && fy % 2 == 1 {
                                        kys += f.ky[fi];
                                    }
                                }
                            }
                            u_row[cx] = u;
                            e_row[cx] = e;
                            kx_row[cx] = kxs;
                            ky_row[cx] = kys;
                        }
                    });
            }
            self.levels[li].finalize_diag();
            let cells = self.levels[li].unk.iter().filter(|&&u| u).count();
            if cells <= COARSEST_MAX_CELLS || (lw <= 2 && lh <= 2) {
                self.levels.truncate(li + 1);
                break;
            }
            lw = lw.div_ceil(2);
            lh = lh.div_ceil(2);
            li += 1;
        }
    }

    /// z = M⁻¹·r (one V-cycle from zero).
    pub fn apply(&mut self, r: &[f64], z: &mut [f64]) {
        self.apply_with(r, z, CYCLE_GAMMA, COARSE_CORRECTION_SCALE);
    }

    pub(crate) fn apply_with(&mut self, r: &[f64], z: &mut [f64], gamma: usize, scale: f32) {
        {
            let l0 = &mut self.levels[0];
            let n = l0.w * l0.h;
            for (b, &rv) in l0.b.iter_mut().zip(&r[..n]) {
                *b = rv as f32;
            }
        }
        self.cycle(0, true, gamma, scale);
        let l0 = &self.levels[0];
        let n = l0.w * l0.h;
        for ((zv, &u), &xv) in z[..n].iter_mut().zip(&l0.unk).zip(&l0.x) {
            *zv = if u { xv as f64 } else { 0.0 };
        }
    }

    /// Multigrid cycle at level `li` (γ=1: V, γ=2: W). `zero`: start from x=0
    /// (otherwise continue from the current x: the second pass of a W-cycle).
    fn cycle(&mut self, li: usize, zero: bool, gamma: usize, scale: f32) {
        let last = self.levels.len() - 1;
        if zero {
            let l = &mut self.levels[li];
            for v in l.x.iter_mut() {
                *v = 0.0;
            }
        }
        if li == last {
            let l = &mut self.levels[li];
            for _ in 0..COARSEST_SWEEPS {
                l.gs_color(0);
                l.gs_color(1);
            }
            for _ in 0..COARSEST_SWEEPS {
                l.gs_color(1);
                l.gs_color(0);
            }
            return;
        }
        {
            let l = &mut self.levels[li];
            for _ in 0..PRE_SWEEPS {
                l.gs_color(0);
                l.gs_color(1);
            }
            l.residual();
        }
        // Restriction (sum of the children).
        {
            let (fine, coarse) = self.levels.split_at_mut(li + 1);
            let f = &fine[li];
            let c = &mut coarse[0];
            let cw = c.w;
            let restrict_row = |(cy, row): (usize, &mut [f32])| {
                for (cx, out) in row.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for fy in 2 * cy..(2 * cy + 2).min(f.h) {
                        for fx in 2 * cx..(2 * cx + 2).min(f.w) {
                            let fi = fy * f.w + fx;
                            if f.unk[fi] {
                                sum += f.r[fi];
                            }
                        }
                    }
                    *out = sum;
                }
            };
            if f.w * f.h < PARALLEL_MIN_CELLS {
                c.b.chunks_mut(cw).enumerate().for_each(restrict_row);
            } else {
                c.b.par_chunks_mut(cw).enumerate().for_each(restrict_row);
            }
        }
        let g = if li + 1 == last { 1 } else { gamma };
        for k in 0..g {
            self.cycle(li + 1, k == 0, gamma, scale);
        }
        // Prolongation (injection) + correction.
        {
            let (fine, coarse) = self.levels.split_at_mut(li + 1);
            let f = &mut fine[li];
            let c = &coarse[0];
            let fw = f.w;
            let n = f.w * f.h;
            let unk = &f.unk;
            let prolong_row = |(fy, row): (usize, &mut [f32])| {
                for (fx, v) in row.iter_mut().enumerate() {
                    if unk[fy * fw + fx] {
                        *v += scale * c.x[(fy / 2) * c.w + fx / 2];
                    }
                }
            };
            if n < PARALLEL_MIN_CELLS {
                f.x.chunks_mut(fw).enumerate().for_each(prolong_row);
            } else {
                f.x.par_chunks_mut(fw).enumerate().for_each(prolong_row);
            }
        }
        let l = &mut self.levels[li];
        for _ in 0..POST_SWEEPS {
            l.gs_color(1);
            l.gs_color(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn bench_pcg_cycles() {
        let (w, h) = (480usize, 146usize);
        let n = w * h;
        // Walls: a few rectangles (like a cylinder), holes in the domain.
        let unk: Vec<bool> = (0..n).map(|i| { let (x, y) = (i % w, i / w); !((100..104).contains(&x) && (20..120).contains(&y)) && !((130..134).contains(&x) && (20..120).contains(&y)) }).collect();
        let extra: Vec<f64> = (0..n).map(|i| if unk[i] { 0.0046 } else { 0.0 } + if i / w == 0 { 1.0 } else { 0.0 }).collect();
        let kx: Vec<f64> = (0..n).map(|i| if i % w + 1 < w && unk[i] && unk[i + 1] { 1.0 } else { 0.0 }).collect();
        let ky: Vec<f64> = (0..n).map(|i| if i / w + 1 < h && unk[i] && unk[i + w] { 1.0 } else { 0.0 }).collect();
        let matvec = |s: &[f64], out: &mut [f64]| {
            for i in 0..n {
                if !unk[i] { out[i] = 0.0; continue; }
                let (x, y) = (i % w, i / w);
                let mut d = extra[i] + kx[i] + ky[i];
                let mut v = 0.0;
                if x > 0 { d += kx[i - 1]; v += kx[i - 1] * s[i - 1]; }
                if y > 0 { d += ky[i - w]; v += ky[i - w] * s[i - w]; }
                if x + 1 < w { v += kx[i] * s[i + 1]; }
                if y + 1 < h { v += ky[i] * s[i + w]; }
                out[i] = d * s[i] - v;
            }
        };
        let mut mg = Multigrid::default();
        mg.build(w, h, &unk, &extra, &kx, &ky);
        for (gamma, scale) in [(1, 1.6f32), (2, 1.6), (2, 1.8), (2, 2.0), (3, 1.6), (3, 1.8)] {
            let b: Vec<f64> = (0..n).map(|i| if unk[i] { (((i * 7919) % 1000) as f64 / 1000.0 - 0.5) + if (200..230).contains(&(i % w)) && (60..80).contains(&(i / w)) { 50.0 } else { 0.0 } } else { 0.0 }).collect();
            let mut r = b.clone();
            let mut q = vec![0.0; n];
            let mut z = vec![0.0; n];
            let mut as_ = vec![0.0; n];
            let r0 = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let t = std::time::Instant::now();
            mg.apply_with(&r, &mut z, gamma, scale);
            let mut s = z.clone();
            let mut sigma: f64 = z.iter().zip(&r).map(|(a, b)| a * b).sum();
            let mut it = 0;
            while it < 200 {
                it += 1;
                matvec(&s, &mut as_);
                let alpha = sigma / s.iter().zip(&as_).map(|(a, b)| a * b).sum::<f64>();
                for i in 0..n { q[i] += alpha * s[i]; r[i] -= alpha * as_[i]; }
                if r.iter().fold(0.0f64, |m, v| m.max(v.abs())) < 1e-6 * r0 { break; }
                mg.apply_with(&r, &mut z, gamma, scale);
                let sn: f64 = z.iter().zip(&r).map(|(a, b)| a * b).sum();
                let beta = sn / sigma;
                for i in 0..n { s[i] = z[i] + beta * s[i]; }
                sigma = sn;
            }
            println!("gamma={gamma} scale={scale}: {it} iters, {:?}", t.elapsed());
        }
    }

    #[test]
    #[ignore]
    fn bench_vcycle() {
        let (w, h) = (480usize, 146usize);
        let n = w * h;
        let unk = vec![true; n];
        let extra = vec![1e-3f64; n];
        let kx: Vec<f64> = (0..n).map(|i| if i % w + 1 < w { 1.0 } else { 0.0 }).collect();
        let ky: Vec<f64> = (0..n).map(|i| if i / w + 1 < h { 1.0 } else { 0.0 }).collect();
        let mut mg = Multigrid::default();
        let t = std::time::Instant::now();
        mg.build(w, h, &unk, &extra, &kx, &ky);
        println!("build {:?}, levels {}", t.elapsed(), mg.levels.len());
        let r: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 1000.0 - 0.5).collect();
        let mut z = vec![0.0; n];
        for _ in 0..10 { mg.apply(&r, &mut z); }
        let t = std::time::Instant::now();
        for _ in 0..100 { mg.apply(&r, &mut z); }
        println!("apply {:?}", t.elapsed() / 100);
        for (k, l) in mg.levels.iter().enumerate() {
            let t = std::time::Instant::now();
            let mut l2 = Level { w: l.w, h: l.h, unk: l.unk.clone(), extra: l.extra.clone(), kx: l.kx.clone(), ky: l.ky.clone(), diag: l.diag.clone(), x: l.x.clone(), b: l.b.clone(), r: l.r.clone(), tmp: l.tmp.clone() };
            for _ in 0..100 { l2.gs_color(0); }
            println!("level {k} {}x{} half-sweep {:?}", l.w, l.h, t.elapsed() / 100);
        }
    }
}
