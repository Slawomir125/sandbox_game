//! Prekondycjoner wielosiatkowy (V-cykl) dla solvera ciśnienia gazu.
//!
//! Układ na siatce: (A x)ᵢ = dᵢ·xᵢ + Σ_f k_f·(xᵢ − xⱼ), gdzie dᵢ to człon
//! "własny" (ściśliwość + ścianki Dirichleta), k_f ≥ 0 to współczynnik
//! ścianki między sąsiednimi niewiadomymi. Symetryczny, dodatnio określony.
//!
//! Hierarchia: agregacja 2×2 z operatorem Galerkina A_c = R·A·P dla
//! przedłużenia przez wstrzyknięcie (P) i restrykcji przez sumę (R = Pᵀ):
//! współczynnik grubej ścianki = suma drobnych ścianek przecinających
//! granicę dwóch bloków, d_c = suma d dzieci. Dokładnie obsługuje zmienne
//! współczynniki (1/ρ) i dowolny kształt obszaru (ściany) — bez żadnych
//! heurystyk geometrycznych. Agregowane operatory są "za słabe" (~2×), co
//! kompensuje mnożnik korekty grubej siatki.
//!
//! Wygładzanie: red-black Gauss-Seidel (równoległy w obrębie koloru),
//! przed korektą w kolejności czerwony→czarny, po niej odwrotnie — V-cykl
//! jest symetryczny, więc nadaje się na prekondycjoner dla CG.

use rayon::prelude::*;

/// Poziomy mniejsze od tego liczone sekwencyjnie (narzut rayon > zysk).
const PARALLEL_MIN_CELLS: usize = 16_384;

/// Surowy wskaźnik do zapisu w miejscu z wielu wątków w półkroku red-black.
/// Bezpieczeństwo: w półkroku koloru c każda komórka koloru c jest pisana
/// przez dokładnie jedno zadanie (swój wiersz), a czytane są wyłącznie
/// komórki drugiego koloru, których w tym półkroku nikt nie pisze.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

const PRE_SWEEPS: usize = 2;
const POST_SWEEPS: usize = 2;
const COARSEST_SWEEPS: usize = 40;
const COARSEST_MAX_CELLS: usize = 64;
/// Mnożnik korekty z grubej siatki (kompensacja agregacji stałej po kawałkach).
const COARSE_CORRECTION_SCALE: f32 = 1.6;

#[derive(Default)]
struct Level {
    w: usize,
    h: usize,
    unk: Vec<bool>,
    /// Człon własny dᵢ.
    extra: Vec<f32>,
    /// Współczynnik ścianki do sąsiada (x+1, y).
    kx: Vec<f32>,
    /// Współczynnik ścianki do sąsiada (x, y+1).
    ky: Vec<f32>,
    /// Pełna diagonala: d + Σ k przyległych ścianek.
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
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if !self.unk[i] {
                    self.diag[i] = 1.0;
                    continue;
                }
                let mut d = self.extra[i] + self.kx[i] + self.ky[i];
                if x > 0 {
                    d += self.kx[i - 1];
                }
                if y > 0 {
                    d += self.ky[i - w];
                }
                self.diag[i] = d.max(1e-30);
            }
        }
    }

    /// Σ k·x sąsiadów komórki i.
    #[inline]
    fn neighbor_sum(&self, xs: &[f32], i: usize) -> f32 {
        let (w, h) = (self.w, self.h);
        let (x, y) = (i % w, i / w);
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

    /// Półkrok GS dla jednego koloru (komórki danego koloru zależą tylko od
    /// sąsiadów drugiego koloru → równolegle).
    /// Półkrok Gaussa-Seidla dla jednego koloru, w miejscu.
    fn gs_color(&mut self, color: usize) {
        let (w, h) = (self.w, self.h);
        if w * h < PARALLEL_MIN_CELLS {
            for y in 0..h {
                let start = (color + y) % 2;
                let mut x = start;
                while x < w {
                    let i = y * w + x;
                    if self.unk[i] {
                        self.x[i] = (self.b[i] + self.neighbor_sum(&self.x, i)) / self.diag[i];
                    }
                    x += 2;
                }
            }
            return;
        }
        let ptr = SyncPtr(self.x.as_mut_ptr());
        let this = &*self;
        (0..h).into_par_iter().for_each(|y| {
            let p = ptr;
            let start = (color + y) % 2;
            let mut x = start;
            while x < w {
                let i = y * w + x;
                if this.unk[i] {
                    // SAFETY: patrz `SyncPtr` — sąsiedzi są innego koloru.
                    let xs = unsafe { std::slice::from_raw_parts(p.0, w * h) };
                    let v = (this.b[i] + this.neighbor_sum(xs, i)) / this.diag[i];
                    unsafe { *p.0.add(i) = v };
                }
                x += 2;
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
                    this.b[i] - (this.diag[i] * this.x[i] - this.neighbor_sum(&this.x, i))
                } else {
                    0.0
                };
            }
        };
        if w * self.h < PARALLEL_MIN_CELLS {
            r.chunks_mut(w).enumerate().for_each(compute_row);
        } else {
            r.par_chunks_mut(w).enumerate().for_each(compute_row);
        }
        self.r = r;
    }
}

#[derive(Default)]
pub struct Multigrid {
    levels: Vec<Level>,
}

impl Multigrid {
    /// Buduje hierarchię dla prostokątnego obszaru `w`×`h` (indeksy lokalne
    /// y·w+x). `kx[i]`/`ky[i]` — współczynniki ścianek do sąsiada +x/+y
    /// (0, gdy któraś strona nie jest niewiadomą), `extra[i]` — człon własny.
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
                for i in 0..w * h {
                    l.unk[i] = unk[i];
                    l.extra[i] = extra[i] as f32;
                    l.kx[i] = kx[i] as f32;
                    l.ky[i] = ky[i] as f32;
                }
            } else {
                let (fine, coarse) = self.levels.split_at_mut(li);
                let f = &fine[li - 1];
                let c = &mut coarse[0];
                for fy in 0..f.h {
                    for fx in 0..f.w {
                        let fi = fy * f.w + fx;
                        if !f.unk[fi] {
                            continue;
                        }
                        let ci = (fy / 2) * lw + fx / 2;
                        c.unk[ci] = true;
                        c.extra[ci] += f.extra[fi];
                        // Ścianka +x: między blokami → gruba ścianka; wewnątrz bloku znika.
                        if fx + 1 < f.w && f.kx[fi] != 0.0 && fx % 2 == 1 {
                            c.kx[ci] += f.kx[fi];
                        }
                        if fy + 1 < f.h && f.ky[fi] != 0.0 && fy % 2 == 1 {
                            c.ky[ci] += f.ky[fi];
                        }
                    }
                }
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

    /// z = M⁻¹·r (jeden V-cykl od zera).
    pub fn apply(&mut self, r: &[f64], z: &mut [f64]) {
        {
            let l0 = &mut self.levels[0];
            let n = l0.w * l0.h;
            for (b, &rv) in l0.b.iter_mut().zip(&r[..n]) {
                *b = rv as f32;
            }
        }
        self.vcycle(0);
        let l0 = &self.levels[0];
        let n = l0.w * l0.h;
        for ((zv, &u), &xv) in z[..n].iter_mut().zip(&l0.unk).zip(&l0.x) {
            *zv = if u { xv as f64 } else { 0.0 };
        }
    }

    fn vcycle(&mut self, li: usize) {
        let last = self.levels.len() - 1;
        {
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
        // Restrykcja (suma dzieci).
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
        self.vcycle(li + 1);
        // Przedłużenie (wstrzyknięcie) + korekta.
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
                        *v += COARSE_CORRECTION_SCALE * c.x[(fy / 2) * c.w + fx / 2];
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
