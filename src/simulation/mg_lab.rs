//! MG-PCG preconditioner lab (tests only): pressure systems captured from scenes
//! (`capture_pressure_systems`) solved by PCG in f64 with different V-cycle
//! variants; measures iterations to the solver tolerance.
//!
//! `SBX_SYS_DIR=… cargo test --release mg_lab_compare -- --ignored --nocapture`

#![cfg(test)]

use std::io::Read;

pub struct Sys {
    pub w: usize,
    pub h: usize,
    pub unk: Vec<bool>,
    pub extra: Vec<f64>,
    pub kx: Vec<f64>,
    pub ky: Vec<f64>,
    pub r: Vec<f64>,
    pub wt: Vec<f64>,
}

pub fn load(path: &std::path::Path) -> Sys {
    let mut buf = Vec::new();
    std::fs::File::open(path).unwrap().read_to_end(&mut buf).unwrap();
    let u64_at = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap()) as usize;
    let (w, h) = (u64_at(0), u64_at(8));
    let n = w * h;
    let unk: Vec<bool> = buf[16..16 + n].iter().map(|&b| b != 0).collect();
    let mut o = 16 + n;
    let mut next = || {
        let v: Vec<f64> = (0..n).map(|k| f64::from_le_bytes(buf[o + 8 * k..o + 8 * k + 8].try_into().unwrap())).collect();
        o += 8 * n;
        v
    };
    let (extra, kx, ky, r, wt) = (next(), next(), next(), next(), next());
    Sys { w, h, unk, extra, kx, ky, r, wt }
}

#[derive(Clone, Default)]
struct Level {
    w: usize,
    h: usize,
    unk: Vec<bool>,
    d: Vec<f64>,
    kx: Vec<f64>,
    ky: Vec<f64>,
    diag: Vec<f64>,
    /// Prolongation to this level from the coarser one: up to 4 per cell (coarse
    /// cell index, weight).
    p: Vec<[(u32, f64); 4]>,
}

impl Level {
    fn finalize(&mut self) {
        let (w, h) = (self.w, self.h);
        self.diag = (0..w * h)
            .map(|i| {
                if !self.unk[i] {
                    return 1.0;
                }
                let (x, y) = (i % w, i / w);
                let mut d = self.d[i] + self.kx[i] + self.ky[i];
                if x > 0 {
                    d += self.kx[i - 1];
                }
                if y > 0 {
                    d += self.ky[i - w];
                }
                d.max(1e-30)
            })
            .collect();
        let _ = h;
    }

    fn nb_sum(&self, i: usize, xs: &[f64]) -> f64 {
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

    fn apply(&self, x: &[f64], out: &mut [f64]) {
        for i in 0..self.w * self.h {
            out[i] = if self.unk[i] { self.diag[i] * x[i] - self.nb_sum(i, x) } else { 0.0 };
        }
    }

    fn sweep(&self, x: &mut [f64], b: &[f64], color: usize) {
        let w = self.w;
        for i in 0..self.w * self.h {
            if self.unk[i] && ((i % w + i / w) & 1) == color {
                x[i] = (b[i] + self.nb_sum(i, x)) / self.diag[i];
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prolong {
    Const,
    Bilinear,
}

#[derive(Clone, Copy, Debug)]
pub struct Cfg {
    pub prolong: Prolong,
    /// Coarse face coefficient = face_scale · Σ fine faces on the block boundary.
    pub face_scale: f64,
    /// Coarse cell self term = d_scale · Σ d of the children.
    pub d_scale: f64,
    /// Multiplier of the coarse grid correction.
    pub scale: f64,
    pub sweeps: usize,
    pub tail_cells: usize,
    pub tail_sweeps: usize,
    pub coarsest_cells: usize,
    pub coarsest_sweeps: usize,
}

impl Cfg {
    /// Equivalent of the current GPU preconditioner.
    pub fn current() -> Self {
        Cfg { prolong: Prolong::Const, face_scale: 1.0, d_scale: 1.0, scale: 1.6, sweeps: 3, tail_cells: 512, tail_sweeps: 4, coarsest_cells: 256, coarsest_sweeps: 8 }
    }
}

pub struct Mg {
    levels: Vec<Level>,
    cfg: Cfg,
}

impl Mg {
    pub fn build(s: &Sys, cfg: Cfg) -> Self {
        let mut l0 = Level { w: s.w, h: s.h, unk: s.unk.clone(), d: s.extra.clone(), kx: s.kx.clone(), ky: s.ky.clone(), ..Default::default() };
        l0.finalize();
        let mut levels = vec![l0];
        while levels.last().unwrap().w * levels.last().unwrap().h > cfg.coarsest_cells {
            let f = levels.last().unwrap();
            let (w, h) = (f.w, f.h);
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            let mut c = Level { w: cw, h: ch, unk: vec![false; cw * ch], d: vec![0.0; cw * ch], kx: vec![0.0; cw * ch], ky: vec![0.0; cw * ch], ..Default::default() };
            for fy in 0..h {
                for fx in 0..w {
                    let fi = fy * w + fx;
                    if !f.unk[fi] {
                        continue;
                    }
                    let ci = (fy / 2) * cw + fx / 2;
                    c.unk[ci] = true;
                    c.d[ci] += cfg.d_scale * f.d[fi];
                    if fx + 1 < w && fx % 2 == 1 {
                        c.kx[ci] += cfg.face_scale * f.kx[fi];
                    }
                    if fy + 1 < h && fy % 2 == 1 {
                        c.ky[ci] += cfg.face_scale * f.ky[fi];
                    }
                }
            }
            c.finalize();
            // Prolongation to level f from c.
            let mut p = vec![[(0u32, 0.0f64); 4]; w * h];
            for fy in 0..h {
                for fx in 0..w {
                    let fi = fy * w + fx;
                    if !f.unk[fi] {
                        continue;
                    }
                    let (cx, cy) = (fx / 2, fy / 2);
                    let ci = cy * cw + cx;
                    match cfg.prolong {
                        Prolong::Const => p[fi] = [(ci as u32, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)],
                        Prolong::Bilinear => {
                            let ox: isize = if fx % 2 == 1 { 1 } else { -1 };
                            let oy: isize = if fy % 2 == 1 { 1 } else { -1 };
                            let nx = cx as isize + ox;
                            let ny = cy as isize + oy;
                            // Connection through a coarse face (k > 0).
                            let link_x = |ax: usize, ay: usize, bx: isize| -> bool {
                                if bx < 0 || bx as usize >= cw || !c.unk[ay * cw + bx as usize] {
                                    return false;
                                }
                                let lo = ax.min(bx as usize);
                                c.kx[ay * cw + lo] > 0.0
                            };
                            let link_y = |ax: usize, ay: usize, by: isize| -> bool {
                                if by < 0 || by as usize >= ch || !c.unk[by as usize * cw + ax] {
                                    return false;
                                }
                                let lo = ay.min(by as usize);
                                c.ky[lo * cw + ax] > 0.0
                            };
                            let hx = link_x(cx, cy, nx);
                            let hy = link_y(cx, cy, ny);
                            let hd = (hx && link_y(nx as usize, cy, ny)) || (hy && link_x(cx, ny as usize, nx));
                            let mut e = [(ci as u32, 9.0), (0, 0.0), (0, 0.0), (0, 0.0)];
                            if hx {
                                e[1] = ((cy * cw + nx as usize) as u32, 3.0);
                            }
                            if hy {
                                e[2] = ((ny as usize * cw + cx) as u32, 3.0);
                            }
                            if hd {
                                e[3] = ((ny as usize * cw + nx as usize) as u32, 1.0);
                            }
                            let sum: f64 = e.iter().map(|q| q.1).sum();
                            for q in e.iter_mut() {
                                q.1 /= sum;
                            }
                            p[fi] = e;
                        }
                    }
                }
            }
            levels.last_mut().unwrap().p = p;
            levels.push(c);
        }
        Mg { levels, cfg }
    }

    fn sweeps_at(&self, l: usize) -> usize {
        let lv = &self.levels[l];
        if lv.w * lv.h <= self.cfg.tail_cells { self.cfg.tail_sweeps } else { self.cfg.sweeps }
    }

    fn cycle(&self, l: usize, b: &[f64], x: &mut [f64]) {
        let lv = &self.levels[l];
        let n = lv.w * lv.h;
        if l + 1 == self.levels.len() {
            for it in 0..self.cfg.coarsest_sweeps {
                let first = it & 1;
                lv.sweep(x, b, first);
                lv.sweep(x, b, 1 - first);
            }
            return;
        }
        let nu = self.sweeps_at(l);
        for _ in 0..nu {
            lv.sweep(x, b, 0);
            lv.sweep(x, b, 1);
        }
        let mut ax = vec![0.0; n];
        lv.apply(x, &mut ax);
        let c = &self.levels[l + 1];
        let mut bc = vec![0.0; c.w * c.h];
        for i in 0..n {
            if lv.unk[i] {
                let r = b[i] - ax[i];
                for &(ci, wgt) in &lv.p[i] {
                    if wgt != 0.0 {
                        bc[ci as usize] += wgt * r;
                    }
                }
            }
        }
        let mut xc = vec![0.0; c.w * c.h];
        self.cycle(l + 1, &bc, &mut xc);
        for i in 0..n {
            if lv.unk[i] {
                let mut v = 0.0;
                for &(ci, wgt) in &lv.p[i] {
                    if wgt != 0.0 {
                        v += wgt * xc[ci as usize];
                    }
                }
                x[i] += self.cfg.scale * v;
            }
        }
        for _ in 0..nu {
            lv.sweep(x, b, 1);
            lv.sweep(x, b, 0);
        }
    }

    pub fn precond(&self, r: &[f64], z: &mut [f64]) {
        z.iter_mut().for_each(|v| *v = 0.0);
        self.cycle(0, r, z);
    }

    pub fn levels(&self) -> usize {
        self.levels.len()
    }
}

/// PCG from x = 0 until max |r|·wt ≤ 1; returns (iterations, rate per iteration).
pub fn pcg(s: &Sys, mg: &Mg, max_it: usize) -> (usize, f64) {
    let n = s.w * s.h;
    let l0 = &mg.levels[0];
    let mut r = s.r.clone();
    for i in 0..n {
        if !s.unk[i] {
            r[i] = 0.0;
        }
    }
    let wmax = |r: &[f64]| (0..n).map(|i| r[i].abs() * s.wt[i]).fold(0.0, f64::max);
    let w0 = wmax(&r);
    if w0 <= 1.0 {
        return (0, 0.0);
    }
    let mut z = vec![0.0; n];
    mg.precond(&r, &mut z);
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let mut ap = vec![0.0; n];
    for it in 1..=max_it {
        l0.apply(&p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        let alpha = rz / pap;
        for i in 0..n {
            r[i] -= alpha * ap[i];
        }
        let wm = wmax(&r);
        if wm <= 1.0 {
            return (it, (wm / w0).powf(1.0 / it as f64));
        }
        mg.precond(&r, &mut z);
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    (max_it, (wmax(&r) / w0).powf(1.0 / max_it as f64))
}

fn systems() -> Vec<(String, Sys)> {
    let dir = std::env::var("SBX_SYS_DIR").expect("SBX_SYS_DIR");
    let mut paths: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "sys")).collect();
    paths.sort();
    let step: usize = std::env::var("SBX_SYS_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    paths.into_iter().step_by(step).map(|p| (p.file_name().unwrap().to_string_lossy().to_string(), load(&p))).collect()
}

#[test]
#[ignore]
fn mg_lab_compare() {
    let sys = systems();
    let base = Cfg::current();
    let variants: Vec<(&str, Cfg)> = vec![
        ("current (const P, agg, x1.6)", base),
        ("const P, agg, x1.0", Cfg { scale: 1.0, ..base }),
        ("bilinear, agg faces", Cfg { prolong: Prolong::Bilinear, scale: 1.0, ..base }),
        ("bilinear, faces x0.5", Cfg { prolong: Prolong::Bilinear, face_scale: 0.5, scale: 1.0, ..base }),
        ("bilinear, faces x0.5, d x1, s1.3", Cfg { prolong: Prolong::Bilinear, face_scale: 0.5, scale: 1.3, ..base }),
        ("bilinear, faces x0.75", Cfg { prolong: Prolong::Bilinear, face_scale: 0.75, scale: 1.0, ..base }),
    ];
    for (name, cfg) in variants {
        let (mut it_sum, mut rate_sum, mut worst) = (0usize, 0.0f64, 0usize);
        for (_, s) in &sys {
            let mg = Mg::build(s, cfg);
            let (it, rate) = pcg(s, &mg, 200);
            it_sum += it;
            rate_sum += rate;
            worst = worst.max(it);
        }
        let k = sys.len() as f64;
        println!("{name:>36}: avg iters {:5.1}  worst {worst:3}  avg rate {:.3}", it_sum as f64 / k, rate_sum / k);
    }
}

/// Parameter scan: SBX_LAB="face,d,scale,sweeps,tail_sweeps;…".
#[test]
#[ignore]
fn mg_lab_scan() {
    let sys = systems();
    let spec = std::env::var("SBX_LAB").expect("SBX_LAB");
    for item in spec.split(';') {
        let v: Vec<f64> = item.split(',').map(|x| x.trim().parse().unwrap()).collect();
        let cfg = Cfg { prolong: Prolong::Bilinear, face_scale: v[0], d_scale: v[1], scale: v[2], sweeps: v[3] as usize, tail_sweeps: v[4] as usize, ..Cfg::current() };
        let (mut it_sum, mut worst) = (0usize, 0usize);
        for (_, s) in &sys {
            let (it, _) = pcg(s, &Mg::build(s, cfg), 200);
            it_sum += it;
            worst = worst.max(it);
        }
        println!("{item:>28}: avg iters {:5.1}  worst {worst:3}", it_sum as f64 / sys.len() as f64);
    }
}

/// Refinement rounds as on the card: each round runs PCG with vectors (and the
/// matrix, when `f32_matrix`) rounded to f32, then the exact residual in f64.
/// Returns (total iterations, rounds).
fn refine_rounds(s: &Sys, mg: &Mg, f32_vectors: bool, f32_matrix: bool, plan: &dyn Fn(usize, f64) -> usize) -> (usize, usize) {
    let n = s.w * s.h;
    let l0 = &mg.levels[0];
    let rnd = |v: f64| if f32_vectors { v as f32 as f64 } else { v };
    let mut l32 = l0.clone();
    if f32_matrix {
        for v in l32.kx.iter_mut().chain(l32.ky.iter_mut()).chain(l32.diag.iter_mut()) {
            *v = *v as f32 as f64;
        }
    }
    let mut x = vec![0.0f64; n];
    let mut r: Vec<f64> = (0..n).map(|i| if s.unk[i] { s.r[i] } else { 0.0 }).collect();
    let wmax = |r: &[f64]| (0..n).map(|i| r[i].abs() * s.wt[i]).fold(0.0, f64::max);
    let (mut its, mut rounds) = (0, 0);
    let mut ap = vec![0.0; n];
    let mut z = vec![0.0; n];
    while wmax(&r) > 1.0 && rounds < 8 {
        let k = plan(rounds, wmax(&r));
        let mut e = vec![0.0f64; n];
        let mut rr: Vec<f64> = r.iter().map(|&v| rnd(v)).collect();
        mg.precond(&rr, &mut z);
        z.iter_mut().for_each(|v| *v = rnd(*v));
        let mut p = z.clone();
        let mut rz: f64 = rnd(rr.iter().zip(&z).map(|(a, b)| a * b).sum());
        for _ in 0..k {
            l32.apply(&p, &mut ap);
            ap.iter_mut().for_each(|v| *v = rnd(*v));
            let alpha = rnd(rz / rnd(p.iter().zip(&ap).map(|(a, b)| a * b).sum()));
            for i in 0..n {
                e[i] = rnd(e[i] + alpha * p[i]);
                rr[i] = rnd(rr[i] - alpha * ap[i]);
            }
            mg.precond(&rr, &mut z);
            z.iter_mut().for_each(|v| *v = rnd(*v));
            let rz2 = rnd(rr.iter().zip(&z).map(|(a, b)| a * b).sum());
            let beta = rnd(rz2 / rz);
            rz = rz2;
            for i in 0..n {
                p[i] = rnd(z[i] + beta * p[i]);
            }
        }
        for i in 0..n {
            x[i] += e[i];
        }
        // Exact residual (f64, true matrix).
        let mut ax = vec![0.0; n];
        l0.apply(&x, &mut ax);
        for i in 0..n {
            r[i] = if s.unk[i] { s.r[i] - ax[i] } else { 0.0 };
        }
        its += k;
        rounds += 1;
    }
    (its, rounds)
}

#[test]
#[ignore]
fn mg_lab_precision() {
    let sys = systems();
    let cfg = Cfg { prolong: Prolong::Bilinear, face_scale: 0.4, scale: 1.0, ..Cfg::current() };
    // Schedule as on the card: rate 0.22, floor 3e-7, min 6 in later rounds.
    let plan = |round: usize, w: f64| -> usize {
        let ratio = (0.5 / w).clamp(3e-7, 1.0);
        let min_it = if round == 0 { 2.0 } else { 6.0 };
        (ratio.ln() / 0.22f64.ln()).ceil().clamp(min_it, 24.0) as usize
    };
    for (name, v32, m32) in [("f64 rounds", false, false), ("f32 vectors, f64 matrix", true, false), ("f32 vectors + matrix", true, true), ("f64 vectors, f32 matrix", false, true)] {
        let (mut it, mut ro) = (0, 0);
        for (_, s) in &sys {
            let mg = Mg::build(s, cfg);
            let (a, b) = refine_rounds(s, &mg, v32, m32, &plan);
            it += a;
            ro += b;
        }
        let k = sys.len() as f64;
        println!("{name:>26}: avg iters {:5.1} avg rounds {:.2}", it as f64 / k, ro as f64 / k);
    }
}
