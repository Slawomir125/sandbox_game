// Pressure on the GPU (f64): equation of state p*, ρ and pressure system
// assembly, 1:1 with `compute_open_and_thermo` and `assemble_cell` (CPU).

struct P {
    w: u32,
    h: u32,
    y0: u32,   // wiersze niewiadomych [y0, y1)
    y1: u32,
    ya: u32,   // rows with halo [ya, yb) (equation of state)
    yb: u32,
    dt: f32,
    dx: f32,
    bx0: u32,  // rectangle of unknowns (PCG level 0): x0, y0, width, height
    by0: u32,
    wl: u32,
    hl: u32,
    qr0: u32,  // range of the previous solution (warm start)
    qr1: u32,
    groups: u32,
    sealed: u32,  // 1: the world boundary is a wall (no atmosphere)
};

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> cell: array<vec4<f32>>;   // (φ_stare, φ, otwarta, przetwarzana)
@group(0) @binding(2) var<storage, read_write> fu: array<f32>;
@group(0) @binding(3) var<storage, read_write> fv: array<f32>;
@group(0) @binding(4) var<storage, read> gres: array<f32>;         // AoS [i·13+k]: 12 species, T
// Species in fours: (M [kg/mol], cp_a, cp_b, particle 0/1); [48] = R.
@group(0) @binding(5) var<storage, read> spec: array<f64>;
@group(0) @binding(6) var<storage, read> pamb: array<f64>;         // atmosfera wierszy −1..=h
@group(0) @binding(7) var<storage, read_write> pstar: array<f64>;
@group(0) @binding(8) var<storage, read_write> rho: array<f32>;
// System: [diag | ax | ay | b], n cells each.
@group(0) @binding(9) var<storage, read_write> asm_: array<f64>;
@group(0) @binding(10) var<storage, read_write> q: array<f64>;      // correction (persists between steps)
@group(0) @binding(11) var<storage, read_write> r: array<f64>;      // reszta
@group(0) @binding(12) var<storage, read_write> wt: array<f64>;     // wagi tolerancji
@group(0) @binding(13) var<storage, read_write> part: array<f64>;   // partial reduction sums
// [0] max|b|, [1] max|r| po rozgrzewce, [2] max|r|, [3] tolerancja bazowa,
// [4] max |r|·wt, [5] skala rozgrzewki Δt/Δt_poprz.
@group(0) @binding(14) var<storage, read_write> scal: array<f64>;
@group(0) @binding(15) var<storage, read_write> e: array<f32>;      // prawa strona/wynik PCG (lokalnie)
@group(0) @binding(16) var<storage, read_write> pcoef: array<vec4<f32>>; // poziom 0 PCG (kx, ky, diag, unk)
// Transport input per cell (p after the solve, ν_t) and ν_t from the velocity stage.
@group(0) @binding(17) var<storage, read_write> aux: array<vec4<f32>>;
@group(0) @binding(18) var<storage, read_write> nut: array<f32>;
// Denominator of the faces' convective term (≥ 1): [u faces | v faces],
// like `PressureScratch::f_u/f_v` on the CPU.
@group(0) @binding(19) var<storage, read_write> ffac: array<f32>;
// PCG in f64 (continuous, no refinement rounds): [s | a], n each (global index).
@group(0) @binding(20) var<storage, read_write> cgv: array<f64>;
// x poziomu 0 prekondycjonera (wynik V-cyklu w f32, indeks lokalny).
@group(0) @binding(21) var<storage, read_write> zx: array<f32>;
// Faces before advection [u | v] and the pressure solved in the previous step
// (convective term).
@group(0) @binding(22) var<storage, read> fprev: array<f32>;
@group(0) @binding(23) var<storage, read> psol: array<f32>;

const RELATIVE_RESIDUAL: f64 = 1e-9;
const CELL_RELATIVE_RESIDUAL: f64 = 1e-6;
const WG: u32 = 256u;
var<workgroup> red: array<f64, 256>;

const NQ: u32 = 13u;
const NS: u32 = 12u;
const PHI_MIN: f32 = 0.05;

fn n_cells() -> u32 { return p.w * p.h; }
// The world boundary lets gas through (open atmosphere, not `WorldBoundary::Sealed`).
fn edge_open() -> bool { return p.sealed == 0u; }
fn is_open(x: i32, y: i32) -> bool { return cell[u32(y) * p.w + u32(x)].z > 0.5; }
fn unknown(x: i32, y: i32) -> bool {
    let i = u32(y) * p.w + u32(x);
    return cell[i].z > 0.5 && cell[i].w > 0.5 && u32(y) >= p.y0 && u32(y) < p.y1;
}
fn phi_at(x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(p.w) || y >= i32(p.h)) { return 1.0; }
    return cell[u32(y) * p.w + u32(x)].y;
}

// Moles of gas (excluding particles) per m³, like species::molar_concentration.
fn molar(i: u32) -> f64 {
    var n = f64(0.0);
    for (var k = 0u; k < NS; k++) {
        if (spec[4u * k + 3u] == f64(0.0)) { n = n + f64(gres[i * NQ + k]) / spec[4u * k]; }
    }
    return n;
}

@compute @workgroup_size(256)
fn thermo(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= n_cells()) { return; }
    let y = i / p.w;
    if (y < p.ya || y >= p.yb) { return; }
    if (cell[i].z < 0.5) {
        pstar[i] = f64(0.0);
        rho[i] = 0.0;
        return;
    }
    let f = f64(max(cell[i].x, PHI_MIN));
    var tot = f64(0.0);
    for (var k = 0u; k < NS; k++) { tot = tot + f64(gres[i * NQ + k]); }
    let t = f64(gres[i * NQ + NS]);
    pstar[i] = molar(i) * spec[48] * t / f;
    rho[i] = f32(tot / f);
}

// γ mieszaniny (energy_coefficients, gamma).
fn gamma_of(i: u32) -> f64 {
    var a = f64(0.0);
    var b2 = f64(0.0);
    for (var k = 0u; k < NS; k++) {
        let r = f64(gres[i * NQ + k]);
        if (r == f64(0.0)) { continue; }
        var r_spec = f64(0.0);
        if (spec[4u * k + 3u] == f64(0.0)) { r_spec = spec[48] / spec[4u * k]; }
        a = a + r * (spec[4u * k + 1u] - r_spec);
        b2 = b2 + r * spec[4u * k + 2u] * f64(0.5);
    }
    let t = f64(gres[i * NQ + NS]);
    let cv = a + f64(2.0) * b2 * t;
    var gamma = f64(1.4);
    if (cv > f64(0.0)) { gamma = (cv + molar(i) * spec[48]) / cv; }
    return gamma;
}

// Isentropic compressibility from the secant through p* and p_g
// (`isentropic::compressibility`; the power in f32, WGSL has no pow for f64).
fn compressibility(p_star: f64, p_guess: f64, gamma: f64) -> f64 {
    let ps = max(p_star, f64(1.0));
    let ratio = p_guess / ps;
    // (NaN fails every comparison: also the tangent.)
    if (!(ratio >= f64(0.05) && ratio <= f64(20.0)) || abs(ratio - f64(1.0)) <= f64(1e-3)) {
        return f64(1.0) / (gamma * ps);
    }
    let v = pow(f32(f64(1.0) / ratio), f32(f64(1.0) / gamma));
    return (f64(v) - f64(1.0)) / (ps - p_guess);
}

// A cell with no body this step (φ = φ_old = 1), `Grid::body_free`.
fn body_free(i: u32) -> bool { return cell[i].x >= 1.0 && cell[i].y >= 1.0; }

// State after isentropic expansion from p* to p (`isentropic::Expansion`):
// (density factor, energy factor).
fn expansion(i: u32) -> vec2<f32> {
    if (!unk_i(i) || !body_free(i) || pstar[i] <= f64(0.0)) { return vec2<f32>(1.0, 1.0); }
    let r = clamp(f32(p_new(i) / pstar[i]), 0.25, 4.0);
    return vec2<f32>(pow(r, f32(f64(1.0) / gamma_of(i))), r);
}

fn face_rho2(oa: bool, ia: u32, ob: bool, ib: u32) -> f32 {
    if (oa && ob) { return 0.5 * (rho[ia] + rho[ib]); }
    if (oa) { return rho[ia]; }
    if (ob) { return rho[ib]; }
    return 1.0;
}

@compute @workgroup_size(256)
fn assemble(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = n_cells();
    if (i >= n) { return; }
    let w = i32(p.w);
    let h = i32(p.h);
    let x = i32(i % p.w);
    let y = i32(i / p.w);
    if (u32(y) < p.ya || u32(y) >= p.yb) { return; }
    if (!unknown(x, y)) {
        asm_[i] = f64(0.0);
        asm_[n + i] = f64(0.0);
        asm_[2u * n + i] = f64(0.0);
        asm_[3u * n + i] = f64(0.0);
        return;
    }
    let dtd = f64(p.dt);
    let dx = f64(p.dx);
    let p_c = pstar[i];
    let phi = cell[i].y;
    let gamma = gamma_of(i);
    // Compressibility: secant through p* and the pressure from the previous
    // solution (psol = `pressure_solved`, as on the CPU); next to a body, the
    // tangent at p*.
    var p_guess = p_c;
    if (body_free(i)) { p_guess = f64(psol[i]); }
    var diag = f64(phi) * compressibility(p_c, p_guess, gamma) / dtd;
    var ax = f64(0.0);
    var ay = f64(0.0);
    let al = min(phi_at(x - 1, y), phi_at(x, y));
    let ar = min(phi_at(x, y), phi_at(x + 1, y));
    let au = min(phi_at(x, y - 1), phi_at(x, y));
    let ad = min(phi_at(x, y), phi_at(x, y + 1));
    let iu_l = u32(y) * (p.w + 1u) + u32(x);
    let iv_u = u32(y) * p.w + u32(x);
    let divf = ar * fu[iu_l + 1u] - al * fu[iu_l] + ad * fv[iv_u + p.w] - au * fv[iv_u];
    let div = f64(divf) / dx;
    var bb = -div - f64(phi - cell[i].x) / dtd;
    // Faces: left, right, top, bottom (same order as on the CPU).
    let nu_f = (p.w + 1u) * p.h;
    for (var dir = 0; dir < 4; dir++) {
        var nx = x;
        var ny = y;
        var ap = al;
        var fi = iu_l;
        if (dir == 0) { nx = x - 1; ap = al; fi = iu_l; }
        if (dir == 1) { nx = x + 1; ap = ar; fi = iu_l + 1u; }
        if (dir == 2) { ny = y - 1; ap = au; fi = nu_f + iv_u; }
        if (dir == 3) { ny = y + 1; ap = ad; fi = nu_f + iv_u + p.w; }
        let outside = nx < 0 || nx >= w || ny < 0 || ny >= h;
        // Open face: gas on both sides (world boundary: the inner side).
        var face_open = false;
        if (outside) { face_open = edge_open(); } else { face_open = is_open(nx, ny); }
        // (cell i is an unknown ⇒ open)
        if (!face_open) { continue; }
        var rf = 1.0;
        if (outside) { rf = rho[i]; } else { rf = face_rho2(true, i, true, u32(ny) * p.w + u32(nx)); }
        let k = f64(ap) * dtd / (f64(max(rf, 1e-6)) * dx * dx * f64(ffac[fi]));
        diag = diag + k;
        if (!outside && unknown(nx, ny)) {
            let j = u32(ny) * p.w + u32(nx);
            bb = bb - k * (p_c - pstar[j]);
            if (dir == 1) { ax = -k; }
            if (dir == 3) { ay = -k; }
        } else {
            var fixed = f64(0.0);
            if (outside) {
                var row = ny;
                if (dir < 2) { row = y; }
                fixed = pamb[u32(row + 1)];
            } else {
                fixed = pstar[u32(ny) * p.w + u32(nx)];
            }
            bb = bb - k * (p_c - fixed);
        }
    }
    asm_[i] = diag;
    asm_[n + i] = ax;
    asm_[2u * n + i] = ay;
    asm_[3u * n + i] = bb;
}


// ── Solve: warm start, tolerances, PCG level 0, refinement rounds ──
fn in_rows(i: u32) -> bool { let y = i / p.w; return y >= p.y0 && y < p.y1; }
fn unk_i(i: u32) -> bool { return unknown(i32(i % p.w), i32(i / p.w)); }

// (A·src)_i like `fluid.rs::matvec` (neighbours in rows [y0, y1)).
fn a_times_q(i: u32) -> f64 {
    let n = n_cells();
    let x = i % p.w;
    let y = i / p.w;
    var v = asm_[i] * q[i];
    if (x + 1u < p.w) { v = v + asm_[n + i] * q[i + 1u]; }
    if (x > 0u) { v = v + asm_[n + i - 1u] * q[i - 1u]; }
    if (y + 1u < p.y1) { v = v + asm_[2u * n + i] * q[i + p.w]; }
    if (y > p.y0) { v = v + asm_[2u * n + i - p.w] * q[i - p.w]; }
    return v;
}

@compute @workgroup_size(256)
fn warm_q(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= n_cells() || !in_rows(i)) { return; }
    if (unk_i(i) && i >= p.qr0 && i < p.qr1 && scal[5] > f64(0.0)) { q[i] = q[i] * scal[5]; } else { q[i] = f64(0.0); }
}

@compute @workgroup_size(256)
fn resid_warm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= n_cells() || !in_rows(i)) { return; }
    let b = asm_[3u * n_cells() + i];
    if (unk_i(i)) { r[i] = b - a_times_q(i); } else { r[i] = b; }
}

fn reduce_part(lid: u32, wid: u32, v: f64) {
    red[lid] = v;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid < st) { red[lid] = max(red[lid], red[lid + st]); }
        workgroupBarrier();
    }
    if (lid == 0u) { part[wid] = red[0]; }
}

fn reduce_final(lid: u32, slot: u32) {
    var m = f64(0.0);
    for (var k = lid; k < p.groups; k += WG) { m = max(m, part[k]); }
    red[lid] = m;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid < st) { red[lid] = max(red[lid], red[lid + st]); }
        workgroupBarrier();
    }
    if (lid == 0u) { scal[slot] = red[0]; }
}

@compute @workgroup_size(256)
fn red_absb(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var v = f64(0.0);
    if (i < n_cells() && in_rows(i)) { v = abs(asm_[3u * n_cells() + i]); }
    reduce_part(lid.x, wid.x, v);
}

@compute @workgroup_size(256)
fn red_absr(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var v = f64(0.0);
    if (i < n_cells() && in_rows(i)) { v = abs(r[i]); }
    reduce_part(lid.x, wid.x, v);
}

@compute @workgroup_size(256)
fn red_wr(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var v = f64(0.0);
    if (i < n_cells() && in_rows(i)) { v = abs(r[i]) * wt[i]; }
    reduce_part(lid.x, wid.x, v);
}

@compute @workgroup_size(256)
fn fin0(@builtin(local_invocation_id) lid: vec3<u32>) { reduce_final(lid.x, 0u); }
@compute @workgroup_size(256)
fn fin1(@builtin(local_invocation_id) lid: vec3<u32>) { reduce_final(lid.x, 1u); }
@compute @workgroup_size(256)
fn fin2(@builtin(local_invocation_id) lid: vec3<u32>) { reduce_final(lid.x, 2u); }
@compute @workgroup_size(256)
fn fin4(@builtin(local_invocation_id) lid: vec3<u32>) { reduce_final(lid.x, 4u); }

// A warm start that worsens the residual is rejected: r = b, q = 0.
@compute @workgroup_size(256)
fn warm_select(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= n_cells() || !in_rows(i)) { return; }
    if (scal[1] > scal[0]) {
        r[i] = asm_[3u * n_cells() + i];
        q[i] = f64(0.0);
    }
}

// Weights: 1/max(tolerance, 1e-6·|b_i| only in full cells).
@compute @workgroup_size(256)
fn weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= n_cells() || !in_rows(i)) { return; }
    var tol = max(scal[3], RELATIVE_RESIDUAL * scal[0]);
    tol = min(tol, f64(0.05) * scal[2]);
    tol = max(tol, f64(1e-9));
    var rel = f64(0.0);
    if (cell[i].y >= 0.99 && cell[i].x >= 0.99) { rel = CELL_RELATIVE_RESIDUAL * abs(asm_[3u * n_cells() + i]); }
    wt[i] = f64(1.0) / max(tol, rel);
}

fn global_of(k: u32) -> u32 { return (p.by0 + k / p.wl) * p.w + p.bx0 + k % p.wl; }

// PCG level 0 from the system (as in `solve_pressure`): couplings inside the
// rectangle, self term = diag − Σ couplings to unknowns.
@compute @workgroup_size(256)
fn fill_level0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.wl * p.hl) { return; }
    let n = n_cells();
    let i = global_of(k);
    let x = i % p.w;
    let y = i / p.w;
    if (!unk_i(i)) {
        pcoef[k] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        e[k] = 0.0;
        return;
    }
    var kx = f64(0.0);
    var ky = f64(0.0);
    if (x + 1u < p.bx0 + p.wl) { kx = -asm_[n + i]; }
    if (y + 1u < p.by0 + p.hl) { ky = -asm_[2u * n + i]; }
    var incident = -asm_[n + i];
    if (y + 1u < p.y1) { incident = incident + -asm_[2u * n + i]; }
    if (x > 0u) { incident = incident + -asm_[n + i - 1u]; }
    if (y > p.y0) { incident = incident + -asm_[2u * n + i - p.w]; }
    pcoef[k] = vec4<f32>(f32(kx), f32(ky), 0.0, 1.0);
    e[k] = f32(asm_[i] - incident);
}

@compute @workgroup_size(256)
fn r_to_e(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.wl * p.hl) { return; }
    e[k] = f32(r[global_of(k)]);
}

// q += e, r −= A·e (e is zero outside the rectangle; rows as in matvec).
@compute @workgroup_size(256)
fn update_rq(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.wl * p.hl) { return; }
    let i = global_of(k);
    let lx = k % p.wl;
    let ly = k / p.wl;
    let ek = f64(e[k]);
    q[i] = q[i] + ek;
    if (!unk_i(i)) { return; }
    let n = n_cells();
    let x = i % p.w;
    let y = i / p.w;
    var v = asm_[i] * ek;
    if (x + 1u < p.w && lx + 1u < p.wl) { v = v + asm_[n + i] * f64(e[k + 1u]); }
    if (x > 0u && lx > 0u) { v = v + asm_[n + i - 1u] * f64(e[k - 1u]); }
    if (y + 1u < p.y1 && ly + 1u < p.hl) { v = v + asm_[2u * n + i] * f64(e[k + p.wl]); }
    if (y > p.y0 && ly > 0u) { v = v + asm_[2u * n + i - p.w] * f64(e[k - p.wl]); }
    r[i] = r[i] - v;
}


// ── Velocity correction and transport input ──────────────────────────────
fn p_new(i: u32) -> f64 {
    if (unk_i(i)) { return pstar[i] + q[i]; }
    return pstar[i];
}

fn rho_face(oa: bool, ia: u32, ob: bool, ib: u32) -> f32 {
    if (oa && ob) { return 0.5 * (rho[ia] + rho[ib]); }
    if (oa) { return rho[ia]; }
    if (ob) { return rho[ib]; }
    return 1.0;
}

fn act_cell(x: i32, y: i32) -> bool { return cell[u32(y) * p.w + u32(x)].w > 0.5; }

// u = u* − Δt/(ρ·f·Δx)·(p_right − p_left) on active and open faces (like
// `correct_face_velocities`); along the way max |u| after the correction
// (transport CFL) into scal[6].
@compute @workgroup_size(256)
fn correct_faces(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let idx = gid.x;
    let w = i32(p.w);
    let h = i32(p.h);
    let nu_f = (p.w + 1u) * p.h;
    let nv_f = p.w * (p.h + 1u);
    let dtd = f64(p.dt);
    let dx = f64(p.dx);
    var vmax = f64(0.0);
    if (idx < nu_f) {
        let x = i32(idx % (p.w + 1u));
        let y = i32(idx / (p.w + 1u));
        let act = (x > 0 && act_cell(x - 1, y)) || (x < w && act_cell(x, y));
        var op = false;
        if (x == 0) { op = edge_open() && is_open(0, y); } else if (x == w) { op = edge_open() && is_open(w - 1, y); } else { op = is_open(x - 1, y) && is_open(x, y); }
        if (u32(y) >= p.y0 && u32(y) < p.y1 && act && op) {
            var pl = f64(0.0);
            var pr = f64(0.0);
            if (x == 0) { pl = pamb[u32(y + 1)]; } else { pl = p_new(u32(y * w + x - 1)); }
            if (x == w) { pr = pamb[u32(y + 1)]; } else { pr = p_new(u32(y * w + x)); }
            let ol = x > 0 && is_open(x - 1, y);
            let orr = x < w && is_open(x, y);
            var il = 0u;
            var ir = 0u;
            if (x > 0) { il = u32(y * w + x - 1); }
            if (x < w) { ir = u32(y * w + x); }
            let rf = f64(max(rho_face(ol, il, orr, ir), 1e-6)) * f64(ffac[idx]);
            let un = fu[idx] - f32(dtd / (rf * dx) * (pr - pl));
            fu[idx] = un;
            vmax = f64(abs(un));
        }
    } else if (idx < nu_f + nv_f) {
        let j = idx - nu_f;
        let x = i32(j % p.w);
        let y = i32(j / p.w);
        let act = (y > 0 && act_cell(x, y - 1)) || (y < h && act_cell(x, y));
        var op = false;
        if (y == 0) { op = edge_open() && is_open(x, 0); } else if (y == h) { op = edge_open() && is_open(x, h - 1); } else { op = is_open(x, y - 1) && is_open(x, y); }
        if (u32(y) >= p.y0 && u32(y) <= min(p.y1, p.h) && act && op) {
            var pu = f64(0.0);
            var pd = f64(0.0);
            if (y == 0) { pu = pamb[0]; } else { pu = p_new(u32((y - 1) * w + x)); }
            if (y == h) { pd = pamb[u32(h + 1)]; } else { pd = p_new(u32(y * w + x)); }
            let ou = y > 0 && is_open(x, y - 1);
            let od = y < h && is_open(x, y);
            var iu = 0u;
            var id = 0u;
            if (y > 0) { iu = u32((y - 1) * w + x); }
            if (y < h) { id = u32(y * w + x); }
            let rf = f64(max(rho_face(ou, iu, od, id), 1e-6)) * f64(ffac[nu_f + j]);
            let vn = fv[j] - f32(dtd / (rf * dx) * (pd - pu));
            fv[j] = vn;
            vmax = f64(abs(vn));
        }
    }
    reduce_part(lid.x, wid.x, vmax);
}

@compute @workgroup_size(256)
fn fin6(@builtin(local_invocation_id) lid: vec3<u32>) {
    var m = f64(0.0);
    let ng = ((p.w + 1u) * p.h + p.w * (p.h + 1u) + WG - 1u) / WG;
    for (var k = lid.x; k < ng; k += WG) { m = max(m, part[k]); }
    red[lid.x] = m;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid.x < st) { red[lid.x] = max(red[lid.x], red[lid.x + st]); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { scal[6] = red[0]; }
}

// Transport input: (p after the solve, ν_t, expansion factors).
@compute @workgroup_size(256)
fn fill_aux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= n_cells()) { return; }
    aux[i] = vec4<f32>(f32(p_new(i)), nut[i], expansion(i));
}


// ── PCG in f64 with an f32 MG preconditioner ─────────────────────────────
// Vectors q, r, s, a in f64 and the f64 matrix (`asm_`), V-cycle (gpu_pcg) in
// f32: one CG run to tolerance, no refinement round restarts (those lost ~1/3
// of the iterations: Krylov restart and the f32 matrix error).
const S_RZ: u32 = 9u;

fn nl_cells() -> u32 { return p.wl * p.hl; }
fn l_groups() -> u32 { return (nl_cells() + WG - 1u) / WG; }
// CG partial sums sit past the max reduction area (red_wr writes
// part[0..groups) at the end of a round; the r·z sums must survive to the next
// round).
fn cgp() -> u32 { return p.groups; }

fn reduce_part_sum(lid: u32, wid: u32, v: f64) {
    red[lid] = v;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid < st) { red[lid] = red[lid] + red[lid + st]; }
        workgroupBarrier();
    }
    if (lid == 0u) { part[wid] = red[0]; }
}

fn reduce_final_sum(lid: u32) -> f64 {
    var m = f64(0.0);
    for (var k = lid; k < l_groups(); k += WG) { m = m + part[k]; }
    red[lid] = m;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid < st) { red[lid] = red[lid] + red[lid + st]; }
        workgroupBarrier();
    }
    return red[0];
}

fn z_at(k: u32, i: u32) -> f64 {
    if (!unk_i(i)) { return f64(0.0); }
    return f64(zx[k]);
}

// V-cycle input: b₀ = r (f32), x₀ = 0.
@compute @workgroup_size(256)
fn cg_start(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= nl_cells()) { return; }
    let i = global_of(k);
    e[k] = select(0.0, f32(r[i]), unk_i(i));
    zx[k] = 0.0;
}

// Partial sums r·z and r·z_old (flexible CG: the f32 preconditioner is not
// exactly symmetric, the Polak–Ribière β cancels the loss of conjugacy).
@compute @workgroup_size(256)
fn cg_zr_dot(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let k = gid.x;
    var v = f64(0.0);
    var c = f64(0.0);
    if (k < nl_cells()) {
        let i = global_of(k);
        v = r[i] * z_at(k, i);
        c = r[i] * cgv[2u * n_cells() + i];
    }
    reduce_part_sum(lid.x, cgp() + wid.x, v);
    workgroupBarrier();
    reduce_part_sum(lid.x, cgp() + l_groups() + wid.x, c);
}

fn reduce_final_sum_at(lid: u32, off: u32) -> f64 {
    var m = f64(0.0);
    for (var k = lid; k < l_groups(); k += WG) { m = m + part[off + k]; }
    red[lid] = m;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid < st) { red[lid] = red[lid] + red[lid + st]; }
        workgroupBarrier();
    }
    return red[0];
}

// s = z (pierwszy kierunek).
@compute @workgroup_size(256)
fn cg_init_s(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= nl_cells()) { return; }
    let i = global_of(k);
    cgv[i] = z_at(k, i);
    cgv[2u * n_cells() + i] = z_at(k, i);
}

// a = A·s (neighbours in the rectangle and rows of unknowns), sum s·a.
@compute @workgroup_size(256)
fn cg_matvec_dot(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let k = gid.x;
    var dotv = f64(0.0);
    if (k < nl_cells()) {
        let i = global_of(k);
        let n = n_cells();
        var v = f64(0.0);
        if (unk_i(i)) {
            let lx = k % p.wl;
            let ly = k / p.wl;
            let x = i % p.w;
            let y = i / p.w;
            v = asm_[i] * cgv[i];
            if (x + 1u < p.w && lx + 1u < p.wl) { v = v + asm_[n + i] * cgv[i + 1u]; }
            if (x > 0u && lx > 0u) { v = v + asm_[n + i - 1u] * cgv[i - 1u]; }
            if (y + 1u < p.y1 && ly + 1u < p.hl) { v = v + asm_[2u * n + i] * cgv[i + p.w]; }
            if (y > p.y0 && ly > 0u) { v = v + asm_[2u * n + i - p.w] * cgv[i - p.w]; }
            dotv = cgv[i] * v;
        }
        cgv[n + i] = v;
    }
    reduce_part_sum(lid.x, cgp() + 2u * l_groups() + wid.x, dotv);
}

// q += α s, r −= α a; V-cycle input from the new residual. Each group computes
// the final sums (r·z from the previous cg_zr_dot, s·a from cg_matvec_dot) by
// itself from the partial sums, with no separate dispatches; group 0 stores r·z
// for cg_update_s (β).
@compute @workgroup_size(256)
fn cg_update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let rz = reduce_final_sum_at(lid.x, cgp());
    workgroupBarrier();
    let den = reduce_final_sum_at(lid.x, cgp() + 2u * l_groups());
    if (wid.x == 0u && lid.x == 0u) { scal[S_RZ] = rz; }
    let k = gid.x;
    if (k >= nl_cells()) { return; }
    let i = global_of(k);
    var alpha = f64(0.0);
    if (den > f64(0.0)) { alpha = rz / den; }
    if (unk_i(i)) {
        q[i] = q[i] + alpha * cgv[i];
        r[i] = r[i] - alpha * cgv[n_cells() + i];
        e[k] = f32(r[i]);
    } else {
        e[k] = 0.0;
    }
    zx[k] = 0.0;
}

// s = z + β s (Polak–Ribière β: new r·z and r·z_old from cg_zr_dot partial
// sums, the previous r·z stored by cg_update).
@compute @workgroup_size(256)
fn cg_update_s(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rz_new = reduce_final_sum_at(lid.x, cgp());
    workgroupBarrier();
    let rz_cross = reduce_final_sum_at(lid.x, cgp() + l_groups());
    let k = gid.x;
    if (k >= nl_cells()) { return; }
    let i = global_of(k);
    let rz = scal[S_RZ];
    var beta = f64(0.0);
    if (rz != f64(0.0)) { beta = max((rz_new - rz_cross) / rz, f64(0.0)); }
    let z = z_at(k, i);
    cgv[i] = z + beta * cgv[i];
    cgv[2u * n_cells() + i] = z;
}


// ── Convective term of the faces (1:1 with `convective_face` on the CPU) ──
// Result: u*' in fu/fv and denominators f in ffac (1 outside computed faces).
fn og_at(x: i32, y: i32) -> bool {
    if (x < 0 || y < 0 || x >= i32(p.w) || y >= i32(p.h)) { return false; }
    return cell[u32(y) * p.w + u32(x)].z > 0.5;
}
fn pm_at(x: i32, y: i32) -> bool {
    if (x < 0 || y < 0 || x >= i32(p.w) || y >= i32(p.h)) { return false; }
    return cell[u32(y) * p.w + u32(x)].w > 0.5;
}
fn u_open(x: i32, y: i32) -> bool {
    let l = x > 0 && og_at(x - 1, y);
    let r = x < i32(p.w) && og_at(x, y);
    if (x == 0) { return edge_open() && r; }
    if (x == i32(p.w)) { return edge_open() && l; }
    return l && r;
}
fn v_open(x: i32, y: i32) -> bool {
    let u = y > 0 && og_at(x, y - 1);
    let d = y < i32(p.h) && og_at(x, y);
    if (y == 0) { return edge_open() && d; }
    if (y == i32(p.h)) { return edge_open() && u; }
    return u && d;
}
// Pressure on a face side: a cell (index ≥ 0) or the row's atmosphere.
fn p_side(ci: i32, row: i32) -> f64 {
    if (ci >= 0) { return f64(psol[u32(ci)]); }
    return pamb[u32(row + 1)];
}

@compute @workgroup_size(256)
fn convective(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    let w = i32(p.w);
    let h = i32(p.h);
    let nu = (p.w + 1u) * p.h;
    let nv = p.w * (p.h + 1u);
    if (f >= nu + nv) { return; }
    var ustar = 0.0;
    var prev = 0.0;
    var has_m = false;
    var has_p = false;
    var vm = 0.0;
    var vp = 0.0;
    var ca = -1;
    var cb = -1;
    var ra = 0;
    var rb = 0;
    var rhof = 1.0;
    if (f < nu) {
        let x = i32(f % (p.w + 1u));
        let y = i32(f / (p.w + 1u));
        let act = (x > 0 && pm_at(x - 1, y)) || (x < w && pm_at(x, y));
        if (u32(y) < p.y0 || u32(y) >= p.y1 || !act || !u_open(x, y)) { ffac[f] = 1.0; return; }
        if (x > 0 && u_open(x - 1, y)) { has_m = true; vm = fprev[f - 1u]; }
        if (x < w && u_open(x + 1, y)) { has_p = true; vp = fprev[f + 1u]; }
        ra = y;
        rb = y;
        if (x > 0) { ca = y * w + x - 1; }
        if (x < w) { cb = y * w + x; }
        let lo = x > 0 && og_at(x - 1, y);
        let ro = x < w && og_at(x, y);
        rhof = face_rho2(lo, u32(max(ca, 0)), ro, u32(max(cb, 0)));
        ustar = fu[f];
        prev = fprev[f];
    } else {
        let k = f - nu;
        let x = i32(k % p.w);
        let y = i32(k / p.w);
        let act = (y > 0 && pm_at(x, y - 1)) || (y < h && pm_at(x, y));
        if (u32(y) < p.y0 || u32(y) >= min(p.y1 + 1u, p.h + 1u) || !act || !v_open(x, y)) { ffac[f] = 1.0; return; }
        if (y > 0 && v_open(x, y - 1)) { has_m = true; vm = fprev[f - p.w]; }
        if (y < h && v_open(x, y + 1)) { has_p = true; vp = fprev[f + p.w]; }
        ra = -1;
        rb = h;
        if (y > 0) { ca = (y - 1) * w + x; }
        if (y < h) { cb = y * w + x; }
        let uo = y > 0 && og_at(x, y - 1);
        let dn = y < h && og_at(x, y);
        rhof = face_rho2(uo, u32(max(ca, 0)), dn, u32(max(cb, 0)));
        ustar = fv[k];
        prev = fprev[f];
    }
    let dx = p.dx;
    let c = p.dt / (2.0 * dx);
    let d = f32(f64(p.dt) * (p_side(ca, ra) - p_side(cb, rb)) / (f64(max(rhof, 1e-6)) * f64(dx)));
    let ub = sqrt(abs(d) / c);
    let bern = select(ub, -ub, d < 0.0);
    let u0 = select(bern, prev, abs(prev) >= abs(bern));
    var u_up = 0.0;
    if (u0 > 0.0) { if (has_m) { u_up = vm; } } else { if (has_p) { u_up = vp; } }
    var beta = max(c * abs(u0) - 1.0, 0.0);
    let pred = (ustar + beta * u_up + d) / (1.0 + beta);
    var u_up_used = u_up;
    if (abs(pred) > 100.0) {
        let sg = select(-1.0, 1.0, pred > 0.0);
        var src_c = cb;
        var up_vel = select(0.0, vp, has_p);
        if (sg > 0.0) { src_c = ca; up_vel = select(0.0, vm, has_m); }
        var g = 1.4;
        var cs = 340.0;
        if (src_c >= 0) {
            let gi = gamma_of(u32(src_c));
            let pp = max(pstar[u32(src_c)], f64(1.0));
            g = f32(gi);
            cs = f32(sqrt(gi * pp / f64(max(rho[u32(src_c)], 1e-6))));
        }
        let m2 = min((up_vel / cs) * (up_vel / cs), 1.0);
        let t0 = 1.0 + 0.5 * (g - 1.0) * m2;
        let kk = pow(2.0 / (g + 1.0), (g + 1.0) / (2.0 * (g - 1.0)));
        let cap = kk * cs * sqrt(t0) * pow(t0, 1.0 / (g - 1.0));
        if (abs(pred) > cap && cap < 1e30) {
            u_up_used = clamp(u_up, -cap, cap);
            let need = (sg * (ustar + d) - cap) / max(cap - sg * u_up_used, 0.05 * cap);
            beta = max(beta, min(need, 1e4));
        }
    }
    let fval = 1.0 + beta;
    let u = (ustar + beta * u_up_used) / fval;
    if (f < nu) { fu[f] = u; } else { fv[f - nu] = u; }
    ffac[f] = fval;
}
