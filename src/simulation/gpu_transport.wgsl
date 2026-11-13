// Transport zachowawczy gazu na GPU: jeden podkrok = strumienie MUSCL przez
// ścianki MAC, ogranicznik dodatniości dawcy, aktualizacja stanu.
// Q = 13 wielkości na komórkę (12 gatunków + energia).
// Odwzorowanie 1:1 z `Grid::transport_conserved` (CPU).

const NQ: u32 = 13u;
const PHI_MIN: f32 = 0.05;

struct P {
    w: u32,
    h: u32,
    ys: u32,       // wiersze przetwarzane [ys, ye)
    ye: u32,
    ratio: f32,    // Δt_pod / Δx
    present: u32,  // maska bitowa obecnych wielkości
    nu: u32,       // liczba ścianek u = (w+1)·h
    nv: u32,       // liczba ścianek v = w·(h+1)
    dt: f32,       // Δt całego kroku (praca ciśnienia, dyfuzja)
    d_max: f32,    // limit współczynnika dyfuzji (stabilność jawnego kroku)
    dx: f32,
    n_dgas: u32,   // liczba zmienionych komórek gazu do wpisania
    n_dcell: u32,  // liczba zmienionych komórek geometrii
    pad1: u32,
    pad2: u32,
};
// Układ na GPU: składowa-główny (SoA) — src/dst/lim[k·NC + i],
// flux[k·NF + f] — sąsiednie wątki czytają sąsiednie adresy.

// Na komórkę: (φ_stare, φ, otwarta 0/1, przetwarzana 0/1).
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> cell: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fu: array<f32>;
@group(0) @binding(3) var<storage, read> fv: array<f32>;
@group(0) @binding(4) var<storage, read> amb: array<f32>;
@group(0) @binding(5) var<storage, read> src: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<f32>;
@group(0) @binding(7) var<storage, read_write> flux: array<f32>;
@group(0) @binding(8) var<storage, read_write> lim: array<f32>;
// Gatunki: (a = cp_a − R/M lub cp_a dla cząstek, b = cp_b/2, R/M lub 0, 0).
@group(0) @binding(9) var<storage, read> spec: array<vec4<f32>, 12>;
// Na komórkę: (p po rozwiązaniu, lepkość turbulentna ν_t).
@group(0) @binding(10) var<storage, read> aux: array<vec2<f32>>;
// Wynik AoS [i·14 + k]: 12 gatunków, T, p.
@group(0) @binding(11) var<storage, read_write> outb: array<f32>;
// Gatunki po pracy ciśnienia (SoA), wejście dyfuzji.
@group(0) @binding(12) var<storage, read_write> gtmp: array<f32>;
// Stan gazu mieszkający na karcie, AoS [i·13 + k]: 12 gatunków, T.
@group(0) @binding(13) var<storage, read_write> gres: array<f32>;
// Różnice z CPU: gaz [indeks, 13 wartości], geometria [indeks, 4 wartości].
@group(0) @binding(14) var<storage, read> dgas: array<f32>;
@group(0) @binding(15) var<storage, read> dcell: array<f32>;

const NS: u32 = 12u;
const NO: u32 = 14u;
const MOLECULAR_DIFFUSIVITY: f32 = 2.0e-5;
const TURBULENT_SCHMIDT: f32 = 0.7;

const CLOSED: i32 = -1000000;

// Kod strony: ≥ 0 komórka; CLOSED; inaczej −(wiersz+2) = atmosfera wiersza.
fn side(x: i32, y: i32) -> i32 {
    let w = i32(p.w);
    let h = i32(p.h);
    if (x < 0 || x >= w) {
        if (y >= 0 && y < h) { return -(y + 2); }
        return CLOSED;
    }
    if (y < 0) { return -1; }        // wiersz −1 → −(−1+2) = −1
    if (y >= h) { return -(h + 2); }
    let i = y * w + x;
    if (cell[i].z > 0.5) { return i; }
    return CLOSED;
}

fn value(code: i32, k: u32) -> f32 {
    if (code >= 0) {
        let c = u32(code);
        return src[k * nc() + c] / max(cell[c].x, PHI_MIN);
    }
    let row = u32(-code - 2 + 1); // indeks w tablicy amb: wiersz + 1
    return amb[row * NQ + k];
}

fn nc() -> u32 { return p.w * p.h; }
fn nf() -> u32 { return p.nu + p.nv; }

fn minmod(a: f32, b: f32) -> f32 {
    if (a * b <= 0.0) { return 0.0; }
    if (abs(a) < abs(b)) { return a; }
    return b;
}

fn present(k: u32) -> bool {
    return ((p.present >> k) & 1u) == 1u;
}

// Strumień MUSCL: aa, a | b, bb (kierunek dodatniej prędkości), × apertura.
fn muscl(base: u32, aa: i32, a: i32, b: i32, bb: i32, vel: f32, ap: f32) {
    var donor = a;
    var up = aa;
    var down = b;
    if (vel < 0.0) { donor = b; up = bb; down = a; }
    if (vel == 0.0 || donor == CLOSED) {
        for (var k = 0u; k < NQ; k++) { flux[k * nf() + base] = 0.0; }
        return;
    }
    let f = 0.5 * (1.0 - min(abs(vel * p.ratio), 1.0));
    let have_slope = up != CLOSED && down != CLOSED;
    for (var k = 0u; k < NQ; k++) {
        if (!present(k)) { flux[k * nf() + base] = 0.0; continue; }
        let qd = value(donor, k);
        var slope = 0.0;
        if (have_slope) { slope = minmod(qd - value(up, k), value(down, k) - qd); }
        flux[k * nf() + base] = vel * (qd + f * slope) * ap;
    }
}

fn phi_at(x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(p.w) || y >= i32(p.h)) { return 1.0; }
    return cell[u32(y) * p.w + u32(x)].y;
}

fn open_at(x: i32, y: i32) -> bool {
    return cell[u32(y) * p.w + u32(x)].z > 0.5;
}

fn pm_at(x: i32, y: i32) -> bool {
    return cell[u32(y) * p.w + u32(x)].w > 0.5;
}

@compute @workgroup_size(256)
fn faces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let w = i32(p.w);
    let h = i32(p.h);
    if (idx < p.nu) {
        let x = i32(idx % (p.w + 1u));
        let y = i32(idx / (p.w + 1u));
        if (u32(y) < p.ys || u32(y) >= p.ye) { return; }
        let base = idx;
        let is_active = (x > 0 && pm_at(x - 1, y)) || (x < w && pm_at(x, y));
        var open = false;
        if (x == 0) { open = open_at(0, y); } else if (x == w) { open = open_at(w - 1, y); } else { open = open_at(x - 1, y) && open_at(x, y); }
        if (!is_active || !open) {
            for (var k = 0u; k < NQ; k++) { flux[k * nf() + base] = 0.0; }
            return;
        }
        let ap = min(phi_at(x - 1, y), phi_at(x, y));
        muscl(base, side(x - 2, y), side(x - 1, y), side(x, y), side(x + 1, y), fu[idx], ap);
        return;
    }
    let j = idx - p.nu;
    if (j >= p.nv) { return; }
    let x = i32(j % p.w);
    let y = i32(j / p.w);
    if (u32(y) < p.ys || u32(y) > p.ye) { return; }
    let base = idx;
    let is_active = (y > 0 && pm_at(x, y - 1)) || (y < h && pm_at(x, y));
    var open = false;
    if (y == 0) { open = open_at(x, 0); } else if (y == h) { open = open_at(x, h - 1); } else { open = open_at(x, y - 1) && open_at(x, y); }
    if (!is_active || !open) {
        for (var k = 0u; k < NQ; k++) { flux[k * nf() + base] = 0.0; }
        return;
    }
    let ap = min(phi_at(x, y - 1), phi_at(x, y));
    muscl(base, side(x, y - 2), side(x, y - 1), side(x, y), side(x, y + 1), fv[j], ap);
}

fn fu_at(x: u32, y: u32, k: u32) -> f32 { return flux[k * nf() + y * (p.w + 1u) + x]; }
fn fv_at(x: u32, y: u32, k: u32) -> f32 { return flux[k * nf() + p.nu + y * p.w + x]; }

@compute @workgroup_size(256)
fn limiter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.w * p.h) { return; }
    let x = i % p.w;
    let y = i / p.w;
    if (y < p.ys || y >= p.ye) { return; }
    for (var k = 0u; k < NQ; k++) { lim[k * nc() + i] = 1.0; }
    if (cell[i].z < 0.5) { return; }
    for (var k = 0u; k < NQ; k++) {
        if (!present(k)) { continue; }
        let fl = fu_at(x, y, k);
        let fr = fu_at(x + 1u, y, k);
        let fup = fv_at(x, y, k);
        let fdn = fv_at(x, y + 1u, k);
        let outflow = p.ratio * (max(fr, 0.0) + max(-fl, 0.0) + max(fdn, 0.0) + max(-fup, 0.0));
        let s = src[k * nc() + i];
        if (outflow > s && outflow > 0.0) { lim[k * nc() + i] = max(s / outflow, 0.0); }
    }
}

fn lim_at(x: i32, y: i32, k: u32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(p.w) || y >= i32(p.h)) { return 1.0; }
    return lim[k * nc() + u32(y) * p.w + u32(x)];
}

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.w * p.h) { return; }
    let x = i % p.w;
    let y = i / p.w;
    if (y < p.ys || y >= p.ye || cell[i].z < 0.5) {
        for (var k = 0u; k < NQ; k++) { dst[k * nc() + i] = src[k * nc() + i]; }
        return;
    }
    let xi = i32(x);
    let yi = i32(y);
    for (var k = 0u; k < NQ; k++) {
        var out = src[k * nc() + i];
        if (present(k)) {
            let li = lim[k * nc() + i];
            let fl = fu_at(x, y, k);
            let fr = fu_at(x + 1u, y, k);
            let fup = fv_at(x, y, k);
            let fdn = fv_at(x, y + 1u, k);
            let sl = fl * select(li, lim_at(xi - 1, yi, k), fl > 0.0);
            let sr = fr * select(lim_at(xi + 1, yi, k), li, fr > 0.0);
            let su = fup * select(li, lim_at(xi, yi - 1, k), fup > 0.0);
            let sd = fdn * select(lim_at(xi, yi + 1, k), li, fdn > 0.0);
            out -= p.ratio * (sr - sl + sd - su);
            out = max(out, 0.0);
        }
        dst[k * nc() + i] = out;
    }
}

// ── Wejście z gęstości i temperatury (E liczone tu, jak na CPU) ──────────
// Ze stanu na karcie (gres). Komórki zamknięte → zero.
@compute @workgroup_size(256)
fn load_gas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= nc()) { return; }
    if (cell[i].z < 0.5) {
        for (var k = 0u; k < NQ; k++) { dst[k * nc() + i] = 0.0; }
        return;
    }
    let t = gres[i * NQ + NS];
    var a = 0.0;
    var b = 0.0;
    for (var k = 0u; k < NS; k++) {
        let r = gres[i * NQ + k];
        dst[k * nc() + i] = r;
        a += r * spec[k].x;
        b += r * spec[k].y;
    }
    dst[NS * nc() + i] = a * t + b * t * t;
}

fn uvel(x: i32, y: i32) -> f32 {
    let w = i32(p.w);
    let act = (x > 0 && pm_at(x - 1, y)) || (x < w && pm_at(x, y));
    if (!act) { return 0.0; }
    return fu[u32(y) * (p.w + 1u) + u32(x)] * min(phi_at(x - 1, y), phi_at(x, y));
}

fn vvel(x: i32, y: i32) -> f32 {
    let h = i32(p.h);
    let act = (y > 0 && pm_at(x, y - 1)) || (y < h && pm_at(x, y));
    if (!act) { return 0.0; }
    return fv[u32(y) * p.w + u32(x)] * min(phi_at(x, y - 1), phi_at(x, y));
}

// ── Praca ciśnienia −p·∇·u·Δt, powrót do (ρₖ, T), ciśnienie z EOS ────────
@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= nc()) { return; }
    let x = i32(i % p.w);
    let y = i32(i / p.w);
    if (u32(y) < p.ys || u32(y) >= p.ye || cell[i].z < 0.5) { return; }
    let phi = cell[i].y;
    let div = (uvel(x + 1, y) - uvel(x, y) + vvel(x, y + 1) - vvel(x, y)) / p.dx + (phi - cell[i].x) / p.dt;
    let e = max(src[NS * nc() + i] - aux[i].x * div * p.dt, 0.0);
    var a = 0.0;
    var b = 0.0;
    var n = 0.0;
    for (var k = 0u; k < NS; k++) {
        let r = src[k * nc() + i];
        gtmp[k * nc() + i] = r;
        outb[i * NO + k] = r;
        a += r * spec[k].x;
        b += r * spec[k].y;
        n += r * spec[k].z;
    }
    var t = 0.0;
    if (a > 0.0) {
        if (b <= 1e-12) { t = e / a; } else { t = 2.0 * e / (a + sqrt(a * a + 4.0 * b * e)); }
    }
    t = max(t, 1.0);
    outb[i * NO + NS] = t;
    outb[i * NO + NS + 1u] = n * t / max(phi, PHI_MIN);
}

// ── Dyfuzja gatunków (gradient udziału, stała T) ─────────────────────────
fn open_rows(x: i32, y: i32) -> bool {
    if (x < 0 || y < 0 || x >= i32(p.w) || y >= i32(p.h)) { return false; }
    if (u32(y) < p.ys || u32(y) >= p.ye) { return false; }
    return cell[u32(y) * p.w + u32(x)].z > 0.5;
}

fn rho_of(i: u32) -> f32 {
    var s = 0.0;
    for (var k = 0u; k < NS; k++) { s += gtmp[k * nc() + i]; }
    return s / max(cell[i].y, PHI_MIN);
}

fn diff_of(i: u32) -> f32 {
    return min(MOLECULAR_DIFFUSIVITY + aux[i].y / TURBULENT_SCHMIDT, p.d_max);
}

// Strumień gatunku k przez ściankę a→b (dodatni a→b).
fn dflux(a: u32, b: u32, k: u32) -> f32 {
    let ra = rho_of(a);
    let rb = rho_of(b);
    if (ra <= 0.0 || rb <= 0.0) { return 0.0; }
    let d = 0.5 * (diff_of(a) + diff_of(b)) * min(cell[a].y, cell[b].y);
    let rho_f = 0.5 * (ra + rb);
    return -rho_f * d * (gtmp[k * nc() + b] / rb - gtmp[k * nc() + a] / ra) / p.dx;
}

@compute @workgroup_size(256)
fn diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= nc()) { return; }
    let x = i32(i % p.w);
    let y = i32(i / p.w);
    if (!open_rows(x, y)) { return; }
    let w = p.w;
    let l = open_rows(x - 1, y);
    let r = open_rows(x + 1, y);
    let u = open_rows(x, y - 1);
    let d = open_rows(x, y + 1);
    for (var k = 0u; k < NS; k++) {
        var net = 0.0;
        if (l) { net += dflux(i - 1u, i, k); }
        if (r) { net -= dflux(i, i + 1u, k); }
        if (u) { net += dflux(i - w, i, k); }
        if (d) { net -= dflux(i, i + w, k); }
        outb[i * NO + k] = max(gtmp[k * nc() + i] + p.dt * net / p.dx, 0.0);
    }
}


// ── Wpisanie różnic z CPU ──────────────────────────────────────────────
@compute @workgroup_size(256)
fn scatter_gas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.n_dgas) { return; }
    let base = k * (NQ + 1u);
    let i = bitcast<u32>(dgas[base]);
    for (var j = 0u; j < NQ; j++) { gres[i * NQ + j] = dgas[base + 1u + j]; }
}

@compute @workgroup_size(256)
fn scatter_cell(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.n_dcell) { return; }
    let base = k * 5u;
    let i = bitcast<u32>(dcell[base]);
    cell[i] = vec4<f32>(dcell[base + 1u], dcell[base + 2u], dcell[base + 3u], dcell[base + 4u]);
}

// Wynik kroku zostaje na karcie jako stan wejściowy następnego (komórki
// otwarte w wierszach — te same, które CPU zapisuje u siebie).
@compute @workgroup_size(256)
fn store_back(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= nc()) { return; }
    let x = i32(i % p.w);
    let y = i32(i / p.w);
    if (!open_rows(x, y)) { return; }
    for (var k = 0u; k < NQ; k++) { gres[i * NQ + k] = outb[i * NO + k]; }
}
