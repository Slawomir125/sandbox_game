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
    vy0: u32,      // etap prędkości: wiersze aktywne [vy0, vy1)
    vy1: u32,
    g: f32,        // grawitacja [m/s²] (dodatnia w dół)
    n_dtemp: u32,  // komórki ze zmienioną tylko temperaturą (za pełnymi)
    n_dheat: u32,  // zmienione rekordy przewodzenia ciepła
    t_amb: f32,    // temperatura otoczenia poza światem [K]
    sealed: u32,   // 1 — brzeg świata jest ścianą (bez atmosfery)
};
// Układ na GPU: składowa-główny (SoA) — src/dst/lim[k·NC + i],
// flux[k·NF + f] — sąsiednie wątki czytają sąsiednie adresy.

// Na komórkę: (φ_stare, φ, otwarta 0/1, przetwarzana 0/1).
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> cell: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fu: array<f32>;
@group(0) @binding(3) var<storage, read_write> fv: array<f32>;
@group(0) @binding(4) var<storage, read> amb: array<f32>;
@group(0) @binding(5) var<storage, read> src: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<f32>;
@group(0) @binding(7) var<storage, read_write> flux: array<f32>;
@group(0) @binding(8) var<storage, read_write> lim: array<f32>;
// Gatunki: (a = cp_a − R/M lub cp_a dla cząstek, b = cp_b/2, R/M lub 0, 0).
@group(0) @binding(9) var<storage, read> spec: array<vec4<f32>, 12>;
// Na komórkę: (p po rozwiązaniu, lepkość turbulentna ν_t, czynnik gęstości
// i energii gazu rozprężonego do p — `isentropic::Expansion`).
@group(0) @binding(10) var<storage, read> aux: array<vec4<f32>>;
// Wynik AoS [i·15 + k]: 12 gatunków, T, p z EOS, p po rozwiązaniu.
@group(0) @binding(11) var<storage, read_write> outb: array<f32>;
// Gatunki po pracy ciśnienia (SoA), wejście dyfuzji.
@group(0) @binding(12) var<storage, read_write> gtmp: array<f32>;
// Stan gazu mieszkający na karcie, AoS [i·13 + k]: 12 gatunków, T.
@group(0) @binding(13) var<storage, read_write> gres: array<f32>;
// Różnice z CPU: gaz [indeks, 13 wartości], geometria [indeks, 4 wartości].
@group(0) @binding(14) var<storage, read> dgas: array<f32>;
@group(0) @binding(15) var<storage, read> dcell: array<f32>;
// Etap prędkości: pola po adwekcji i lepkość turbulentna na komórkę.
@group(0) @binding(16) var<storage, read_write> fu2: array<f32>;
@group(0) @binding(17) var<storage, read_write> fv2: array<f32>;
@group(0) @binding(18) var<storage, read_write> nut: array<f32>;
// Przewodzenie ciepła: T komórek zamkniętych dla gazu (otwarte — w gres),
// właściwości (pojemność [J/K], przewodność [W/(m·K)], T wrzenia lub −1,
// współczynnik wrzenia [W/(m²·K)]); pojemność < 0 — gaz liczony tu.
@group(0) @binding(19) var<storage, read_write> tall: array<f32>;
@group(0) @binding(20) var<storage, read_write> hprop: array<vec4<f32>>;
// Różnice z CPU: [indeks, T, c, k, wrzenie, htc].
@group(0) @binding(21) var<storage, read> dheat: array<f32>;
// T po przewodzeniu (wszystkie komórki wierszy; też odczyt CPU).
@group(0) @binding(22) var<storage, read_write> tnew: array<f32>;

const NS: u32 = 12u;
const NO: u32 = 15u;
const MOLECULAR_DIFFUSIVITY: f32 = 2.0e-5;
const TURBULENT_SCHMIDT: f32 = 0.7;

const CLOSED: i32 = -1000000;

// Brzeg świata przepuszcza gaz (otwarta atmosfera, nie `WorldBoundary::Sealed`).
fn edge_open() -> bool { return p.sealed == 0u; }

// Kod strony: ≥ 0 komórka; CLOSED; inaczej −(wiersz+2) = atmosfera wiersza.
fn side(x: i32, y: i32) -> i32 {
    let w = i32(p.w);
    let h = i32(p.h);
    if (!edge_open() && (x < 0 || x >= w || y < 0 || y >= h)) { return CLOSED; }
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
        // Stan rozprężony do ciśnienia z rozwiązania (w nim gaz wypływa).
        let c = u32(code);
        let e = select(aux[c].z, aux[c].w, k == NS);
        return src[k * nc() + c] * e / max(cell[c].x, PHI_MIN);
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
        if (x == 0) { open = edge_open() && open_at(0, y); } else if (x == w) { open = edge_open() && open_at(w - 1, y); } else { open = open_at(x - 1, y) && open_at(x, y); }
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
    if (y == 0) { open = edge_open() && open_at(x, 0); } else if (y == h) { open = edge_open() && open_at(x, h - 1); } else { open = open_at(x, y - 1) && open_at(x, y); }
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
    outb[i * NO + NS + 2u] = aux[i].x;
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
    let rho_f = min(ra, rb); // dodatniość bez obcinania (jak na CPU)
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
    if (k < p.n_dgas) {
        let base = k * (NQ + 1u);
        let i = bitcast<u32>(dgas[base]);
        for (var j = 0u; j < NQ; j++) { gres[i * NQ + j] = dgas[base + 1u + j]; }
        return;
    }
    // Rekordy (indeks, T) za pełnymi.
    let t = k - p.n_dgas;
    if (t >= p.n_dtemp) { return; }
    let base = p.n_dgas * (NQ + 1u) + 2u * t;
    let i = bitcast<u32>(dgas[base]);
    gres[i * NQ + NQ - 1u] = dgas[base + 1u];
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


// ── Etap prędkości: adwekcja ścianek, lepkość + grawitacja, ścianki ────────
// 1:1 z `advect_face_velocities`, `apply_gravity_and_viscosity` i
// `enforce_wall_faces` (CPU).
const SMAGORINSKY_CS: f32 = 0.17;
const AIR_KINEMATIC_VISCOSITY: f32 = 1.5e-5;

fn ok_cell(x: i32, y: i32) -> bool { return cell[u32(y) * p.w + u32(x)].z > 0.5; }

fn u_open(x: i32, y: i32) -> bool {
    let w = i32(p.w);
    if (x == 0) { return edge_open() && ok_cell(0, y); }
    if (x == w) { return edge_open() && ok_cell(w - 1, y); }
    return ok_cell(x - 1, y) && ok_cell(x, y);
}

fn v_open(x: i32, y: i32) -> bool {
    let h = i32(p.h);
    if (y == 0) { return edge_open() && ok_cell(x, 0); }
    if (y == h) { return edge_open() && ok_cell(x, h - 1); }
    return ok_cell(x, y - 1) && ok_cell(x, y);
}

fn u_act(x: i32, y: i32) -> bool { return (x > 0 && pm_at(x - 1, y)) || (x < i32(p.w) && pm_at(x, y)); }
fn v_act(x: i32, y: i32) -> bool { return (y > 0 && pm_at(x, y - 1)) || (y < i32(p.h) && pm_at(x, y)); }

fn bilerp(a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32) -> f32 {
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

fn sample_u(px: f32, py: f32) -> f32 {
    let w = p.w;
    let h = p.h;
    let gx = clamp(px + 0.5, 0.0, f32(w));
    let gy = clamp(py, 0.0, f32(h - 1u));
    let x0 = min(u32(floor(gx)), w - 1u);
    let y0 = min(u32(floor(gy)), h - 1u);
    let x1 = min(x0 + 1u, w);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = gx - f32(x0);
    let ty = gy - f32(y0);
    return bilerp(fu[y0 * (w + 1u) + x0], fu[y0 * (w + 1u) + x1], fu[y1 * (w + 1u) + x0], fu[y1 * (w + 1u) + x1], tx, ty);
}

fn sample_v(px: f32, py: f32) -> f32 {
    let w = p.w;
    let h = p.h;
    let gx = clamp(px, 0.0, f32(w - 1u));
    let gy = clamp(py + 0.5, 0.0, f32(h));
    let x0 = min(u32(floor(gx)), w - 1u);
    let y0 = min(u32(floor(gy)), h - 1u);
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h);
    let tx = gx - f32(x0);
    let ty = gy - f32(y0);
    return bilerp(fv[y0 * w + x0], fv[y0 * w + x1], fv[y1 * w + x0], fv[y1 * w + x1], tx, ty);
}

// Ślad wstecz RK2 (punkt środkowy) dla każdej ścianki; fu/fv → fu2/fv2.
@compute @workgroup_size(256)
fn advect_faces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let k = p.dt / p.dx;
    if (idx < p.nu) {
        let x = i32(idx % (p.w + 1u));
        let y = i32(idx / (p.w + 1u));
        let cur = fu[idx];
        if (u32(y) < p.vy0 || u32(y) >= p.vy1 || !u_act(x, y) || !u_open(x, y)) { fu2[idx] = cur; return; }
        let px = f32(x) - 0.5;
        let py = f32(y);
        let vel_v = sample_v(px, py);
        let mx = px - 0.5 * k * cur;
        let my = py - 0.5 * k * vel_v;
        let um = sample_u(mx, my);
        let vm = sample_v(mx, my);
        fu2[idx] = sample_u(px - k * um, py - k * vm);
        return;
    }
    let j = idx - p.nu;
    if (j >= p.nv) { return; }
    let x = i32(j % p.w);
    let y = i32(j / p.w);
    let cur = fv[j];
    if (u32(y) < p.vy0 || u32(y) > min(p.vy1, p.h) || !v_act(x, y) || !v_open(x, y)) { fv2[j] = cur; return; }
    let px = f32(x);
    let py = f32(y) - 0.5;
    let vel_u = sample_u(px, py);
    let mx = px - 0.5 * k * vel_u;
    let my = py - 0.5 * k * cur;
    let um = sample_u(mx, my);
    let vm = sample_v(mx, my);
    fv2[j] = sample_v(px - k * um, py - k * vm);
}

fn cu2(x: u32, y: u32) -> f32 { return 0.5 * (fu2[y * (p.w + 1u) + x] + fu2[y * (p.w + 1u) + x + 1u]); }
fn cv2(x: u32, y: u32) -> f32 { return 0.5 * (fv2[y * p.w + x] + fv2[(y + 1u) * p.w + x]); }

// Lepkość turbulentna Smagorinsky'ego (z pól po adwekcji), wiersze
// [vy0−1, vy1+1).
@compute @workgroup_size(256)
fn nu_smag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= nc()) { return; }
    let w = p.w;
    let h = p.h;
    let x = i % w;
    let y = i / w;
    let ys = select(0u, p.vy0 - 1u, p.vy0 > 0u);
    let ye = min(p.vy1 + 1u, h);
    if (y < ys || y >= ye) { return; }
    if (cell[i].z < 0.5 || cell[i].w < 0.5) { nut[i] = 0.0; return; }
    let dx = p.dx;
    let dudx = (fu2[y * (w + 1u) + x + 1u] - fu2[y * (w + 1u) + x]) / dx;
    let dvdy = (fv2[(y + 1u) * w + x] - fv2[y * w + x]) / dx;
    let xl = select(0u, x - 1u, x > 0u);
    let xr = min(x + 1u, w - 1u);
    let yu = select(0u, y - 1u, y > 0u);
    let yd = min(y + 1u, h - 1u);
    let dudy = (cu2(x, yd) - cu2(x, yu)) / (dx * f32(max(yd - yu, 1u)));
    let dvdx = (cv2(xr, y) - cv2(xl, y)) / (dx * f32(max(xr - xl, 1u)));
    let s2 = 2.0 * (dudx * dudx + dvdy * dvdy) + (dudy + dvdx) * (dudy + dvdx);
    let l = SMAGORINSKY_CS * dx;
    nut[i] = l * l * sqrt(s2);
}

// Lepkość (+ grawitacja dla v) z fu2/fv2 do fu/fv; zamknięte aktywne
// ścianki = 0 (enforce_wall_faces).
@compute @workgroup_size(256)
fn visc_walls(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let w = i32(p.w);
    let h = i32(p.h);
    if (idx < p.nu) {
        let x = i32(idx % (p.w + 1u));
        let y = i32(idx / (p.w + 1u));
        let cur = fu2[idx];
        if (u32(y) < p.vy0 || u32(y) >= p.vy1 || !u_act(x, y)) { fu[idx] = cur; return; }
        if (!u_open(x, y)) { fu[idx] = 0.0; return; }
        var nl = 0.0;
        var nr = 0.0;
        if (x > 0) { nl = nut[u32(y * w + x - 1)]; }
        if (x < w) { nr = nut[u32(y * w + x)]; }
        let nuf = min(AIR_KINEMATIC_VISCOSITY + 0.5 * (nl + nr), p.d_max);
        var left = cur;
        var right = cur;
        if (x > 0) { left = fu2[idx - 1u]; }
        if (x < w) { right = fu2[idx + 1u]; }
        var up = cur;
        if (y > 0) { up = select(0.0, fu2[idx - (p.w + 1u)], u_open(x, y - 1)); }
        var down = cur;
        if (y + 1 < h) { down = select(0.0, fu2[idx + (p.w + 1u)], u_open(x, y + 1)); }
        fu[idx] = cur + p.dt * nuf * (left + right + up + down - 4.0 * cur) / (p.dx * p.dx);
        return;
    }
    let j = idx - p.nu;
    if (j >= p.nv) { return; }
    let x = i32(j % p.w);
    let y = i32(j / p.w);
    let cur = fv2[j];
    if (u32(y) < p.vy0 || u32(y) > min(p.vy1, p.h) || !v_act(x, y)) { fv[j] = cur; return; }
    if (!v_open(x, y)) { fv[j] = 0.0; return; }
    var nu_ = 0.0;
    var nd = 0.0;
    if (y > 0) { nu_ = nut[u32((y - 1) * w + x)]; }
    if (y < h) { nd = nut[u32(y * w + x)]; }
    let nuf = min(AIR_KINEMATIC_VISCOSITY + 0.5 * (nu_ + nd), p.d_max);
    var up = cur;
    var down = cur;
    if (y > 0) { up = fv2[j - p.w]; }
    if (y < h) { down = fv2[j + p.w]; }
    var left = cur;
    if (x > 0) { left = select(0.0, fv2[j - 1u], v_open(x - 1, y)); }
    var right = cur;
    if (x + 1 < w) { right = select(0.0, fv2[j + 1u], v_open(x + 1, y)); }
    fv[j] = cur + p.dt * nuf * (left + right + up + down - 4.0 * cur) / (p.dx * p.dx) + p.g * p.dt;
}


// ── Przewodzenie ciepła (1:1 z `Grid::diffuse_temperature`) ───────────────
// Po transporcie: krok przewodzenia następnego podkroku na stanie z karty.
const TURBULENT_PRANDTL: f32 = 0.85;

@compute @workgroup_size(256)
fn scatter_heat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.n_dheat) { return; }
    let base = k * 6u;
    let i = bitcast<u32>(dheat[base]);
    tall[i] = dheat[base + 1u];
    hprop[i] = vec4<f32>(dheat[base + 2u], dheat[base + 3u], dheat[base + 4u], dheat[base + 5u]);
}

fn air_conductivity(t: f32) -> f32 {
    return 0.0257 * pow(max(t, 50.0) / 293.15, 0.8);
}

// T wejściowe: komórka otwarta z rekordem T < 0 — ze stanu gazu po
// transporcie; reszta (zamknięte, otwarte z T bryły) — z rekordu.
fn heat_t(i: u32) -> f32 {
    if (cell[i].z > 0.5 && tall[i] < 0.0) { return gres[i * NQ + NS]; }
    return tall[i];
}

// (pojemność, przewodność, T wrzenia lub −1, htc) komórki.
fn heat_props(i: u32) -> vec4<f32> {
    let hp = hprop[i];
    if (hp.x >= 0.0) { return hp; }
    // Gaz: c_v·V, przewodność molekularna + turbulentna (c_p·ν_t/Pr_t).
    let t = gres[i * NQ + NS];
    var a = 0.0;
    var b = 0.0;
    var n = 0.0;
    for (var k = 0u; k < NS; k++) {
        let r = gres[i * NQ + k];
        a += r * spec[k].x;
        b += r * spec[k].y;
        n += r * spec[k].z;
    }
    let cv = a + 2.0 * b * t;
    let cp = cv + n;
    var nu_t = 0.0;
    if (cell[i].w > 0.5) { nu_t = nut[i]; }
    let v = p.dx * p.dx * p.dx;
    return vec4<f32>(max(cv * v, 1e-6), air_conductivity(t) + cp * nu_t / TURBULENT_PRANDTL, -1.0, 0.0);
}

fn harmonic(k1: f32, k2: f32) -> f32 {
    if (k1 + k2 <= 1.1920929e-7) { return 0.0; }
    return 2.0 * k1 * k2 / (k1 + k2);
}

@compute @workgroup_size(256)
fn heat_diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= nc()) { return; }
    let x = i32(i % p.w);
    let y = i32(i / p.w);
    let ts = heat_t(i);
    tnew[i] = ts;
    if (u32(y) < p.ys || u32(y) >= p.ye || cell[i].w < 0.5) { return; }
    let pi = heat_props(i);
    let dtd = p.dt;
    var flux = 0.0;
    for (var d = 0; d < 4; d++) {
        var nx = x;
        var ny = y;
        if (d == 0) { nx = x - 1; }
        if (d == 1) { nx = x + 1; }
        if (d == 2) { ny = y - 1; }
        if (d == 3) { ny = y + 1; }
        let inside = nx >= 0 && ny >= 0 && nx < i32(p.w) && ny < i32(p.h);
        if (!inside && p.sealed != 0u) { continue; } // szczelny brzeg świata
        var tn = p.t_amb;
        var kn = air_conductivity(p.t_amb);
        var cn = 3.0e38;
        var bn = -1.0;
        var hn = 0.0;
        if (inside) {
            let j = u32(ny) * p.w + u32(nx);
            let pj = heat_props(j);
            tn = heat_t(j);
            cn = pj.x;
            kn = pj.y;
            bn = pj.z;
            hn = pj.w;
        }
        var g = harmonic(pi.y, kn) * p.dx;
        // Wrzenie: ciecz na punkcie wrzenia, sąsiad cieplejszy.
        if (pi.z >= 0.0 && ts >= pi.z - 0.5 && tn > ts) { g = max(g, pi.w * p.dx * p.dx); }
        if (bn >= 0.0 && tn >= bn - 0.5 && ts > tn) { g = max(g, hn * p.dx * p.dx); }
        g = min(g, 0.2 * min(pi.x, cn) / dtd);
        flux += g * (tn - ts);
    }
    tnew[i] = ts + dtd * flux / pi.x;
}

// Zapis T po przewodzeniu: stan na karcie (gres / tall) i wynik dla CPU.
@compute @workgroup_size(256)
fn heat_store(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= nc()) { return; }
    let y = i / p.w;
    if (y < p.ys || y >= p.ye || cell[i].w < 0.5) { return; }
    if (cell[i].z > 0.5) {
        gres[i * NQ + NS] = tnew[i];
        outb[i * NO + NS] = tnew[i];
    } else {
        tall[i] = tnew[i];
    }
}
