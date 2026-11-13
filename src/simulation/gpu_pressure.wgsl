// Ciśnienie na GPU (f64): równanie stanu p*, ρ i składanie układu
// ciśnienia — 1:1 z `compute_open_and_thermo` i `assemble_cell` (CPU).

struct P {
    w: u32,
    h: u32,
    y0: u32,   // wiersze niewiadomych [y0, y1)
    y1: u32,
    ya: u32,   // wiersze z halo [ya, yb) (równanie stanu)
    yb: u32,
    dt: f32,
    dx: f32,
};

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> cell: array<vec4<f32>>;   // (φ_stare, φ, otwarta, przetwarzana)
@group(0) @binding(2) var<storage, read> fu: array<f32>;
@group(0) @binding(3) var<storage, read> fv: array<f32>;
@group(0) @binding(4) var<storage, read> gres: array<f32>;         // AoS [i·13+k]: 12 gatunków, T
// Gatunki po 4: (M [kg/mol], cp_a, cp_b, cząstka 0/1); [48] = R.
@group(0) @binding(5) var<storage, read> spec: array<f64>;
@group(0) @binding(6) var<storage, read> pamb: array<f64>;         // atmosfera wierszy −1..=h
@group(0) @binding(7) var<storage, read_write> pstar: array<f64>;
@group(0) @binding(8) var<storage, read_write> rho: array<f32>;
// Układ: [diag | ax | ay | b] po n komórek.
@group(0) @binding(9) var<storage, read_write> asm_: array<f64>;

const NQ: u32 = 13u;
const NS: u32 = 12u;
const PHI_MIN: f32 = 0.05;

fn n_cells() -> u32 { return p.w * p.h; }
fn is_open(x: i32, y: i32) -> bool { return cell[u32(y) * p.w + u32(x)].z > 0.5; }
fn unknown(x: i32, y: i32) -> bool {
    let i = u32(y) * p.w + u32(x);
    return cell[i].z > 0.5 && cell[i].w > 0.5 && u32(y) >= p.y0 && u32(y) < p.y1;
}
fn phi_at(x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(p.w) || y >= i32(p.h)) { return 1.0; }
    return cell[u32(y) * p.w + u32(x)].y;
}

// Liczba moli gazu (bez cząstek) na m³, jak species::molar_concentration.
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
    // γ mieszaniny (energy_coefficients, gamma).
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
    var diag = f64(phi) / (gamma * max(p_c, f64(1.0)) * dtd);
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
    // Ścianki: lewa, prawa, górna, dolna (kolejność jak na CPU).
    for (var dir = 0; dir < 4; dir++) {
        var nx = x;
        var ny = y;
        var ap = al;
        if (dir == 0) { nx = x - 1; ap = al; }
        if (dir == 1) { nx = x + 1; ap = ar; }
        if (dir == 2) { ny = y - 1; ap = au; }
        if (dir == 3) { ny = y + 1; ap = ad; }
        let outside = nx < 0 || nx >= w || ny < 0 || ny >= h;
        // Ścianka otwarta: obie strony gazem (brzeg świata — strona wewnętrzna).
        var face_open = false;
        if (outside) { face_open = true; } else { face_open = is_open(nx, ny); }
        // (komórka i jest niewiadomą ⇒ otwarta)
        if (!face_open) { continue; }
        var rf = 1.0;
        if (outside) { rf = rho[i]; } else { rf = face_rho2(true, i, true, u32(ny) * p.w + u32(nx)); }
        let k = f64(ap) * dtd / (f64(max(rf, 1e-6)) * dx * dx);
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
