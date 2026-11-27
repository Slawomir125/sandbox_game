// MG-PCG dla równania ciśnienia gazu na GPU (f32). Operator na siatce:
// (A x)_i = diag_i x_i − Σ_f k_f x_j, k ≥ 0 (patrz simulation::multigrid).
// Poziomy hierarchii leżą w jednym buforze, każdy pod swoim przesunięciem.
// Wektory PCG (q, r, s, z, a) tylko na poziomie 0 (przesunięcie 0).

struct P {
    off: u32,     // przesunięcie poziomu
    w: u32,
    h: u32,
    coff: u32,    // poziom grubszy (restrykcja/przedłużenie)
    cw: u32,
    ch: u32,
    color: u32,
    n: u32,       // liczba komórek poziomu 0 (kernele PCG)
    scale: f32,
    slot: u32,
    sweeps: u32,
    fscale: f32,  // skala grubych ścianek przy budowie hierarchii
};

struct Coef {
    kx: f32,    // ścianka do (x+1, y)
    ky: f32,    // ścianka do (x, y+1)
    diag: f32,
    unk: f32,   // 1 = niewiadoma
};

struct V {
    q: f32,
    r: f32,
    s: f32,
    z: f32,
    a: f32,
};

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> coef: array<Coef>;
@group(0) @binding(2) var<storage, read_write> xs: array<f32>;
@group(0) @binding(3) var<storage, read_write> bs: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>; // SoA: [q | r | s | z | a] po n
@group(0) @binding(5) var<storage, read_write> partials: array<f32>;
@group(0) @binding(6) var<storage, read_write> sc: array<f32>;

const SIGMA: u32 = 0u;
const DENOM: u32 = 1u;
const SNEW: u32 = 2u;
const WG: u32 = 256u;

var<workgroup> red: array<f32, 256>;

// Σ k·x sąsiadów komórki (x, y) poziomu (off, w, h).
fn nb_sum(off: u32, w: u32, h: u32, x: u32, y: u32) -> f32 {
    let i = off + y * w + x;
    var s = 0.0;
    if (x + 1u < w) { s += coef[i].kx * xs[i + 1u]; }
    if (x > 0u) { s += coef[i - 1u].kx * xs[i - 1u]; }
    if (y + 1u < h) { s += coef[i].ky * xs[i + w]; }
    if (y > 0u) { s += coef[i - w].ky * xs[i - w]; }
    return s;
}

@compute @workgroup_size(256)
fn mg_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.w * p.h) { return; }
    let x = k % p.w;
    let y = k / p.w;
    if (((x + y) & 1u) != p.color) { return; }
    let i = p.off + k;
    let c = coef[i];
    if (c.unk == 0.0) { return; }
    xs[i] = (bs[i] + nb_sum(p.off, p.w, p.h, x, y)) / c.diag;
}


// ── Przedłużenie dwuliniowe (świadome ścian) i restrykcja R = Pᵀ ─────────
// Komórka drobna (fx, fy) bierze 9/16 z rodzica, 3/16 z sąsiada rodzica po
// swojej stronie w x i w y, 1/16 z przekątnego — tylko z grubych komórek
// połączonych z rodzicem grubą ścianką (k > 0); wagi znormalizowane. Gruby
// operator: ścianki = fscale · suma drobnych (poziom niżej), co pasuje do
// dwuliniowego P lepiej niż pełna suma (agregacja przy stałym P).
struct PW {
    i: vec4<u32>,   // indeksy w poziomie grubym
    w: vec4<f32>,
};

fn link_x(coff: u32, cw: u32, ax: u32, ay: u32, bx: i32) -> bool {
    if (bx < 0 || u32(bx) >= cw) { return false; }
    let b = coff + ay * cw + u32(bx);
    if (coef[b].unk == 0.0) { return false; }
    return coef[coff + ay * cw + min(ax, u32(bx))].kx > 0.0;
}

fn link_y(coff: u32, cw: u32, ch: u32, ax: u32, ay: u32, by: i32) -> bool {
    if (by < 0 || u32(by) >= ch) { return false; }
    let b = coff + u32(by) * cw + ax;
    if (coef[b].unk == 0.0) { return false; }
    return coef[coff + min(ay, u32(by)) * cw + ax].ky > 0.0;
}

// Bity połączeń komórki drobnej z grubymi sąsiadami rodzica (1 — w x,
// 2 — w y, 4 — po przekątnej), zapisane przez `mg_links` w coef.unk = 1 + bity.
fn link_bits(coff: u32, cw: u32, ch: u32, fx: u32, fy: u32) -> u32 {
    let cx = fx / 2u;
    let cy = fy / 2u;
    let nx = i32(cx) + select(-1, 1, (fx & 1u) == 1u);
    let ny = i32(cy) + select(-1, 1, (fy & 1u) == 1u);
    let hx = link_x(coff, cw, cx, cy, nx);
    let hy = link_y(coff, cw, ch, cx, cy, ny);
    var hd = false;
    if (hx) { hd = link_y(coff, cw, ch, u32(nx), cy, ny); }
    if (!hd && hy) { hd = link_x(coff, cw, cx, u32(ny), nx); }
    return select(0u, 1u, hx) | select(0u, 2u, hy) | select(0u, 4u, hd);
}

// Bity połączeń dla poziomu (p.off, p.w, p.h) względem grubszego (p.coff…).
@compute @workgroup_size(256)
fn mg_links(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.w * p.h) { return; }
    let i = p.off + k;
    if (coef[i].unk == 0.0) { return; }
    coef[i].unk = 1.0 + f32(link_bits(p.coff, p.cw, p.ch, k % p.w, k / p.w));
}

// Wagi przedłużenia komórki drobnej `fi` (globalny indeks) z bitów połączeń.
fn pweights(coff: u32, cw: u32, ch: u32, fx: u32, fy: u32, fi: u32) -> PW {
    let bits = u32(coef[fi].unk) - 1u;
    let cx = fx / 2u;
    let cy = fy / 2u;
    let nx = select(cx - 1u, cx + 1u, (fx & 1u) == 1u);
    let ny = select(cy - 1u, cy + 1u, (fy & 1u) == 1u);
    var o: PW;
    o.i = vec4<u32>(cy * cw + cx, cy * cw + nx, ny * cw + cx, ny * cw + nx);
    o.w = vec4<f32>(9.0, select(0.0, 3.0, (bits & 1u) != 0u), select(0.0, 3.0, (bits & 2u) != 0u), select(0.0, 1.0, (bits & 4u) != 0u));
    o.w = o.w / (o.w.x + o.w.y + o.w.z + o.w.w);
    return o;
}

// Reszta komórki drobnej (0 poza niewiadomymi).
fn resid(off: u32, w: u32, h: u32, fx: u32, fy: u32) -> f32 {
    let i = off + fy * w + fx;
    let c = coef[i];
    if (c.unk == 0.0) { return 0.0; }
    return bs[i] - (c.diag * xs[i] - nb_sum(off, w, h, fx, fy));
}

// b grubej komórki k = Σ P[f][k]·r_f po drobnych komórkach, które mogą do
// niej sięgać (4×4 wokół bloku 2×2).
fn restrict_cell(off: u32, w: u32, h: u32, coff: u32, cw: u32, ch: u32, k: u32) -> f32 {
    let cx = k % cw;
    let cy = k / cw;
    var sum = 0.0;
    let fx0 = max(i32(2u * cx) - 1, 0);
    let fy0 = max(i32(2u * cy) - 1, 0);
    let fx1 = min(2u * cx + 3u, w);
    let fy1 = min(2u * cy + 3u, h);
    for (var fy = u32(fy0); fy < fy1; fy++) {
        for (var fx = u32(fx0); fx < fx1; fx++) {
            let fi = off + fy * w + fx;
            if (coef[fi].unk == 0.0) { continue; }
            let pw = pweights(coff, cw, ch, fx, fy, fi);
            var wk = 0.0;
            if (pw.i.x == k) { wk += pw.w.x; }
            if (pw.w.y > 0.0 && pw.i.y == k) { wk += pw.w.y; }
            if (pw.w.z > 0.0 && pw.i.z == k) { wk += pw.w.z; }
            if (pw.w.w > 0.0 && pw.i.w == k) { wk += pw.w.w; }
            if (wk > 0.0) { sum += wk * resid(off, w, h, fx, fy); }
        }
    }
    return sum;
}

// Korekta komórki drobnej (fx, fy) z poziomu grubego.
fn prolong_val(coff: u32, cw: u32, ch: u32, fx: u32, fy: u32, fi: u32) -> f32 {
    let pw = pweights(coff, cw, ch, fx, fy, fi);
    var v = pw.w.x * xs[coff + pw.i.x];
    if (pw.w.y > 0.0) { v += pw.w.y * xs[coff + pw.i.y]; }
    if (pw.w.z > 0.0) { v += pw.w.z * xs[coff + pw.i.z]; }
    if (pw.w.w > 0.0) { v += pw.w.w * xs[coff + pw.i.w]; }
    return v;
}

@compute @workgroup_size(256)
fn mg_restrict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.cw * p.ch) { return; }
    bs[p.coff + k] = restrict_cell(p.off, p.w, p.h, p.coff, p.cw, p.ch, k);
    xs[p.coff + k] = 0.0;
}

@compute @workgroup_size(256)
fn mg_prolong(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.w * p.h) { return; }
    let i = p.off + k;
    if (coef[i].unk == 0.0) { return; }
    xs[i] += p.scale * prolong_val(p.coff, p.cw, p.ch, k % p.w, k / p.w, i);
}

// Najgrubszy poziom: jedna grupa robocza, wiele przebiegów red-black od x = 0.
@compute @workgroup_size(256)
fn mg_coarse(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = p.w * p.h;
    for (var k = lid.x; k < n; k += WG) { xs[p.off + k] = 0.0; }
    storageBarrier();
    workgroupBarrier();
    for (var it = 0u; it < p.sweeps; it++) {
        for (var col = 0u; col < 2u; col++) {
            let color = select(col, 1u - col, (it & 1u) == 1u);
            for (var k = lid.x; k < n; k += WG) {
                let x = k % p.w;
                let y = k / p.w;
                if (((x + y) & 1u) == color) {
                    let i = p.off + k;
                    let c = coef[i];
                    if (c.unk != 0.0) {
                        xs[i] = (bs[i] + nb_sum(p.off, p.w, p.h, x, y)) / c.diag;
                    }
                }
            }
            storageBarrier();
            workgroupBarrier();
        }
    }
}

// Ogon V-cyklu w jednej grupie roboczej: poziomy od (p.off, p.w, p.h)
// w dół (p.n poziomów, każdy grubszy ma wymiary ⌈w/2⌉×⌈h/2⌉ i leży zaraz za
// poprzednim). Grube poziomy prawie nie zajmują karty — liczone osobnymi
// dyspozycjami kosztowały głównie opóźnienie wywołań. p.sweeps — przebiegi
// red-black przed i po korekcie (symetrycznie), p.coff — przebiegi na
// najgrubszym poziomie, p.scale — skala korekty grubej.
fn tail_sweep(off: u32, w: u32, h: u32, color: u32, lid: u32) {
    let n = w * h;
    for (var k = lid; k < n; k += WG) {
        let x = k % w;
        let y = k / w;
        if (((x + y) & 1u) == color) {
            let i = off + k;
            let c = coef[i];
            if (c.unk != 0.0) {
                xs[i] = (bs[i] + nb_sum(off, w, h, x, y)) / c.diag;
            }
        }
    }
    storageBarrier();
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn mg_tail(@builtin(local_invocation_id) lid3: vec3<u32>) {
    let lid = lid3.x;
    var offs: array<u32, 16>;
    var ws: array<u32, 16>;
    var hs: array<u32, 16>;
    let nl = clamp(p.n, 1u, 16u);
    offs[0] = p.off;
    ws[0] = p.w;
    hs[0] = p.h;
    for (var l = 1u; l < nl; l++) {
        offs[l] = offs[l - 1u] + ws[l - 1u] * hs[l - 1u];
        ws[l] = (ws[l - 1u] + 1u) / 2u;
        hs[l] = (hs[l - 1u] + 1u) / 2u;
    }
    // W dół: wygładzanie, reszta → b grubszego, x grubszego = 0.
    for (var l = 0u; l + 1u < nl; l++) {
        let off = offs[l];
        let w = ws[l];
        let h = hs[l];
        for (var it = 0u; it < p.sweeps; it++) {
            tail_sweep(off, w, h, 0u, lid);
            tail_sweep(off, w, h, 1u, lid);
        }
        let coff = offs[l + 1u];
        let cw = ws[l + 1u];
        let ch = hs[l + 1u];
        let cn = cw * ch;
        for (var k = lid; k < cn; k += WG) {
            bs[coff + k] = restrict_cell(off, w, h, coff, cw, ch, k);
            xs[coff + k] = 0.0;
        }
        storageBarrier();
        workgroupBarrier();
    }
    // Najgrubszy: przebiegi red-black z naprzemienną kolejnością kolorów.
    {
        let l = nl - 1u;
        let off = offs[l];
        let w = ws[l];
        let h = hs[l];
        for (var k = lid; k < w * h; k += WG) { xs[off + k] = 0.0; }
        storageBarrier();
        workgroupBarrier();
        for (var it = 0u; it < p.coff; it++) {
            let first = it & 1u;
            tail_sweep(off, w, h, first, lid);
            tail_sweep(off, w, h, 1u - first, lid);
        }
    }
    // W górę: korekta z grubszego, wygładzanie w odwrotnej kolejności.
    for (var l = nl - 1u; l > 0u; l--) {
        let f = l - 1u;
        let off = offs[f];
        let w = ws[f];
        let h = hs[f];
        let coff = offs[l];
        let cw = ws[l];
        let ch = hs[l];
        for (var k = lid; k < w * h; k += WG) {
            let i = off + k;
            if (coef[i].unk != 0.0) {
                xs[i] += p.scale * prolong_val(coff, cw, ch, k % w, k / w, i);
            }
        }
        storageBarrier();
        workgroupBarrier();
        for (var it = 0u; it < p.sweeps; it++) {
            tail_sweep(off, w, h, 1u, lid);
            tail_sweep(off, w, h, 0u, lid);
        }
    }
}

// ── Budowa hierarchii na GPU (agregacja Galerkina 2×2) ────────────────
// Człon własny poziomów w buforze b (tylko na czas budowy). Kolejność
// sumowania jak w `Multigrid::build` (wynik identyczny z CPU).
@compute @workgroup_size(256)
fn mg_coarsen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.cw * p.ch) { return; }
    let cx = k % p.cw;
    let cy = k / p.cw;
    var u = false;
    var e = 0.0;
    var kxs = 0.0;
    var kys = 0.0;
    for (var fy = 2u * cy; fy < min(2u * cy + 2u, p.h); fy++) {
        for (var fx = 2u * cx; fx < min(2u * cx + 2u, p.w); fx++) {
            let fi = p.off + fy * p.w + fx;
            let c = coef[fi];
            if (c.unk == 0.0) { continue; }
            u = true;
            e += bs[fi];
            if (fx + 1u < p.w && c.kx != 0.0 && (fx & 1u) == 1u) { kxs += c.kx; }
            if (fy + 1u < p.h && c.ky != 0.0 && (fy & 1u) == 1u) { kys += c.ky; }
        }
    }
    coef[p.coff + k] = Coef(p.fscale * kxs, p.fscale * kys, 0.0, select(0.0, 1.0, u));
    bs[p.coff + k] = e;
}

// Pełna przekątna: d + Σ k przyległych ścianek (niewiadome), 1 poza nimi.
@compute @workgroup_size(256)
fn mg_diag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= p.w * p.h) { return; }
    let i = p.off + k;
    let c = coef[i];
    if (c.unk == 0.0) {
        coef[i].diag = 1.0;
        return;
    }
    let x = k % p.w;
    let y = k / p.w;
    var d = bs[i] + c.kx + c.ky;
    if (x > 0u) { d += coef[i - 1u].kx; }
    if (y > 0u) { d += coef[i - p.w].ky; }
    coef[i].diag = max(d, 1e-30);
}

// b₀ = r, x₀ = 0 (wejście prekondycjonera).
@compute @workgroup_size(256)
fn pre_precond(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    bs[i] = v[1u * p.n + i];
    xs[i] = 0.0;
}

@compute @workgroup_size(256)
fn post_precond(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    v[3u * p.n + i] = select(0.0, xs[i], coef[i].unk != 0.0);
}

// Pierwsza iteracja: z = M r, s = z, q = 0.
@compute @workgroup_size(256)
fn post_precond_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let z = select(0.0, xs[i], coef[i].unk != 0.0);
    v[3u * p.n + i] = z;
    v[2u * p.n + i] = z;
    v[0u * p.n + i] = 0.0;
}

@compute @workgroup_size(256)
fn matvec(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let c = coef[i];
    if (c.unk == 0.0) { v[4u * p.n + i] = 0.0; return; }
    let x = i % p.w;
    let y = i / p.w;
    var s = 0.0;
    if (x + 1u < p.w) { s += c.kx * v[2u * p.n + i + 1u]; }
    if (x > 0u) { s += coef[i - 1u].kx * v[2u * p.n + i - 1u]; }
    if (y + 1u < p.h) { s += c.ky * v[2u * p.n + i + p.w]; }
    if (y > 0u) { s += coef[i - p.w].ky * v[2u * p.n + i - p.w]; }
    v[4u * p.n + i] = c.diag * v[2u * p.n + i] - s;
}

fn reduce_store(lid: u32, wid: u32, val: f32) {
    red[lid] = val;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid < st) { red[lid] += red[lid + st]; }
        workgroupBarrier();
    }
    if (lid == 0u) { partials[wid] = red[0]; }
}

@compute @workgroup_size(256)
fn dot_sa(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var val = 0.0;
    if (i < p.n) { val = v[2u * p.n + i] * v[4u * p.n + i]; }
    reduce_store(lid.x, wid.x, val);
}

@compute @workgroup_size(256)
fn dot_zr(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var val = 0.0;
    if (i < p.n) { val = v[3u * p.n + i] * v[1u * p.n + i]; }
    reduce_store(lid.x, wid.x, val);
}

// Suma sum częściowych → sc[slot] (stała kolejność — deterministycznie).
@compute @workgroup_size(256)
fn dot_final(@builtin(local_invocation_id) lid: vec3<u32>) {
    let groups = (p.n + WG - 1u) / WG;
    var acc = 0.0;
    for (var k = lid.x; k < groups; k += WG) { acc += partials[k]; }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid.x < st) { red[lid.x] += red[lid.x + st]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) { sc[p.slot] = red[0]; }
}

@compute @workgroup_size(256)
fn update_qr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let d = sc[DENOM];
    var alpha = 0.0;
    if (abs(d) > 1e-30) { alpha = sc[SIGMA] / d; }
    v[0u * p.n + i] += alpha * v[2u * p.n + i];
    v[1u * p.n + i] -= alpha * v[4u * p.n + i];
}

@compute @workgroup_size(256)
fn update_s(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let sg = sc[SIGMA];
    var beta = 0.0;
    if (abs(sg) > 1e-30) { beta = sc[SNEW] / sg; }
    v[2u * p.n + i] = v[3u * p.n + i] + beta * v[2u * p.n + i];
}

@compute @workgroup_size(1)
fn rotate_scalars() {
    sc[SIGMA] = sc[SNEW];
}

// Wejście: r przesłane do bs[0..n] (4 B/komórkę zamiast całego V).
@compute @workgroup_size(256)
fn load_r(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    v[1u * p.n + i] = bs[i];
    v[0u * p.n + i] = 0.0;
}

// Wyjście: q do bs[0..n] (odczyt 4 B/komórkę).
@compute @workgroup_size(256)
fn extract_q(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    bs[i] = v[0u * p.n + i];
}

// Wygładzanie blokowe: kafelek 16×16 w pamięci współdzielonej (z halo 1),
// `p.sweeps` przebiegów red-black wewnątrz kafelka przy stałym halo; jedna
// dyspozycja zamiast 2·sweeps. `p.color` = 0: kolejność R→B (przed
// korektą), 1: B→R (po korekcie) — złożenie zostaje symetryczne.
const T: u32 = 16u;
var<workgroup> tx: array<f32, 324>;   // 18×18
var<workgroup> tkx: array<f32, 324>;
var<workgroup> tky: array<f32, 324>;

@compute @workgroup_size(16, 16)
fn mg_smooth_block(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    // Kafelki w szachownicę (p.slot = kolor kafelków w tej dyspozycji):
    // kafelki jednego koloru nie dzielą krawędzi, więc halo czytane przez
    // kafelek nie jest w tej samej chwili pisane przez sąsiada. (Wariant z
    // dwiema kopiami x i wszystkimi kafelkami naraz — blokowy Jacobi —
    // potrzebował ~40% więcej iteracji PCG; wolniejszy w sumie.)
    if (((wid.x + wid.y) & 1u) != p.slot) { return; }
    let ox = i32(wid.x * T) - 1;
    let oy = i32(wid.y * T) - 1;
    let w = i32(p.w);
    let h = i32(p.h);
    let t = lid.y * T + lid.x;
    // Wczytanie 18×18 (x, kx, ky) — 324 wartości na 256 wątków.
    for (var k = t; k < 324u; k += 256u) {
        let lx = i32(k % 18u);
        let ly = i32(k / 18u);
        let gx = ox + lx;
        let gy = oy + ly;
        if (gx >= 0 && gy >= 0 && gx < w && gy < h) {
            let i = p.off + u32(gy) * p.w + u32(gx);
            let c = coef[i];
            var xv = xs[i];
            // Wygładzanie po korekcie z wbudowanym przedłużeniem (bez osobnej
            // dyspozycji): p.n = 1 — pierwszy kolor kafelków, korekta własnych
            // komórek i halo (halo jeszcze nie poprawione w pamięci); p.n = 2
            // — drugi kolor, tylko własne (halo poprawił już pierwszy).
            if (p.n != 0u && c.unk != 0.0) {
                let own = lx >= 1 && lx <= 16 && ly >= 1 && ly <= 16;
                if (own || p.n == 1u) {
                    xv += p.scale * prolong_val(p.coff, p.cw, p.ch, u32(gx), u32(gy), i);
                }
            }
            tx[k] = xv;
            tkx[k] = c.kx;
            tky[k] = c.ky;
        } else {
            tx[k] = 0.0;
            tkx[k] = 0.0;
            tky[k] = 0.0;
        }
    }
    workgroupBarrier();
    let gx = ox + 1 + i32(lid.x);
    let gy = oy + 1 + i32(lid.y);
    let inside = gx < w && gy < h;
    var bi = 0.0;
    var di = 1.0;
    var unk = false;
    if (inside) {
        let i = p.off + u32(gy) * p.w + u32(gx);
        let c = coef[i];
        bi = bs[i];
        di = c.diag;
        unk = c.unk != 0.0;
    }
    let s = (lid.y + 1u) * 18u + lid.x + 1u;
    let parity = u32(gx + gy) & 1u;
    for (var it = 0u; it < p.sweeps; it++) {
        for (var half = 0u; half < 2u; half++) {
            let color = half ^ p.color;
            if (unk && parity == color) {
                var sum = 0.0;
                if (gx + 1 < w) { sum += tkx[s] * tx[s + 1u]; }
                if (gx > 0) { sum += tkx[s - 1u] * tx[s - 1u]; }
                if (gy + 1 < h) { sum += tky[s] * tx[s + 18u]; }
                if (gy > 0) { sum += tky[s - 18u] * tx[s - 18u]; }
                tx[s] = (bi + sum) / di;
            }
            workgroupBarrier();
        }
    }
    if (inside && unk) {
        xs[p.off + u32(gy) * p.w + u32(gx)] = tx[s];
    }
}

// ── Kernele scalone (mniej dyspozycji na iterację) ────────────────────────
// Skalary: sigma w slocie p.coff, wynik iloczynu / sigma_new w p.slot
// (sloty 0 i 2 na zmianę między iteracjami — bez osobnego "rotate").

fn s_at(i: u32) -> f32 { return v[2u * p.n + i]; }

// a = A·s oraz suma częściowa s·a.
@compute @workgroup_size(256)
fn matvec_dot(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var val = 0.0;
    if (i < p.n) {
        let c = coef[i];
        var a = 0.0;
        if (c.unk != 0.0) {
            let x = i % p.w;
            let y = i / p.w;
            var s = 0.0;
            if (x + 1u < p.w) { s += c.kx * s_at(i + 1u); }
            if (x > 0u) { s += coef[i - 1u].kx * s_at(i - 1u); }
            if (y + 1u < p.h) { s += c.ky * s_at(i + p.w); }
            if (y > 0u) { s += coef[i - p.w].ky * s_at(i - p.w); }
            a = c.diag * s_at(i) - s;
        }
        v[4u * p.n + i] = a;
        val = s_at(i) * a;
    }
    reduce_store(lid.x, wid.x, val);
}

// q += α s, r −= α a, wejście prekondycjonera: b = r, x = 0.
@compute @workgroup_size(256)
fn update_qr_pre(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let d = sc[DENOM];
    var alpha = 0.0;
    if (abs(d) > 1e-30) { alpha = sc[p.coff] / d; }
    v[i] += alpha * v[2u * p.n + i];
    let r = v[1u * p.n + i] - alpha * v[4u * p.n + i];
    v[1u * p.n + i] = r;
    bs[i] = r;
    xs[i] = 0.0;
}

// z = M r (wynik V-cyklu) i suma częściowa z·r.
@compute @workgroup_size(256)
fn post_dot(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var val = 0.0;
    if (i < p.n) {
        let z = select(0.0, xs[i], coef[i].unk != 0.0);
        v[3u * p.n + i] = z;
        val = z * v[1u * p.n + i];
    }
    reduce_store(lid.x, wid.x, val);
}

// Pierwsza iteracja: z = M r, s = z, q = 0, suma częściowa z·r.
@compute @workgroup_size(256)
fn post_first_dot(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var val = 0.0;
    if (i < p.n) {
        let z = select(0.0, xs[i], coef[i].unk != 0.0);
        v[3u * p.n + i] = z;
        v[2u * p.n + i] = z;
        v[i] = 0.0;
        val = z * v[1u * p.n + i];
    }
    reduce_store(lid.x, wid.x, val);
}

// s = z + β s, β = sigma_new (p.slot) / sigma (p.coff).
@compute @workgroup_size(256)
fn update_s2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let sg = sc[p.coff];
    var beta = 0.0;
    if (abs(sg) > 1e-30) { beta = sc[p.slot] / sg; }
    v[2u * p.n + i] = v[3u * p.n + i] + beta * v[2u * p.n + i];
}

// Restrykcja kafelkami: grupa 16×16 grubych komórek liczy residua swojego
// obszaru drobnego (34×34, z marginesem 1) raz do pamięci współdzielonej
// (restrict_cell liczyło każde residuum ~4×). Kolejność sumowania jak w
// restrict_cell — wynik bit w bit.
var<workgroup> rres: array<f32, 1156>;
var<workgroup> rbits: array<u32, 1156>;   // bity połączeń + 1; 0 — nie niewiadoma

@compute @workgroup_size(16, 16)
fn mg_restrict_tile(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.y * 16u + lid.x;
    let fx0 = i32(wid.x * 32u) - 1;
    let fy0 = i32(wid.y * 32u) - 1;
    for (var k = t; k < 1156u; k += 256u) {
        let fx = fx0 + i32(k % 34u);
        let fy = fy0 + i32(k / 34u);
        var rv = 0.0;
        var bits = 0u;
        if (fx >= 0 && fy >= 0 && fx < i32(p.w) && fy < i32(p.h)) {
            let i = p.off + u32(fy) * p.w + u32(fx);
            let c = coef[i];
            if (c.unk != 0.0) {
                rv = bs[i] - (c.diag * xs[i] - nb_sum(p.off, p.w, p.h, u32(fx), u32(fy)));
                bits = u32(c.unk);
            }
        }
        rres[k] = rv;
        rbits[k] = bits;
    }
    workgroupBarrier();
    let cx = wid.x * 16u + lid.x;
    let cy = wid.y * 16u + lid.y;
    if (cx >= p.cw || cy >= p.ch) { return; }
    let kc = cy * p.cw + cx;
    var sum = 0.0;
    let fxa = max(i32(2u * cx) - 1, 0);
    let fya = max(i32(2u * cy) - 1, 0);
    let fxb = min(2u * cx + 3u, p.w);
    let fyb = min(2u * cy + 3u, p.h);
    for (var fy = u32(fya); fy < fyb; fy++) {
        for (var fx = u32(fxa); fx < fxb; fx++) {
            let sidx = u32(i32(fy) - fy0) * 34u + u32(i32(fx) - fx0);
            let b1 = rbits[sidx];
            if (b1 == 0u) { continue; }
            let bits = b1 - 1u;
            let pcx = fx / 2u;
            let pcy = fy / 2u;
            let nx = select(pcx - 1u, pcx + 1u, (fx & 1u) == 1u);
            let ny = select(pcy - 1u, pcy + 1u, (fy & 1u) == 1u);
            var wv = vec4<f32>(9.0, select(0.0, 3.0, (bits & 1u) != 0u), select(0.0, 3.0, (bits & 2u) != 0u), select(0.0, 1.0, (bits & 4u) != 0u));
            wv = wv / (wv.x + wv.y + wv.z + wv.w);
            var wk = 0.0;
            if (pcy * p.cw + pcx == kc) { wk += wv.x; }
            if (wv.y > 0.0 && pcy * p.cw + nx == kc) { wk += wv.y; }
            if (wv.z > 0.0 && ny * p.cw + pcx == kc) { wk += wv.z; }
            if (wv.w > 0.0 && ny * p.cw + nx == kc) { wk += wv.w; }
            if (wk > 0.0) { sum += wk * rres[sidx]; }
        }
    }
    bs[p.coff + kc] = sum;
    xs[p.coff + kc] = 0.0;
}
