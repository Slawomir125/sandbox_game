// Iterative refinement of the pressure solution in f64 on the GPU: residual r
// and correction q in f64; PCG (f32, separate module) solves A·e = r in buffer e.
// Operator as in `fluid.rs::matvec`: (A x)_i = a0_i x_i + ax_i x_{i+1}
// + ax_{i-1} x_{i-1} + ay_i x_{i+w} + ay_{i-w} x_{i-w} (unknowns only).

struct P {
    n: u32,
    w: u32,
    h: u32,
    groups: u32,
};

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f64>;      // [a0 | ax | ay]
@group(0) @binding(2) var<storage, read_write> r: array<f64>;
@group(0) @binding(3) var<storage, read_write> q: array<f64>;
@group(0) @binding(4) var<storage, read> wt: array<f64>;
@group(0) @binding(5) var<storage, read_write> e: array<f32>;
@group(0) @binding(6) var<storage, read_write> part: array<f32>;
@group(0) @binding(7) var<storage, read_write> res: array<f32>;
@group(0) @binding(8) var<storage, read> unk: array<u32>;

const WG: u32 = 256u;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn r_to_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    e[i] = f32(r[i]);
}

@compute @workgroup_size(256)
fn update_rq(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n || unk[i] == 0u) { return; }
    let x = i % p.w;
    let y = i / p.w;
    let n = p.n;
    let ei = f64(e[i]);
    q[i] = q[i] + ei;
    var v = a[i] * ei;
    if (x + 1u < p.w) { v = v + a[n + i] * f64(e[i + 1u]); }
    if (x > 0u) { v = v + a[n + i - 1u] * f64(e[i - 1u]); }
    if (y + 1u < p.h) { v = v + a[2u * n + i] * f64(e[i + p.w]); }
    if (y > 0u) { v = v + a[2u * n + i - p.w] * f64(e[i - p.w]); }
    r[i] = r[i] - v;
}

// Weighted max-norm of the residual: max |r_i|·wt_i (stopping criterion, in f32).
@compute @workgroup_size(256)
fn wmax_partial(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var m = 0.0;
    if (i < p.n) { m = f32(abs(r[i]) * wt[i]); }
    red[lid.x] = m;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid.x < st) { red[lid.x] = max(red[lid.x], red[lid.x + st]); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { part[wid.x] = red[0]; }
}

@compute @workgroup_size(256)
fn wmax_final(@builtin(local_invocation_id) lid: vec3<u32>) {
    var m = 0.0;
    for (var k = lid.x; k < p.groups; k += WG) { m = max(m, part[k]); }
    red[lid.x] = m;
    workgroupBarrier();
    for (var st = WG / 2u; st > 0u; st >>= 1u) {
        if (lid.x < st) { red[lid.x] = max(red[lid.x], red[lid.x + st]); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { res[0] = red[0]; }
}
