//! Solver równania ciśnienia na GPU (wgpu compute): MG-PCG w f32.
//!
//! Hierarchia wielosiatkowa jest budowana na CPU (`simulation::multigrid`)
//! i przesyłana co rozwiązanie; cała pętla PCG (iloczyny skalarne, skalary
//! α/β, V-cykl) wykonuje się na GPU w jednym zgłoszeniu, bez odczytów po
//! drodze. Dokładność f64 zapewnia wołający przez iteracyjne poprawianie
//! (reszta liczona na CPU w f64, GPU rozwiązuje A·e = r).

use std::num::NonZeroU64;

use crate::simulation::multigrid::LevelView;

/// Poziom staje się najgrubszym, gdy ma tyle komórek (lub mniej) —
/// rozwiązywany przebiegami red-black w jednej grupie roboczej.
const COARSEST_CELLS: usize = 256;
const COARSE_SWEEPS: u32 = 60;
const PRE_SWEEPS: usize = 2;
const POST_SWEEPS: usize = 2;
const WG: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    off: u32,
    w: u32,
    h: u32,
    coff: u32,
    cw: u32,
    ch: u32,
    color: u32,
    n: u32,
    scale: f32,
    slot: u32,
    sweeps: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Coef {
    kx: f32,
    ky: f32,
    diag: f32,
    unk: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Vec5 {
    q: f32,
    r: f32,
    s: f32,
    z: f32,
    a: f32,
}

struct Pipes {
    smooth: wgpu::ComputePipeline,
    restrict: wgpu::ComputePipeline,
    prolong: wgpu::ComputePipeline,
    coarse: wgpu::ComputePipeline,
    pre: wgpu::ComputePipeline,
    post: wgpu::ComputePipeline,
    post_first: wgpu::ComputePipeline,
    matvec: wgpu::ComputePipeline,
    dot_sa: wgpu::ComputePipeline,
    dot_zr: wgpu::ComputePipeline,
    dot_final: wgpu::ComputePipeline,
    update_qr: wgpu::ComputePipeline,
    update_s: wgpu::ComputePipeline,
    rotate: wgpu::ComputePipeline,
    load_r: wgpu::ComputePipeline,
    extract_q: wgpu::ComputePipeline,
}

/// Układ aktualnie wczytanej macierzy (hierarchii).
struct Matrix {
    sizes: Vec<usize>,
    restrict_base: usize,
    coarse_idx: usize,
    pcg_base: usize,
    n: usize,
}

#[allow(dead_code)] // xs/bs/partials/sc: używane tylko przez GPU (przez grupę wiązań)
struct Bufs {
    cap_cells: usize,
    cap_n: usize,
    cap_params: usize,
    params: wgpu::Buffer,
    coef: wgpu::Buffer,
    xs: wgpu::Buffer,
    bs: wgpu::Buffer,
    v: wgpu::Buffer,
    partials: wgpu::Buffer,
    sc: wgpu::Buffer,
    staging: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

pub struct GpuPcg {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipes: Pipes,
    bufs: Option<Bufs>,
    param_stride: u64,
    matrix: Option<Matrix>,
    pub adapter_name: String,
}

impl GpuPcg {
    /// Własne urządzenie wgpu (karta o wysokiej wydajności). None, gdy brak
    /// odpowiedniego GPU — wtedy zostaje solver CPU.
    pub fn new() -> Option<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor { label: Some("gpu_pcg"), required_features: wgpu::Features::empty(), required_limits: adapter.limits() },
                None,
            )
            .await
            .ok()?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_pcg.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_pcg.wgsl").into()),
        });
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_pcg layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_pcg pl"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&pl), module: &module, entry_point: entry })
        };
        let pipes = Pipes {
            smooth: mk("mg_smooth"),
            restrict: mk("mg_restrict"),
            prolong: mk("mg_prolong"),
            coarse: mk("mg_coarse"),
            pre: mk("pre_precond"),
            post: mk("post_precond"),
            post_first: mk("post_precond_first"),
            matvec: mk("matvec"),
            dot_sa: mk("dot_sa"),
            dot_zr: mk("dot_zr"),
            dot_final: mk("dot_final"),
            update_qr: mk("update_qr"),
            update_s: mk("update_s"),
            rotate: mk("rotate_scalars"),
            load_r: mk("load_r"),
            extract_q: mk("extract_q"),
        };
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let param_stride = (std::mem::size_of::<Params>() as u64).div_ceil(align) * align;
        Some(Self { device, queue, layout, pipes, bufs: None, param_stride, matrix: None, adapter_name: info.name })
    }

    fn ensure_buffers(&mut self, cells: usize, n: usize, params: usize) {
        if let Some(b) = &self.bufs {
            if b.cap_cells >= cells && b.cap_n >= n && b.cap_params >= params {
                return;
            }
        }
        let cells = cells.next_power_of_two().max(1024);
        let n = n.next_power_of_two().max(1024);
        let params = params.next_power_of_two().max(64);
        let d = &self.device;
        let mk = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let params_buf = mk("params", self.param_stride * params as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let coef = mk("coef", (cells * 16) as u64, st);
        let xs = mk("xs", (cells * 4) as u64, st);
        let bs = mk("bs", (cells * 4) as u64, st);
        let v = mk("v", (n * 20) as u64, st);
        let partials = mk("partials", (n / WG as usize + 1) as u64 * 4, st);
        let sc = mk("sc", 64, st);
        let staging = mk("staging", (n * 20) as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_pcg bind"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params_buf,
                        offset: 0,
                        size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: coef.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: xs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: v.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: partials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: sc.as_entire_binding() },
            ],
        });
        self.bufs = Some(Bufs { cap_cells: cells, cap_n: n, cap_params: params, params: params_buf, coef, xs, bs, v, partials, sc, staging, bind });
    }

    fn push_vcycle<'a>(cmds: &mut Vec<(&'a wgpu::ComputePipeline, usize, u32)>, pipes: &'a Pipes, sizes: &[usize], restrict_base: usize, coarse_idx: usize) {
        let groups = |cells: usize| (cells as u32).div_ceil(WG);
        let nl = sizes.len();
        for l in 0..nl - 1 {
            for _ in 0..PRE_SWEEPS {
                cmds.push((&pipes.smooth, 2 * l, groups(sizes[l])));
                cmds.push((&pipes.smooth, 2 * l + 1, groups(sizes[l])));
            }
            cmds.push((&pipes.restrict, restrict_base + l, groups(sizes[l + 1])));
        }
        cmds.push((&pipes.coarse, coarse_idx, 1));
        for l in (0..nl - 1).rev() {
            cmds.push((&pipes.prolong, restrict_base + l, groups(sizes[l])));
            for _ in 0..POST_SWEEPS {
                cmds.push((&pipes.smooth, 2 * l + 1, groups(sizes[l])));
                cmds.push((&pipes.smooth, 2 * l, groups(sizes[l])));
            }
        }
    }

    /// Rozwiązuje A·q ≈ r (A = operator poziomu 0 hierarchii) przez
    /// `iterations` iteracji MG-PCG od q = 0. Zwraca q (długość w₀·h₀).
    #[allow(dead_code)] // wygodne API jednorazowe (testy)
    pub fn solve(&mut self, levels: &[LevelView], r: &[f64], iterations: usize, coarse_scale: f32) -> Vec<f32> {
        self.set_matrix(levels, coarse_scale);
        self.solve_rhs(r, iterations)
    }

    /// Przesyła hierarchię (macierz i prekondycjoner) — raz na rozwiązanie;
    /// kolejne rundy poprawiania wołają tylko `solve_rhs`.
    pub fn set_matrix(&mut self, levels: &[LevelView], coarse_scale: f32) {
        let mut nl = levels.len();
        for (k, l) in levels.iter().enumerate() {
            if l.w * l.h <= COARSEST_CELLS {
                nl = k + 1;
                break;
            }
        }
        let levels = &levels[..nl];
        let n = levels[0].w * levels[0].h;
        let mut offs = Vec::with_capacity(nl);
        let mut total = 0usize;
        for l in levels {
            offs.push(total);
            total += l.w * l.h;
        }
        let lv = |k: usize| (offs[k] as u32, levels[k].w as u32, levels[k].h as u32);
        let mut params: Vec<Params> = Vec::new();
        for l in 0..nl {
            for c in 0..2 {
                let (off, w, h) = lv(l);
                params.push(Params { off, w, h, color: c as u32, ..Default::default() });
            }
        }
        let restrict_base = params.len();
        for l in 0..nl - 1 {
            let (off, w, h) = lv(l);
            let (coff, cw, ch) = lv(l + 1);
            params.push(Params { off, w, h, coff, cw, ch, scale: coarse_scale, ..Default::default() });
        }
        let coarse_idx = params.len();
        {
            let (off, w, h) = lv(nl - 1);
            params.push(Params { off, w, h, sweeps: COARSE_SWEEPS, ..Default::default() });
        }
        let pcg_base = params.len();
        for slot in 0..3u32 {
            let (_, w, h) = lv(0);
            params.push(Params { off: 0, w, h, n: n as u32, slot, ..Default::default() });
        }
        self.ensure_buffers(total, n, params.len());
        let b = self.bufs.as_ref().unwrap();
        let mut pbytes = vec![0u8; self.param_stride as usize * params.len()];
        for (k, p) in params.iter().enumerate() {
            let o = k * self.param_stride as usize;
            pbytes[o..o + std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(p));
        }
        self.queue.write_buffer(&b.params, 0, &pbytes);
        let mut coef: Vec<Coef> = Vec::with_capacity(total);
        for l in levels {
            for i in 0..l.w * l.h {
                coef.push(Coef { kx: l.kx[i], ky: l.ky[i], diag: l.diag[i], unk: if l.unk[i] { 1.0 } else { 0.0 } });
            }
        }
        self.queue.write_buffer(&b.coef, 0, bytemuck::cast_slice(&coef));
        self.matrix = Some(Matrix { sizes: levels.iter().map(|l| l.w * l.h).collect(), restrict_base, coarse_idx, pcg_base, n });
    }

    /// `iterations` iteracji MG-PCG dla prawej strony r (macierz z
    /// `set_matrix`), od q = 0.
    pub fn solve_rhs(&mut self, r: &[f64], iterations: usize) -> Vec<f32> {
        let m = self.matrix.as_ref().expect("set_matrix first");
        let n = m.n;
        assert_eq!(r.len(), n);
        let b = self.bufs.as_ref().unwrap();
        let rf: Vec<f32> = r.iter().map(|&v| v as f32).collect();
        self.queue.write_buffer(&b.bs, 0, bytemuck::cast_slice(&rf));
        let groups = |cells: usize| (cells as u32).div_ceil(WG);
        let stride = self.param_stride as u32;
        let pipes = &self.pipes;
        let mut cmds: Vec<(&wgpu::ComputePipeline, usize, u32)> = Vec::new();
        let g = groups(n);
        let (p_sigma, p_denom, p_snew) = (m.pcg_base, m.pcg_base + 1, m.pcg_base + 2);
        cmds.push((&pipes.load_r, p_sigma, g));
        cmds.push((&pipes.pre, p_sigma, g));
        Self::push_vcycle(&mut cmds, pipes, &m.sizes, m.restrict_base, m.coarse_idx);
        cmds.push((&pipes.post_first, p_sigma, g));
        cmds.push((&pipes.dot_zr, p_sigma, g));
        cmds.push((&pipes.dot_final, p_sigma, 1));
        for _ in 0..iterations {
            cmds.push((&pipes.matvec, p_denom, g));
            cmds.push((&pipes.dot_sa, p_denom, g));
            cmds.push((&pipes.dot_final, p_denom, 1));
            cmds.push((&pipes.update_qr, p_denom, g));
            cmds.push((&pipes.pre, p_sigma, g));
            Self::push_vcycle(&mut cmds, pipes, &m.sizes, m.restrict_base, m.coarse_idx);
            cmds.push((&pipes.post, p_sigma, g));
            cmds.push((&pipes.dot_zr, p_snew, g));
            cmds.push((&pipes.dot_final, p_snew, 1));
            cmds.push((&pipes.update_s, p_snew, g));
            cmds.push((&pipes.rotate, p_snew, 1));
        }
        cmds.push((&pipes.extract_q, p_sigma, g));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_pcg") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pcg"), timestamp_writes: None });
            for &(pipe, pidx, grp) in &cmds {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &b.bind, &[pidx as u32 * stride]);
                pass.dispatch_workgroups(grp.max(1), 1, 1);
            }
        }
        let bytes = (n * 4) as u64;
        enc.copy_buffer_to_buffer(&b.bs, 0, &b.staging, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = b.staging.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let ok = matches!(rx.recv(), Ok(Ok(())));
        let mut out = vec![0.0f32; n];
        if ok {
            let data = slice.get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&data));
        }
        b.staging.unmap();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::multigrid::Multigrid;

    /// Problem jak w ciśnieniu gazu: Laplasjan + mały człon ściśliwości,
    /// ściany wewnątrz, brzeg Dirichleta u góry.
    fn problem(w: usize, h: usize) -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = w * h;
        let unk: Vec<bool> = (0..n)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                !((w / 4..w / 4 + 4).contains(&x) && (h / 8..h * 7 / 8).contains(&y))
            })
            .collect();
        let extra: Vec<f64> = (0..n).map(|i| if unk[i] { 0.0046 } else { 0.0 } + if i / w == 0 { 1.0 } else { 0.0 }).collect();
        let kx: Vec<f64> = (0..n).map(|i| if i % w + 1 < w && unk[i] && unk[i + 1] { 1.0 } else { 0.0 }).collect();
        let ky: Vec<f64> = (0..n).map(|i| if i / w + 1 < h && unk[i] && unk[i + w] { 1.0 } else { 0.0 }).collect();
        let b: Vec<f64> = (0..n)
            .map(|i| if unk[i] { ((i * 7919) % 1000) as f64 / 1000.0 - 0.5 + if (w / 2..w / 2 + 20).contains(&(i % w)) { 30.0 } else { 0.0 } } else { 0.0 })
            .collect();
        (unk, extra, kx, ky, b)
    }

    fn apply_a(w: usize, h: usize, unk: &[bool], extra: &[f64], kx: &[f64], ky: &[f64], x: &[f64]) -> Vec<f64> {
        (0..w * h)
            .map(|i| {
                if !unk[i] {
                    return 0.0;
                }
                let (cx, cy) = (i % w, i / w);
                let mut d = extra[i] + kx[i] + ky[i];
                let mut s = 0.0;
                if cx > 0 {
                    d += kx[i - 1];
                    s += kx[i - 1] * x[i - 1];
                }
                if cy > 0 {
                    d += ky[i - w];
                    s += ky[i - w] * x[i - w];
                }
                if cx + 1 < w {
                    s += kx[i] * x[i + 1];
                }
                if cy + 1 < h {
                    s += ky[i] * x[i + w];
                }
                d * x[i] - s
            })
            .collect()
    }

    #[test]
    fn gpu_pcg_with_refinement_reaches_f64_accuracy() {
        let Some(mut gpu) = GpuPcg::new() else {
            eprintln!("no GPU — skipped");
            return;
        };
        let (w, h) = (240usize, 270usize);
        let (unk, extra, kx, ky, b) = problem(w, h);
        let mut mg = Multigrid::default();
        mg.build(w, h, &unk, &extra, &kx, &ky);
        let r0 = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let mut q = vec![0.0f64; w * h];
        let mut r = b.clone();
        let t = std::time::Instant::now();
        let mut outer = 0;
        for _ in 0..6 {
            outer += 1;
            let e = gpu.solve(&mg.levels(), &r, 12, crate::simulation::multigrid::COARSE_CORRECTION_SCALE);
            for (qv, ev) in q.iter_mut().zip(&e) {
                *qv += *ev as f64;
            }
            let aq = apply_a(w, h, &unk, &extra, &kx, &ky, &q);
            r = b.iter().zip(&aq).map(|(bv, av)| bv - av).collect();
            let rm = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            println!("outer {outer}: max|r|/r0 = {:.2e}", rm / r0);
            if rm < 1e-7 * r0 {
                break;
            }
        }
        println!("adapter {}: {:?} total, {} outer", gpu.adapter_name, t.elapsed(), outer);
        let rm = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(rm < 1e-6 * r0, "residual {:.2e}", rm / r0);
        // Czas pojedynczego rozwiązania (12 iteracji).
        let t = std::time::Instant::now();
        for _ in 0..10 {
            let _ = gpu.solve(&mg.levels(), &b, 12, crate::simulation::multigrid::COARSE_CORRECTION_SCALE);
        }
        println!("one GPU solve (12 it): {:?}", t.elapsed() / 10);
        for it in [0usize, 4, 8, 24] {
            let t = std::time::Instant::now();
            for _ in 0..10 {
                let _ = gpu.solve(&mg.levels(), &b, it, crate::simulation::multigrid::COARSE_CORRECTION_SCALE);
            }
            println!("  {it} it: {:?}", t.elapsed() / 10);
        }
    }
}
