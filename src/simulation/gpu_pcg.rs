//! Pressure equation solver on the GPU (wgpu compute): MG-PCG in f32.
//!
//! The multigrid hierarchy is built on the CPU (`simulation::multigrid`) and
//! uploaded per solve; the whole PCG loop (dot products, α/β scalars, V-cycle)
//! runs on the GPU in one submission, with no readbacks along the way. The caller
//! provides f64 accuracy through iterative refinement (residual computed on the
//! CPU in f64, the GPU solves A·e = r).

use std::num::NonZeroU64;

use crate::simulation::multigrid::LevelView;

/// A level becomes the coarsest when it has this many cells (or fewer), solved
/// by red-black passes in one workgroup.
const COARSEST_CELLS: usize = 256;
const COARSE_SWEEPS: u32 = 8;
/// Red-black passes in a tile per block smoothing.
const BLOCK_SWEEPS: u32 = 3;
/// Levels with this many cells (or fewer) are computed together by one `mg_tail`
/// kernel (one workgroup) instead of separate dispatches.
const TAIL_CELLS: usize = 512;
/// Red-black passes on the tail levels (before and after the correction).
const TAIL_SWEEPS: u32 = 4;
const WG: u32 = 256;
/// Coarse faces = FACE_SCALE · sum of the fine ones (matches bilinear
/// prolongation; tuned on systems from engine scenes, `mg_lab`).
const FACE_SCALE: f32 = 0.4;
/// Coarse grid correction multiplier (≈ 1 with bilinear P).
pub const COARSE_SCALE: f32 = 1.0;

/// Override of a tuning constant from an environment variable (experiments).
fn tune(name: &str, default: f32) -> f32 {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, Option<f32>>>> = std::sync::OnceLock::new();
    let m = CACHE.get_or_init(Default::default);
    let mut m = m.lock().unwrap();
    m.entry(name.to_string()).or_insert_with(|| std::env::var(name).ok().and_then(|v| v.parse().ok())).unwrap_or(default)
}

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
    /// Coarse face scale (hierarchy build).
    fscale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Coef {
    kx: f32,
    ky: f32,
    diag: f32,
    unk: f32,
}


/// Dispatch: pipeline, parameter block, groups (x, y).
type Cmd<'a> = (&'a wgpu::ComputePipeline, usize, (u32, u32));

#[allow(dead_code)] // older, unmerged kernels are kept for comparisons
struct Pipes {
    #[allow(dead_code)] // plain red-black half-step (replaced by the block one)
    smooth: wgpu::ComputePipeline,
    smooth_block: wgpu::ComputePipeline,
    restrict: wgpu::ComputePipeline,
    restrict_tile: wgpu::ComputePipeline,
    prolong: wgpu::ComputePipeline,
    coarse: wgpu::ComputePipeline,
    tail: wgpu::ComputePipeline,
    coarsen: wgpu::ComputePipeline,
    diag: wgpu::ComputePipeline,
    links: wgpu::ComputePipeline,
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
    matvec_dot: wgpu::ComputePipeline,
    update_qr_pre: wgpu::ComputePipeline,
    post_dot: wgpu::ComputePipeline,
    post_first_dot: wgpu::ComputePipeline,
    update_s2: wgpu::ComputePipeline,
    extract_q: wgpu::ComputePipeline,
}

/// Layout of the currently loaded matrix (hierarchy).
struct Matrix {
    sizes: Vec<usize>,
    dims: Vec<(usize, usize)>,
    restrict_base: usize,
    coarse_idx: usize,
    /// The first level computed in `mg_tail` and its parameter block.
    tail_start: usize,
    tail_idx: usize,
    pcg_base: usize,
    n: usize,
}

#[allow(dead_code)] // xs/bs/partials/sc: used only by the GPU (through the bind group)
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
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    layout: wgpu::BindGroupLayout,
    pipes: Pipes,
    bufs: Option<Bufs>,
    param_stride: u64,
    matrix: Option<Matrix>,
    #[allow(dead_code)]
    pub adapter_name: String,
}

impl GpuPcg {
    /// Own device (tests). In the game the device is shared by `GpuFluid`.
    #[allow(dead_code)]
    pub fn new() -> Option<Self> {
        let (device, queue, name) = crate::simulation::gpu_fluid::request_device()?;
        Some(Self::with_device(device, queue, name))
    }

    pub fn with_device(device: std::sync::Arc<wgpu::Device>, queue: std::sync::Arc<wgpu::Queue>, adapter_name: String) -> Self {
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
                storage(1, false),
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
            smooth_block: mk("mg_smooth_block"),
            restrict: mk("mg_restrict"),
            restrict_tile: mk("mg_restrict_tile"),
            prolong: mk("mg_prolong"),
            coarse: mk("mg_coarse"),
            tail: mk("mg_tail"),
            coarsen: mk("mg_coarsen"),
            diag: mk("mg_diag"),
            links: mk("mg_links"),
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
            matvec_dot: mk("matvec_dot"),
            update_qr_pre: mk("update_qr_pre"),
            post_dot: mk("post_dot"),
            post_first_dot: mk("post_first_dot"),
            update_s2: mk("update_s2"),
            extract_q: mk("extract_q"),
        };
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let param_stride = (std::mem::size_of::<Params>() as u64).div_ceil(align) * align;
        Self { device, queue, layout, pipes, bufs: None, param_stride, matrix: None, adapter_name }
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

    fn push_vcycle<'a>(cmds: &mut Vec<Cmd<'a>>, pipes: &'a Pipes, m: &Matrix) {
        let tiles = |l: usize| ((m.dims[l].0 as u32).div_ceil(16), (m.dims[l].1 as u32).div_ceil(16));
        let nl = m.sizes.len();
        let ts = m.tail_start.min(nl - 1);
        let _ = m.coarse_idx;
        for l in 0..ts {
            cmds.push((&pipes.smooth_block, 4 * l, tiles(l)));
            cmds.push((&pipes.smooth_block, 4 * l + 1, tiles(l)));
            cmds.push((&pipes.restrict_tile, m.restrict_base + l, tiles(l + 1)));
        }
        cmds.push((&pipes.tail, m.tail_idx, (1, 1)));
        for l in (0..ts).rev() {
            // Prolongation built into the post-correction smoothing.
            cmds.push((&pipes.smooth_block, 4 * l + 2, tiles(l)));
            cmds.push((&pipes.smooth_block, 4 * l + 3, tiles(l)));
        }
    }

    /// Solves A·q ≈ r (A = level 0 operator of the hierarchy) with `iterations`
    /// MG-PCG iterations from q = 0. Returns q (length w₀·h₀).
    #[allow(dead_code)] // convenient one-shot API (tests)
    pub fn solve(&mut self, levels: &[LevelView], r: &[f64], iterations: usize, coarse_scale: f32) -> Vec<f32> {
        self.set_matrix(levels, coarse_scale);
        self.solve_rhs(r, iterations)
    }

    /// Uploads the hierarchy (matrix and preconditioner) once per solve; subsequent
    /// refinement rounds only call `solve_rhs`.
    #[allow(dead_code)] // hierarchy from the CPU (tests, comparisons)
    pub fn set_matrix(&mut self, levels: &[LevelView], coarse_scale: f32) {
        let mut nl = levels.len();
        for (k, l) in levels.iter().enumerate() {
            if l.w * l.h <= COARSEST_CELLS {
                nl = k + 1;
                break;
            }
        }
        let levels = &levels[..nl];
        let dims: Vec<(usize, usize)> = levels.iter().map(|l| (l.w, l.h)).collect();
        let total = self.layout(&dims, coarse_scale);
        let b = self.bufs.as_ref().unwrap();
        let mut coef: Vec<Coef> = Vec::with_capacity(total);
        // The CPU hierarchy has full face sums; on the card coarse faces are scaled
        // (FACE_SCALE per level), so the diagonals are recomputed.
        let face_scale = tune("SBX_FSCALE", FACE_SCALE);
        for (li, l) in levels.iter().enumerate() {
            let fs = face_scale.powi(li as i32);
            for i in 0..l.w * l.h {
                let (x, y) = (i % l.w, i / l.w);
                let mut inc = l.kx[i] + l.ky[i];
                if x > 0 {
                    inc += l.kx[i - 1];
                }
                if y > 0 {
                    inc += l.ky[i - l.w];
                }
                let diag = if l.unk[i] { l.diag[i] - inc + fs * inc } else { l.diag[i] };
                coef.push(Coef { kx: fs * l.kx[i], ky: fs * l.ky[i], diag, unk: if l.unk[i] { 1.0 } else { 0.0 } });
            }
        }
        self.queue.write_buffer(&b.coef, 0, bytemuck::cast_slice(&coef));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mg links") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mg links"), timestamp_writes: None });
            self.encode_links(&mut pass);
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Like `set_matrix`, but from level 0 alone (2×2 Galerkin aggregation and
    /// diagonals computed on the GPU, in the same summation order as
    /// `Multigrid::build`). `extra`: the self term, `kx`/`ky`: faces to the +x/+y
    /// neighbour (0 when either side is not an unknown).
    #[allow(clippy::too_many_arguments)]
    pub fn set_matrix_fine(&mut self, w: usize, h: usize, unk: &[bool], extra: &[f64], kx: &[f64], ky: &[f64], coarse_scale: f32) {
        self.layout_fine(w, h, coarse_scale);
        let n = w * h;
        let b = self.bufs.as_ref().unwrap();
        let coef: Vec<Coef> = (0..n).map(|i| Coef { kx: kx[i] as f32, ky: ky[i] as f32, diag: 0.0, unk: if unk[i] { 1.0 } else { 0.0 } }).collect();
        let ex: Vec<f32> = extra[..n].iter().map(|&v| v as f32).collect();
        self.queue.write_buffer(&b.coef, 0, bytemuck::cast_slice(&coef));
        // Self term in buffer b (free until the first solve).
        self.queue.write_buffer(&b.bs, 0, bytemuck::cast_slice(&ex));
        self.build_hierarchy();
    }

    /// Hierarchy layout for a w×h level 0 (without uploading coefficients).
    pub(crate) fn layout_fine(&mut self, w: usize, h: usize, coarse_scale: f32) {
        let mut dims = vec![(w, h)];
        while dims.last().is_some_and(|&(lw, lh)| lw * lh > COARSEST_CELLS && (lw > 2 || lh > 2)) {
            let &(lw, lh) = dims.last().unwrap();
            dims.push((lw.div_ceil(2), lh.div_ceil(2)));
        }
        self.layout(&dims, coarse_scale);
    }

    /// Coefficient buffer (Coef: kx, ky, diag, unk), level 0 at the start.
    pub(crate) fn coef_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.as_ref().expect("buffers").coef
    }

    /// Coarser levels and diagonals from level 0 held in the buffers (coefficients
    /// in `coef`, self term in `bs`).
    pub(crate) fn build_hierarchy(&mut self) {
        let b = self.bufs.as_ref().unwrap();
        let m = self.matrix.as_ref().unwrap();
        let groups = |cells: usize| (cells as u32).div_ceil(WG);
        let stride = self.param_stride as u32;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mg build") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mg build"), timestamp_writes: None });
            let nl = m.sizes.len();
            pass.set_pipeline(&self.pipes.coarsen);
            for l in 0..nl - 1 {
                pass.set_bind_group(0, &b.bind, &[(m.restrict_base + l) as u32 * stride]);
                pass.dispatch_workgroups(groups(m.sizes[l + 1]).max(1), 1, 1);
            }
            pass.set_pipeline(&self.pipes.diag);
            for l in 0..nl {
                pass.set_bind_group(0, &b.bind, &[(4 * l) as u32 * stride]);
                pass.dispatch_workgroups(groups(m.sizes[l]).max(1), 1, 1);
            }
            self.encode_links(&mut pass);
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Connection bits for bilinear prolongation (after the coarse levels are built).
    fn encode_links<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        let b = self.bufs.as_ref().unwrap();
        let m = self.matrix.as_ref().unwrap();
        let stride = self.param_stride as u32;
        pass.set_pipeline(&self.pipes.links);
        for l in 0..m.sizes.len() - 1 {
            pass.set_bind_group(0, &b.bind, &[(m.restrict_base + l) as u32 * stride]);
            pass.dispatch_workgroups((m.sizes[l] as u32).div_ceil(WG).max(1), 1, 1);
        }
    }

    /// Parameter blocks and hierarchy description for levels of dimensions `dims`;
    /// returns the total cell count of all levels.
    fn layout(&mut self, dims: &[(usize, usize)], coarse_scale: f32) -> usize {
        let coarse_scale = tune("SBX_CCS", coarse_scale);
        let face_scale = tune("SBX_FSCALE", FACE_SCALE);
        let block_sweeps = tune("SBX_BLOCK_SWEEPS", BLOCK_SWEEPS as f32) as u32;
        let coarse_sweeps = tune("SBX_COARSE_SWEEPS", COARSE_SWEEPS as f32) as u32;
        let tail_sweeps = tune("SBX_TAIL_SWEEPS", TAIL_SWEEPS as f32) as u32;
        let tail_cells = tune("SBX_TAIL_CELLS", TAIL_CELLS as f32) as usize;
        let nl = dims.len();
        let n = dims[0].0 * dims[0].1;
        let mut offs = Vec::with_capacity(nl);
        let mut total = 0usize;
        for &(w, h) in dims {
            offs.push(total);
            total += w * h;
        }
        let lv = |k: usize| (offs[k] as u32, dims[k].0 as u32, dims[k].1 as u32);
        let mut params: Vec<Params> = Vec::new();
        // 4 smoothing blocks per level: (order, tile colour) = before the correction
        // (0,0),(0,1); after the correction (1,1),(1,0).
        let tail_start = (0..nl).find(|&k| dims[k].0 * dims[k].1 <= tail_cells).unwrap_or(nl - 1);
        for l in 0..nl {
            for (j, (order, tile)) in [(0u32, 0u32), (0, 1), (1, 1), (1, 0)].into_iter().enumerate() {
                let (off, w, h) = lv(l);
                let mut pr = Params { off, w, h, color: order, slot: tile, sweeps: block_sweeps, ..Default::default() };
                // Post-correction smoothing prolongs the coarser level's correction when it
                // loads the tile (n = 1 / 2, see mg_smooth_block).
                if j >= 2 && l < tail_start && l + 1 < nl {
                    let (coff, cw, ch) = lv(l + 1);
                    pr = Params { coff, cw, ch, scale: coarse_scale, n: if j == 2 { 1 } else { 2 }, ..pr };
                }
                params.push(pr);
            }
        }
        let restrict_base = params.len();
        for l in 0..nl - 1 {
            let (off, w, h) = lv(l);
            let (coff, cw, ch) = lv(l + 1);
            params.push(Params { off, w, h, coff, cw, ch, scale: coarse_scale, fscale: face_scale, ..Default::default() });
        }
        let coarse_idx = params.len();
        {
            let (off, w, h) = lv(nl - 1);
            params.push(Params { off, w, h, sweeps: coarse_sweeps, ..Default::default() });
        }
        let tail_idx = params.len();
        {
            let (off, w, h) = lv(tail_start);
            params.push(Params { off, w, h, n: (nl - tail_start) as u32, sweeps: tail_sweeps, coff: coarse_sweeps, scale: coarse_scale, ..Default::default() });
        }
        // PCG blocks: [initial sigma → slot 0], then for even and odd iterations
        // (sigma in slot 0 / 2): the denominator (slot 1) and sigma_new (the other
        // slot).
        let pcg_base = params.len();
        let (_, w0, h0) = lv(0);
        for (slot, coff) in [(0u32, 0u32), (1, 0), (2, 0), (1, 2), (0, 2)] {
            params.push(Params { off: 0, w: w0, h: h0, n: n as u32, slot, coff, ..Default::default() });
        }
        self.ensure_buffers(total, n, params.len());
        let b = self.bufs.as_ref().unwrap();
        let mut pbytes = vec![0u8; self.param_stride as usize * params.len()];
        for (k, p) in params.iter().enumerate() {
            let o = k * self.param_stride as usize;
            pbytes[o..o + std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(p));
        }
        self.queue.write_buffer(&b.params, 0, &pbytes);
        self.matrix = Some(Matrix {
            sizes: dims.iter().map(|&(w, h)| w * h).collect(),
            dims: dims.to_vec(),
            restrict_base,
            coarse_idx,
            tail_start,
            tail_idx,
            pcg_base,
            n,
        });
        total
    }

    /// Records into the pass `iterations` MG-PCG iterations from q = 0 for the
    /// right-hand side held in `rhs_buffer()` (f32, n cells); the result q goes back
    /// into that buffer.
    pub(crate) fn encode_iterations<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>, iterations: usize) {
        self.encode_start(pass);
        self.encode_iters(pass, 0, iterations);
        self.encode_finish(pass);
    }

    fn run_cmds<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>, cmds: &[Cmd<'a>]) {
        let b = self.bufs.as_ref().unwrap();
        let stride = self.param_stride as u32;
        for &(pipe, pidx, (gx, gy)) in cmds {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &b.bind, &[pidx as u32 * stride]);
            pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
        }
    }

    /// PCG start from q = 0 (right-hand side in `rhs_buffer`): z = M r, s = z.
    pub(crate) fn encode_start<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        let m = self.matrix.as_ref().expect("set_matrix first");
        let pipes = &self.pipes;
        let g = ((m.n as u32).div_ceil(WG), 1);
        let p_sigma = m.pcg_base;
        let mut cmds: Vec<Cmd> = vec![(&pipes.load_r, p_sigma, g), (&pipes.pre, p_sigma, g)];
        Self::push_vcycle(&mut cmds, pipes, m);
        cmds.push((&pipes.post_first_dot, p_sigma, g));
        cmds.push((&pipes.dot_final, p_sigma, (1, 1)));
        self.run_cmds(pass, &cmds);
    }

    /// PCG iterations numbered [first, first + count) (the number selects the
    /// scalar slots, so batches can be recorded in separate submissions).
    pub(crate) fn encode_iters<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>, first: usize, count: usize) {
        let m = self.matrix.as_ref().expect("set_matrix first");
        let pipes = &self.pipes;
        let g = ((m.n as u32).div_ceil(WG), 1);
        let mut cmds: Vec<Cmd> = Vec::new();
        for it in first..first + count {
            let (p_denom, p_snew) = if it % 2 == 0 { (m.pcg_base + 1, m.pcg_base + 2) } else { (m.pcg_base + 3, m.pcg_base + 4) };
            cmds.push((&pipes.matvec_dot, p_denom, g));
            cmds.push((&pipes.dot_final, p_denom, (1, 1)));
            cmds.push((&pipes.update_qr_pre, p_denom, g));
            Self::push_vcycle(&mut cmds, pipes, m);
            cmds.push((&pipes.post_dot, p_snew, g));
            cmds.push((&pipes.dot_final, p_snew, (1, 1)));
            cmds.push((&pipes.update_s2, p_snew, g));
        }
        self.run_cmds(pass, &cmds);
    }

    /// Result q into `rhs_buffer`.
    pub(crate) fn encode_finish<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        let m = self.matrix.as_ref().expect("set_matrix first");
        let g = ((m.n as u32).div_ceil(WG), 1);
        self.run_cmds(pass, &[(&self.pipes.extract_q, m.pcg_base, g)]);
    }

    /// Right-hand side / result buffer (f32), shared with `GpuRefine`.
    pub(crate) fn x_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.as_ref().expect("buffers").xs
    }

    /// The V-cycle alone (preconditioner): level 0 b in `rhs_buffer`, level 0 x
    /// (zeroed by the caller) in `x_buffer`.
    pub(crate) fn encode_vcycle<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        let m = self.matrix.as_ref().expect("set_matrix first");
        let mut cmds: Vec<Cmd> = Vec::new();
        Self::push_vcycle(&mut cmds, &self.pipes, m);
        self.run_cmds(pass, &cmds);
    }

    pub(crate) fn rhs_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.as_ref().expect("buffers").bs
    }

    pub(crate) fn device_queue(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.device, &self.queue)
    }

    /// `iterations` MG-PCG iterations for the right-hand side r (matrix from
    /// `set_matrix`), from q = 0.
    pub fn solve_rhs(&mut self, r: &[f64], iterations: usize) -> Vec<f32> {
        let m = self.matrix.as_ref().expect("set_matrix first");
        let n = m.n;
        assert_eq!(r.len(), n);
        let b = self.bufs.as_ref().unwrap();
        let rf: Vec<f32> = r.iter().map(|&v| v as f32).collect();
        self.queue.write_buffer(&b.bs, 0, bytemuck::cast_slice(&rf));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_pcg") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pcg"), timestamp_writes: None });
            self.encode_iterations(&mut pass, iterations);
        }
        let bytes = (n * 4) as u64;
        enc.copy_buffer_to_buffer(&b.bs, 0, &b.staging, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = b.staging.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        super::gpu_fluid::wait_gpu(&self.device);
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
impl GpuPcg {
    /// Profile of one PCG iteration: each dispatch in a separate pass with
    /// timestamps; total GPU time [µs] per kernel. Needs a device with
    /// `TIMESTAMP_QUERY` and a loaded matrix (`set_matrix` + `solve_rhs`).
    pub fn profile_iteration(&mut self) -> Vec<(&'static str, f64, usize)> {
        let m = self.matrix.as_ref().expect("set_matrix first");
        let b = self.bufs.as_ref().unwrap();
        let pipes = &self.pipes;
        let groups = |cells: usize| (cells as u32).div_ceil(WG);
        let g = (groups(m.n), 1);
        let mut cmds: Vec<Cmd> = Vec::new();
        cmds.push((&pipes.matvec_dot, m.pcg_base + 1, g));
        cmds.push((&pipes.dot_final, m.pcg_base + 1, (1, 1)));
        cmds.push((&pipes.update_qr_pre, m.pcg_base + 1, g));
        Self::push_vcycle(&mut cmds, pipes, m);
        cmds.push((&pipes.post_dot, m.pcg_base + 2, g));
        cmds.push((&pipes.dot_final, m.pcg_base + 2, (1, 1)));
        cmds.push((&pipes.update_s2, m.pcg_base + 2, g));
        let names: [(&wgpu::ComputePipeline, &'static str); 10] = [
            (&pipes.matvec_dot, "matvec_dot"),
            (&pipes.dot_final, "dot_final"),
            (&pipes.update_qr_pre, "update_qr_pre"),
            (&pipes.smooth_block, "smooth_block"),
            (&pipes.restrict, "restrict"),
            (&pipes.prolong, "prolong"),
            (&pipes.tail, "mg_tail"),
            (&pipes.post_dot, "post_dot"),
            (&pipes.update_s2, "update_s2"),
            (&pipes.coarse, "coarse"),
        ];
        let n = cmds.len() as u32;
        let qs = self.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 * n });
        let size = (2 * n as u64) * 8;
        let resolve = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let stride = self.param_stride as u32;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for (k, &(pipe, pidx, (gx, gy))) in cmds.iter().enumerate() {
            let tw = wgpu::ComputePassTimestampWrites { query_set: &qs, beginning_of_pass_write_index: Some(2 * k as u32), end_of_pass_write_index: Some(2 * k as u32 + 1) };
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: Some(tw) });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &b.bind, &[pidx as u32 * stride]);
            pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
        }
        enc.resolve_query_set(&qs, 0..2 * n, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, size);
        self.queue.submit(Some(enc.finish()));
        let slice = read.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        super::gpu_fluid::wait_gpu(&self.device);
        let ts: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let period = self.queue.get_timestamp_period() as f64;
        let mut out: Vec<(&'static str, f64, usize)> = Vec::new();
        for (k, &(pipe, _, _)) in cmds.iter().enumerate() {
            let name = names.iter().find(|(p, _)| std::ptr::eq(*p, pipe)).map(|(_, nm)| *nm).unwrap_or("?");
            let us = ts[2 * k + 1].saturating_sub(ts[2 * k]) as f64 * period / 1000.0;
            match out.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += us;
                    e.2 += 1;
                }
                None => out.push((name, us, 1)),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::multigrid::Multigrid;

    /// A problem like the gas pressure: Laplacian + a small compressibility term,
    /// walls inside, Dirichlet boundary at the top.
    pub(super) fn problem(w: usize, h: usize) -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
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
            let e = gpu.solve(&mg.levels(), &r, 12, crate::simulation::gpu_pcg::COARSE_SCALE);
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
        // Time of a single solve (12 iterations).
        let t = std::time::Instant::now();
        for _ in 0..10 {
            let _ = gpu.solve(&mg.levels(), &b, 12, crate::simulation::gpu_pcg::COARSE_SCALE);
        }
        println!("one GPU solve (12 it): {:?}", t.elapsed() / 10);
        for it in [0usize, 4, 8, 24] {
            let t = std::time::Instant::now();
            for _ in 0..10 {
                let _ = gpu.solve(&mg.levels(), &b, it, crate::simulation::gpu_pcg::COARSE_SCALE);
            }
            println!("  {it} it: {:?}", t.elapsed() / 10);
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::simulation::multigrid::Multigrid;

    #[test]
    fn gpu_built_hierarchy_matches_cpu_built() {
        let Some(mut gpu) = GpuPcg::new() else { return };
        let (w, h) = (37usize, 29usize);
        let (unk, extra, kx, ky, b) = super::tests::problem(w, h);
        let mut mg = Multigrid::default();
        mg.build(w, h, &unk, &extra, &kx, &ky);
        gpu.set_matrix(&mg.levels(), crate::simulation::gpu_pcg::COARSE_SCALE);
        let a = gpu.solve_rhs(&b, 12);
        gpu.set_matrix_fine(w, h, &unk, &extra, &kx, &ky, crate::simulation::gpu_pcg::COARSE_SCALE);
        let c = gpu.solve_rhs(&b, 12);
        let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let diff = a.iter().zip(&c).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        println!("max |cpu-built - gpu-built| = {diff:e} (scale {scale:e})");
        assert!(diff <= 1e-4 * scale, "GPU-built hierarchy differs: {diff} vs scale {scale}");
    }

    #[test]
    #[ignore]
    fn profile_pcg_kernels() {
        let Some((device, queue, name)) = crate::simulation::gpu_fluid::request_device_with(wgpu::Features::TIMESTAMP_QUERY) else {
            eprintln!("no GPU with timestamps — skipped");
            return;
        };
        let mut gpu = GpuPcg::with_device(device, queue, name);
        for (w, h) in [(120usize, 135usize), (240, 270)] {
            let n = w * h;
            let unk = vec![true; n];
            let extra: Vec<f64> = (0..n).map(|i| 0.0046 + if i / w == 0 { 1.0 } else { 0.0 }).collect();
            let kx: Vec<f64> = (0..n).map(|i| if i % w + 1 < w { 1.0 } else { 0.0 }).collect();
            let ky: Vec<f64> = (0..n).map(|i| if i / w + 1 < h { 1.0 } else { 0.0 }).collect();
            let b: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 1000.0 - 0.5).collect();
            let mut mg = Multigrid::default();
            mg.build(w, h, &unk, &extra, &kx, &ky);
            gpu.set_matrix(&mg.levels(), crate::simulation::gpu_pcg::COARSE_SCALE);
            let _ = gpu.solve_rhs(&b, 4);
            let mut acc: Vec<(&'static str, f64, usize)> = Vec::new();
            let reps = 20;
            for _ in 0..reps {
                for (nm, us, c) in gpu.profile_iteration() {
                    match acc.iter_mut().find(|e| e.0 == nm) {
                        Some(e) => { e.1 += us; e.2 += c; }
                        None => acc.push((nm, us, c)),
                    }
                }
            }
            let total: f64 = acc.iter().map(|e| e.1).sum::<f64>() / reps as f64;
            println!("{w}x{h}: GPU time per iteration {total:.1} us");
            for (nm, us, c) in &acc {
                println!("  {nm:>14}: {:7.1} us  ({} dispatches)", us / reps as f64, c / reps);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_pcg_scaling() {
        let Some(mut gpu) = GpuPcg::new() else { return };
        for (w, h) in [(60usize, 68usize), (120, 135), (240, 270), (480, 540)] {
            let n = w * h;
            let unk = vec![true; n];
            let extra: Vec<f64> = (0..n).map(|i| 0.0046 + if i / w == 0 { 1.0 } else { 0.0 }).collect();
            let kx: Vec<f64> = (0..n).map(|i| if i % w + 1 < w { 1.0 } else { 0.0 }).collect();
            let ky: Vec<f64> = (0..n).map(|i| if i / w + 1 < h { 1.0 } else { 0.0 }).collect();
            let b: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 1000.0 - 0.5).collect();
            let mut mg = Multigrid::default();
            mg.build(w, h, &unk, &extra, &kx, &ky);
            gpu.set_matrix(&mg.levels(), crate::simulation::gpu_pcg::COARSE_SCALE);
            let _ = gpu.solve_rhs(&b, 4);
            let time = |it: usize, gpu: &mut GpuPcg| {
                let t = std::time::Instant::now();
                for _ in 0..10 { let _ = gpu.solve_rhs(&b, it); }
                t.elapsed().as_secs_f64() * 100.0
            };
            let t0 = time(0, &mut gpu);
            let t24 = time(24, &mut gpu);
            println!("{w}x{h}: fixed {t0:.2} ms, per iteration {:.3} ms, levels {}", (t24 - t0) / 24.0, mg.levels().len());
        }
    }
}
