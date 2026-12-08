//! Pressure on the GPU (f64, needs `SHADER_F64`): equation of state and system
//! assembly. Uses the `GpuTransport` buffers (geometry, faces, gas state living
//! on the card).

use std::num::NonZeroU64;

use super::gpu_transport::GpuTransport;

const WG: u32 = 256;

/// Profile: CPU time spent recording PCG commands [ns] (without waiting).
pub(crate) static ENCODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Restart CG in every continuation round (SBX_CG_RESTART, for comparisons;
/// flexible CG with the Polak–Ribière β does not need restarts).
fn restart_rounds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SBX_CG_RESTART").is_some())
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    w: u32,
    h: u32,
    y0: u32,
    y1: u32,
    ya: u32,
    yb: u32,
    dt: f32,
    dx: f32,
    bx0: u32,
    by0: u32,
    wl: u32,
    hl: u32,
    qr0: u32,
    qr1: u32,
    groups: u32,
    /// 1: the world boundary is a wall (`WorldBoundary::Sealed`).
    sealed: u32,
}

/// Result of the solve on the GPU.
pub struct SolveOut {
    pub iterations: usize,
    pub rounds: usize,
    /// Largest face velocity after the correction [m/s] (transport CFL).
    pub max_vel: f32,
}

struct Bufs {
    n: usize,
    h: usize,
    params: wgpu::Buffer,
    pamb: wgpu::Buffer,
    pstar: wgpu::Buffer,
    rho: wgpu::Buffer,
    asm_: wgpu::Buffer,
    q: wgpu::Buffer,
    r: wgpu::Buffer,
    wt: wgpu::Buffer,
    part: wgpu::Buffer,
    scal: wgpu::Buffer,
    read: wgpu::Buffer,
    /// Denominators of the faces' convective term [u | v].
    ffac: wgpu::Buffer,
    /// Wektory PCG w f64: [s | a | z poprzednie].
    cgv: wgpu::Buffer,
    /// Pressure solved in the previous step (from the CPU, convective term).
    psol: wgpu::Buffer,
    /// `ffac` holds only ones (no need to upload again).
    ffac_ones: bool,
}

struct SolveKernels {
    warm_q: wgpu::ComputePipeline,
    resid_warm: wgpu::ComputePipeline,
    red_absb: wgpu::ComputePipeline,
    red_absr: wgpu::ComputePipeline,
    red_wr: wgpu::ComputePipeline,
    fin0: wgpu::ComputePipeline,
    fin1: wgpu::ComputePipeline,
    fin2: wgpu::ComputePipeline,
    fin4: wgpu::ComputePipeline,
    warm_select: wgpu::ComputePipeline,
    weights: wgpu::ComputePipeline,
    fill_level0: wgpu::ComputePipeline,
    r_to_e: wgpu::ComputePipeline,
    update_rq: wgpu::ComputePipeline,
    correct_faces: wgpu::ComputePipeline,
    fin6: wgpu::ComputePipeline,
    fill_aux: wgpu::ComputePipeline,
    cg_start: wgpu::ComputePipeline,
    cg_zr_dot: wgpu::ComputePipeline,
    cg_init_s: wgpu::ComputePipeline,
    cg_matvec_dot: wgpu::ComputePipeline,
    cg_update: wgpu::ComputePipeline,
    cg_update_s: wgpu::ComputePipeline,
    convective: wgpu::ComputePipeline,
}

pub struct GpuPressure {
    layout: wgpu::BindGroupLayout,
    thermo: wgpu::ComputePipeline,
    assemble: wgpu::ComputePipeline,
    k: SolveKernels,
    spec: wgpu::Buffer,
    bufs: Option<Bufs>,
    /// World boundary condition from the last `assemble` (for `solve`).
    sealed: bool,
}

impl GpuPressure {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_pressure.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_pressure.wgsl").into()),
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_pressure layout"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, ro),
                entry(2, rw),
                entry(3, rw),
                entry(4, ro),
                entry(5, ro),
                entry(6, ro),
                entry(7, rw),
                entry(8, rw),
                entry(9, rw),
                entry(10, rw),
                entry(11, rw),
                entry(12, rw),
                entry(13, rw),
                entry(14, rw),
                entry(15, rw),
                entry(16, rw),
                entry(17, rw),
                entry(18, rw),
                entry(19, rw),
                entry(20, rw),
                entry(21, rw),
                entry(22, ro),
                entry(23, ro),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&layout], push_constant_ranges: &[] });
        let mk = |e: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&pl), module: &module, entry_point: e });
        let mut tab = vec![0.0f64; 49];
        for (k, sp) in crate::simulation::species::ALL_SPECIES.iter().enumerate() {
            let pr = crate::simulation::species::props(*sp);
            tab[4 * k] = pr.molar_mass;
            tab[4 * k + 1] = pr.cp_a;
            tab[4 * k + 2] = pr.cp_b;
            tab[4 * k + 3] = if pr.particulate { 1.0 } else { 0.0 };
        }
        tab[48] = crate::simulation::species::R_UNIVERSAL;
        let spec = device.create_buffer(&wgpu::BufferDescriptor { label: Some("p spec"), size: 49 * 8, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        queue.write_buffer(&spec, 0, bytemuck::cast_slice(&tab));
        let k = SolveKernels {
            warm_q: mk("warm_q"),
            resid_warm: mk("resid_warm"),
            red_absb: mk("red_absb"),
            red_absr: mk("red_absr"),
            red_wr: mk("red_wr"),
            fin0: mk("fin0"),
            fin1: mk("fin1"),
            fin2: mk("fin2"),
            fin4: mk("fin4"),
            warm_select: mk("warm_select"),
            weights: mk("weights"),
            fill_level0: mk("fill_level0"),
            r_to_e: mk("r_to_e"),
            update_rq: mk("update_rq"),
            correct_faces: mk("correct_faces"),
            fin6: mk("fin6"),
            fill_aux: mk("fill_aux"),
            cg_start: mk("cg_start"),
            cg_zr_dot: mk("cg_zr_dot"),
            cg_init_s: mk("cg_init_s"),
            cg_matvec_dot: mk("cg_matvec_dot"),
            cg_update: mk("cg_update"),
            cg_update_s: mk("cg_update_s"),
            convective: mk("convective"),
        };
        Self { layout, thermo: mk("thermo"), assemble: mk("assemble"), k, spec, bufs: None, sealed: false }
    }

    fn ensure(&mut self, device: &wgpu::Device, n: usize, h: usize) {
        if self.bufs.as_ref().is_some_and(|b| b.n == n && b.h == h) {
            return;
        }
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mk = |label: &str, size: usize, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16) as u64, usage, mapped_at_creation: false });
        self.bufs = Some(Bufs {
            n,
            h,
            params: mk("p params", std::mem::size_of::<Params>(), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            pamb: mk("p amb", (h + 2) * 8, st),
            pstar: mk("p pstar", n * 8, st),
            rho: mk("p rho", n * 4, st),
            asm_: mk("p asm", n * 32, st),
            q: mk("p q", n * 8, st),
            r: mk("p r", n * 8, st),
            wt: mk("p wt", n * 8, st),
            // Partial reduction sums over cells and over faces (≈2n).
            part: mk("p part", ((4 * n as u32).div_ceil(WG) as usize + 8) * 8, st),
            scal: mk("p scal", 128, st),
            cgv: mk("p cgv", 3 * n * 8, st),
            psol: mk("p psol", n * 4, st),
            read: mk("p read", n * 44, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            ffac: mk("p ffac", (2 * n + n / h.max(1) + h) * 4, st),
            ffac_ones: false,
        });
    }

    fn bind(&self, device: &wgpu::Device, t: &GpuTransport, pcg: &super::gpu_pcg::GpuPcg) -> wgpu::BindGroup {
        let b = self.bufs.as_ref().unwrap();
        let (cell, fu, fv, gres) = t.shared_buffers();
        let (aux, nut) = t.aux_buffers();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_pressure bind"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &b.params, offset: 0, size: NonZeroU64::new(std::mem::size_of::<Params>() as u64) }) },
                wgpu::BindGroupEntry { binding: 1, resource: cell.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: fu.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: fv.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: gres.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.spec.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b.pamb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: b.pstar.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: b.rho.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: b.asm_.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: b.q.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: b.r.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: b.wt.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: b.part.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: b.scal.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: pcg.rhs_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 16, resource: pcg.coef_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: aux.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: nut.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: b.ffac.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 20, resource: b.cgv.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: pcg.x_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 22, resource: t.fprev_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 23, resource: b.psol.as_entire_binding() },
            ],
        })
    }

    /// Equation of state (rows [ya, yb)) and system assembly (unknowns in rows
    /// [y0, y1)) on the state held in the transport buffers.
    /// `p_solved`: pressure solved in the previous step (reference point for the
    /// compressibility and the convective term). `convective`: convective term
    /// computed on the card (faces u*' and denominators f in buffers); without it
    /// f = 1 and faces are unchanged. `sealed`: the world boundary is a wall.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(&mut self, t: &GpuTransport, pcg: &mut super::gpu_pcg::GpuPcg, w: usize, h: usize, y0: usize, y1: usize, ya: usize, yb: usize, dt: f32, dx: f32, pamb: &[f64], sealed: bool, p_solved: &[f32], convective: bool) {
        self.sealed = sealed;
        let (device, queue) = t.device_queue();
        let n = w * h;
        self.ensure(device, n, h);
        {
            let b = self.bufs.as_mut().unwrap();
            let nu_f = (w + 1) * h;
            queue.write_buffer(&b.psol, 0, bytemuck::cast_slice(p_solved));
            if convective {
                b.ffac_ones = false;
            } else if !b.ffac_ones {
                queue.write_buffer(&b.ffac, 0, bytemuck::cast_slice(&vec![1.0f32; nu_f + w * (h + 1)]));
                b.ffac_ones = true;
            }
        }
        pcg.layout_fine(16, 16, 1.0); // PCG buffers must exist for binding
        let b = self.bufs.as_ref().unwrap();
        let groups = (n as u32).div_ceil(WG);
        queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&Params { w: w as u32, h: h as u32, y0: y0 as u32, y1: y1 as u32, ya: ya as u32, yb: yb as u32, dt, dx, groups, sealed: sealed as u32, ..Default::default() }));
        queue.write_buffer(&b.pamb, 0, bytemuck::cast_slice(pamb));
        let bind = self.bind(device, t, pcg);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_pressure") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("assemble"), timestamp_writes: None });
            pass.set_bind_group(0, &bind, &[]);
            pass.set_pipeline(&self.thermo);
            pass.dispatch_workgroups(groups, 1, 1);
            if convective {
                pass.set_pipeline(&self.k.convective);
                pass.dispatch_workgroups((((w + 1) * h + w * (h + 1)) as u32).div_ceil(WG), 1, 1);
            }
            pass.set_pipeline(&self.assemble);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        queue.submit(Some(enc.finish()));
    }

    fn read_scalars(&self, device: &wgpu::Device, queue: &wgpu::Queue, mut enc: wgpu::CommandEncoder) -> [f64; 8] {
        let b = self.bufs.as_ref().unwrap();
        enc.copy_buffer_to_buffer(&b.scal, 0, &b.read, 0, 64);
        queue.submit(Some(enc.finish()));
        let slice = b.read.slice(..64);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        super::gpu_fluid::wait_gpu_at(device, 1);
        let mut out = [0.0f64; 8];
        out.copy_from_slice(bytemuck::cast_slice(&slice.get_mapped_range()));
        b.read.unmap();
        out
    }

    /// Solves the system assembled by `assemble` (called earlier this step): warm
    /// start from the previous correction (range `q_range`, scale `scale`; 0: no
    /// warm start), tolerances, PCG level 0 in the rectangle `bbox` (x0, y0, width,
    /// height) and f64 refinement rounds. `rounds_plan` picks the round's iteration
    /// count from the weighted residual norm (as on the CPU).
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        t: &GpuTransport,
        pcg: &mut super::gpu_pcg::GpuPcg,
        w: usize,
        h: usize,
        y0: usize,
        y1: usize,
        ya: usize,
        yb: usize,
        dt: f32,
        dx: f32,
        bbox: (usize, usize, usize, usize),
        q_range: (usize, usize),
        scale: f64,
        tol_base: f64,
        mut inner_for: impl FnMut(usize, f64) -> Option<usize>,
    ) -> SolveOut {
        let (device, queue) = t.device_queue();
        let n = w * h;
        let (bx0, by0, wl, hl) = bbox;
        let nl = wl * hl;
        pcg.layout_fine(wl, hl, crate::simulation::gpu_pcg::COARSE_SCALE);
        let b = self.bufs.as_ref().unwrap();
        let groups = (n as u32).div_ceil(WG);
        queue.write_buffer(
            &b.params,
            0,
            bytemuck::bytes_of(&Params {
                w: w as u32,
                h: h as u32,
                y0: y0 as u32,
                y1: y1 as u32,
                ya: ya as u32,
                yb: yb as u32,
                dt,
                dx,
                bx0: bx0 as u32,
                by0: by0 as u32,
                wl: wl as u32,
                hl: hl as u32,
                qr0: q_range.0 as u32,
                qr1: q_range.1 as u32,
                groups,
                sealed: self.sealed as u32,
            }),
        );
        queue.write_buffer(&b.scal, 24, bytemuck::cast_slice(&[tol_base]));
        queue.write_buffer(&b.scal, 40, bytemuck::cast_slice(&[scale]));
        let bind = self.bind(device, t, pcg);
        let k = &self.k;
        let gl = (nl as u32).div_ceil(WG).max(1);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("p solve setup") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("p setup"), timestamp_writes: None });
            pass.set_bind_group(0, &bind, &[]);
            for (pipe, g) in [
                (&k.warm_q, groups),
                (&k.resid_warm, groups),
                (&k.red_absb, groups),
                (&k.fin0, 1),
                (&k.red_absr, groups),
                (&k.fin1, 1),
                (&k.warm_select, groups),
                (&k.red_absr, groups),
                (&k.fin2, 1),
                (&k.weights, groups),
                (&k.red_wr, groups),
                (&k.fin4, 1),
                (&k.fill_level0, gl),
            ] {
                pass.set_pipeline(pipe);
                pass.dispatch_workgroups(g, 1, 1);
            }
        }
        queue.submit(Some(enc.finish()));
        pcg.build_hierarchy();
        let sc = self.read_scalars(device, queue, device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None }));
        let (max_r, mut wmax) = (sc[2], sc[4]);
        let mut out = SolveOut { iterations: 0, rounds: 0, max_vel: 0.0 };
        let bind = self.bind(device, t, pcg);
        let use_cg = std::env::var_os("SBX_GPU_ROUNDS").is_none();
        if use_cg && max_r > 1e-9 {
            // Continuous PCG in f64 (f32 V-cycle as the preconditioner); iteration batches
            // are submitted at once, max |r|·wt is read at the end of a planned batch;
            // without convergence CG carries on without a restart.
            const BATCH: usize = 4;
            let lg = (nl as u32).div_ceil(WG).max(1);
            let mut started = false;
            let mut round = 0;
            while let Some(inner) = inner_for(round, wmax) {
                // Plain CG (Fletcher–Reeves β) with an f32 preconditioner (not quite
                // symmetric) got stuck for long rounds without progress (gear demo), hence
                // the Polak–Ribière β in the shader; round restarts only for comparisons.
                if restart_rounds() {
                    started = false;
                }
                let mut done = 0;
                loop {
                    let cnt = (inner - done).min(BATCH);
                    let last = done + cnt == inner;
                    let t_enc = std::time::Instant::now();
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("p cg") });
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("p cg"), timestamp_writes: None });
                        if !started {
                            pass.set_bind_group(0, &bind, &[]);
                            pass.set_pipeline(&k.cg_start);
                            pass.dispatch_workgroups(lg, 1, 1);
                            pcg.encode_vcycle(&mut pass);
                            pass.set_bind_group(0, &bind, &[]);
                            pass.set_pipeline(&k.cg_zr_dot);
                            pass.dispatch_workgroups(lg, 1, 1);
                            pass.set_pipeline(&k.cg_init_s);
                            pass.dispatch_workgroups(lg, 1, 1);
                            started = true;
                        }
                        for _ in 0..cnt {
                            pass.set_bind_group(0, &bind, &[]);
                            pass.set_pipeline(&k.cg_matvec_dot);
                            pass.dispatch_workgroups(lg, 1, 1);
                            pass.set_pipeline(&k.cg_update);
                            pass.dispatch_workgroups(lg, 1, 1);
                            pcg.encode_vcycle(&mut pass);
                            pass.set_bind_group(0, &bind, &[]);
                            pass.set_pipeline(&k.cg_zr_dot);
                            pass.dispatch_workgroups(lg, 1, 1);
                            pass.set_pipeline(&k.cg_update_s);
                            pass.dispatch_workgroups(lg, 1, 1);
                        }
                        if last {
                            pass.set_bind_group(0, &bind, &[]);
                            pass.set_pipeline(&k.red_wr);
                            pass.dispatch_workgroups(groups, 1, 1);
                            pass.set_pipeline(&k.fin4);
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }
                    done += cnt;
                    ENCODE_NS.fetch_add(t_enc.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    if last {
                        wmax = self.read_scalars(device, queue, enc)[4];
                        break;
                    }
                    queue.submit(Some(enc.finish()));
                }
                out.iterations += inner;
                out.rounds += 1;
                round += 1;
            }
        }
        for round in 0.. {
            if use_cg || max_r <= 1e-9 {
                break;
            }
            let Some(inner) = inner_for(round, wmax) else { break };
            // Iteration batches are submitted at once: the card computes a batch while
            // the CPU records the next one (recording ~2 µs/dispatch).
            const BATCH: usize = 4;
            let first = inner.min(BATCH);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("p round start") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("p round start"), timestamp_writes: None });
                pass.set_bind_group(0, &bind, &[]);
                pass.set_pipeline(&k.r_to_e);
                pass.dispatch_workgroups(gl, 1, 1);
                pcg.encode_start(&mut pass);
                pcg.encode_iters(&mut pass, 0, first);
            }
            queue.submit(Some(enc.finish()));
            let mut done = first;
            while inner - done > BATCH {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("p round batch") });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("p round batch"), timestamp_writes: None });
                    pcg.encode_iters(&mut pass, done, BATCH);
                }
                queue.submit(Some(enc.finish()));
                done += BATCH;
            }
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("p round end") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("p round end"), timestamp_writes: None });
                pcg.encode_iters(&mut pass, done, inner - done);
                pcg.encode_finish(&mut pass);
                pass.set_bind_group(0, &bind, &[]);
                pass.set_pipeline(&k.update_rq);
                pass.dispatch_workgroups(gl, 1, 1);
                pass.set_pipeline(&k.red_wr);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&k.fin4);
                pass.dispatch_workgroups(1, 1, 1);
            }
            wmax = self.read_scalars(device, queue, enc)[4];
            out.iterations += inner;
            out.rounds += 1;
        }
        // Velocity correction, transport input, max |u| (CFL).
        let gf = (((w + 1) * h + w * (h + 1)) as u32).div_ceil(WG);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("p correct") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("p correct"), timestamp_writes: None });
            pass.set_bind_group(0, &bind, &[]);
            pass.set_pipeline(&k.correct_faces);
            pass.dispatch_workgroups(gf, 1, 1);
            pass.set_pipeline(&k.fin6);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&k.fill_aux);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        out.max_vel = self.read_scalars(device, queue, enc)[6] as f32;
        let _ = (ya, yb);
        out
    }

    /// Odczyt (kontrola): p*, ρ, [diag | ax | ay | b].
    pub fn download(&mut self, t: &GpuTransport) -> (Vec<f64>, Vec<f32>, Vec<f64>) {
        let (device, queue) = t.device_queue();
        let b = self.bufs.as_ref().unwrap();
        let n = b.n as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&b.pstar, 0, &b.read, 0, n * 8);
        enc.copy_buffer_to_buffer(&b.rho, 0, &b.read, n * 8, n * 4);
        enc.copy_buffer_to_buffer(&b.asm_, 0, &b.read, n * 12, n * 32);
        queue.submit(Some(enc.finish()));
        let slice = b.read.slice(..n * 44);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        super::gpu_fluid::wait_gpu(device);
        let out = {
            let data = slice.get_mapped_range();
            let ps: Vec<f64> = bytemuck::cast_slice(&data[..(n * 8) as usize]).to_vec();
            let rho: Vec<f32> = bytemuck::cast_slice(&data[(n * 8) as usize..(n * 12) as usize]).to_vec();
            let a: Vec<f64> = bytemuck::cast_slice(&data[(n * 12) as usize..(n * 44) as usize]).to_vec();
            (ps, rho, a)
        };
        b.read.unmap();
        out
    }

    /// Diagnostics: denominators of the convective term [u | v] from the card.
    pub fn download_ffac(&mut self, t: &GpuTransport, nfaces: usize) -> Vec<f32> {
        let (device, queue) = t.device_queue();
        let b = self.bufs.as_ref().unwrap();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&b.ffac, 0, &b.read, 0, (nfaces * 4) as u64);
        queue.submit(Some(enc.finish()));
        let slice = b.read.slice(..(nfaces * 4) as u64);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        super::gpu_fluid::wait_gpu(device);
        let out: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        b.read.unmap();
        out
    }
}
