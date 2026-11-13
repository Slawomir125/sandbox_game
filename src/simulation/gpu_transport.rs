//! Transport zachowawczy gazu na GPU (podkroki MUSCL + ogranicznik), 1:1 z
//! `Grid::transport_conserved`. Wszystkie podkroki w jednym zgłoszeniu,
//! stan w dwóch buforach na zmianę.

use std::num::NonZeroU64;
use std::sync::Arc;

pub const NQ: usize = 13;
const WG: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    w: u32,
    h: u32,
    ys: u32,
    ye: u32,
    ratio: f32,
    present: u32,
    nu: u32,
    nv: u32,
    dt: f32,
    d_max: f32,
    dx: f32,
    pad: u32,
}

/// Liczba wielkości wyniku na komórkę: 12 gatunków, T, p.
pub const NO: usize = 14;

struct Bufs {
    w: usize,
    h: usize,
    params: wgpu::Buffer,
    cell: wgpu::Buffer,
    fu: wgpu::Buffer,
    fv: wgpu::Buffer,
    amb: wgpu::Buffer,
    #[allow(dead_code)] // stan SoA w grupach wiązań
    sa: wgpu::Buffer,
    sb: wgpu::Buffer,
    staging: wgpu::Buffer,
    aux: wgpu::Buffer,
    outb: wgpu::Buffer,
    bind_ab: wgpu::BindGroup,
    bind_ba: wgpu::BindGroup,
    #[allow(dead_code)] // bufory robocze żyjące przez grupy wiązań
    work: (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer),
}

pub struct GpuTransport {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layout: wgpu::BindGroupLayout,
    faces: wgpu::ComputePipeline,
    limiter: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    load_gas: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    diffuse: wgpu::ComputePipeline,
    spec: wgpu::Buffer,
    bufs: Option<Bufs>,
}

/// Wejście jednego wywołania transportu (z pracą ciśnienia i dyfuzją).
pub struct TransportInput<'a> {
    /// Na komórkę AoS: 12 gatunków [kg/m³ objętości komórki], T.
    pub gas_t: &'a [f32],
    /// Na komórkę: (ciśnienie po rozwiązaniu, ν_t).
    pub aux: &'a [[f32; 2]],
    pub dt: f32,
    pub d_max: f32,
    pub dx: f32,
    pub w: usize,
    pub h: usize,
    pub ys: usize,
    pub ye: usize,
    /// Na komórkę: (φ_stare, φ, otwarta, przetwarzana).
    pub cell: &'a [[f32; 4]],
    pub fu: &'a [f32],
    pub fv: &'a [f32],
    /// Atmosfera wierszy −1..=h, po NQ wielkości.
    pub amb: &'a [f32],
    pub n_sub: usize,
    pub ratio: f32,
    pub present: u32,
}

impl GpuTransport {
    pub fn with_device(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_transport.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_transport.wgsl").into()),
        });
        let entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_transport layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                    },
                    count: None,
                },
                entry(1, true),
                entry(2, true),
                entry(3, true),
                entry(4, true),
                entry(5, true),
                entry(6, false),
                entry(7, false),
                entry(8, false),
                entry(9, true),
                entry(10, true),
                entry(11, false),
                entry(12, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_transport pl"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mk = |e: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&pl), module: &module, entry_point: e });
        let (faces, limiter, update) = (mk("faces"), mk("limiter"), mk("update"));
        let (load_gas, finish, diffuse) = (mk("load_gas"), mk("finish"), mk("diffuse"));
        // Tabela gatunków (stała): współczynniki energii i R/M do EOS.
        let mut tab = [[0.0f32; 4]; 12];
        for (k, sp) in crate::simulation::species::ALL_SPECIES.iter().enumerate() {
            let pr = crate::simulation::species::props(*sp);
            let r_spec = if pr.particulate { 0.0 } else { crate::simulation::species::R_UNIVERSAL / pr.molar_mass };
            tab[k] = [(pr.cp_a - r_spec) as f32, (pr.cp_b * 0.5) as f32, r_spec as f32, 0.0];
        }
        let spec = device.create_buffer(&wgpu::BufferDescriptor { label: Some("t spec"), size: 12 * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        queue.write_buffer(&spec, 0, bytemuck::cast_slice(&tab));
        Self { device, queue, layout, faces, limiter, update, load_gas, finish, diffuse, spec, bufs: None }
    }

    fn ensure(&mut self, w: usize, h: usize) {
        if self.bufs.as_ref().is_some_and(|b| b.w == w && b.h == h) {
            return;
        }
        let d = &self.device;
        let cells = w * h;
        let nfaces = (w + 1) * h + w * (h + 1);
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mk = |label: &str, size: usize, usage: wgpu::BufferUsages| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4) as u64, usage, mapped_at_creation: false })
        };
        let params = mk("t params", std::mem::size_of::<Params>(), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let cell = mk("t cell", cells * 16, st);
        let fu = mk("t fu", (w + 1) * h * 4, st);
        let fv = mk("t fv", w * (h + 1) * 4, st);
        let amb = mk("t amb", (h + 2) * NQ * 4, st);
        let sa = mk("t state a", cells * NQ * 4, st);
        let sb = mk("t state b", cells * NQ * 4, st);
        let flux = mk("t flux", nfaces * NQ * 4, st);
        let lim = mk("t lim", cells * NQ * 4, st);
        let staging = mk("t staging", cells * NO * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let aux = mk("t aux", cells * 8, st);
        let outb = mk("t out", cells * NO * 4, st);
        let gtmp = mk("t gas tmp", cells * 12 * 4, st);
        let bind = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("t bind"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cell.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: fu.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: fv.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: amb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: flux.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: lim.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: self.spec.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: aux.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: outb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: gtmp.as_entire_binding() },
                ],
            })
        };
        let bind_ab = bind(&sa, &sb);
        let bind_ba = bind(&sb, &sa);
        self.bufs = Some(Bufs { w, h, params, cell, fu, fv, amb, sa, sb, staging, aux, outb, bind_ab, bind_ba, work: (flux, lim, gtmp) });
    }

    /// `n_sub` podkroków transportu, praca ciśnienia i dyfuzja gatunków.
    /// Wynik AoS `out` (w·h·NO): gatunki, T, p — ważny dla komórek otwartych
    /// w wierszach [ys, ye).
    pub fn run(&mut self, inp: &TransportInput, out: &mut [f32]) {
        let (w, h) = (inp.w, inp.h);
        assert_eq!(inp.gas_t.len(), w * h * NQ);
        assert_eq!(out.len(), w * h * NO);
        self.ensure(w, h);
        let b = self.bufs.as_ref().unwrap();
        let p = Params {
            w: w as u32,
            h: h as u32,
            ys: inp.ys as u32,
            ye: inp.ye as u32,
            ratio: inp.ratio,
            present: inp.present,
            nu: ((w + 1) * h) as u32,
            nv: (w * (h + 1)) as u32,
            dt: inp.dt,
            d_max: inp.d_max,
            dx: inp.dx,
            pad: 0,
        };
        self.queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&p));
        self.queue.write_buffer(&b.cell, 0, bytemuck::cast_slice(inp.cell));
        self.queue.write_buffer(&b.fu, 0, bytemuck::cast_slice(inp.fu));
        self.queue.write_buffer(&b.fv, 0, bytemuck::cast_slice(inp.fv));
        self.queue.write_buffer(&b.amb, 0, bytemuck::cast_slice(inp.amb));
        self.queue.write_buffer(&b.aux, 0, bytemuck::cast_slice(inp.aux));
        // Gatunki + T (AoS) do sb; load_gas liczy E i przestawia do SoA w sa.
        self.queue.write_buffer(&b.sb, 0, bytemuck::cast_slice(inp.gas_t));
        let gf = (((w + 1) * h + w * (h + 1)) as u32).div_ceil(WG);
        let gc = ((w * h) as u32).div_ceil(WG);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_transport") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("transport"), timestamp_writes: None });
            pass.set_bind_group(0, &b.bind_ba, &[]);
            pass.set_pipeline(&self.load_gas);
            pass.dispatch_workgroups(gc, 1, 1);
            for sub in 0..inp.n_sub {
                let bg = if sub.is_multiple_of(2) { &b.bind_ab } else { &b.bind_ba };
                pass.set_bind_group(0, bg, &[]);
                pass.set_pipeline(&self.faces);
                pass.dispatch_workgroups(gf, 1, 1);
                pass.set_pipeline(&self.limiter);
                pass.dispatch_workgroups(gc, 1, 1);
                pass.set_pipeline(&self.update);
                pass.dispatch_workgroups(gc, 1, 1);
            }
            // Wynik w sa przy parzystej liczbie podkroków (src grupy ab).
            pass.set_bind_group(0, if inp.n_sub.is_multiple_of(2) { &b.bind_ab } else { &b.bind_ba }, &[]);
            pass.set_pipeline(&self.finish);
            pass.dispatch_workgroups(gc, 1, 1);
            pass.set_pipeline(&self.diffuse);
            pass.dispatch_workgroups(gc, 1, 1);
        }
        let bytes = (w * h * NO * 4) as u64;
        enc.copy_buffer_to_buffer(&b.outb, 0, &b.staging, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = b.staging.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        if matches!(rx.recv(), Ok(Ok(()))) {
            let data = slice.get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&data));
        }
        b.staging.unmap();
    }
}
