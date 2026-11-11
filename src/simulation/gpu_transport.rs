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
}

struct Bufs {
    w: usize,
    h: usize,
    params: wgpu::Buffer,
    cell: wgpu::Buffer,
    fu: wgpu::Buffer,
    fv: wgpu::Buffer,
    amb: wgpu::Buffer,
    sa: wgpu::Buffer,
    sb: wgpu::Buffer,
    staging: wgpu::Buffer,
    bind_ab: wgpu::BindGroup,
    bind_ba: wgpu::BindGroup,
    #[allow(dead_code)] // bufory robocze żyjące przez grupy wiązań
    work: (wgpu::Buffer, wgpu::Buffer),
}

pub struct GpuTransport {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layout: wgpu::BindGroupLayout,
    faces: wgpu::ComputePipeline,
    limiter: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    to_soa: wgpu::ComputePipeline,
    to_aos: wgpu::ComputePipeline,
    bufs: Option<Bufs>,
}

/// Wejście jednego wywołania transportu.
pub struct TransportInput<'a> {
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
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_transport pl"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mk = |e: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&pl), module: &module, entry_point: e });
        let (faces, limiter, update) = (mk("faces"), mk("limiter"), mk("update"));
        let (to_soa, to_aos) = (mk("aos_to_soa"), mk("soa_to_aos"));
        Self { device, queue, layout, faces, limiter, update, to_soa, to_aos, bufs: None }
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
        let staging = mk("t staging", cells * NQ * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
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
                ],
            })
        };
        let bind_ab = bind(&sa, &sb);
        let bind_ba = bind(&sb, &sa);
        self.bufs = Some(Bufs { w, h, params, cell, fu, fv, amb, sa, sb, staging, bind_ab, bind_ba, work: (flux, lim) });
    }

    /// `n_sub` podkroków transportu stanu `state` (w·h·NQ, w miejscu).
    pub fn run(&mut self, inp: &TransportInput, state: &mut [f32]) {
        let (w, h) = (inp.w, inp.h);
        assert_eq!(state.len(), w * h * NQ);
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
        };
        self.queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&p));
        self.queue.write_buffer(&b.cell, 0, bytemuck::cast_slice(inp.cell));
        self.queue.write_buffer(&b.fu, 0, bytemuck::cast_slice(inp.fu));
        self.queue.write_buffer(&b.fv, 0, bytemuck::cast_slice(inp.fv));
        self.queue.write_buffer(&b.amb, 0, bytemuck::cast_slice(inp.amb));
        // Stan AoS z CPU do sb, na GPU przestawiany do SoA w sa.
        self.queue.write_buffer(&b.sb, 0, bytemuck::cast_slice(state));
        let gf = (((w + 1) * h + w * (h + 1)) as u32).div_ceil(WG);
        let gc = ((w * h) as u32).div_ceil(WG);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_transport") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("transport"), timestamp_writes: None });
            pass.set_bind_group(0, &b.bind_ba, &[]);
            pass.set_pipeline(&self.to_soa);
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
            // Wynik SoA (sa przy parzystej liczbie podkroków) → AoS w drugim buforze.
            pass.set_bind_group(0, if inp.n_sub.is_multiple_of(2) { &b.bind_ab } else { &b.bind_ba }, &[]);
            pass.set_pipeline(&self.to_aos);
            pass.dispatch_workgroups(gc, 1, 1);
        }
        let result = if inp.n_sub.is_multiple_of(2) { &b.sb } else { &b.sa };
        let bytes = (w * h * NQ * 4) as u64;
        enc.copy_buffer_to_buffer(result, 0, &b.staging, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = b.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        if matches!(rx.recv(), Ok(Ok(()))) {
            let data = slice.get_mapped_range();
            state.copy_from_slice(bytemuck::cast_slice(&data));
        }
        b.staging.unmap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn bench_transport_transfer_vs_compute() {
        let Some((device, queue, name)) = crate::simulation::gpu_fluid::request_device() else { return };
        let mut t = GpuTransport::with_device(device, queue);
        let (w, h) = (240usize, 270usize);
        let cell = vec![[1.0f32, 1.0, 1.0, 1.0]; w * h];
        let fu = vec![3.0f32; (w + 1) * h];
        let fv = vec![-2.0f32; w * (h + 1)];
        let amb = vec![0.5f32; (h + 2) * NQ];
        let mut state = vec![1.0f32; w * h * NQ];
        for n_sub in [1usize, 1, 10, 40, 160] {
            let inp = TransportInput { w, h, ys: 0, ye: h, cell: &cell, fu: &fu, fv: &fv, amb: &amb, n_sub, ratio: 0.01, present: 0x1fff };
            let t0 = std::time::Instant::now();
            for _ in 0..10 { t.run(&inp, &mut state); }
            println!("{name}: n_sub={n_sub}: {:?} per run", t0.elapsed() / 10);
        }
    }
}
