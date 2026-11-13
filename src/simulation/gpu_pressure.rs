//! Ciśnienie na GPU (f64, wymaga `SHADER_F64`): równanie stanu i składanie
//! układu. Korzysta z buforów `GpuTransport` (geometria, ścianki, stan gazu
//! mieszkający na karcie).

use std::num::NonZeroU64;

use super::gpu_transport::GpuTransport;

const WG: u32 = 256;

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
}

struct Bufs {
    n: usize,
    h: usize,
    params: wgpu::Buffer,
    pamb: wgpu::Buffer,
    pstar: wgpu::Buffer,
    rho: wgpu::Buffer,
    asm_: wgpu::Buffer,
    read: wgpu::Buffer,
}

pub struct GpuPressure {
    layout: wgpu::BindGroupLayout,
    thermo: wgpu::ComputePipeline,
    assemble: wgpu::ComputePipeline,
    spec: wgpu::Buffer,
    bufs: Option<Bufs>,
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
                entry(2, ro),
                entry(3, ro),
                entry(4, ro),
                entry(5, ro),
                entry(6, ro),
                entry(7, rw),
                entry(8, rw),
                entry(9, rw),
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
        Self { layout, thermo: mk("thermo"), assemble: mk("assemble"), spec, bufs: None }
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
            read: mk("p read", n * 44, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
        });
    }

    /// Równanie stanu (wiersze [ya, yb)) i składanie układu (niewiadome w
    /// wierszach [y0, y1)) na stanie leżącym w buforach transportu.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(&mut self, t: &GpuTransport, w: usize, h: usize, y0: usize, y1: usize, ya: usize, yb: usize, dt: f32, dx: f32, pamb: &[f64]) {
        let (device, queue) = t.device_queue();
        let n = w * h;
        self.ensure(device, n, h);
        let b = self.bufs.as_ref().unwrap();
        let (cell, fu, fv, gres) = t.shared_buffers();
        queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&Params { w: w as u32, h: h as u32, y0: y0 as u32, y1: y1 as u32, ya: ya as u32, yb: yb as u32, dt, dx }));
        queue.write_buffer(&b.pamb, 0, bytemuck::cast_slice(pamb));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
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
            ],
        });
        let gc = (n as u32).div_ceil(WG);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_pressure") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("assemble"), timestamp_writes: None });
            pass.set_bind_group(0, &bind, &[]);
            pass.set_pipeline(&self.thermo);
            pass.dispatch_workgroups(gc, 1, 1);
            pass.set_pipeline(&self.assemble);
            pass.dispatch_workgroups(gc, 1, 1);
        }
        queue.submit(Some(enc.finish()));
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
        device.poll(wgpu::Maintain::Wait);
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
}
