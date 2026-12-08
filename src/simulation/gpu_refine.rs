//! Iterative refinement of the pressure solution in f64 on the GPU (needs
//! `SHADER_F64`). Replaces the round loop on the CPU: residual, correction and
//! stopping criterion stay on the card; only one number per round returns to the CPU.

use std::num::NonZeroU64;

use super::gpu_pcg::GpuPcg;

const WG: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    w: u32,
    h: u32,
    groups: u32,
}

struct Bufs {
    cap: usize,
    params: wgpu::Buffer,
    a: wgpu::Buffer,
    r: wgpu::Buffer,
    q: wgpu::Buffer,
    wt: wgpu::Buffer,
    unk: wgpu::Buffer,
    part: wgpu::Buffer,
    res: wgpu::Buffer,
    res_read: wgpu::Buffer,
    q_read: wgpu::Buffer,
}

pub struct GpuRefine {
    layout: wgpu::BindGroupLayout,
    r_to_f32: wgpu::ComputePipeline,
    update_rq: wgpu::ComputePipeline,
    wmax_partial: wgpu::ComputePipeline,
    wmax_final: wgpu::ComputePipeline,
    bufs: Option<Bufs>,
    n: usize,
}

impl GpuRefine {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_refine.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_refine.wgsl").into()),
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
            label: Some("gpu_refine layout"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, ro),
                entry(2, rw),
                entry(3, rw),
                entry(4, ro),
                entry(5, rw),
                entry(6, rw),
                entry(7, rw),
                entry(8, ro),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&layout], push_constant_ranges: &[] });
        let mk = |e: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&pl), module: &module, entry_point: e });
        Self {
            r_to_f32: mk("r_to_f32"),
            update_rq: mk("update_rq"),
            wmax_partial: mk("wmax_partial"),
            wmax_final: mk("wmax_final"),
            layout,
            bufs: None,
            n: 0,
        }
    }

    fn ensure(&mut self, device: &wgpu::Device, n: usize) {
        if self.bufs.as_ref().is_some_and(|b| b.cap >= n) {
            return;
        }
        let cap = n.next_power_of_two().max(1024);
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mk = |label: &str, size: u64, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        self.bufs = Some(Bufs {
            cap,
            params: mk("refine params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            a: mk("refine a", (cap * 24) as u64, st),
            r: mk("refine r", (cap * 8) as u64, st),
            q: mk("refine q", (cap * 8) as u64, st),
            wt: mk("refine wt", (cap * 8) as u64, st),
            unk: mk("refine unk", (cap * 4) as u64, st),
            part: mk("refine part", ((cap as u32).div_ceil(WG) as u64 + 1) * 4, st),
            res: mk("refine res", 16, st),
            res_read: mk("refine res read", 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            q_read: mk("refine q read", (cap * 8) as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
        });
    }

    /// Uploads the system (local w×h rectangle): diagonal a0, couplings
    /// ax (+x) and ay (+y), residual r, tolerance weights wt, unknowns; q = 0.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(&mut self, pcg: &GpuPcg, w: usize, h: usize, a0: &[f64], ax: &[f64], ay: &[f64], r: &[f64], wt: &[f64], unk: &[bool]) {
        let (device, queue) = pcg.device_queue();
        let n = w * h;
        self.ensure(device, n);
        self.n = n;
        let b = self.bufs.as_ref().unwrap();
        let groups = (n as u32).div_ceil(WG);
        queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&Params { n: n as u32, w: w as u32, h: h as u32, groups }));
        let mut a = Vec::with_capacity(3 * n);
        a.extend_from_slice(&a0[..n]);
        a.extend_from_slice(&ax[..n]);
        a.extend_from_slice(&ay[..n]);
        queue.write_buffer(&b.a, 0, bytemuck::cast_slice(&a));
        queue.write_buffer(&b.r, 0, bytemuck::cast_slice(&r[..n]));
        queue.write_buffer(&b.wt, 0, bytemuck::cast_slice(&wt[..n]));
        queue.write_buffer(&b.q, 0, bytemuck::cast_slice(&vec![0.0f64; n]));
        let u: Vec<u32> = unk[..n].iter().map(|&v| v as u32).collect();
        queue.write_buffer(&b.unk, 0, bytemuck::cast_slice(&u));
    }

    /// One round: e ≈ A⁻¹r (PCG, `iterations` iterations), q += e,
    /// r −= A·e (f64). Returns the new weighted max-norm of the residual.
    pub fn round(&mut self, pcg: &GpuPcg, iterations: usize) -> f32 {
        let (device, queue) = pcg.device_queue();
        let b = self.bufs.as_ref().unwrap();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_refine bind"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &b.params, offset: 0, size: NonZeroU64::new(16) }) },
                wgpu::BindGroupEntry { binding: 1, resource: b.a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.r.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b.q.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b.wt.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: pcg.rhs_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b.part.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: b.res.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: b.unk.as_entire_binding() },
            ],
        });
        let groups = (self.n as u32).div_ceil(WG).max(1);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_refine") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("refine"), timestamp_writes: None });
            pass.set_pipeline(&self.r_to_f32);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
            pcg.encode_iterations(&mut pass, iterations);
            pass.set_pipeline(&self.update_rq);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_pipeline(&self.wmax_partial);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_pipeline(&self.wmax_final);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&b.res, 0, &b.res_read, 0, 16);
        queue.submit(Some(enc.finish()));
        let slice = b.res_read.slice(0..16);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        super::gpu_fluid::wait_gpu(device);
        let v = bytemuck::cast_slice::<u8, f32>(&slice.get_mapped_range())[0];
        b.res_read.unmap();
        v
    }

    /// Accumulated correction q (f64, n cells).
    pub fn download_q(&mut self, pcg: &GpuPcg) -> Vec<f64> {
        let (device, queue) = pcg.device_queue();
        let b = self.bufs.as_ref().unwrap();
        let bytes = (self.n * 8) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("refine q") });
        enc.copy_buffer_to_buffer(&b.q, 0, &b.q_read, 0, bytes);
        queue.submit(Some(enc.finish()));
        let slice = b.q_read.slice(0..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        super::gpu_fluid::wait_gpu(device);
        let out = bytemuck::cast_slice::<u8, f64>(&slice.get_mapped_range()).to_vec();
        b.q_read.unmap();
        out
    }
}
