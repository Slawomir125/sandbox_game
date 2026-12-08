//! Shared GPU device for the gas solver: pressure solve (`gpu_pcg`) and
//! transport (`gpu_transport`). No suitable card → None, and all physics runs
//! on the CPU.

use std::sync::Arc;

use super::gpu_pcg::GpuPcg;
use super::gpu_pressure::GpuPressure;
use super::gpu_refine::GpuRefine;
use super::gpu_transport::GpuTransport;

/// Time [ns] and count of blocking CPU waits on the card (profiling).
pub(crate) static GPU_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static GPU_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `device.poll(Wait)` with a measurement of the wait time.
pub(crate) fn wait_gpu(device: &wgpu::Device) {
    wait_gpu_at(device, 3);
}

/// Wait time [ns] by place: 0 velocities, 1 pressure solver scalars,
/// 2 transport result, 3 other.
pub(crate) static GPU_WAIT_SITE_NS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn wait_gpu_at(device: &wgpu::Device, site: usize) {
    let t = std::time::Instant::now();
    device.poll(wgpu::Maintain::Wait);
    let ns = t.elapsed().as_nanos() as u64;
    GPU_WAIT_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    GPU_WAIT_SITE_NS[site].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    GPU_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub struct GpuFluid {
    pub pcg: GpuPcg,
    pub transport: GpuTransport,
    /// f64 refinement on the card (None: card without `SHADER_F64`; then the CPU
    /// runs the refinement rounds).
    pub refine: Option<GpuRefine>,
    /// Equation of state and system assembly on the card (f64).
    pub pressure: Option<GpuPressure>,
    pub adapter_name: String,
}

/// wgpu device on the high-performance card (no window surface).
pub fn request_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)> {
    request_device_with(wgpu::Features::empty())
}

/// Like `request_device`, with extra features (e.g. timestamps for
/// profiling); None when the card lacks them.
pub fn request_device_with(features: wgpu::Features) -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..Default::default() });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu || !adapter.features().contains(features) {
            return None;
        }
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor { label: Some("gpu_fluid"), required_features: features, required_limits: adapter.limits() },
                None,
            )
            .await
            .ok()?;
        Some((Arc::new(device), Arc::new(queue), info.name))
    })
}

impl GpuFluid {
    pub fn new() -> Option<Self> {
        let (device, queue, name, f64_ok) = match request_device_with(wgpu::Features::SHADER_F64) {
            Some((d, q, n)) => (d, q, n, true),
            None => {
                let (d, q, n) = request_device()?;
                (d, q, n, false)
            }
        };
        // f64 refinement on the card is off by default: while the matrix and residual
        // are built on the CPU, uploading them (~12 ms/tick on the engine scene) costs
        // more than the rounds save (measured). It pays off once assembly and the
        // velocity correction are on the GPU.
        let refine = (f64_ok && std::env::var_os("SBX_GPU_REFINE").is_some()).then(|| GpuRefine::new(&device));
        let pressure = f64_ok.then(|| GpuPressure::new(&device, &queue));
        Some(Self {
            pressure,
            pcg: GpuPcg::with_device(device.clone(), queue.clone(), name.clone()),
            transport: GpuTransport::with_device(device, queue),
            refine,
            adapter_name: name,
        })
    }
}

#[cfg(test)]
mod probe {
    #[test]
    #[ignore]
    fn probe_adapter_features() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..Default::default() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None })).unwrap();
        let f = adapter.features();
        println!("{} f64={} timestamp={} inside_passes={}", adapter.get_info().name, f.contains(wgpu::Features::SHADER_F64), f.contains(wgpu::Features::TIMESTAMP_QUERY), f.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES));
    }
}
