//! Wspólne urządzenie GPU dla solvera gazu: rozwiązanie ciśnienia
//! (`gpu_pcg`) i transport (`gpu_transport`). Brak odpowiedniej karty →
//! None i cała fizyka liczy się na CPU.

use std::sync::Arc;

use super::gpu_pcg::GpuPcg;
use super::gpu_transport::GpuTransport;

pub struct GpuFluid {
    pub pcg: GpuPcg,
    pub transport: GpuTransport,
    pub adapter_name: String,
}

/// Urządzenie wgpu na karcie o wysokiej wydajności (bez powierzchni okna).
pub fn request_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)> {
    request_device_with(wgpu::Features::empty())
}

/// Jak `request_device`, z dodatkowymi cechami (np. znaczniki czasu do
/// profilowania); None, gdy karta ich nie ma.
pub fn request_device_with(features: wgpu::Features) -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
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
        let (device, queue, name) = request_device()?;
        Some(Self {
            pcg: GpuPcg::with_device(device.clone(), queue.clone(), name.clone()),
            transport: GpuTransport::with_device(device, queue),
            adapter_name: name,
        })
    }
}

#[cfg(test)]
mod probe {
    #[test]
    #[ignore]
    fn probe_adapter_features() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: None })).unwrap();
        let f = adapter.features();
        println!("{} f64={} timestamp={} inside_passes={}", adapter.get_info().name, f.contains(wgpu::Features::SHADER_F64), f.contains(wgpu::Features::TIMESTAMP_QUERY), f.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES));
    }
}
