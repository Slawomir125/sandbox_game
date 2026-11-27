//! Wspólne urządzenie GPU dla solvera gazu: rozwiązanie ciśnienia
//! (`gpu_pcg`) i transport (`gpu_transport`). Brak odpowiedniej karty →
//! None i cała fizyka liczy się na CPU.

use std::sync::Arc;

use super::gpu_pcg::GpuPcg;
use super::gpu_pressure::GpuPressure;
use super::gpu_refine::GpuRefine;
use super::gpu_transport::GpuTransport;

/// Czas [ns] i liczba blokujących oczekiwań CPU na kartę (profilowanie).
pub(crate) static GPU_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static GPU_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `device.poll(Wait)` z pomiarem czasu oczekiwania.
pub(crate) fn wait_gpu(device: &wgpu::Device) {
    wait_gpu_at(device, 3);
}

/// Czas oczekiwania [ns] wg miejsca: 0 prędkości (velocity), 1 skalary
/// solvera ciśnienia, 2 wynik transportu, 3 inne.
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
    /// Poprawianie w f64 na karcie (None — karta bez `SHADER_F64`; wtedy
    /// rundy poprawiania liczy CPU).
    pub refine: Option<GpuRefine>,
    /// Równanie stanu i składanie układu na karcie (f64).
    pub pressure: Option<GpuPressure>,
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
        // Poprawianie f64 na karcie: domyślnie wyłączone — dopóki macierz i
        // reszta powstają na CPU, ich wysyłka (~12 ms/tick na scenie silnika)
        // kosztuje więcej, niż oszczędzają rundy (zmierzone). Opłaci się,
        // gdy składanie i korekta prędkości będą na GPU.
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
