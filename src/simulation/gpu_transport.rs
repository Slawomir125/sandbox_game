//! Transport zachowawczy gazu na GPU (podkroki MUSCL + ogranicznik), 1:1 z
//! `Grid::transport_conserved`. Wszystkie podkroki w jednym zgłoszeniu,
//! stan w dwóch buforach na zmianę.

use std::num::NonZeroU64;
use std::sync::Arc;

use rayon::prelude::*;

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
    n_dgas: u32,
    n_dcell: u32,
    vy0: u32,
    vy1: u32,
    g: f32,
    n_dtemp: u32,
    n_dheat: u32,
    t_amb: f32,
    sealed: u32,
}

/// Liczba wielkości wyniku na komórkę: 12 gatunków, T, p z równania stanu,
/// p po rozwiązaniu (wejście aux).
pub const NO: usize = 15;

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
    gres: wgpu::Buffer,
    /// Etap prędkości: pola po adwekcji i lepkość turbulentna.
    fu2: wgpu::Buffer,
    fv2: wgpu::Buffer,
    nut: wgpu::Buffer,
    /// Ścianki u, v sprzed adwekcji (punkt linearyzacji członu konwekcyjnego).
    fprev: wgpu::Buffer,
    /// Przewodzenie: T komórek zamkniętych, właściwości, T po przewodzeniu.
    tall: wgpu::Buffer,
    hprop: wgpu::Buffer,
    tnew: wgpu::Buffer,
    bind_ab: Option<wgpu::BindGroup>,
    bind_ba: Option<wgpu::BindGroup>,
    #[allow(dead_code)] // bufory robocze żyjące przez grupy wiązań
    work: (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer),
}

/// Liczba ścianek u i v siatki w×h.
fn nfaces_uv(w: usize, h: usize) -> usize {
    (w + 1) * h + w * (h + 1)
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
    scatter_gas: wgpu::ComputePipeline,
    scatter_cell: wgpu::ComputePipeline,
    store_back: wgpu::ComputePipeline,
    scatter_heat: wgpu::ComputePipeline,
    heat_diffuse: wgpu::ComputePipeline,
    heat_store: wgpu::ComputePipeline,
    advect_faces: wgpu::ComputePipeline,
    nu_smag: wgpu::ComputePipeline,
    visc_walls: wgpu::ComputePipeline,
    spec: wgpu::Buffer,
    bufs: Option<Bufs>,
    /// Bufory różnic (rosną w miarę potrzeby; zmiana → nowe grupy wiązań).
    dgas: wgpu::Buffer,
    dcell: wgpu::Buffer,
    dheat: wgpu::Buffer,
    /// Kopia rekordów przewodzenia na karcie: (T zamkniętej, c, k, wrzenie, htc).
    mirror_heat: Vec<[f32; 5]>,
    /// Kopia tego, co leży na karcie: gaz AoS (13/komórkę) i geometria (4).
    mirror_gas: Vec<f32>,
    mirror_cell: Vec<[f32; 4]>,
    /// `velocity` właśnie wysłał delty, a stan CPU (gaz, T, geometria) się
    /// od tego czasu nie zmienił — `run` pomija ponowne porównanie.
    synced: bool,
    /// Wysłany transport czekający na odczyt: (w, h, bajty, przesunięcie ν_t, kanał mapowania).
    #[allow(clippy::type_complexity)]
    pending: Option<(usize, usize, u64, u64, Arc<std::sync::atomic::AtomicU32>)>,
    /// Przesunięcie T po przewodzeniu w buforze odczytu (gdy ciepło na karcie).
    pending_heat: Option<u64>,
    heat_check: bool,
}

/// Wejście jednego wywołania transportu (z pracą ciśnienia i dyfuzją).
pub struct TransportInput<'a> {
    /// Gatunki [kg/m³ objętości komórki] i T na komórkę (CPU).
    pub gas: &'a [[f32; 12]],
    pub temperature: &'a [f32],
    /// Na komórkę: (ciśnienie po rozwiązaniu, ν_t, czynniki gęstości i
    /// energii rozprężenia — `isentropic::Expansion`). `None` — wypełnione już
    /// na karcie przez moduł ciśnienia (wraz z poprawionymi ściankami).
    pub aux: Option<&'a [[f32; 4]]>,
    pub dt: f32,
    pub d_max: f32,
    pub dx: f32,
    pub w: usize,
    pub h: usize,
    pub ys: usize,
    pub ye: usize,
    /// Na komórkę: (φ_stare, φ, otwarta, przetwarzana).
    pub cell: &'a [[f32; 4]],
    /// Komórki otwarte (gaz w nich jest wysyłany; reszta = 0).
    pub open: &'a [bool],
    pub fu: &'a [f32],
    pub fv: &'a [f32],
    /// Atmosfera wierszy −1..=h, po NQ wielkości.
    pub amb: &'a [f32],
    pub n_sub: usize,
    pub ratio: f32,
    pub present: u32,
    /// Przewodzenie ciepła po transporcie (krok następnego podkroku) na
    /// karcie: na komórkę (T lub −1 — ze stanu gazu, pojemność [J/K] lub < 0
    /// dla gazu otwartego — liczony na karcie, przewodność, T wrzenia lub −1,
    /// htc wrzenia).
    pub heat: Option<&'a [[f32; 5]]>,
    /// Temperatura otoczenia poza światem [K] (przewodzenie).
    pub t_amb: f32,
    /// Brzeg świata jest ścianą (`WorldBoundary::Sealed`).
    pub sealed: bool,
    /// Kontrola (SBX_CHECK_HEAT): przewodzenie policzone, ale nie zapisane
    /// do stanu na karcie (CPU liczy swoje i porównuje).
    pub heat_check: bool,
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
                entry(1, false),
                entry(2, false),
                entry(3, false),
                entry(4, true),
                entry(5, true),
                entry(6, false),
                entry(7, false),
                entry(8, false),
                entry(9, true),
                entry(10, true),
                entry(11, false),
                entry(12, false),
                entry(13, false),
                entry(14, true),
                entry(15, true),
                entry(16, false),
                entry(17, false),
                entry(18, false),
                entry(19, false),
                entry(20, false),
                entry(21, true),
                entry(22, false),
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
        let (scatter_gas, scatter_cell, store_back) = (mk("scatter_gas"), mk("scatter_cell"), mk("store_back"));
        let (scatter_heat, heat_diffuse, heat_store) = (mk("scatter_heat"), mk("heat_diffuse"), mk("heat_store"));
        let (advect_faces, nu_smag, visc_walls) = (mk("advect_faces"), mk("nu_smag"), mk("visc_walls"));
        let mkd = |label: &str| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 1024, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let (dgas, dcell, dheat) = (mkd("t dgas"), mkd("t dcell"), mkd("t dheat"));
        // Tabela gatunków (stała): współczynniki energii i R/M do EOS.
        let mut tab = [[0.0f32; 4]; 12];
        for (k, sp) in crate::simulation::species::ALL_SPECIES.iter().enumerate() {
            let pr = crate::simulation::species::props(*sp);
            let r_spec = if pr.particulate { 0.0 } else { crate::simulation::species::R_UNIVERSAL / pr.molar_mass };
            tab[k] = [(pr.cp_a - r_spec) as f32, (pr.cp_b * 0.5) as f32, r_spec as f32, 0.0];
        }
        let spec = device.create_buffer(&wgpu::BufferDescriptor { label: Some("t spec"), size: 12 * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        queue.write_buffer(&spec, 0, bytemuck::cast_slice(&tab));
        Self { device, queue, layout, faces, limiter, update, load_gas, finish, diffuse, scatter_gas, scatter_cell, store_back, scatter_heat, heat_diffuse, heat_store, advect_faces, nu_smag, visc_walls, spec, bufs: None, dgas, dcell, dheat, mirror_heat: Vec::new(), mirror_gas: Vec::new(), mirror_cell: Vec::new(), synced: false, pending: None, pending_heat: None, heat_check: false }
    }

    fn ensure(&mut self, w: usize, h: usize) {
        if self.bufs.as_ref().is_some_and(|b| b.w == w && b.h == h) {
            return;
        }
        self.bufs = None;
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
        // Wynik + ścianki u, v (≈ 2 wartości na komórkę + brzegi).
        let staging = mk("t staging", (cells * (NO + 4) + w + h + 2) * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let aux = mk("t aux", cells * 16, st);
        let outb = mk("t out", cells * NO * 4, st);
        let gtmp = mk("t gas tmp", cells * 12 * 4, st);
        let gres = mk("t gas resident", cells * NQ * 4, st);
        let fu2 = mk("t fu2", (w + 1) * h * 4, st);
        let fv2 = mk("t fv2", w * (h + 1) * 4, st);
        let nut = mk("t nu_t", cells * 4, st);
        let fprev = mk("t fprev", nfaces_uv(w, h) * 4, st);
        let tall = mk("t heat T", cells * 4, st);
        let hprop = mk("t heat props", cells * 16, st);
        let tnew = mk("t heat T new", cells * 4, st);
        // Nowe bufory na karcie: kopia CPU nieaktualna — pełne wpisanie.
        self.mirror_gas.clear();
        self.mirror_cell.clear();
        self.mirror_heat.clear();
        let old = Bufs { w, h, params, cell, fu, fv, amb, sa, sb, staging, aux, outb, gres, fu2, fv2, nut, fprev, tall, hprop, tnew, bind_ab: None, bind_ba: None, work: (flux, lim, gtmp) };
        self.rebind(old);
    }

    /// Grupy wiązań (oba kierunki ping-pong) dla buforów `b`.
    fn rebind(&mut self, mut b: Bufs) {
        let d = &self.device;
        let bind = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("t bind"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: b.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: b.cell.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b.fu.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: b.fv.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: b.amb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: b.work.0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: b.work.1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: self.spec.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: b.aux.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: b.outb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: b.work.2.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 13, resource: b.gres.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 14, resource: self.dgas.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 15, resource: self.dcell.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 16, resource: b.fu2.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 17, resource: b.fv2.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 18, resource: b.nut.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 19, resource: b.tall.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 20, resource: b.hprop.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 21, resource: self.dheat.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 22, resource: b.tnew.as_entire_binding() },
                ],
            })
        };
        b.bind_ab = Some(bind(&b.sa, &b.sb));
        b.bind_ba = Some(bind(&b.sb, &b.sa));
        self.bufs = Some(b);
    }

    /// Wejście transportu (p, ν_t) i ν_t etapu prędkości — dla modułu ciśnienia.
    /// Ścianki sprzed adwekcji (dla członu konwekcyjnego na karcie).
    pub(crate) fn fprev_buffer(&self) -> &wgpu::Buffer {
        &self.bufs.as_ref().expect("transport buffers").fprev
    }

    pub(crate) fn aux_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        let b = self.bufs.as_ref().expect("transport buffers");
        (&b.aux, &b.nut)
    }

    pub(crate) fn device_queue(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.device, &self.queue)
    }

    /// Bufory współdzielone z modułem ciśnienia: geometria, ścianki u i v,
    /// stan gazu (AoS 13).
    pub(crate) fn shared_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) {
        let b = self.bufs.as_ref().expect("transport buffers");
        (&b.cell, &b.fu, &b.fv, &b.gres)
    }

    /// Różnice stanu gazu (gatunki + T, zero w komórkach zamkniętych)
    /// względem kopii na karcie (aktualizuje kopię).
    fn gas_deltas(&mut self, gas: &[[f32; 12]], temp: &[f32], open: &[bool]) -> (Vec<f32>, usize, usize) {
        // Bloki po BLK komórek: każdy zbiera swoje różnice lokalnie. Komórka
        // ze zmienioną tylko temperaturą (przewodzenie zmienia T prawie
        // wszędzie, skład — tylko przy spalaniu) idzie krótkim rekordem
        // (indeks, T); pozostałe pełnym (indeks, 12 gatunków, T).
        const BLK: usize = 1024;
        let parts: Vec<(Vec<f32>, Vec<f32>)> = self
            .mirror_gas
            .par_chunks_mut(NQ * BLK)
            .enumerate()
            .map(|(blk, ms)| {
                let (mut full, mut tonly) = (Vec::new(), Vec::new());
                for (k, m) in ms.chunks_mut(NQ).enumerate() {
                    let i = blk * BLK + k;
                    let mut want = [0.0f32; NQ];
                    if open[i] {
                        want[..12].copy_from_slice(&gas[i]);
                        want[12] = temp[i];
                    }
                    let species_same = want[..12].iter().zip(m[..12].iter()).all(|(a, b)| a.to_bits() == b.to_bits());
                    if species_same {
                        if want[12].to_bits() != m[12].to_bits() {
                            m[12] = want[12];
                            tonly.push(f32::from_bits(i as u32));
                            tonly.push(want[12]);
                        }
                        continue;
                    }
                    m.copy_from_slice(&want);
                    full.push(f32::from_bits(i as u32));
                    full.extend_from_slice(&want);
                }
                (full, tonly)
            })
            .collect();
        let n_full: usize = parts.iter().map(|p| p.0.len()).sum::<usize>() / (NQ + 1);
        let n_temp: usize = parts.iter().map(|p| p.1.len()).sum::<usize>() / 2;
        let mut out = Vec::with_capacity(n_full * (NQ + 1) + 2 * n_temp);
        for p in &parts {
            out.extend_from_slice(&p.0);
        }
        for p in &parts {
            out.extend_from_slice(&p.1);
        }
        (out, n_full, n_temp)
    }

    /// Różnice rekordów przewodzenia względem kopii na karcie (aktualizuje
    /// kopię): [indeks, T (−1 — ze stanu gazu), c, k, wrzenie, htc].
    fn heat_deltas(&mut self, heat: &[[f32; 5]]) -> Vec<f32> {
        const BLK: usize = 1024;
        if self.mirror_heat.len() != heat.len() {
            self.mirror_heat = vec![[f32::NAN; 5]; heat.len()];
        }
        self.mirror_heat
            .par_chunks_mut(BLK)
            .enumerate()
            .map(|(blk, ms)| {
                let mut v = Vec::new();
                for (k, m) in ms.iter_mut().enumerate() {
                    let i = blk * BLK + k;
                    let want = heat[i];
                    if want.iter().zip(m.iter()).all(|(a, b)| a.to_bits() == b.to_bits()) {
                        continue;
                    }
                    *m = want;
                    v.push(f32::from_bits(i as u32));
                    v.extend_from_slice(&want);
                }
                v
            })
            .collect::<Vec<Vec<f32>>>()
            .concat()
    }

    /// Różnice geometrii względem kopii na karcie (aktualizuje kopię).
    fn cell_deltas(&mut self, cellv: &[[f32; 4]]) -> Vec<f32> {
        const BLK: usize = 1024;
        self
            .mirror_cell
            .par_chunks_mut(BLK)
            .enumerate()
            .map(|(blk, ms)| {
                let mut v = Vec::new();
                for (k, m) in ms.iter_mut().enumerate() {
                    let i = blk * BLK + k;
                    let want = cellv[i];
                    if want.iter().zip(m.iter()).all(|(a, b)| a.to_bits() == b.to_bits()) {
                        continue;
                    }
                    *m = want;
                    v.extend_from_slice(&[f32::from_bits(i as u32), want[0], want[1], want[2], want[3]]);
                }
                v
            })
            .collect::<Vec<Vec<f32>>>()
            .concat()
    }

    /// Powiększa bufor różnic, jeśli trzeba (wtedy odtwarza grupy wiązań).
    fn fit_delta_buffers(&mut self, dg_len: usize, dc_len: usize, dh_len: usize) {
        let mut grown = false;
        for (buf, len, label) in [(&mut self.dgas, dg_len, "t dgas"), (&mut self.dcell, dc_len, "t dcell"), (&mut self.dheat, dh_len, "t dheat")] {
            let bytes = (len * 4) as u64;
            if bytes > buf.size() {
                *buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: bytes.next_power_of_two(), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                grown = true;
            }
        }
        if grown {
            let old = self.bufs.take().unwrap();
            self.rebind(old);
        }
    }

    /// Etap prędkości jednego kroku gazu: adwekcja ścianek (RK2), lepkość
    /// turbulentna, lepkość + grawitacja, zamknięte ścianki = 0. Wiersze
    /// aktywne [y0, y1). Wynik do `fu`, `fv` (w miejscu) i `nu_t` (wiersze
    /// [y0−1, y1+1)).
    #[allow(clippy::too_many_arguments)]
    /// Stan CPU mógł się zmienić od ostatniego `velocity` (nowy krok) —
    /// następny `run` porówna stan z kopią na karcie.
    pub fn invalidate_sync(&mut self) {
        self.synced = false;
    }

    /// Etap prędkości na karcie (adwekcja, lepkość, ścianki) — bez odczytu:
    /// wynik zostaje w buforach (człon konwekcyjny i składanie układu też na
    /// karcie); `read_velocity`, gdy CPU go potrzebuje.
    #[allow(clippy::too_many_arguments)]
    pub fn velocity(&mut self, w: usize, h: usize, gas: (&[[f32; 12]], &[f32], &[bool]), cell: &[[f32; 4]], y0: usize, y1: usize, dt: f32, dx: f32, g: f32, sealed: bool, fu: &[f32], fv: &[f32]) {
        self.ensure(w, h);
        if self.mirror_cell.len() != w * h {
            self.mirror_gas = vec![f32::NAN; w * h * NQ];
            self.mirror_cell = vec![[f32::NAN; 4]; w * h];
        }
        // Stan gazu na karcie aktualny już na początku kroku (spalanie i
        // ciepło zmieniły go na CPU) — potrzebny równaniu stanu na GPU.
        let (dg, n_dgas, n_dtemp) = self.gas_deltas(gas.0, gas.1, gas.2);
        let dc = self.cell_deltas(cell);
        self.synced = true;
        self.fit_delta_buffers(dg.len(), dc.len(), 0);
        let b = self.bufs.as_ref().unwrap();
        let n_dcell = dc.len() / 5;
        let p = Params {
            w: w as u32,
            h: h as u32,
            ys: 0,
            ye: 0,
            ratio: 0.0,
            present: 0,
            nu: ((w + 1) * h) as u32,
            nv: (w * (h + 1)) as u32,
            dt,
            d_max: 0.2 * dx * dx / dt,
            dx,
            n_dgas: n_dgas as u32,
            n_dcell: n_dcell as u32,
            vy0: y0 as u32,
            vy1: y1 as u32,
            g,
            n_dtemp: n_dtemp as u32,
            n_dheat: 0,
            t_amb: 0.0,
            sealed: sealed as u32,
        };
        self.queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&p));
        if !dc.is_empty() {
            self.queue.write_buffer(&self.dcell, 0, bytemuck::cast_slice(&dc));
        }
        if !dg.is_empty() {
            self.queue.write_buffer(&self.dgas, 0, bytemuck::cast_slice(&dg));
        }
        self.queue.write_buffer(&b.fu, 0, bytemuck::cast_slice(fu));
        self.queue.write_buffer(&b.fv, 0, bytemuck::cast_slice(fv));
        let gf = (((w + 1) * h + w * (h + 1)) as u32).div_ceil(WG);
        let gc = ((w * h) as u32).div_ceil(WG);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_velocity") });
        let (nub, nvb) = (((w + 1) * h * 4) as u64, (w * (h + 1) * 4) as u64);
        enc.copy_buffer_to_buffer(&b.fu, 0, &b.fprev, 0, nub);
        enc.copy_buffer_to_buffer(&b.fv, 0, &b.fprev, nub, nvb);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("velocity"), timestamp_writes: None });
            pass.set_bind_group(0, b.bind_ab.as_ref().unwrap(), &[]);
            if n_dcell > 0 {
                pass.set_pipeline(&self.scatter_cell);
                pass.dispatch_workgroups((n_dcell as u32).div_ceil(WG), 1, 1);
            }
            if n_dgas + n_dtemp > 0 {
                pass.set_pipeline(&self.scatter_gas);
                pass.dispatch_workgroups(((n_dgas + n_dtemp) as u32).div_ceil(WG), 1, 1);
            }
            pass.set_pipeline(&self.advect_faces);
            pass.dispatch_workgroups(gf, 1, 1);
            pass.set_pipeline(&self.nu_smag);
            pass.dispatch_workgroups(gc, 1, 1);
            pass.set_pipeline(&self.visc_walls);
            pass.dispatch_workgroups(gf, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Odczyt wyniku etapu prędkości (ścianki u*, v* i ν_t w wierszach
    /// [y0−1, y1+1)) — gdy dalszy krok liczy CPU.
    pub fn read_velocity(&mut self, w: usize, h: usize, y0: usize, y1: usize, fu: &mut [f32], fv: &mut [f32], nu_t: &mut [f32]) {
        let b = self.bufs.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read velocity") });
        let (nub, nvb, ncb) = (((w + 1) * h * 4) as u64, (w * (h + 1) * 4) as u64, (w * h * 4) as u64);
        enc.copy_buffer_to_buffer(&b.fu, 0, &b.staging, 0, nub);
        enc.copy_buffer_to_buffer(&b.fv, 0, &b.staging, nub, nvb);
        enc.copy_buffer_to_buffer(&b.nut, 0, &b.staging, nub + nvb, ncb);
        self.queue.submit(Some(enc.finish()));
        let total = nub + nvb + ncb;
        let slice = b.staging.slice(..total);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        super::gpu_fluid::wait_gpu_at(&self.device, 0);
        {
            let data = slice.get_mapped_range();
            let all: &[f32] = bytemuck::cast_slice(&data);
            let (nu_n, nv_n) = ((w + 1) * h, w * (h + 1));
            fu.copy_from_slice(&all[..nu_n]);
            fv.copy_from_slice(&all[nu_n..nu_n + nv_n]);
            let ys = y0.saturating_sub(1);
            let ye = (y1 + 1).min(h);
            nu_t[ys * w..ye * w].copy_from_slice(&all[nu_n + nv_n + ys * w..nu_n + nv_n + ye * w]);
        }
        b.staging.unmap();
    }

    /// `n_sub` podkroków transportu, praca ciśnienia i dyfuzja gatunków —
    /// wysyłane przez `submit`, wynik (AoS w·h·NO: gatunki, T, p, p po
    /// rozwiązaniu — dla komórek otwartych w wierszach [ys, ye)) przez `finish`.
    /// Pierwsza połowa:: delty, podkroki transportu i kopia wyniku do
    /// bufora odczytu (mapowanie zlecone).
    pub fn submit(&mut self, inp: &TransportInput, want_faces: bool, want_nut: bool) {
        let (w, h) = (inp.w, inp.h);
        self.ensure(w, h);
        // Różnice względem stanu na karcie (CPU zmienia zwykle kilka-kilkanaście
        // procent komórek między krokami — reszta już tam jest).
        let n = w * h;
        let full = self.mirror_gas.len() != n * NQ;
        if full {
            self.mirror_gas = vec![f32::NAN; n * NQ];
            self.mirror_cell = vec![[f32::NAN; 4]; n];
        }
        let (gas, temp, open, cellv) = (inp.gas, inp.temperature, inp.open, inp.cell);
        let ((dg, n_dgas, n_dtemp), dc) = if std::mem::take(&mut self.synced) && !full { ((Vec::new(), 0, 0), Vec::new()) } else { (self.gas_deltas(gas, temp, open), self.cell_deltas(cellv)) };
        let n_dcell = dc.len() / 5;
        let dh = match inp.heat {
            Some(heat) => self.heat_deltas(heat),
            None => Vec::new(),
        };
        let n_dheat = dh.len() / 6;
        self.fit_delta_buffers(dg.len(), dc.len(), dh.len());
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
            n_dgas: n_dgas as u32,
            n_dcell: n_dcell as u32,
            vy0: 0,
            vy1: 0,
            g: 0.0,
            n_dtemp: n_dtemp as u32,
            n_dheat: n_dheat as u32,
            t_amb: inp.t_amb,
            sealed: inp.sealed as u32,
        };
        self.queue.write_buffer(&b.params, 0, bytemuck::bytes_of(&p));
        if !dh.is_empty() {
            self.queue.write_buffer(&self.dheat, 0, bytemuck::cast_slice(&dh));
        }
        if !dg.is_empty() {
            self.queue.write_buffer(&self.dgas, 0, bytemuck::cast_slice(&dg));
        }
        if !dc.is_empty() {
            self.queue.write_buffer(&self.dcell, 0, bytemuck::cast_slice(&dc));
        }
        if let Some(aux) = inp.aux {
            self.queue.write_buffer(&b.fu, 0, bytemuck::cast_slice(inp.fu));
            self.queue.write_buffer(&b.fv, 0, bytemuck::cast_slice(inp.fv));
            self.queue.write_buffer(&b.aux, 0, bytemuck::cast_slice(aux));
        }
        self.queue.write_buffer(&b.amb, 0, bytemuck::cast_slice(inp.amb));
        let gf = (((w + 1) * h + w * (h + 1)) as u32).div_ceil(WG);
        let gc = ((w * h) as u32).div_ceil(WG);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gpu_transport") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("transport"), timestamp_writes: None });
            pass.set_bind_group(0, b.bind_ba.as_ref().unwrap(), &[]);
            if n_dgas + n_dtemp > 0 {
                pass.set_pipeline(&self.scatter_gas);
                pass.dispatch_workgroups(((n_dgas + n_dtemp) as u32).div_ceil(WG), 1, 1);
            }
            if n_dcell > 0 {
                pass.set_pipeline(&self.scatter_cell);
                pass.dispatch_workgroups((n_dcell as u32).div_ceil(WG), 1, 1);
            }
            pass.set_pipeline(&self.load_gas);
            pass.dispatch_workgroups(gc, 1, 1);
            for sub in 0..inp.n_sub {
                let bg = if sub.is_multiple_of(2) { b.bind_ab.as_ref().unwrap() } else { b.bind_ba.as_ref().unwrap() };
                pass.set_bind_group(0, bg, &[]);
                pass.set_pipeline(&self.faces);
                pass.dispatch_workgroups(gf, 1, 1);
                pass.set_pipeline(&self.limiter);
                pass.dispatch_workgroups(gc, 1, 1);
                pass.set_pipeline(&self.update);
                pass.dispatch_workgroups(gc, 1, 1);
            }
            // Wynik w sa przy parzystej liczbie podkroków (src grupy ab).
            pass.set_bind_group(0, if inp.n_sub.is_multiple_of(2) { b.bind_ab.as_ref().unwrap() } else { b.bind_ba.as_ref().unwrap() }, &[]);
            pass.set_pipeline(&self.finish);
            pass.dispatch_workgroups(gc, 1, 1);
            pass.set_pipeline(&self.diffuse);
            pass.dispatch_workgroups(gc, 1, 1);
            pass.set_pipeline(&self.store_back);
            pass.dispatch_workgroups(gc, 1, 1);
            if inp.heat.is_some() {
                if n_dheat > 0 {
                    pass.set_pipeline(&self.scatter_heat);
                    pass.dispatch_workgroups((n_dheat as u32).div_ceil(WG), 1, 1);
                }
                pass.set_pipeline(&self.heat_diffuse);
                pass.dispatch_workgroups(gc, 1, 1);
                if !inp.heat_check {
                    pass.set_pipeline(&self.heat_store);
                    pass.dispatch_workgroups(gc, 1, 1);
                }
            }
        }
        let bytes = (w * h * NO * 4) as u64;
        enc.copy_buffer_to_buffer(&b.outb, 0, &b.staging, 0, bytes);
        let (nub, nvb) = (((w + 1) * h * 4) as u64, (w * (h + 1) * 4) as u64);
        let mut total = if want_faces {
            enc.copy_buffer_to_buffer(&b.fu, 0, &b.staging, bytes, nub);
            enc.copy_buffer_to_buffer(&b.fv, 0, &b.staging, bytes + nub, nvb);
            bytes + nub + nvb
        } else {
            bytes
        };
        let nut_at = total;
        if want_nut {
            let ncb = (w * h * 4) as u64;
            enc.copy_buffer_to_buffer(&b.nut, 0, &b.staging, total, ncb);
            total += ncb;
        }
        self.pending_heat = None;
        self.heat_check = inp.heat_check;
        if inp.heat.is_some() {
            let ncb = (w * h * 4) as u64;
            enc.copy_buffer_to_buffer(&b.tnew, 0, &b.staging, total, ncb);
            self.pending_heat = Some(total);
            total += ncb;
        }
        self.queue.submit(Some(enc.finish()));
        let slice = b.staging.slice(..total);
        // Stan mapowania: 0 — w toku, 1 — gotowe, 2 — błąd.
        let st = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let st2 = st.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            st2.store(if r.is_ok() { 1 } else { 2 }, std::sync::atomic::Ordering::Release);
        });
        self.pending = Some((w, h, total, nut_at, st));
    }

    /// Druga połowa: czeka na wynik i oddaje go (`consume` dostaje
    /// AoS w·h·NO wprost ze zmapowanego bufora), ścianki i ν_t do wyjść,
    /// kopia CPU stanu na karcie.
    #[allow(clippy::type_complexity)]
    pub fn finish(&mut self, open: &[bool], ys: usize, ye: usize, faces_out: Option<(&mut [f32], &mut [f32])>, nut_out: Option<(&mut [f32], usize, usize)>, heat_out: Option<&mut [f32]>, consume: impl FnOnce(&[f32])) {
        let Some((w, h, total, nut_at, st)) = self.pending.take() else { return };
        let heat_at = self.pending_heat.take();
        let b = self.bufs.as_ref().unwrap();
        let slice = b.staging.slice(..total);
        super::gpu_fluid::wait_gpu_at(&self.device, 2);
        if st.load(std::sync::atomic::Ordering::Acquire) == 1 {
            let data = slice.get_mapped_range();
            let all: &[f32] = bytemuck::cast_slice(&data);
            let res = &all[..w * h * NO];
            consume(res);
            if let Some((fu, fv)) = faces_out {
                let o = w * h * NO;
                fu.copy_from_slice(&all[o..o + (w + 1) * h]);
                fv.copy_from_slice(&all[o + (w + 1) * h..o + (w + 1) * h + w * (h + 1)]);
            }
            if let Some((nu_t, y0, y1)) = nut_out {
                // ν_t z etapu prędkości (wiersze jak w `read_velocity`).
                let o = nut_at as usize / 4;
                let ys = y0.saturating_sub(1);
                let ye = (y1 + 1).min(h);
                nu_t[ys * w..ye * w].copy_from_slice(&all[o + ys * w..o + ye * w]);
            }
            if let (Some(t_out), Some(at)) = (heat_out, heat_at) {
                // T po przewodzeniu w wierszach (komórki otwarte — też w
                // wyniku transportu); kopia T komórek zamkniętych na karcie.
                let o = at as usize / 4;
                let tn = &all[o + ys * w..o + ye * w];
                t_out[ys * w..ye * w].copy_from_slice(tn);
                if self.mirror_heat.len() == w * h && !self.heat_check {
                    self.mirror_heat[ys * w..ye * w].par_iter_mut().zip(tn.par_iter()).enumerate().for_each(|(k, (m, &t))| {
                        // heat_store pisze tall tylko w komórkach zamkniętych.
                        if !open[ys * w + k] {
                            m[0] = t;
                        }
                    });
                }
            }
            // Kopia CPU tego, co store_back zostawił na karcie.
            self.mirror_gas[ys * w * NQ..ye * w * NQ].par_chunks_mut(NQ).enumerate().for_each(|(k, m)| {
                let i = ys * w + k;
                if open[i] {
                    m.copy_from_slice(&res[i * NO..i * NO + NQ]);
                }
            });
        }
        b.staging.unmap();
    }
}
