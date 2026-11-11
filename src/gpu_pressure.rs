//! Faza 4 (TODO): most między `Grid::step_pressure_gpu` (world/grid.rs,
//! przetestowane na CPU — patrz test `project_with_external_jacobi_matches_project_...`)
//! a rzeczywistym dispatchem na GPU (`gpu_pressure.wgsl`).
//!
//! **STATUS (zaktualizowany po pierwszym realnym uruchomieniu):** matematyka
//! jest ZWERYFIKOWANA — tryb porównania (`I` w main.rs) potwierdził zgodność
//! GPU z CPU co do ~1e-6 Pa. Problemem NIE jest poprawność, tylko wydajność:
//! pierwsza wersja blokowała CPU (`device.poll(Maintain::Wait)`) od razu po
//! wysłaniu pracy do GPU, więc oba procesory czekały na siebie NAWZAJEM
//! zamiast nakładać się w czasie (zgłoszone: CPU 50%/GPU 20%, a mimo to
//! lagi — klasyczny objaw wymuszonej serializacji, nie braku mocy).
//!
//! Naprawione potokowaniem z JEDNYM tickiem opóźnienia: `solve()` zwraca
//! wynik z POPRZEDNIEGO wywołania (na który GPU miał czas od poprzedniego
//! ticku), a dopiero potem wysyła nowe dane i wraca natychmiast, bez
//! czekania. Realny koszt oczekiwania nie znika (GPU wciąż musi skończyć
//! swoją pracę), ale przestaje wymuszać zerowy nakładanie się z resztą
//! pracy CPU w tym samym ticku. Kompromis: korekcja prędkości w danym
//! ticku używa ciśnienia sprzed jednego ticku, nie bieżącego — przy 60Hz i
//! fizyce, która i tak jest pełna podobnych przybliżeń (patrz reszta tego
//! silnika), to nieodczuwalne.

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuParams {
    width: u32,
    height: u32,
    coeff: f32,
    _pad: u32,
}

/// Dane jednego wysłanego, jeszcze nieodebranego zlecenia — trzymane, żeby
/// `parity_check` mogło porównać wynik GPU z CPU na TYCH SAMYCH danych
/// wejściowych, którymi GPU faktycznie liczyło (nie z danymi z ticku, w
/// którym wynik zostaje odebrany — to byłoby porównanie jabłek z
/// gruszkami, patrz komentarz modułu o potokowaniu).
struct PendingSolve {
    receiver: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    divergence: Vec<f32>,
    cell_kind: Vec<u8>,
    initial_pressure: Vec<f32>,
    width: usize,
    height: usize,
    coeff: f32,
}

pub struct GpuPressureSolver {
    pipeline: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    divergence_buf: wgpu::Buffer,
    cell_kind_buf: wgpu::Buffer,
    pressure_a: wgpu::Buffer,
    pressure_b: wgpu::Buffer,
    staging: wgpu::Buffer,
    bind_group_ab: wgpu::BindGroup, // czyta z A, pisze do B
    bind_group_ba: wgpu::BindGroup, // czyta z B, pisze do A
    width: usize,
    height: usize,
    cell_count: usize,
    /// Patrz `PendingSolve` i komentarz modułu o potokowaniu — `None` tylko
    /// przy pierwszym wywołaniu `solve()` w życiu tego solvera.
    pending: Option<PendingSolve>,
}

impl GpuPressureSolver {
    /// Tworzy WSZYSTKIE zasoby GPU raz, dla ustalonego rozmiaru świata
    /// (WORLD_W×WORLD_H w main.rs się nie zmienia w trakcie działania gry).
    /// Wołane LENIWIE (dopiero przy pierwszym włączeniu trybu GPU przez
    /// użytkownika, nie przy starcie gry) — patrz main.rs: jeśli
    /// `create_shader_module`/`create_compute_pipeline` tu panikuje przez
    /// błąd w WGSL, niech zepsuje TYLKO moment włączenia eksperymentalnej
    /// funkcji, nie każde uruchomienie gry.
    pub fn new(device: &wgpu::Device, width: usize, height: usize) -> Self {
        let cell_count = width * height;
        let byte_len = (cell_count * std::mem::size_of::<f32>()) as u64;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_pressure_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_pressure.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_pressure_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_pressure_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_pressure_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "jacobi_iteration",
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_pressure_params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let divergence_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_pressure_divergence"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cell_kind_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_pressure_cell_kind"),
            size: (cell_count * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pressure_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_pressure_a"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pressure_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_pressure_b"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_pressure_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_bind_group = |label: &str, in_buf: &wgpu::Buffer, out_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: divergence_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cell_kind_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: in_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                ],
            })
        };
        let bind_group_ab = make_bind_group("gpu_pressure_bg_ab", &pressure_a, &pressure_b);
        let bind_group_ba = make_bind_group("gpu_pressure_bg_ba", &pressure_b, &pressure_a);

        Self {
            pipeline,
            params_buf,
            divergence_buf,
            cell_kind_buf,
            pressure_a,
            pressure_b,
            staging,
            bind_group_ab,
            bind_group_ba,
            width,
            height,
            cell_count,
            pending: None,
        }
    }

    /// Odpowiednik kontraktu `Grid::cpu_reference_jacobi_solve` — patrz
    /// dokumentacja `project_with_external_jacobi` w world/grid.rs.
    ///
    /// POTOKOWANE (patrz komentarz modułu): zwraca wynik z POPRZEDNIEGO
    /// wywołania (dla `parity_check` porównywany z CPU na TYCH SAMYCH,
    /// zapamiętanych danych — nie z bieżącymi argumentami), a dopiero potem
    /// wysyła BIEŻĄCE dane do GPU i wraca, nie czekając na nie. Pierwsze
    /// wywołanie w życiu solvera nie ma jeszcze niczego do odebrania — zwraca
    /// `initial_pressure` bez zmian (jeden tick nieskonwergowanego ciśnienia
    /// przy starcie, samo się naprawia w kolejnym ticku).
    pub fn solve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        divergence: &[f32],
        cell_kind: &[u8],
        initial_pressure: &[f32],
        width: usize,
        height: usize,
        coeff: f32,
        parity_check: bool,
    ) -> Vec<f32> {
        assert_eq!(width, self.width, "GpuPressureSolver zbudowany dla innej szerokości świata");
        assert_eq!(height, self.height, "GpuPressureSolver zbudowany dla innej wysokości świata");
        assert_eq!(divergence.len(), self.cell_count);
        assert_eq!(cell_kind.len(), self.cell_count);
        assert_eq!(initial_pressure.len(), self.cell_count);

        // 1) Odbierz wynik POPRZEDNIEGO zlecenia, jeśli jakieś jest w drodze.
        //    Blokowanie tu wciąż istnieje (GPU musi faktycznie skończyć), ale
        //    od momentu wysłania (poprzednie wywołanie solve()) do TEGO
        //    miejsca minęła cała reszta ticku po stronie CPU — więc w
        //    typowym przypadku GPU już dawno skończyło i `recv()` wraca
        //    natychmiast, zamiast wymuszać zero-nakładania jak poprzednio.
        let result = if let Some(pending) = self.pending.take() {
            device.poll(wgpu::Maintain::Wait);
            pending.receiver.recv()
                .expect("kanał odczytu bufora GPU zamknięty niespodziewanie")
                .expect("mapowanie bufora wynikowego GPU nie powiodło się");

            let data = self.staging.slice(..).get_mapped_range();
            let gpu_result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
            drop(data);
            self.staging.unmap();

            if parity_check {
                let cpu_result = crate::world::grid::Grid::cpu_reference_jacobi_solve(
                    &pending.divergence, &pending.cell_kind, &pending.initial_pressure,
                    pending.width, pending.height, pending.coeff,
                );
                let max_diff = gpu_result.iter().zip(cpu_result.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                if max_diff > 1e-2 {
                    eprintln!(
                        "[GPU PARITY WARNING] GPU/CPU rozjazd ciśnienia: {max_diff:.4} Pa \
                         — solver GPU prawdopodobnie ma błąd, patrz gpu_pressure.wgsl"
                    );
                } else {
                    println!("[GPU parity] OK, maks. różnica {max_diff:.6} Pa");
                }
            }
            gpu_result
        } else {
            initial_pressure.to_vec()
        };

        // 2) Wystrzel BIEŻĄCE dane, nie czekając na wynik — odbierze go
        //    NASTĘPNE wywołanie solve() (patrz punkt 1 powyżej).
        let params = GpuParams { width: width as u32, height: height as u32, coeff, _pad: 0 };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.divergence_buf, 0, bytemuck::cast_slice(divergence));
        let cell_kind_u32: Vec<u32> = cell_kind.iter().map(|&k| k as u32).collect();
        queue.write_buffer(&self.cell_kind_buf, 0, bytemuck::cast_slice(&cell_kind_u32));
        queue.write_buffer(&self.pressure_a, 0, bytemuck::cast_slice(initial_pressure));

        let iterations = crate::simulation::pressure::JACOBI_ITERATIONS;
        let workgroups_x = (width as u32 + 7) / 8;
        let workgroups_y = (height as u32 + 7) / 8;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_pressure_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_pressure_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            for iter in 0..iterations {
                let bind_group = if iter % 2 == 0 { &self.bind_group_ab } else { &self.bind_group_ba };
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
            }
        }
        // Po `iterations` iteracjach (parzyste JACOBI_ITERATIONS=20 -> ostatni
        // zapis przy iter=19, nieparzysty index -> bind_group_ba -> wynik w A).
        let result_buf = if iterations % 2 == 0 { &self.pressure_a } else { &self.pressure_b };
        let byte_len = (self.cell_count * std::mem::size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(result_buf, 0, &self.staging, 0, byte_len);
        queue.submit(std::iter::once(encoder.finish()));

        let slice = self.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        // BRAK czekania tutaj — to jest cała naprawa. `pending` przechowuje
        // wszystko potrzebne, żeby NASTĘPNE wywołanie mogło to odebrać i
        // (jeśli parity_check) porównać z CPU na tych samych danych.
        self.pending = Some(PendingSolve {
            receiver: rx,
            divergence: divergence.to_vec(),
            cell_kind: cell_kind.to_vec(),
            initial_pressure: initial_pressure.to_vec(),
            width,
            height,
            coeff,
        });

        result
    }
}
