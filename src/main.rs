mod gpu_pressure;
mod materials;
mod simulation;
mod world;
mod gpu;
mod tools;
mod ui;

use std::sync::Arc;
use std::time::Instant;

use winit::{
    dpi::PhysicalPosition,
    event::{ElementState, Event, MouseButton, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::WindowBuilder,
};

use materials::Material;
use materials::SubstanceId;
use simulation::falling_body::FallingBodyCellSpec;
use world::grid::Grid;

use gpu::*;
use tools::*;
use ui::*;

/// Rozmiar CAŁEGO świata w komórkach — teraz wyraźnie większy niż to, co
/// mieści się na ekranie naraz (duże płótno + kamera). Prawdziwie
/// nieskończone/dynamicznie ładowane płótno wymagałoby chunkowania — to
/// dosłownie treść kroku 9 (optymalizacja), więc na razie duży, ALE
/// skończony świat jako praktyczny krok pośredni, nie udawane "nieskończone".
const WORLD_W: usize = 480;
const WORLD_H: usize = 270;

/// Ile komórek świata mieści się na ekranie naraz — to jest rozmiar tekstury
/// i bufora RGBA, niezależny od WORLD_W/H. Kamera (camera_x/camera_y w main())
/// przesuwa, KTÓRY fragment świata renderujemy tym samym oknem.
const VIEWPORT_W: usize = 240;
const VIEWPORT_H: usize = 135;

/// Krok symulacji jest stały i niezależny od klatek renderu (accumulator pattern).
/// To ta sama zasada, którą docelowo będzie używać sub-krokowanie chemii/entalpii —
/// tu na razie napędza tylko grawitację, ale szkielet zostaje ten sam.
const SIM_HZ: f64 = 60.0;
const SIM_DT: f64 = 1.0 / SIM_HZ;
/// Maksymalna liczba ticków fizyki liczonych w jednej klatce (patrz pętla
/// w `RedrawRequested`). Przy wolniejszej fizyce gra zwalnia zamiast zamarzać.
const MAX_TICKS_PER_FRAME: u32 = 4;

/// Temperatura "iskry" narzucanej pędzlem grzewczym (PPM) — powyżej progu
/// zapłonu drewna (600K), więc trafienie w drewno faktycznie je zapala.
const SPARK_TEMPERATURE: f32 = 1400.0;

/// Parametry impulsu fali uderzeniowej (środkowy przycisk myszy). Promień
/// niezależny od promienia pędzla malowania — wybuch to inna skala niż
/// stawianie pojedynczych komórek materiału.
const SHOCKWAVE_RADIUS_CELLS: isize = 14;
const SHOCKWAVE_PEAK_VELOCITY_M_S: f32 = 8000.0;

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().unwrap();
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("sandbox — krok 8+: kamera, menu, nowe materiały")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0))
            .build(&event_loop)
            .unwrap(),
    );

    let mut gpu = pollster::block_on(GpuState::new(window.clone()));

    let mut grid = Grid::new(WORLD_W, WORLD_H);
    for x in 0..WORLD_W {
        grid.set_material(x, WORLD_H - 1, Material::Wall);
    }

    // Zautomatyzowana bimbrownia w lewym dolnym rogu (test integracyjny, krok 8)
    const STILL_X: usize = 20;
    const STILL_Y: usize = WORLD_H - 4;
    for dx in 0..6 {
        grid.set_material(STILL_X + dx, STILL_Y, Material::Wall);
    }
    grid.paint_liquid_mixture(
        (STILL_X + 3) as isize,
        (STILL_Y - 1) as isize,
        2,
        materials::composition::binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol),
    );
    grid.add_automation_rule(simulation::automation::AutomationRule {
        sensor: simulation::automation::Sensor::Temperature { x: STILL_X + 3, y: STILL_Y - 1 },
        threshold: 368.0,
        mode: simulation::automation::ThresholdMode::ActivateBelow,
        actuator: simulation::automation::Actuator::Heater {
            x: STILL_X + 3,
            y: STILL_Y - 1,
            radius: 2,
            power_watts: 6000.0,
        },
    });

    // Bufor widoku (nie całego świata) — VIEWPORT_W × VIEWPORT_H komórek.
    let mut rgba_buf = vec![0u8; VIEWPORT_W * VIEWPORT_H * 4];

    let mut brush = Brush { paint: PaintKind::Material(Material::Sand), radius: 3, pump_dir: 0 };
    let mut mouse_down = false;
    let mut heat_brush_down = false;
    let mut cursor_pos = PhysicalPosition::new(0.0f64, 0.0f64);
    // Kamera w jednostkach komórek świata — przesunięcie lewego górnego rogu
    // widocznego obszaru względem (0,0) świata.
    let mut cam_x: isize = 0;
    let mut cam_y: isize = 0;
    // Który suwak jest aktualnie przeciągany (Some(index)) — potrzebne, żeby
    // ruch myszy między klatkamipodczas trzymania LPM na suwaku nadal go
    // aktualizował, nawet jeśli kursor lekko wyjdzie poza tor.
    let mut dragging_slider: Option<usize> = None;
    let mut sim_speed = 1.0f32;
    // Faza 1 (TODO obiektów grawitacyjnych): checkbox "gravity" i bufor
    // rysowania. Gdy włączony, PaintKind::Material NIE pisze od razu do
    // grid.material — zbiera się tu (ostatni zapis wygrywa przy nakładaniu
    // się kliknięć w tej samej komórce, dokładnie jak w TODO), dopóki nie
    // zatwierdzone (checkbox przycisk/ENTER) w Grid::spawn_falling_body.
    // Klucz to pozycja W ŚWIECIE (nie względna) — przeliczenie na
    // przesunięcia względem kotwicy dzieje się dopiero przy zatwierdzeniu.
    let mut gravity_paint_enabled = false;
    let mut gravity_buffer: std::collections::HashMap<(i32, i32), (Material, f32, f32)> =
        std::collections::HashMap::new();
    // "SPIN" (T): modyfikator checkboxa gravity — gdy włączony, zatwierdzenie
    // (ENTER/przycisk) tworzy RotatingBody (swobodna rotacja, Faza 2 TODO)
    // zamiast FallingBody (tylko translacja, Faza 1). Bez wpływu, jeśli
    // gravity_paint_enabled jest wyłączony.
    let mut spin_paint_enabled = false;

    // Faza 4 (TODO): solver ciśnienia na GPU. Matematyka zweryfikowana
    // (parity check potwierdził zgodność z CPU co do ~1e-6 Pa) — patrz
    // gpu_pressure.rs. Domyślnie WYŁĄCZONE; CPU (grid.step_pressure) zostaje
    // ścieżką domyślną. Tworzony leniwie (dopiero przy pierwszym włączeniu),
    // żeby błąd w shaderze nie psuł zwykłego uruchomienia gry. Potokowany
    // (1 tick opóźnienia) — patrz komentarz modułu w gpu_pressure.rs, naprawa
    // zgłoszonego blokowania się CPU/GPU nawzajem. `gpu_pressure_parity_check`:
    // gdy włączony RAZEM z GPU, liczy TAKŻE referencyjny wynik CPU i loguje różnicę —
    // WŁĄCZ TO PRZED zaufaniem wynikom GPU.
    let mut gpu_pressure_enabled = false;
    let mut gpu_pressure_parity_check = false;
    let mut gpu_pressure_solver: Option<gpu_pressure::GpuPressureSolver> = None;

    let mut last_frame = Instant::now();
    let mut sim_accumulator = 0.0f64;
    let mut perf_log_counter: u32 = 0;

    event_loop
        .run(move |event, elwt| {
            elwt.set_control_flow(ControlFlow::Poll);

            if let Event::WindowEvent { event, window_id } = event {
                if window_id != window.id() {
                    return;
                }
                match event {
                    WindowEvent::CloseRequested => elwt.exit(),
                    WindowEvent::Resized(size) => gpu.resize(size.width, size.height),
                    WindowEvent::CursorMoved { position, .. } => {
                        cursor_pos = position;
                        // Suwak w trakcie przeciągania: aktualizuj wartość na każdy
                        // ruch myszy, nie tylko na naciśnięcie — to standardowe
                        // zachowanie suwaków.
                        if mouse_down {
                            if let Some(si) = dragging_slider {
                                let (x, _, w, _) = UiLayout::slider_rect(si);
                                apply_slider_value(si, cursor_pos.x as f32, x, w, &mut grid, &mut sim_speed);
                            }
                        }
                    }
                    WindowEvent::MouseInput { state, button, .. } => match button {
                        MouseButton::Left => {
                            mouse_down = state == ElementState::Pressed;
                            if mouse_down {
                                let cx = cursor_pos.x as f32;
                                let cy = cursor_pos.y as f32;
                                if cx < PANEL_WIDTH_PX {
                                    // Klik w panel — test kafelków, suwaków, checkboxa i przycisku.
                                    match handle_panel_click(cx, cy, &mut brush, &mut grid, &mut sim_speed) {
                                        PanelClick::Slider(i) => dragging_slider = Some(i),
                                        PanelClick::None => dragging_slider = None,
                                        PanelClick::ToggleGravityPaint => {
                                            dragging_slider = None;
                                            gravity_paint_enabled = !gravity_paint_enabled;
                                            if !gravity_paint_enabled {
                                                // Wyłączenie checkboxa PRZED zatwierdzeniem porzuca
                                                // narysowany kształt — zgodne z tym, że to wciąż
                                                // "sesja rysowania", nie coś już zapisanego.
                                                gravity_buffer.clear();
                                            }
                                            println!("gravity paint: {}", if gravity_paint_enabled { "ON" } else { "OFF" });
                                        }
                                        PanelClick::ToggleSpinPaint => {
                                            dragging_slider = None;
                                            spin_paint_enabled = !spin_paint_enabled;
                                            println!("spin (rotacja): {}", if spin_paint_enabled { "ON" } else { "OFF" });
                                        }
                                        PanelClick::ConfirmGravityBody => {
                                            dragging_slider = None;
                                            commit_gravity_buffer(&mut grid, &mut gravity_buffer, spin_paint_enabled);
                                        }
                                    }
                                } else {
                                    dragging_slider = None;
                                }
                            } else {
                                dragging_slider = None;
                            }
                        }
                        MouseButton::Right => heat_brush_down = state == ElementState::Pressed,
                        MouseButton::Middle => {
                            if state == ElementState::Pressed {
                                if let Some((gx, gy)) = cursor_to_world(
                                    cursor_pos.x as f32, cursor_pos.y as f32,
                                    gpu.config.width as f32, gpu.config.height as f32,
                                    cam_x, cam_y,
                                ) {
                                    grid.inject_shockwave(gx, gy, SHOCKWAVE_RADIUS_CELLS, SHOCKWAVE_PEAK_VELOCITY_M_S);
                                }
                            }
                        }
                        _ => {}
                    },
                    WindowEvent::KeyboardInput { event, .. } => {
                        if event.state == ElementState::Pressed {
                            if let PhysicalKey::Code(code) = event.physical_key {
                                match code {
                                    KeyCode::Digit1 => brush.paint = PaintKind::Material(Material::Sand),
                                    KeyCode::Digit2 => brush.paint = PaintKind::Material(Material::Water),
                                    KeyCode::Digit3 => brush.paint = PaintKind::Material(Material::Wall),
                                    KeyCode::Digit4 => brush.paint = PaintKind::Material(Material::Wood),
                                    KeyCode::Digit5 => brush.paint = PaintKind::Mash,
                                    KeyCode::Digit6 => brush.paint = PaintKind::PureEthanol,
                                    KeyCode::Digit7 => brush.paint = PaintKind::Material(Material::Iron),
                                    KeyCode::Digit8 => brush.paint = PaintKind::Material(Material::Copper),
                                    KeyCode::Digit9 => brush.paint = PaintKind::Material(Material::Rubble),
                                    KeyCode::KeyP => {
                                        brush.paint = if brush.paint == PaintKind::PressureAdd {
                                            PaintKind::PressureRemove
                                        } else {
                                            PaintKind::PressureAdd
                                        };
                                    }
                                    // R — obróć kierunek pompy (0→1→2→3→0)
                                    KeyCode::KeyR => {
                                        brush.pump_dir = (brush.pump_dir + 1) % 4;
                                        brush.paint = PaintKind::PumpPlace;
                                        let dir_name = ["PRAWO","LEWO","DÓŁ","GÓRA"][brush.pump_dir as usize];
                                        println!("pompa: {dir_name}");
                                    }
                                    KeyCode::Digit0 => brush.paint = PaintKind::Material(Material::Empty),
                                    // U — Faza 4 TODO, solver ciśnienia na GPU (matematyka
                                    // zweryfikowana, patrz gpu_pressure.rs). I — tryb porównania z CPU.
                                    KeyCode::KeyU => {
                                        gpu_pressure_enabled = !gpu_pressure_enabled;
                                        if gpu_pressure_enabled && gpu_pressure_solver.is_none() {
                                            println!("GPU pressure: tworzenie zasobów GPU (pierwsze włączenie)...");
                                            gpu_pressure_solver = Some(gpu_pressure::GpuPressureSolver::new(
                                                &gpu.device, WORLD_W, WORLD_H,
                                            ));
                                            println!("GPU pressure: zasoby utworzone.");
                                        }
                                        println!(
                                            "GPU pressure: {} (potokowany, 1 tick opóźnienia — I dla porównania z CPU)",
                                            if gpu_pressure_enabled { "ON" } else { "OFF" }
                                        );
                                    }
                                    KeyCode::KeyI => {
                                        gpu_pressure_parity_check = !gpu_pressure_parity_check;
                                        println!(
                                            "GPU/CPU parity check: {}",
                                            if gpu_pressure_parity_check { "ON" } else { "OFF" }
                                        );
                                    }
                                    // T — checkbox "SPIN" (Faza 2 TODO): modyfikator gravity,
                                    // patrz komentarz przy deklaracji spin_paint_enabled.
                                    KeyCode::KeyT => {
                                        spin_paint_enabled = !spin_paint_enabled;
                                        println!("spin (rotacja): {}", if spin_paint_enabled { "ON" } else { "OFF" });
                                    }
                                    // G — checkbox "gravity" (Faza 1 TODO), ENTER — zatwierdź bufor.
                                    KeyCode::KeyG => {
                                        gravity_paint_enabled = !gravity_paint_enabled;
                                        if !gravity_paint_enabled {
                                            gravity_buffer.clear();
                                        }
                                        println!("gravity paint: {}", if gravity_paint_enabled { "ON" } else { "OFF" });
                                    }
                                    KeyCode::Enter if gravity_paint_enabled => {
                                        commit_gravity_buffer(&mut grid, &mut gravity_buffer, spin_paint_enabled);
                                    }
                                    KeyCode::BracketLeft  => brush.radius = (brush.radius - 1).max(1),
                                    KeyCode::BracketRight => brush.radius = (brush.radius + 1).min(30),
                                    // Kamera — WASD lub strzałki. Krok = 8 komórek na
                                    // naciśnięcie klawisza, przyciśnięcie i trzymanie
                                    // jest obsługiwane przez powtarzanie zdarzeń systemu
                                    // operacyjnego (KeyboardInput z repeat=true).
                                    KeyCode::KeyW | KeyCode::ArrowUp    => cam_y = (cam_y - 8).max(0),
                                    KeyCode::KeyS | KeyCode::ArrowDown  => cam_y = (cam_y + 8).min((WORLD_H - VIEWPORT_H) as isize),
                                    KeyCode::KeyA | KeyCode::ArrowLeft  => cam_x = (cam_x - 8).max(0),
                                    KeyCode::KeyD | KeyCode::ArrowRight => cam_x = (cam_x + 8).min((WORLD_W - VIEWPORT_W) as isize),
                                    KeyCode::Home => { cam_x = 0; cam_y = 0; }
                                    KeyCode::End  => { cam_x = (WORLD_W - VIEWPORT_W) as isize; cam_y = (WORLD_H - VIEWPORT_H) as isize; }
                                    KeyCode::PageDown => {
                                        grid.set_ambient_pressure(grid.ambient_pressure_pa - 2000.0);
                                        println!("ciśnienie otoczenia: {:.0} Pa", grid.ambient_pressure_pa);
                                    }
                                    KeyCode::PageUp => {
                                        grid.set_ambient_pressure(grid.ambient_pressure_pa + 2000.0);
                                        println!("ciśnienie otoczenia: {:.0} Pa", grid.ambient_pressure_pa);
                                    }
                                    KeyCode::Escape => elwt.exit(),
                                    _ => {}
                                }
                            }
                        }
                    }
                    WindowEvent::RedrawRequested => {
                        let now = Instant::now();
                        let frame_dt = (now - last_frame).as_secs_f64();
                        last_frame = now;
                        sim_accumulator += (frame_dt * sim_speed as f64).min(0.5);

                        // Malowanie — tylko jeśli kursor jest PO PRAWEJ od panelu
                        // i nie przeciągamy suwaka.
                        if (mouse_down || heat_brush_down) && dragging_slider.is_none() {
                            let cx = cursor_pos.x as f32;
                            let cy = cursor_pos.y as f32;
                            if cx >= PANEL_WIDTH_PX {
                                if let Some((gx, gy)) = cursor_to_world(
                                    cx, cy,
                                    gpu.config.width as f32, gpu.config.height as f32,
                                    cam_x, cam_y,
                                ) {
                                    if mouse_down {
                                        match brush.paint {
                                            PaintKind::Material(m) => {
                                                if gravity_paint_enabled {
                                                    // Bufor, NIE grid.material -- patrz komentarz
                                                    // przy deklaracji gravity_buffer i TODO Fazy 1
                                                    // ("rysowanie NIE pisze bezpośrednio do
                                                    // grid.material"). Ten sam krąg co paint_circle,
                                                    // żeby zachowanie pędzla było identyczne.
                                                    let temperature = match m {
                                                        Material::Ice => 273.0,
                                                        Material::LiquidNitrogen => 77.0,
                                                        _ => materials::AMBIENT_TEMPERATURE,
                                                    };
                                                    let fuel_fraction =
                                                        if materials::properties(m).flammable { 1.0 } else { 0.0 };
                                                    let r = brush.radius;
                                                    for dy in -r..=r {
                                                        for dx in -r..=r {
                                                            if dx * dx + dy * dy > r * r { continue; }
                                                            let x = gx + dx;
                                                            let y = gy + dy;
                                                            if x >= 0 && y >= 0
                                                                && (x as usize) < grid.width
                                                                && (y as usize) < grid.height
                                                            {
                                                                gravity_buffer.insert(
                                                                    (x as i32, y as i32),
                                                                    (m, temperature, fuel_fraction),
                                                                );
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    grid.paint_circle(gx, gy, brush.radius, m);
                                                }
                                            }
                                            PaintKind::Mash => grid.paint_liquid_mixture(
                                                gx, gy, brush.radius,
                                                materials::composition::binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol),
                                            ),
                                            PaintKind::PureEthanol => grid.paint_liquid_mixture(
                                                gx, gy, brush.radius,
                                                materials::composition::pure(SubstanceId::Ethanol),
                                            ),
                                            PaintKind::PressureAdd => {
                                                grid.inject_pressure_delta(gx, gy, brush.radius as isize, true);
                                            }
                                            PaintKind::PressureRemove => {
                                                grid.inject_pressure_delta(gx, gy, brush.radius as isize, false);
                                            }
                                            PaintKind::PumpPlace => {
                                                grid.paint_circle(gx, gy, brush.radius, Material::Pump);
                                                // Ustaw kierunek dla wszystkich właśnie postawionych komórek pompy
                                                let r = brush.radius;
                                                for dy in -r..=r {
                                                    for dx in -r..=r {
                                                        if dx*dx + dy*dy <= r*r {
                                                            let px = gx + dx;
                                                            let py = gy + dy;
                                                            if px >= 0 && py >= 0 && (px as usize) < grid.width && (py as usize) < grid.height {
                                                                grid.set_pump_direction(px as usize, py as usize, brush.pump_dir);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if heat_brush_down {
                                        grid.heat_circle(gx, gy, brush.radius, SPARK_TEMPERATURE);
                                    }
                                }
                            }
                        }

                        // Ochrona przed "spiralą śmierci": gdy tick fizyki trwa
                        // dłużej niż SIM_DT, akumulator rósłby z klatki na klatkę
                        // i każda klatka liczyłaby coraz więcej ticków (aż do
                        // zamrożenia gry). Ograniczamy liczbę ticków na klatkę i
                        // odrzucamy nadmiar — symulacja zwalnia zamiast się zawieszać.
                        let mut ticks_this_frame = 0u32;
                        while sim_accumulator >= SIM_DT && ticks_this_frame < MAX_TICKS_PER_FRAME {
                            ticks_this_frame += 1;
                            let tick_start = Instant::now();
                            grid.begin_tick();
                            grid.step_heat_and_combustion(SIM_DT as f32);
                            grid.step_radiation(SIM_DT as f32);
                            if gpu_pressure_enabled {
                                if let Some(solver) = gpu_pressure_solver.as_mut() {
                                    let parity = gpu_pressure_parity_check;
                                    grid.step_pressure_gpu(SIM_DT as f32, |div, kind, init, w, h, coeff| {
                                        solver.solve(&gpu.device, &gpu.queue, div, kind, init, w, h, coeff, parity)
                                    });
                                } else {
                                    grid.step_pressure(SIM_DT as f32);
                                }
                            } else {
                                grid.step_pressure(SIM_DT as f32);
                            }
                            grid.step_phase_transitions();
                            grid.step_destruction();
                            // Faza 1 (TODO obiektów grawitacyjnych): PRZED gravity_liquid/
                            // gravity_solid — patrz komentarz przy Grid::step_falling_bodies
                            // w grid.rs (falling_body_mask musi być świeży dla tamtych kroków,
                            // a woda wyparta w tym ticku ma szansę zacząć się rozchodzić od razu).
                            grid.step_falling_bodies(SIM_DT as f32);
                            // Faza 3 (TODO): jointy PRZED RotatingBody -- ciała
                            // z jointem mają pozycję w 100% wyznaczoną
                            // geometrycznie tutaj, step_rotating_bodies later
                            // tylko je pomija (patrz simulation::joints).
                            grid.step_joints(SIM_DT as f32);
                            // Faza 2 (TODO): RotatingBody. Kolejność względem
                            // step_falling_bodies nie jest krytyczna (nie ma
                            // jeszcze kolizji między nimi nawzajem), ale
                            // stawiamy zaraz obok dla czytelności — oba to
                            // "obiekty grawitacyjne" z tego samego planu.
                            grid.step_rotating_bodies(SIM_DT as f32);
                            for _ in 0..3 { grid.step_gravity_liquid(); }
                            grid.step_liquid_pressure_equalize();
                            grid.step_gravity_solid();
                            grid.step_gas_ca();
                            grid.step_pumps();
                            grid.step_automation(SIM_DT as f32);
                            grid.end_tick();
                            sim_accumulator -= SIM_DT;

                            // Diagnostyka dirty-chunk trackingu (krok 9 roadmapy) —
                            // co ~2s wypisuje na stderr, ile chunków świata faktycznie
                            // przetwarza silnik i ile trwał ten tick. Nie wpływa na
                            // rozgrywkę, tylko na konsolę (RUST_LOG/println nie koliduje
                            // z oknem wgpu). Usuń tę sekcję, jeśli przeszkadza w logach.
                            perf_log_counter += 1;
                            if perf_log_counter >= 120 {
                                perf_log_counter = 0;
                                let (active, total) = grid.active_chunk_stats();
                                eprintln!(
                                    "[perf] tick={:.2}ms  chunks aktywne={}/{} ({:.0}%)",
                                    tick_start.elapsed().as_secs_f64() * 1000.0,
                                    active,
                                    total,
                                    100.0 * active as f64 / total as f64,
                                );
                            }
                        }
                        if ticks_this_frame == MAX_TICKS_PER_FRAME {
                            sim_accumulator = sim_accumulator.min(SIM_DT);
                        }

                        grid.render_rgba_viewport(&mut rgba_buf, cam_x as usize, cam_y as usize, VIEWPORT_W, VIEWPORT_H);
                        overlay_rotating_bodies(&mut rgba_buf, &grid, cam_x, cam_y);
                        if gravity_paint_enabled && !gravity_buffer.is_empty() {
                            overlay_gravity_buffer_preview(&mut rgba_buf, &gravity_buffer, cam_x, cam_y);
                        }
                        gpu.upload_world(&rgba_buf);

                        let ww = gpu.config.width as f32;
                        let wh = gpu.config.height as f32;
                        let ui_verts = build_ui_vertices(
                            &brush, &grid, sim_speed,
                            gravity_paint_enabled, gravity_buffer.len(), spin_paint_enabled,
                            ww, wh,
                        );
                        gpu.upload_ui(&ui_verts);

                        match gpu.render(PANEL_WIDTH_PX, ui_verts.len() as u32) {
                            Ok(_) => {}
                            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                                gpu.resize(gpu.config.width, gpu.config.height)
                            }
                            Err(wgpu::SurfaceError::OutOfMemory) => elwt.exit(),
                            Err(e) => eprintln!("błąd renderu: {e:?}"),
                        }

                        window.request_redraw();
                    }
                    _ => {}
                }
            }
        })
        .unwrap();
}

/// Przelicza pozycję kursora (fizyczne piksele okna) na współrzędne komórki
/// świata z uwzględnieniem kamery i panelu. Zwraca None, gdy kursor jest w
/// panelu lub poza granicami świata.
fn cursor_to_world(
    cursor_x: f32,
    cursor_y: f32,
    window_w: f32,
    window_h: f32,
    cam_x: isize,
    cam_y: isize,
) -> Option<(isize, isize)> {
    let viewport_w = window_w - PANEL_WIDTH_PX;
    if viewport_w <= 0.0 || cursor_x < PANEL_WIDTH_PX {
        return None;
    }
    let rel_x = cursor_x - PANEL_WIDTH_PX;
    let gx = cam_x + (rel_x / viewport_w * VIEWPORT_W as f32) as isize;
    let gy = cam_y + (cursor_y / window_h * VIEWPORT_H as f32) as isize;
    if gx < 0 || gy < 0 || gx as usize >= WORLD_W || gy as usize >= WORLD_H {
        return None;
    }
    Some((gx, gy))
}

