//! Stan gry: świat, kamera, narzędzia gracza i panel z zakładkami.
//!
//! Wszystko, z czego zbudowane są silniki referencyjne (bryły, przeguby,
//! prowadnice, korbowody, zawory, świece, wtryskiwacze, reguły automatyki
//! z oknami kątowymi i warunkiem dodatkowym), gracz może zbudować i
//! edytować tymi narzędziami — sceny referencyjne to tylko przykłady.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use crate::materials::{self, composition, Material, SubstanceId};
use crate::scenes;
use crate::simulation::automation::{Actuator, AutomationRule, Gate, Sensor, ThresholdMode};
use crate::simulation::joints::{JointKind, Motor};
use crate::tools::*;
use crate::ui::*;
use crate::simulation::species::{self, Species};
use crate::world::grid::{Grid, ViewMode};

mod popups;
mod program_win;
use popups::Popup;
#[cfg(test)]
use popups::PopupTarget;

/// Rozmiar widoku [komórki] — tekstura świata na ekranie.
pub(crate) const VIEWPORT_W: usize = 240;
pub(crate) const VIEWPORT_H: usize = 135;

pub(crate) const SIM_DT: f64 = 1.0 / 60.0;
/// Maks. ticków fizyki na klatkę — przy wolnej fizyce gra zwalnia zamiast
/// zamarzać.
const MAX_TICKS_PER_FRAME: u32 = 4;
/// Budżet czasu fizyki na klatkę [s] — powyżej przestajemy liczyć kolejne
/// ticki w tej klatce (płynność okna ważniejsza niż nadrabianie).
const PHYSICS_BUDGET_S: f64 = 0.05;
const SPARK_TEMPERATURE: f32 = 1400.0;
const BLAST_RADIUS_CELLS: isize = 6;
const BLAST_ENERGY_J: f32 = 1.0e6;
const PROBE_HISTORY: usize = 240;
const SCENE_DIR: &str = "scenes";

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Tab {
    Mat,
    Body,
    Joint,
    Auto,
    Scene,
    View,
}

const TABS: [(Tab, &str); 6] =
    [(Tab::Mat, "MAT"), (Tab::Body, "BODY"), (Tab::Joint, "JOINT"), (Tab::Auto, "AUTO"), (Tab::Scene, "SCENE"), (Tab::View, "VIEW")];

/// Kształt pędzla: okrąg (malowanie ciągłe) albo figura przeciągana
/// myszą od punktu naciśnięcia do puszczenia.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum BrushShape {
    Circle,
    Line,
    Rect,
    Box,
}

const SHAPES: [(BrushShape, &str); 4] = [(BrushShape::Circle, "BRUSH"), (BrushShape::Line, "LINE"), (BrushShape::Rect, "RECT"), (BrushShape::Box, "BOX")];

#[derive(Clone, Copy, PartialEq)]
enum BodyTool {
    Draw,
    Select,
    Fix,
    Delete,
}

#[derive(Clone, Copy, PartialEq)]
enum JointTool {
    Pin,
    Slide,
    Rod,
    Weld,
    Gear,
    Belt,
    Rack,
    Spring,
    Delete,
}

#[derive(Clone, Copy, PartialEq)]
enum SensorKind {
    Temp,
    Pres,
    Level,
    Angle,
    Rpm,
    PosX,
    PosY,
    Time,
    JointLen,
}

const SENSOR_KINDS: [(SensorKind, &str); 9] = [
    (SensorKind::Temp, "TEMP"),
    (SensorKind::Pres, "PRES"),
    (SensorKind::Level, "LEVEL"),
    (SensorKind::Angle, "ANGLE"),
    (SensorKind::Rpm, "RPM"),
    (SensorKind::PosX, "POS X"),
    (SensorKind::PosY, "POS Y"),
    (SensorKind::Time, "TIME"),
    (SensorKind::JointLen, "JOINT LEN"),
];

impl SensorKind {
    fn on_body(self) -> bool {
        matches!(self, SensorKind::Angle | SensorKind::Rpm | SensorKind::PosX | SensorKind::PosY)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum ActKind {
    Valve,
    Heater,
    Fan,
    Spark,
    Injector,
    Motor,
    Clutch,
}

const ACT_KINDS: [(ActKind, &str); 7] = [
    (ActKind::Valve, "VALVE"),
    (ActKind::Spark, "SPARK"),
    (ActKind::Injector, "INJECT"),
    (ActKind::Heater, "HEATER"),
    (ActKind::Fan, "FAN"),
    (ActKind::Motor, "MOTOR"),
    (ActKind::Clutch, "CLUTCH"),
];

#[derive(Clone, Copy, PartialEq)]
enum ModeKind {
    Above,
    Below,
    Window,
}

#[derive(Clone, Copy)]
enum AutoStage {
    Sensor,
    Actuator(Sensor),
    Gate(Sensor, Actuator),
}

struct JointState {
    tool: JointTool,
    /// Tarcie: moment [N·m] dla przegubu, siła [N] dla prowadnicy.
    friction: f32,
    motor: bool,
    motor_rpm: f32,
    motor_torque: f32,
    /// Pierwszy klik dwuklikowych narzędzi: punkt świata i bryła pod nim.
    pending: Option<((f32, f32), Option<usize>)>,
    /// Przekładnia: stosunek z promieni brył (auto) albo ręczny.
    auto_ratio: bool,
    ratio: f32,
    /// Sprężyna: sztywność [N/m] i tłumienie [N·s/m].
    stiffness: f32,
    damping: f32,
}

struct AutoState {
    sensor: SensorKind,
    mode: ModeKind,
    threshold: f32,
    from: f32,
    to: f32,
    period720: bool,
    act: ActKind,
    heater_kw: f32,
    fan_speed: f32,
    nozzle_mm2: f32,
    rail_bar: f32,
    /// Dawka wtrysku na cykl [g] (0 — wtrysk ciągły w oknie).
    dose_g: f32,
    motor_rpm: f32,
    motor_torque: f32,
    gate: bool,
    gate_sensor: SensorKind,
    gate_below: bool,
    gate_threshold: f32,
    stage: AutoStage,
}

/// Strony menu (Esc).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Menu {
    Main,
    Load,
    Save,
    Guide(usize),
    Controls,
}

#[derive(Clone, Copy, PartialEq)]
enum Probe {
    None,
    Cell(usize, usize),
    Body(usize),
}

pub(crate) struct App {
    pub(crate) grid: Grid,
    pub(crate) cam: (isize, isize),
    pub(crate) brush: Brush,
    pub(crate) tab: Tab,
    body_tool: BodyTool,
    pub(crate) shape: BrushShape,
    /// Początek przeciąganej figury [komórki].
    drag_start: Option<(isize, isize)>,
    body_buffer: HashMap<(i32, i32), (Material, f32, f32)>,
    body_spin: bool,
    body_fixed: bool,
    joint: JointState,
    auto: AutoState,
    view: ViewMode,
    show_joints: bool,
    pub(crate) sim_speed: f32,
    pub(crate) paused: bool,
    status: String,
    status_warn: bool,
    probe: Probe,
    probe_hist: VecDeque<f32>,
    selected_body: Option<usize>,
    selected_rule: Option<usize>,
    selected_joint: Option<usize>,
    sim_accumulator: f64,
    tick_ms: f32,
    rt_factor: f32,
    /// Kursor nad światem [komórki, środek komórki = liczba całkowita].
    pub(crate) cursor_world: Option<(f32, f32)>,
    /// Solver GPU odłączony przyciskiem (trzymany tutaj, żeby nie tworzyć
    /// urządzenia od nowa).
    parked_gpu: Option<Box<crate::simulation::gpu_fluid::GpuFluid>>,
    /// Stan pól tekstowych (edycja wartości, nazwa sceny).
    pub(crate) ui: UiState,
    pub(crate) menu: Option<Menu>,
    save_name: String,
    scene_files: Vec<String>,
    /// Gracz wybrał "QUIT".
    pub(crate) quit: bool,
    /// Narzędzie INSPECT: klik w świecie otwiera okienko podglądu.
    pub(crate) inspect: bool,
    popups: Vec<Popup>,
    /// Przeciągane okienko: (indeks, przesunięcie kursora w okienku).
    pub(crate) popup_drag: Option<(usize, f32, f32)>,
    /// Okno programu tekstowego automatyki.
    pub(crate) program: program_win::ProgramWin,
    /// Rozmiar okna [px] (ostatnia klatka).
    pub(crate) win: (f32, f32),
}

fn default_threshold(kind: SensorKind, period: f32, grid: &Grid) -> (f32, f32, f32) {
    match kind {
        SensorKind::Temp => (373.0, 300.0, 400.0),
        SensorKind::Pres => (2.0, 1.5, 3.0),
        SensorKind::Level => (0.5, 0.2, 0.8),
        SensorKind::Angle => (period / 2.0, 0.0, period / 4.0),
        SensorKind::Rpm => (100.0, 50.0, 150.0),
        SensorKind::PosX => (grid.width as f32 / 2.0, 0.0, grid.width as f32),
        SensorKind::PosY => (grid.height as f32 / 2.0, 0.0, grid.height as f32),
        SensorKind::Time => (8.0, 0.0, 10.0),
        SensorKind::JointLen => (10.0, 5.0, 15.0),
    }
}

impl App {
    pub(crate) fn new() -> Self {
        let mut grid = scenes::sandbox_world();
        // W testach UI bez GPU (wiele równoległych urządzeń bywało zawodne).
        if !cfg!(test) && std::env::var_os("SBX_CPU").is_none() {
            grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
        }
        let (t, f, to) = default_threshold(SensorKind::Angle, 720.0, &grid);
        Self {
            grid,
            cam: (0, (scenes::SANDBOX_H - VIEWPORT_H) as isize),
            brush: Brush { paint: PaintKind::Material(Material::Sand), radius: 3, pump_dir: 0 },
            tab: Tab::Mat,
            body_tool: BodyTool::Draw,
            shape: BrushShape::Circle,
            drag_start: None,
            body_buffer: HashMap::new(),
            body_spin: true,
            body_fixed: false,
            joint: JointState {
                tool: JointTool::Pin,
                friction: 10.0,
                motor: false,
                motor_rpm: 60.0,
                motor_torque: 5000.0,
                pending: None,
                auto_ratio: true,
                ratio: 2.0,
                stiffness: 20000.0,
                damping: 500.0,
            },
            auto: AutoState {
                sensor: SensorKind::Angle,
                mode: ModeKind::Window,
                threshold: t,
                from: f,
                to,
                period720: true,
                act: ActKind::Valve,
                heater_kw: 3.0,
                fan_speed: 5.0,
                nozzle_mm2: 1.0,
                rail_bar: 3.0,
                dose_g: 0.0,
                motor_rpm: 60.0,
                motor_torque: 20000.0,
                gate: false,
                gate_sensor: SensorKind::Rpm,
                gate_below: true,
                gate_threshold: 150.0,
                stage: AutoStage::Sensor,
            },
            view: ViewMode::Normal,
            show_joints: true,
            sim_speed: 1.0,
            paused: false,
            status: "ESC: MENU AND BUILD GUIDE. TAB: NEXT PANEL".into(),
            status_warn: false,
            probe: Probe::None,
            probe_hist: VecDeque::new(),
            selected_body: None,
            selected_rule: None,
            selected_joint: None,
            sim_accumulator: 0.0,
            tick_ms: 0.0,
            rt_factor: 1.0,
            cursor_world: None,
            parked_gpu: None,
            ui: UiState::default(),
            menu: Some(Menu::Main),
            save_name: "my_engine".into(),
            scene_files: Vec::new(),
            quit: false,
            inspect: false,
            popups: Vec::new(),
            popup_drag: None,
            program: Default::default(),
            win: (1280.0, 720.0),
        }
    }

    fn say(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_warn = false;
    }

    fn warn(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_warn = true;
    }

    // ── Scena ────────────────────────────────────────────────────────────

    fn set_world(&mut self, mut grid: Grid, cam: (isize, isize)) {
        grid.set_gpu_solver(self.grid.take_gpu_solver());
        self.grid = grid;
        self.cam = cam;
        self.clamp_camera();
        self.body_buffer.clear();
        self.joint.pending = None;
        self.auto.stage = AutoStage::Sensor;
        self.probe = Probe::None;
        self.probe_hist.clear();
        self.selected_body = None;
        self.selected_rule = None;
        self.selected_joint = None;
        self.popups.clear();
        self.popup_drag = None;
        self.sim_accumulator = 0.0;
    }

    pub(crate) fn clamp_camera(&mut self) {
        let max_x = self.grid.width.saturating_sub(VIEWPORT_W) as isize;
        let max_y = self.grid.height.saturating_sub(VIEWPORT_H) as isize;
        self.cam.0 = self.cam.0.clamp(0, max_x);
        self.cam.1 = self.cam.1.clamp(0, max_y);
    }

    fn slot_path(name: &str) -> std::path::PathBuf {
        std::path::Path::new(SCENE_DIR).join(format!("{name}.sbx"))
    }

    pub(crate) fn save_to(&mut self, name: &str) {
        let path = Self::slot_path(name);
        let res = std::fs::create_dir_all(SCENE_DIR).and_then(|_| self.grid.save_scene_file(&path, self.cam));
        match res {
            Ok(()) => self.say(format!("SAVED {}", path.display())),
            Err(e) => self.warn(format!("SAVE FAILED: {e}")),
        }
    }

    pub(crate) fn load_from(&mut self, name: &str) {
        let path = Self::slot_path(name);
        match Grid::load_scene_file(&path) {
            Ok((g, cam)) => {
                self.set_world(g, cam);
                self.say(format!("LOADED {}", path.display()));
            }
            Err(e) => self.warn(format!("LOAD FAILED: {e}")),
        }
    }

    /// Start z argumentu wiersza poleceń: "otto", "diesel" albo ścieżka .sbx.
    pub(crate) fn load_arg(&mut self, arg: &str) {
        match arg {
            "otto" => self.load_engine(false),
            "inline4" | "clutch" | "v2" | "boxer" | "compressor" | "windmill" | "pump" | "wheel" | "pneumatic" => self.load_demo(arg),
            "gears" => {
                let (g, cam) = scenes::mechanisms_demo();
                self.set_world(g, cam);
            }
            "diesel" => self.load_engine(true),
            path => match Grid::load_scene_file(std::path::Path::new(path)) {
                Ok((g, cam)) => {
                    self.set_world(g, cam);
                    self.say(format!("LOADED {path}"));
                }
                Err(e) => self.warn(format!("LOAD FAILED: {e}")),
            },
        }
    }

    pub(crate) fn set_tab_view(&mut self, tab: Tab, view: ViewMode) {
        self.tab = tab;
        self.view = view;
    }

    fn load_demo(&mut self, which: &str) {
        if which == "windmill" {
            let (g, cam) = scenes::windmill_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("WINDMILL: FANS BLOW ON THE LOWER BLADES, BELT X4 TO THE WORK WHEEL");
            return;
        }
        if which == "pneumatic" {
            let (g, cam) = scenes::pneumatic_actuator_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("PNEUMATIC ACTUATOR: AIR LIFTS THE WEIGHT UNTIL THE POSITION SENSOR CLOSES THE VALVE, EXHAUST AT 6 S");
            return;
        }
        if which == "wheel" {
            let (g, cam) = scenes::water_wheel_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("WATER WHEEL: WATER FROM THE TOP TANK FILLS THE BUCKETS, ITS WEIGHT TURNS THE WHEEL");
            return;
        }
        if which == "pump" {
            let (g, cam) = scenes::water_pump_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("WATER PUMP: PISTON PUSHES AND SUCKS WATER, TWO CHECK VALVES LIFT IT TO THE TOP TANK");
            return;
        }
        let (sc, msg) = match which {
            "inline4" => (scenes::engine_inline4(), "INLINE-4: FOUR CYLINDERS ON A CHAINED CRANKSHAFT, FIRING ORDER 1-3-4-2"),
            "v2" => (scenes::engine_v2(), "V2 (90 DEG L-TWIN): VERTICAL + HORIZONTAL CYLINDER ON ONE CRANK PIN"),
            "compressor" => (scenes::engine_compressor(), "ENGINE + AIR COMPRESSOR: BELT 2:1, CHECK VALVES, CLUTCH WHEN RPM > 200 AND TANK < 4 BAR"),
            "boxer" => (scenes::engine_boxer(), "BOXER: TWO OPPOSED CYLINDERS, CRANK PINS 180 DEG APART, FIRING EVERY 360 DEG"),
            _ => (scenes::engine_with_clutch(), "ENGINE + CLUTCH: BELT TO A LOADED WHEEL ENGAGES ABOVE 220 RPM"),
        };
        let fly = sc.flywheel;
        self.set_world(sc.grid, sc.camera);
        self.selected_body = Some(fly);
        self.probe = Probe::Body(fly);
        self.show_joints = true;
        self.say(msg);
    }

    fn load_engine(&mut self, diesel: bool) {
        let sc = if diesel { scenes::engine_diesel() } else { scenes::engine_otto() };
        let fly = sc.flywheel;
        self.set_world(sc.grid, sc.camera);
        self.selected_body = Some(fly);
        self.probe = Probe::Body(fly);
        self.say(if diesel {
            "DIESEL DEMO: STARTER RULE SPINS THE CRANK, COMPRESSION IGNITES"
        } else {
            "OTTO DEMO: STARTER RULE SPINS THE CRANK, SPARK IGNITES"
        });
    }

    // ── Fizyka ───────────────────────────────────────────────────────────

    /// Ticki fizyki dla klatki trwającej `frame_dt` [s].
    pub(crate) fn step_frame(&mut self, frame_dt: f64) {
        if self.paused || self.menu.is_some() {
            self.sim_accumulator = 0.0;
            self.rt_factor = 0.0;
            return;
        }
        self.sim_accumulator += (frame_dt * self.sim_speed as f64).min(0.5);
        let start = Instant::now();
        let mut ticks = 0u32;
        while self.sim_accumulator >= SIM_DT && ticks < MAX_TICKS_PER_FRAME {
            let t0 = Instant::now();
            self.grid.step(SIM_DT as f32);
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            self.tick_ms = if self.tick_ms == 0.0 { ms } else { self.tick_ms * 0.9 + ms * 0.1 };
            self.sim_accumulator -= SIM_DT;
            ticks += 1;
            self.sample_probe();
            self.sample_popups();
            if start.elapsed().as_secs_f64() > PHYSICS_BUDGET_S {
                break;
            }
        }
        if self.sim_accumulator > SIM_DT {
            // Nie nadrabiamy zaległości — gra zwalnia.
            self.sim_accumulator = SIM_DT;
        }
        let rt = if frame_dt > 0.0 { (ticks as f64 * SIM_DT / frame_dt) as f32 } else { 0.0 };
        self.rt_factor = self.rt_factor * 0.95 + rt * 0.05;
    }

    fn probe_value(&self) -> Option<f32> {
        match self.probe {
            Probe::None => None,
            Probe::Cell(x, y) => Some(self.grid.absolute_pressure_at(x, y) / 1e5),
            Probe::Body(b) => self.grid.body_kinematics(b).map(|(_, _, _, w)| w * 60.0 / std::f32::consts::TAU),
        }
    }

    fn sample_probe(&mut self) {
        if let Some(v) = self.probe_value() {
            self.probe_hist.push_back(v);
            while self.probe_hist.len() > PROBE_HISTORY {
                self.probe_hist.pop_front();
            }
        }
    }

    // ── Wejście ──────────────────────────────────────────────────────────

    /// Klawisz. `text` — wpisany znak (pola tekstowe).
    pub(crate) fn key(&mut self, code: winit::keyboard::KeyCode, text: Option<&str>) {
        use winit::keyboard::KeyCode as K;
        if self.ui.key(code, text) {
            return;
        }
        if code == K::Escape {
            let busy = self.joint.pending.is_some() || !matches!(self.auto.stage, AutoStage::Sensor) || !self.body_buffer.is_empty();
            if busy && self.menu.is_none() {
                self.joint.pending = None;
                self.auto.stage = AutoStage::Sensor;
                self.body_buffer.clear();
                self.say("CANCELLED");
            } else {
                self.menu = match self.menu {
                    None => Some(Menu::Main),
                    Some(Menu::Main) => None,
                    Some(_) => Some(Menu::Main),
                };
            }
            return;
        }
        if self.menu.is_some() {
            return;
        }
        match code {
            K::Tab => {
                let i = TABS.iter().position(|(t, _)| *t == self.tab).unwrap_or(0);
                self.tab = TABS[(i + 1) % TABS.len()].0;
            }
            K::F5 => self.save_to("quick"),
            K::F9 => self.load_from("quick"),
            K::Space => {
                self.paused = !self.paused;
                self.say(if self.paused { "PAUSED (SPACE)" } else { "RUNNING" });
            }
            K::Period if self.paused => {
                self.grid.step(SIM_DT as f32);
                self.sample_probe();
            }
            K::Enter if self.tab == Tab::Body => {
                let msg = commit_body_buffer(&mut self.grid, &mut self.body_buffer, self.body_spin, self.body_fixed);
                self.say(msg);
            }
            K::BracketLeft => self.brush.radius = (self.brush.radius - 1).max(0),
            K::BracketRight => self.brush.radius = (self.brush.radius + 1).min(30),
            K::KeyI => {
                self.inspect = !self.inspect;
                self.say(if self.inspect { "INSPECT ON: CLICK ANY PART TO SEE HOW IT WORKS" } else { "INSPECT OFF" });
            }
            K::KeyB => {
                let i = SHAPES.iter().position(|(sh, _)| *sh == self.shape).unwrap_or(0);
                self.shape = SHAPES[(i + 1) % SHAPES.len()].0;
                self.say(format!("BRUSH SHAPE: {}", SHAPES[(i + 1) % SHAPES.len()].1));
            }
            K::KeyR => {
                self.brush.pump_dir = (self.brush.pump_dir + 1) % 4;
                let d = ["RIGHT", "LEFT", "DOWN", "UP"][self.brush.pump_dir as usize];
                self.say(format!("FAN / CHECK VALVE DIRECTION: {d}"));
            }
            K::KeyW | K::ArrowUp => self.cam.1 -= 8,
            K::KeyS | K::ArrowDown => self.cam.1 += 8,
            K::KeyA | K::ArrowLeft => self.cam.0 -= 8,
            K::KeyD | K::ArrowRight => self.cam.0 += 8,
            K::PageDown => self.grid.set_ambient_pressure(self.grid.ambient_pressure_pa - 2000.0),
            K::PageUp => self.grid.set_ambient_pressure(self.grid.ambient_pressure_pa + 2000.0),
            K::Digit1 | K::Digit2 | K::Digit3 | K::Digit4 | K::Digit5 | K::Digit6 | K::Digit7 | K::Digit8 | K::Digit9 => {
                let n = match code {
                    K::Digit1 => 0,
                    K::Digit2 => 1,
                    K::Digit3 => 2,
                    K::Digit4 => 3,
                    K::Digit5 => 4,
                    K::Digit6 => 5,
                    K::Digit7 => 6,
                    K::Digit8 => 7,
                    _ => 8,
                };
                self.brush.paint = PAINT_OPTIONS[n];
            }
            K::Digit0 => self.brush.paint = PaintKind::Material(Material::Empty),
            _ => {}
        }
        self.clamp_camera();
    }

    /// Malowanie ciągłe (przytrzymany przycisk) — co klatkę.
    pub(crate) fn world_hold(&mut self, left: bool, right: bool) {
        let Some((fx, fy)) = self.cursor_world else { return };
        let (gx, gy) = (fx.round() as isize, fy.round() as isize);
        if right {
            self.grid.heat_circle(gx, gy, self.brush.radius, SPARK_TEMPERATURE);
        }
        if !left {
            return;
        }
        if self.inspect || (self.shape != BrushShape::Circle && self.draws_in_world()) {
            return; // INSPECT nie maluje; figura rysowana przy puszczeniu
        }
        let r = self.brush.radius;
        self.stamp(gx, gy, r);
    }

    /// Czy bieżąca zakładka maluje w świecie (materiał albo kształt bryły).
    fn draws_in_world(&self) -> bool {
        self.tab == Tab::Mat || (self.tab == Tab::Body && self.body_tool == BodyTool::Draw)
    }

    /// Jedno przyłożenie pędzla o promieniu `r` w (gx, gy): materiał (MAT)
    /// albo komórki rysowanej bryły (BODY).
    fn stamp(&mut self, gx: isize, gy: isize, r: isize) {
        match self.tab {
            Tab::Mat => self.paint(gx, gy, r),
            Tab::Body if self.body_tool == BodyTool::Draw => {
                let PaintKind::Material(m) = self.brush.paint else {
                    self.warn("PICK A SOLID MATERIAL IN MAT TAB");
                    return;
                };
                if m == Material::Empty {
                    // Gumka: usuwa z bufora.
                    let r = r as i32;
                    self.body_buffer.retain(|&(x, y), _| (x - gx as i32).pow(2) + (y - gy as i32).pow(2) > r * r);
                    return;
                }
                let temperature = match m {
                    Material::Ice => 273.0,
                    Material::LiquidNitrogen => 77.0,
                    _ => materials::AMBIENT_TEMPERATURE,
                };
                let fuel = if materials::properties(m).flammable { 1.0 } else { 0.0 };
                for dy in -r..=r {
                    for dx in -r..=r {
                        if dx * dx + dy * dy > r * r {
                            continue;
                        }
                        let (x, y) = (gx + dx, gy + dy);
                        if x >= 0 && y >= 0 && (x as usize) < self.grid.width && (y as usize) < self.grid.height {
                            self.body_buffer.insert((x as i32, y as i32), (m, temperature, fuel));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Komórki figury od `a` do `b`: (x, y, promień przyłożenia).
    fn shape_cells(&self, a: (isize, isize), b: (isize, isize)) -> Vec<(isize, isize, isize)> {
        let r = self.brush.radius;
        let (x0, x1) = (a.0.min(b.0), a.0.max(b.0));
        let (y0, y1) = (a.1.min(b.1), a.1.max(b.1));
        match self.shape {
            BrushShape::Circle => vec![(b.0, b.1, r)],
            BrushShape::Line => {
                // Bresenham, każdy punkt z promieniem pędzla (grubość linii).
                let (dx, dy) = ((b.0 - a.0).abs(), -(b.1 - a.1).abs());
                let (sx, sy) = ((b.0 - a.0).signum(), (b.1 - a.1).signum());
                let (mut x, mut y, mut err) = (a.0, a.1, dx + dy);
                let mut out = Vec::new();
                loop {
                    out.push((x, y, r));
                    if x == b.0 && y == b.1 {
                        break;
                    }
                    let e2 = 2 * err;
                    if e2 >= dy {
                        err += dy;
                        x += sx;
                    }
                    if e2 <= dx {
                        err += dx;
                        y += sy;
                    }
                }
                out
            }
            BrushShape::Rect => (y0..=y1).flat_map(|y| (x0..=x1).map(move |x| (x, y, 0))).collect(),
            BrushShape::Box => {
                let t = r.max(1);
                (y0..=y1)
                    .flat_map(|y| (x0..=x1).map(move |x| (x, y)))
                    .filter(|&(x, y)| x < x0 + t || x > x1 - t || y < y0 + t || y > y1 - t)
                    .map(|(x, y)| (x, y, 0))
                    .collect()
            }
        }
    }

    /// Puszczenie LPM nad światem: rysuje przeciąganą figurę.
    pub(crate) fn world_release(&mut self) {
        let Some(start) = self.drag_start.take() else { return };
        let Some((fx, fy)) = self.cursor_world else { return };
        let end = (fx.round() as isize, fy.round() as isize);
        for (x, y, r) in self.shape_cells(start, end) {
            self.stamp(x, y, r);
        }
    }

    fn paint(&mut self, gx: isize, gy: isize, r: isize) {
        match self.brush.paint {
            PaintKind::Material(Material::CheckValve) => {
                // Kierunek przepływu z pędzla (R obraca), tylko dla nowych komórek
                // (istniejący zawór w zasięgu zachowuje swój kierunek i stan).
                for dy in -r..=r {
                    for dx in -r..=r {
                        let (px, py) = (gx + dx, gy + dy);
                        if dx * dx + dy * dy <= r * r && px >= 0 && py >= 0 && (px as usize) < self.grid.width && (py as usize) < self.grid.height {
                            let (ux, uy) = (px as usize, py as usize);
                            if !matches!(self.grid.material_at(ux, uy), Material::CheckValve | Material::CheckValveOpen) {
                                self.grid.set_material(ux, uy, Material::CheckValve);
                                self.grid.set_pump_direction(ux, uy, self.brush.pump_dir);
                            }
                        }
                    }
                }
            }
            PaintKind::Material(m) => self.grid.paint_circle(gx, gy, r, m),
            PaintKind::Mash => {
                self.grid.paint_liquid_mixture(gx, gy, r, composition::binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol))
            }
            PaintKind::PureEthanol => self.grid.paint_liquid_mixture(gx, gy, r, composition::pure(SubstanceId::Ethanol)),
            PaintKind::PressureAdd => self.grid.inject_pressure_delta(gx, gy, r, true),
            PaintKind::PressureRemove => self.grid.inject_pressure_delta(gx, gy, r, false),
            PaintKind::PumpPlace => {
                self.grid.paint_circle(gx, gy, r, Material::Pump);
                for dy in -r..=r {
                    for dx in -r..=r {
                        let (px, py) = (gx + dx, gy + dy);
                        if dx * dx + dy * dy <= r * r
                            && px >= 0
                            && py >= 0
                            && (px as usize) < self.grid.width
                            && (py as usize) < self.grid.height
                        {
                            self.grid.set_pump_direction(px as usize, py as usize, self.brush.pump_dir);
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn world_middle_press(&mut self) {
        if let Some((fx, fy)) = self.cursor_world {
            self.grid.inject_blast(fx.round() as isize, fy.round() as isize, BLAST_RADIUS_CELLS, BLAST_ENERGY_J);
        }
    }

    /// Pojedynczy klik LPM w świecie (narzędzia zakładek).
    pub(crate) fn world_press(&mut self) {
        let Some((fx, fy)) = self.cursor_world else { return };
        if self.program_pick(fx, fy) {
            return;
        }
        if self.inspect {
            let (ww, wh) = self.win;
            self.inspect_at(fx, fy, ww, wh);
            return;
        }
        if self.shape != BrushShape::Circle && self.draws_in_world() {
            self.drag_start = Some((fx.round() as isize, fy.round() as isize));
            return;
        }
        let (cx, cy) = (fx.round().max(0.0) as usize, fy.round().max(0.0) as usize);
        let (cx, cy) = (cx.min(self.grid.width - 1), cy.min(self.grid.height - 1));
        match self.tab {
            Tab::Body => self.body_press(fx, fy),
            Tab::Joint => self.joint_press(fx, fy),
            Tab::Auto => self.auto_press(fx, fy, cx, cy),
            Tab::View => {
                self.probe = match self.grid.body_at_world(fx, fy) {
                    Some(b) => Probe::Body(b),
                    None => Probe::Cell(cx, cy),
                };
                self.probe_hist.clear();
                self.say("PROBE SET");
            }
            _ => {}
        }
    }

    fn body_press(&mut self, fx: f32, fy: f32) {
        let hit = self.grid.body_at_world(fx, fy);
        match self.body_tool {
            BodyTool::Draw => {}
            BodyTool::Select => {
                self.selected_body = hit;
                if let Some(b) = hit {
                    self.probe = Probe::Body(b);
                    self.probe_hist.clear();
                }
            }
            BodyTool::Fix => match hit {
                Some(b) => {
                    let f = !self.grid.body_is_fixed(b);
                    self.grid.set_body_fixed(b, f);
                    self.say(format!("BODY {b} {}", if f { "FIXED" } else { "FREE" }));
                }
                None => self.warn("NO BODY HERE"),
            },
            BodyTool::Delete => match hit {
                Some(b) => {
                    self.grid.remove_rotating_body(b);
                    self.selected_body = None;
                    self.probe = Probe::None;
                    self.say(format!("BODY {b} DELETED (WITH ITS JOINTS AND RULES)"));
                }
                None => self.warn("NO BODY HERE"),
            },
        }
    }

    fn joint_press(&mut self, fx: f32, fy: f32) {
        let bodies = self.grid.bodies_at_world(fx, fy);
        let top = bodies.last().copied();
        let friction = self.joint.friction;
        match self.joint.tool {
            JointTool::Pin => {
                // Przegub w punkcie: dwie nałożone bryły → między nimi; jedna
                // → do świata.
                let Some(b) = top else {
                    self.warn("CLICK ON A BODY (OR WHERE TWO BODIES OVERLAP)");
                    return;
                };
                let a = if bodies.len() >= 2 { Some(bodies[bodies.len() - 2]) } else { None };
                let motor = self.joint.motor.then_some(Motor {
                    speed_rad_s: self.joint.motor_rpm * std::f32::consts::TAU / 60.0,
                    max_torque: self.joint.motor_torque,
                });
                match self.grid.add_revolute_joint(a, b, (fx, fy), motor, friction) {
                    Some(j) => self.say(format!("PIN J{j}: BODY {b} TO {}", a.map_or("WORLD".to_string(), |a| format!("BODY {a}")))),
                    None => self.warn("PIN FAILED"),
                }
            }
            JointTool::Gear | JointTool::Belt | JointTool::Rack | JointTool::Spring => {
                if let Some(((px, py), first)) = self.joint.pending {
                    self.joint.pending = None;
                    let Some(a) = first else { return };
                    let res = match self.joint.tool {
                        JointTool::Gear | JointTool::Belt => {
                            let Some(b) = top.filter(|&t| t != a) else {
                                self.warn("SECOND CLICK MUST BE ON ANOTHER BODY");
                                return;
                            };
                            let mag = if self.joint.auto_ratio {
                                let ra = self.grid.body_radius_cells(a);
                                let rb = self.grid.body_radius_cells(b);
                                ra / rb.max(0.5)
                            } else {
                                self.joint.ratio
                            };
                            // Zazębione koła kręcą się w przeciwne strony, pasek w tę samą.
                            let ratio = if self.joint.tool == JointTool::Gear { -mag } else { mag };
                            let name = if self.joint.tool == JointTool::Gear { "GEAR" } else { "BELT" };
                            self.grid.add_gear_joint(a, b, ratio).map(|j| format!("{name} J{j}: BODY {b} TURNS {:.2}X BODY {a}", ratio))
                        }
                        JointTool::Rack => {
                            let Some(b) = top.filter(|&t| t != a) else {
                                self.warn("SECOND CLICK MUST BE ON THE RACK BODY");
                                return;
                            };
                            // Oś listwy: styczna do koła w punkcie styku.
                            let (cx, cy, _, _) = self.grid.body_kinematics(a).unwrap_or((px, py, 0.0, 0.0));
                            let d = (fx - cx, fy - cy);
                            let axis = (-d.1, d.0);
                            self.grid.add_rack_joint(a, b, axis, (fx, fy)).map(|j| format!("RACK J{j}"))
                        }
                        _ => {
                            let b_other = bodies.iter().rev().copied().find(|&t| t != a);
                            match b_other {
                                Some(b) => self.grid.add_spring_joint(Some(a), (px, py), b, (fx, fy), self.joint.stiffness, self.joint.damping),
                                None => self.grid.add_spring_joint(None, (fx, fy), a, (px, py), self.joint.stiffness, self.joint.damping),
                            }
                            .map(|j| format!("SPRING J{j}"))
                        }
                    };
                    match res {
                        Some(m) => self.say(m),
                        None => self.warn("JOINT FAILED"),
                    }
                } else {
                    let Some(b) = top else {
                        self.warn("FIRST CLICK MUST BE ON A BODY");
                        return;
                    };
                    self.joint.pending = Some(((fx, fy), Some(b)));
                    self.say(match self.joint.tool {
                        JointTool::Gear | JointTool::Belt => "NOW CLICK THE SECOND WHEEL",
                        JointTool::Rack => "NOW CLICK THE RACK WHERE THE WHEEL TOUCHES IT",
                        _ => "NOW CLICK THE OTHER END (BODY OR WORLD)",
                    });
                }
            }
            JointTool::Weld | JointTool::Rod | JointTool::Slide => {
                if let Some(((px, py), first)) = self.joint.pending {
                    self.joint.pending = None;
                    let Some(b) = first else { return };
                    let res = match self.joint.tool {
                        JointTool::Weld => {
                            let a = top.filter(|&t| t != b);
                            self.grid.add_weld_joint(a, b).map(|j| format!("WELD J{j}"))
                        }
                        JointTool::Rod => {
                            let a = bodies.iter().rev().copied().find(|&t| t != b);
                            self.grid.add_distance_joint(a, (fx, fy), b, (px, py)).map(|j| format!("ROD J{j}"))
                        }
                        _ => {
                            // Prowadnica: oś = kierunek od pierwszego do drugiego
                            // kliku; względem innej bryły pod pierwszym klikiem
                            // albo świata.
                            let others = self.grid.bodies_at_world(px, py);
                            let a = others.iter().rev().copied().find(|&t| t != b);
                            self.grid
                                .add_prismatic_joint(a, b, (px, py), (fx - px, fy - py), None, friction)
                                .map(|j| format!("SLIDER J{j}"))
                        }
                    };
                    match res {
                        Some(m) => self.say(m),
                        None => self.warn("JOINT FAILED (SAME BODY OR ZERO AXIS?)"),
                    }
                } else {
                    let Some(b) = top else {
                        self.warn("FIRST CLICK MUST BE ON A BODY");
                        return;
                    };
                    self.joint.pending = Some(((fx, fy), Some(b)));
                    self.say(match self.joint.tool {
                        JointTool::Weld => "NOW CLICK THE OTHER BODY (EMPTY = WORLD)",
                        JointTool::Rod => "NOW CLICK THE OTHER END (BODY OR WORLD)",
                        _ => "NOW CLICK ALONG THE SLIDE DIRECTION",
                    });
                }
            }
            JointTool::Delete => match self.grid.joint_near(fx, fy, 3.0) {
                Some(j) => {
                    self.grid.remove_joint(j);
                    self.say(format!("JOINT J{j} DELETED"));
                }
                None => self.warn("NO JOINT NEAR"),
            },
        }
    }

    fn make_sensor(&mut self, kind: SensorKind, fx: f32, fy: f32, cx: usize, cy: usize) -> Option<Sensor> {
        if kind.on_body() {
            let Some(body) = self.grid.body_at_world(fx, fy) else {
                self.warn("CLICK ON A BODY FOR THIS SENSOR");
                return None;
            };
            let period_deg = if self.auto.period720 { 720.0 } else { 360.0 };
            return Some(match kind {
                SensorKind::Angle => Sensor::BodyAngle { body, period_deg },
                SensorKind::Rpm => Sensor::BodyRpm { body },
                SensorKind::PosX => Sensor::BodyPositionX { body },
                _ => Sensor::BodyPositionY { body },
            });
        }
        if kind == SensorKind::JointLen {
            let Some(joint) = self.grid.joint_near(fx, fy, 3.0) else {
                self.warn("CLICK NEAR A JOINT (SLIDE OR SPRING) FOR THIS SENSOR");
                return None;
            };
            return Some(Sensor::JointLength { joint });
        }
        Some(match kind {
            SensorKind::Time => Sensor::Time,
            SensorKind::Temp => Sensor::Temperature { x: cx, y: cy },
            SensorKind::Pres => Sensor::Pressure { x: cx, y: cy },
            _ => {
                // Kolumna od kliku w dół do pierwszej przeszkody.
                let mut yb = cy;
                while yb + 1 < self.grid.height {
                    let m = self.grid.material_at(cx, yb + 1);
                    if !materials::properties(m).is_gas && !materials::is_liquid(m) {
                        break;
                    }
                    yb += 1;
                }
                Sensor::LiquidLevel { x: cx, y_top: cy, y_bottom: yb }
            }
        })
    }

    /// Próg w jednostkach reguły (ciśnienie: bar → Pa).
    fn rule_units(kind: SensorKind, v: f32) -> f32 {
        if kind == SensorKind::Pres { v * 1e5 } else { v }
    }

    fn auto_press(&mut self, fx: f32, fy: f32, cx: usize, cy: usize) {
        match self.auto.stage {
            AutoStage::Sensor => {
                if let Some(s) = self.make_sensor(self.auto.sensor, fx, fy, cx, cy) {
                    self.auto.stage = AutoStage::Actuator(s);
                    self.say(format!("SENSOR {}. NOW CLICK THE ACTUATOR", sensor_desc(&s)));
                }
            }
            AutoStage::Actuator(sensor) => {
                let m = self.grid.material_at(cx, cy);
                let a = &self.auto;
                let act = match a.act {
                    ActKind::Valve => {
                        if !matches!(m, Material::Valve | Material::ValveOpen) {
                            self.warn("CLICK A VALVE CELL");
                            return;
                        }
                        Actuator::Valve { x: cx, y: cy }
                    }
                    ActKind::Spark => {
                        if m != Material::SparkPlug {
                            self.warn("CLICK A SPARK PLUG CELL");
                            return;
                        }
                        Actuator::Spark { x: cx, y: cy }
                    }
                    ActKind::Injector => {
                        if m != Material::Injector {
                            self.warn("CLICK AN INJECTOR CELL");
                            return;
                        }
                        Actuator::Injector { x: cx, y: cy, nozzle_area_mm2: a.nozzle_mm2, rail_pressure_bar: a.rail_bar, dose_g: a.dose_g }
                    }
                    ActKind::Heater => Actuator::Heater { x: cx, y: cy, radius: self.brush.radius.max(0), power_watts: a.heater_kw * 1000.0 },
                    ActKind::Fan => {
                        let (vx, vy) = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)][self.brush.pump_dir as usize];
                        Actuator::Pump { x: cx, y: cy, radius: self.brush.radius.max(0), vx: vx * a.fan_speed, vy: vy * a.fan_speed }
                    }
                    ActKind::Motor => {
                        let joint = self.grid.joint_near(fx, fy, 3.0).filter(|&j| matches!(self.grid.joints()[j].kind, JointKind::Revolute { .. }));
                        let Some(joint) = joint else {
                            self.warn("CLICK NEAR A PIN JOINT");
                            return;
                        };
                        Actuator::JointMotor {
                            joint,
                            speed_rad_s: a.motor_rpm * std::f32::consts::TAU / 60.0,
                            max_torque: a.motor_torque,
                        }
                    }
                    ActKind::Clutch => {
                        // Przekładnia (zębata/pasowa/listwowa) najbliżej kliku.
                        let joint = (0..self.grid.joints().len())
                            .filter(|&j| matches!(self.grid.joints()[j].kind, JointKind::Gear { .. } | JointKind::RackPinion { .. }))
                            .filter_map(|j| {
                                let (pa, pb) = self.grid.joint_world_points(j)?;
                                let d = |p: (f32, f32)| ((p.0 - fx).powi(2) + (p.1 - fy).powi(2)).sqrt();
                                Some((j, d(pa).min(d(pb))))
                            })
                            .filter(|&(_, d)| d < 20.0)
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                            .map(|(j, _)| j);
                        let Some(joint) = joint else {
                            self.warn("CLICK A WHEEL OF A GEAR, BELT OR RACK JOINT");
                            return;
                        };
                        Actuator::Clutch { joint }
                    }
                };
                if self.auto.gate {
                    self.auto.stage = AutoStage::Gate(sensor, act);
                    self.say("NOW CLICK THE GATE SENSOR TARGET");
                } else {
                    self.finish_rule(sensor, act, None);
                }
            }
            AutoStage::Gate(sensor, act) => {
                if let Some(gs) = self.make_sensor(self.auto.gate_sensor, fx, fy, cx, cy) {
                    let g = Gate {
                        sensor: gs,
                        threshold: Self::rule_units(self.auto.gate_sensor, self.auto.gate_threshold),
                        mode: if self.auto.gate_below { ThresholdMode::ActivateBelow } else { ThresholdMode::ActivateAbove },
                    };
                    self.finish_rule(sensor, act, Some(g));
                }
            }
        }
    }

    fn finish_rule(&mut self, sensor: Sensor, actuator: Actuator, gate: Option<Gate>) {
        let a = &self.auto;
        let k = a.sensor;
        let mode = match a.mode {
            ModeKind::Above => ThresholdMode::ActivateAbove,
            ModeKind::Below => ThresholdMode::ActivateBelow,
            ModeKind::Window => ThresholdMode::Window { from: Self::rule_units(k, a.from), to: Self::rule_units(k, a.to) },
        };
        let rule = AutomationRule { sensor, threshold: Self::rule_units(k, a.threshold), mode, actuator, gate, enabled: true };
        self.grid.add_automation_rule(rule);
        self.auto.stage = AutoStage::Sensor;
        let n = self.grid.automation_rules().len();
        self.say(format!("RULE {} ADDED", n - 1));
    }

    // ── Przebiegi UI (stan pól tekstowych pożyczany na czas przebiegu) ────

    /// Panel boczny; zwraca (klik zużyty, chwycony suwak).
    pub(crate) fn run_panel(&mut self, v: &mut Vec<UiVertex>, input: UiInput, ww: f32, wh: f32) -> (bool, Option<u32>) {
        let mut st = std::mem::take(&mut self.ui);
        let r = {
            let mut ui = ImUi::new(v, &mut st, input, ww, wh);
            self.panel(&mut ui);
            (ui.consumed, ui.grabbed_slider)
        };
        self.ui = st;
        r
    }

    /// Okno menu nad światem (gdy otwarte).
    pub(crate) fn run_menu(&mut self, v: &mut Vec<UiVertex>, input: UiInput, ww: f32, wh: f32) -> (bool, Option<u32>) {
        let Some(page) = self.menu else { return (false, None) };
        let mut st = std::mem::take(&mut self.ui);
        let (w, h) = match page {
            Menu::Guide(_) | Menu::Controls => (560.0f32.min(ww - 40.0), (wh - 60.0).min(620.0)),
            _ => (320.0, (wh - 60.0).min(560.0)),
        };
        let (x, y) = ((ww - w) / 2.0, (wh - h) / 2.0);
        let r = {
            let mut ui = ImUi::window(v, &mut st, input, ww, wh, x, y, w, h);
            self.menu_page(&mut ui, page, y + h);
            (true, ui.grabbed_slider)
        };
        self.ui = st;
        r
    }

    fn refresh_scene_files(&mut self) {
        let mut files: Vec<(std::time::SystemTime, String)> = std::fs::read_dir(SCENE_DIR)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| {
                        let name = e.file_name().to_string_lossy().to_string();
                        let stem = name.strip_suffix(".sbx")?.to_string();
                        let t = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
                        Some((t, stem))
                    })
                    .collect()
            })
            .unwrap_or_default();
        files.sort_by_key(|f| std::cmp::Reverse(f.0));
        self.scene_files = files.into_iter().map(|(_, n)| n).collect();
    }

    fn menu_page(&mut self, ui: &mut ImUi, page: Menu, bottom: f32) {
        match page {
            Menu::Main => {
                ui.title("ENGINE SANDBOX");
                ui.text("BUILD MACHINES FROM REAL PHYSICS: GAS, FIRE, LIQUIDS, RIGID BODIES, JOINTS AND AUTOMATION.", COL_DIM);
                ui.space(6.0);
                if ui.button("CONTINUE (ESC)", true) {
                    self.menu = None;
                }
                if ui.button("BUILD GUIDE: YOUR FIRST ENGINE", false) {
                    self.menu = Some(Menu::Guide(0));
                }
                if ui.button("CONTROLS", false) {
                    self.menu = Some(Menu::Controls);
                }
                ui.space(6.0);
                if ui.button("NEW SANDBOX", false) {
                    self.set_world(scenes::sandbox_world(), (0, (scenes::SANDBOX_H - VIEWPORT_H) as isize));
                    self.menu = None;
                }
                if ui.button("NEW EMPTY WORLD", false) {
                    self.set_world(scenes::empty_world(scenes::SANDBOX_W, scenes::SANDBOX_H), (0, (scenes::SANDBOX_H - VIEWPORT_H) as isize));
                    self.menu = None;
                }
                if ui.button("DEMO: OTTO ENGINE", false) {
                    self.load_engine(false);
                    self.menu = None;
                }
                if ui.button("DEMO: DIESEL ENGINE", false) {
                    self.load_engine(true);
                    self.menu = None;
                }
                if ui.button("DEMO: INLINE-4 ENGINE", false) {
                    self.load_demo("inline4");
                    self.menu = None;
                }
                if ui.button("DEMO: ENGINE DRIVING A MACHINE", false) {
                    self.load_demo("clutch");
                    self.menu = None;
                }
                for (key, label) in [
                    ("v2", "DEMO: V2 ENGINE"),
                    ("boxer", "DEMO: BOXER ENGINE"),
                    ("compressor", "DEMO: ENGINE + AIR COMPRESSOR"),
                    ("windmill", "DEMO: WINDMILL"),
                    ("pump", "DEMO: WATER PUMP"),
                    ("wheel", "DEMO: WATER WHEEL"),
                    ("pneumatic", "DEMO: PNEUMATIC ACTUATOR"),
                ] {
                    if ui.button(label, false) {
                        self.load_demo(key);
                        self.menu = None;
                    }
                }
                if ui.button("DEMO: GEARS AND MECHANISMS", false) {
                    let (g, cam) = scenes::mechanisms_demo();
                    self.set_world(g, cam);
                    self.show_joints = true;
                    self.say("GEARS DEMO: MOTOR -> GEARS -> BELT (CLUTCH AT 4 S), RACK JACK, SPRING");
                    self.menu = None;
                }
                ui.space(6.0);
                if ui.button("SAVE SCENE AS...", false) {
                    self.menu = Some(Menu::Save);
                }
                if ui.button("LOAD SCENE...", false) {
                    self.refresh_scene_files();
                    self.menu = Some(Menu::Load);
                }
                ui.space(6.0);
                if ui.button("QUIT", false) {
                    self.quit = true;
                }
            }
            Menu::Save => {
                ui.title("SAVE SCENE");
                ui.text("CLICK THE NAME, TYPE, PRESS ENTER.", COL_DIM);
                let name = self.save_name.clone();
                if let Some(n) = ui.text_field("NAME", &name) {
                    let n: String = n.trim().chars().map(|c| if c == ' ' { '_' } else { c }).collect();
                    if !n.is_empty() {
                        self.save_name = n;
                    }
                }
                if ui.button(&format!("SAVE AS {}", self.save_name.to_uppercase()), true) {
                    let n = self.save_name.clone();
                    self.save_to(&n);
                    self.menu = None;
                }
                if ui.button("BACK", false) {
                    self.menu = Some(Menu::Main);
                }
                let status = self.status.clone();
                ui.text(&status, if self.status_warn { COL_WARN } else { COL_OK });
            }
            Menu::Load => {
                ui.title("LOAD SCENE");
                if self.scene_files.is_empty() {
                    ui.text("NO SAVED SCENES YET (SCENES FOLDER). SAVE ONE WITH F5 OR SAVE AS.", COL_DIM);
                }
                let max_rows = ((bottom - ui.y - 60.0) / 19.0).max(1.0) as usize;
                let files = self.scene_files.clone();
                for f in files.iter().take(max_rows) {
                    if ui.button(&f.to_uppercase(), false) {
                        self.load_from(f);
                        self.save_name = f.clone();
                        self.menu = None;
                    }
                }
                if ui.button("BACK", false) {
                    self.menu = Some(Menu::Main);
                }
            }
            Menu::Controls => {
                ui.title("CONTROLS");
                for line in CONTROLS_TEXT {
                    ui.text(line, if line.ends_with(':') { COL_HEAD } else { COL_TEXT });
                }
                ui.space(6.0);
                if ui.button("BACK", false) {
                    self.menu = Some(Menu::Main);
                }
            }
            Menu::Guide(k) => {
                let k = k.min(GUIDE.len() - 1);
                let (title, lines) = GUIDE[k];
                ui.title(&format!("{}/{}  {title}", k + 1, GUIDE.len()));
                for line in lines.iter() {
                    ui.text(line, if line.starts_with('-') { COL_TEXT } else { COL_DIM });
                    ui.space(2.0);
                }
                ui.y = ui.y.max(bottom - 3.0 * 19.0 - 8.0);
                match ui.choice(&["< PREV", "NEXT >"], None, 2) {
                    Some(0) => self.menu = Some(Menu::Guide(k.saturating_sub(1))),
                    Some(1) => self.menu = Some(Menu::Guide((k + 1).min(GUIDE.len() - 1))),
                    _ => {}
                }
                match ui.choice(&["CLOSE AND BUILD", "MAIN MENU"], None, 2) {
                    Some(0) => self.menu = None,
                    Some(1) => self.menu = Some(Menu::Main),
                    _ => {}
                }
            }
        }
    }

    // ── Panel ────────────────────────────────────────────────────────────

    pub(crate) fn panel(&mut self, ui: &mut ImUi) {
        let label = if self.inspect { "INSPECT ON (I)" } else { "INSPECT (I)" };
        if ui.button(label, self.inspect) {
            self.inspect = !self.inspect;
        }
        let labels: Vec<&str> = TABS.iter().map(|(_, l)| *l).collect();
        let sel = TABS.iter().position(|(t, _)| *t == self.tab);
        if let Some(i) = ui.choice(&labels, sel, 3) {
            self.tab = TABS[i].0;
        }
        ui.space(4.0);
        match self.tab {
            Tab::Mat => self.panel_mat(ui),
            Tab::Body => self.panel_body(ui),
            Tab::Joint => self.panel_joint(ui),
            Tab::Auto => self.panel_auto(ui),
            Tab::Scene => self.panel_scene(ui),
            Tab::View => self.panel_view(ui),
        }
        // Pasek stanu na dole panelu.
        let col = if self.status_warn { COL_WARN } else { COL_OK };
        ui.y = ui.y.max(ui.wh - 34.0);
        let status = self.status.clone();
        ui.text(&status, col);
    }

    fn panel_mat(&mut self, ui: &mut ImUi) {
        ui.heading("MATERIALS");
        let items: Vec<([u8; 4], &str)> = PAINT_OPTIONS[..PAINT_OPTION_COUNT].iter().map(|p| (p.swatch_color(), p.label())).collect();
        let sel = PAINT_OPTIONS[..PAINT_OPTION_COUNT].iter().position(|p| *p == self.brush.paint);
        if let Some(i) = ui.swatches(&items, sel) {
            self.brush.paint = PAINT_OPTIONS[i];
        }
        self.shape_choice(ui);
        let mut r = self.brush.radius as f32;
        if ui.slider("BRUSH RADIUS", &mut r, 0.0, 30.0, false, &format!("{}", self.brush.radius)) {
            self.brush.radius = r.round() as isize;
        }
        if self.brush.paint == PaintKind::PumpPlace {
            let d = ["RIGHT", "LEFT", "DOWN", "UP"][self.brush.pump_dir as usize];
            ui.text(&format!("FAN BLOWS {d} (R ROTATES)"), COL_TEXT);
        }
        if self.brush.paint == PaintKind::Material(Material::CheckValve) {
            let d = ["RIGHT", "LEFT", "DOWN", "UP"][self.brush.pump_dir as usize];
            ui.text(&format!("CHECK VALVE LETS GAS FLOW {d} ONLY (R ROTATES). OPENS BY ITSELF AT 0.01 BAR, CLOSES ON BACKFLOW. LIGHT EDGE = OUTLET.", ), COL_TEXT);
        }
        ui.text("LMB PAINT  RMB HEAT  MMB BLAST", COL_DIM);
        ui.text("VALVE: OPENED/CLOSED BY RULES. SPARK/INJECT: FIRED BY RULES (AUTO TAB)", COL_DIM);
    }

    fn shape_choice(&mut self, ui: &mut ImUi) {
        let sel = SHAPES.iter().position(|(sh, _)| *sh == self.shape);
        if let Some(i) = ui.choice(&SHAPES.iter().map(|s| s.1).collect::<Vec<_>>(), sel, 4) {
            self.shape = SHAPES[i].0;
        }
        if self.shape != BrushShape::Circle {
            ui.text("DRAG FROM START TO END. LINE/BOX THICKNESS = BRUSH SIZE.", COL_DIM);
        }
    }

    fn panel_body(&mut self, ui: &mut ImUi) {
        ui.heading("RIGID BODIES");
        let tools = [(BodyTool::Draw, "DRAW"), (BodyTool::Select, "SELECT"), (BodyTool::Fix, "FIX"), (BodyTool::Delete, "DELETE")];
        let sel = tools.iter().position(|(t, _)| *t == self.body_tool);
        if let Some(i) = ui.choice(&tools.iter().map(|t| t.1).collect::<Vec<_>>(), sel, 4) {
            self.body_tool = tools[i].0;
        }
        match self.body_tool {
            BodyTool::Draw => {
                ui.text(&format!("MATERIAL: {} (MAT TAB)", self.brush.paint.label()), COL_TEXT);
                self.shape_choice(ui);
                ui.text("PAINT THE SHAPE, THEN CREATE. ERASE REMOVES FROM SHAPE.", COL_DIM);
                ui.checkbox("ROTATING", &mut self.body_spin);
                ui.checkbox("FIXED IN PLACE", &mut self.body_fixed);
                let n = self.body_buffer.len();
                if ui.button(&format!("CREATE ({n} CELLS) ENTER"), n > 0) {
                    let msg = commit_body_buffer(&mut self.grid, &mut self.body_buffer, self.body_spin, self.body_fixed);
                    self.say(msg);
                }
                if ui.button("CLEAR SHAPE", false) {
                    self.body_buffer.clear();
                }
            }
            BodyTool::Select => {
                ui.text("CLICK A BODY", COL_DIM);
            }
            BodyTool::Fix => ui.text("CLICK A BODY TO PIN IT TO THE WORLD / FREE IT", COL_DIM),
            BodyTool::Delete => ui.text("CLICK A BODY TO DELETE IT", COL_DIM),
        }
        if let Some(b) = self.selected_body.filter(|&b| b < self.grid.rotating_body_count()) {
            self.target_rpm_ui(ui);
            ui.heading(&format!("BODY {b}"));
            if let Some((x, y, ang, w)) = self.grid.body_kinematics(b) {
                ui.text(&format!("MASS {:.1} KG", self.grid.body_mass_kg(b)), COL_TEXT);
                ui.text(&format!("POS {x:.1},{y:.1}  ANG {:.0}", ang.to_degrees().rem_euclid(360.0)), COL_TEXT);
                ui.text(&format!("RPM {:.1}", w * 60.0 / std::f32::consts::TAU), COL_TEXT);
            }
            let fixed = self.grid.body_is_fixed(b);
            if ui.button(if fixed { "UNFIX" } else { "FIX" }, fixed) {
                self.grid.set_body_fixed(b, !fixed);
            }
            if ui.button("DELETE BODY", false) {
                self.grid.remove_rotating_body(b);
                self.selected_body = None;
                self.probe = Probe::None;
            }
        }
        ui.text(&format!("{} BODIES", self.grid.rotating_body_count()), COL_DIM);
    }

    fn panel_joint(&mut self, ui: &mut ImUi) {
        if let Some(k) = self.selected_joint.filter(|&k| k < self.grid.joints().len()) {
            self.panel_joint_edit(ui, k);
            ui.space(6.0);
        } else {
            self.selected_joint = None;
        }
        ui.heading("JOINTS");
        let tools = [
            (JointTool::Pin, "PIN"),
            (JointTool::Slide, "SLIDE"),
            (JointTool::Rod, "ROD"),
            (JointTool::Weld, "WELD"),
            (JointTool::Delete, "DEL"),
            (JointTool::Gear, "GEAR"),
            (JointTool::Belt, "BELT"),
            (JointTool::Rack, "RACK"),
            (JointTool::Spring, "SPRING"),
        ];
        let sel = tools.iter().position(|(t, _)| *t == self.joint.tool);
        if let Some(i) = ui.choice(&tools.iter().map(|t| t.1).collect::<Vec<_>>(), sel, 5) {
            self.joint.tool = tools[i].0;
            self.joint.pending = None;
        }
        let help = match self.joint.tool {
            JointTool::Pin => "CLICK A POINT: PINS THE BODY TO THE WORLD, OR TWO OVERLAPPING BODIES TOGETHER (AXLE, CRANK PIN).",
            JointTool::Slide => "CLICK THE BODY, THEN A POINT ALONG THE AXIS (PISTON IN A CYLINDER). NO ROTATION.",
            JointTool::Rod => "CLICK A POINT ON BODY 1, THEN ON BODY 2 OR WORLD: RIGID ROD (CONNECTING ROD).",
            JointTool::Weld => "CLICK BODY 1, THEN BODY 2 (EMPTY = WORLD): GLUES THEM.",
            JointTool::Delete => "CLICK NEAR A JOINT MARKER.",
            JointTool::Gear => "MESHING GEARS: CLICK WHEEL 1, THEN WHEEL 2 (EACH ON ITS OWN PIN). THEY TURN OPPOSITE WAYS, SPEED RATIO = RADIUS RATIO.",
            JointTool::Belt => "BELT / CHAIN: CLICK PULLEY 1, THEN PULLEY 2. SAME DIRECTION, RATIO = RADIUS RATIO. CAN BE FAR APART.",
            JointTool::Rack => "RACK AND PINION: CLICK THE WHEEL, THEN THE RACK WHERE THEY TOUCH (RACK USUALLY ON A SLIDE). ROTATION <-> LINE.",
            JointTool::Spring => "SPRING: CLICK A POINT ON A BODY, THEN THE OTHER END (BODY OR WORLD). REST LENGTH = DISTANCE NOW.",
        };
        ui.text(help, COL_DIM);
        match self.joint.tool {
            JointTool::Pin => {
                let f = self.joint.friction;
                ui.slider("BEARING FRICTION", &mut self.joint.friction, 0.1, 5000.0, true, &format!("{f:.0} NM"));
                ui.checkbox("MOTOR", &mut self.joint.motor);
                if self.joint.motor {
                    let r = self.joint.motor_rpm;
                    ui.slider("MOTOR SPEED", &mut self.joint.motor_rpm, -600.0, 600.0, false, &format!("{r:.0} RPM"));
                    let t = self.joint.motor_torque;
                    ui.slider("MOTOR MAX TORQUE", &mut self.joint.motor_torque, 1.0, 100000.0, true, &format!("{t:.0} NM"));
                }
            }
            JointTool::Slide => {
                let f = self.joint.friction;
                ui.slider("SLIDE FRICTION", &mut self.joint.friction, 0.1, 5000.0, true, &format!("{f:.0} N"));
            }
            JointTool::Gear | JointTool::Belt => {
                ui.checkbox("RATIO FROM WHEEL SIZES", &mut self.joint.auto_ratio);
                if !self.joint.auto_ratio {
                    let r = self.joint.ratio;
                    let txt = format!("{r:.2}X");
                    ui.slider("SPEED RATIO (WHEEL 2 / WHEEL 1)", &mut self.joint.ratio, 0.05, 20.0, true, &txt);
                }
            }
            JointTool::Spring => {
                let k = self.joint.stiffness;
                let txt = format!("{k:.0} N/M");
                ui.slider("STIFFNESS", &mut self.joint.stiffness, 10.0, 1.0e6, true, &txt);
                let c = self.joint.damping;
                let txt = format!("{c:.0} NS/M");
                ui.slider("DAMPING", &mut self.joint.damping, 0.0, 20000.0, false, &txt);
            }
            _ => {}
        }
        if self.joint.pending.is_some() && ui.button("CANCEL (ESC)", false) {
            self.joint.pending = None;
        }
        ui.heading(&format!("{} JOINTS (CLICK TO EDIT)", self.grid.joints().len()));
        let mut del = None;
        let mut sel = None;
        for (k, j) in self.grid.joints().iter().enumerate().take(12) {
            let a = j.body_a.map_or("W".to_string(), |a| a.to_string());
            let kind = match j.kind {
                JointKind::Revolute { motor: Some(_), .. } => "PIN+M",
                JointKind::Revolute { .. } => "PIN",
                JointKind::Prismatic { .. } => "SLIDE",
                JointKind::Distance { .. } => "ROD",
                JointKind::Weld { .. } => "WELD",
                JointKind::Gear { ratio, engaged, .. } => match (ratio < 0.0, engaged) {
                    (true, true) => "GEAR",
                    (false, true) => "BELT",
                    _ => "OFF",
                },
                JointKind::RackPinion { .. } => "RACK",
                JointKind::Spring { .. } => "SPRING",
            };
            match ui.list_row(&format!("J{k} {kind} {a}-{}", j.body_b), None, COL_TEXT, self.selected_joint == Some(k)) {
                Some(RowHit::Delete) => del = Some(k),
                Some(RowHit::Select) => sel = Some(k),
                None => {}
            }
        }
        if let Some(k) = sel {
            self.selected_joint = if self.selected_joint == Some(k) { None } else { Some(k) };
        }
        if let Some(k) = del {
            self.grid.remove_joint(k);
            self.selected_joint = None;
            self.say(format!("JOINT J{k} DELETED"));
        }
    }

    /// Edycja wybranego więzu: tarcie i silnik, na żywo.
    fn panel_joint_edit(&mut self, ui: &mut ImUi, k: usize) {
        let j = self.grid.joints()[k];
        ui.heading(&format!("EDIT JOINT J{k}"));
        match j.kind {
            JointKind::Revolute { motor, friction_torque } => {
                ui.text(&format!("PIN: BODY {} TO {}", j.body_b, j.body_a.map_or("WORLD".into(), |a| format!("BODY {a}"))), COL_TEXT);
                let mut f = friction_torque;
                let txt = format!("{f:.0} NM");
                if ui.slider("BEARING FRICTION", &mut f, 0.1, 5000.0, true, &txt) {
                    self.grid.set_joint_friction(k, f);
                }
                let mut on = motor.is_some();
                let m = motor.unwrap_or(Motor { speed_rad_s: self.joint.motor_rpm * std::f32::consts::TAU / 60.0, max_torque: self.joint.motor_torque });
                let mut rpm = m.speed_rad_s * 60.0 / std::f32::consts::TAU;
                let mut tq = m.max_torque;
                let mut changed = ui.checkbox("MOTOR ON", &mut on);
                if on {
                    changed |= { let txt = format!("{rpm:.0} RPM"); ui.slider("MOTOR SPEED", &mut rpm, -600.0, 600.0, false, &txt) };
                    changed |= { let txt = format!("{tq:.0} NM"); ui.slider("MOTOR MAX TORQUE", &mut tq, 1.0, 100000.0, true, &txt) };
                }
                if changed {
                    let motor = on.then_some(Motor { speed_rad_s: rpm * std::f32::consts::TAU / 60.0, max_torque: tq });
                    self.grid.set_joint_motor(k, motor);
                }
                ui.text("A RULE WITH ACTUATOR MOTOR CAN SWITCH THIS MOTOR (STARTER).", COL_DIM);
            }
            JointKind::Prismatic { friction_force, .. } => {
                ui.text(&format!("SLIDE: BODY {}", j.body_b), COL_TEXT);
                let mut f = friction_force;
                let txt = format!("{f:.0} N");
                if ui.slider("SLIDE FRICTION", &mut f, 0.1, 5000.0, true, &txt) {
                    self.grid.set_joint_friction(k, f);
                }
            }
            JointKind::Distance { length_m } => ui.text(&format!("ROD, LENGTH {:.2} M", length_m), COL_TEXT),
            JointKind::Weld { .. } => ui.text("WELD (NO PARAMETERS)", COL_TEXT),
            JointKind::Gear { ratio, engaged, .. } => {
                ui.text(&format!("{}: BODY {} TURNS {:.2}X BODY {}", if ratio < 0.0 { "GEAR" } else { "BELT" }, j.body_b, ratio, j.body_a.unwrap_or(0)), COL_TEXT);
                let mut mag = ratio.abs();
                let txt = format!("{mag:.2}X");
                if ui.slider("SPEED RATIO", &mut mag, 0.05, 20.0, true, &txt) {
                    self.grid.set_joint_params(k, mag.copysign(ratio), 0.0);
                }
                let mut on = engaged;
                if ui.checkbox("ENGAGED (CLUTCH)", &mut on) {
                    self.grid.set_joint_engaged(k, on);
                }
                ui.text("AUTO: ACTUATOR CLUTCH ENGAGES IT BY A RULE.", COL_DIM);
            }
            JointKind::RackPinion { radius_m, engaged, .. } => {
                ui.text(&format!("RACK: WHEEL {} MOVES BODY {}, {:.2} M PER RADIAN", j.body_a.unwrap_or(0), j.body_b, radius_m.abs()), COL_TEXT);
                let mut on = engaged;
                if ui.checkbox("ENGAGED (CLUTCH)", &mut on) {
                    self.grid.set_joint_engaged(k, on);
                }
            }
            JointKind::Spring { rest_m, stiffness, damping } => {
                ui.text(&format!("SPRING, REST LENGTH {rest_m:.2} M"), COL_TEXT);
                let (mut kk, mut cc) = (stiffness, damping);
                let t1 = format!("{kk:.0} N/M");
                let t2 = format!("{cc:.0} NS/M");
                let ch1 = ui.slider("STIFFNESS", &mut kk, 10.0, 1.0e6, true, &t1);
                let ch2 = ui.slider("DAMPING", &mut cc, 0.0, 20000.0, false, &t2);
                if ch1 || ch2 {
                    self.grid.set_joint_params(k, kk, cc);
                }
            }
        }
        match ui.choice(&["DONE", "DELETE"], None, 2) {
            Some(0) => self.selected_joint = None,
            Some(1) => {
                self.grid.remove_joint(k);
                self.selected_joint = None;
                self.say(format!("JOINT J{k} DELETED"));
            }
            _ => {}
        }
    }

    fn threshold_range(&self, kind: SensorKind) -> (f32, f32, bool, &'static str) {
        let period = if self.auto.period720 { 720.0 } else { 360.0 };
        match kind {
            SensorKind::Temp => (0.0, 3000.0, false, "K"),
            SensorKind::Pres => (0.01, 200.0, true, "BAR"),
            SensorKind::Level => (0.0, 1.0, false, ""),
            SensorKind::Angle => (0.0, period, false, "DEG"),
            SensorKind::Rpm => (0.0, 3000.0, false, "RPM"),
            SensorKind::PosX => (0.0, self.grid.width as f32, false, ""),
            SensorKind::PosY => (0.0, self.grid.height as f32, false, ""),
            SensorKind::Time => (0.0, 600.0, false, "S"),
            SensorKind::JointLen => (0.0, 100.0, false, "CELLS"),
        }
    }

    /// Sterowanie obrotami wybranego wału: suwak docelowych RPM (progi bramek
    /// „RPM poniżej” jego reguł) albo przycisk dodający takie ograniczenie do
    /// reguł wtrysku silnika gracza.
    fn target_rpm_ui(&mut self, ui: &mut ImUi) {
        let Some(b) = self.selected_body.filter(|&b| b < self.grid.rotating_body_count()) else { return };
        match self.grid.rpm_limit(b) {
            Some(mut rpm) => {
                ui.heading("ENGINE SPEED");
                let label = format!("{rpm:.0} RPM");
                if ui.slider("TARGET RPM", &mut rpm, 100.0, 600.0, false, &label) {
                    self.grid.set_rpm_limit(b, rpm.max(1.0));
                }
                ui.text("INJECTION SKIPS CYCLES ABOVE THE TARGET. TOO LOW + HEAVY LOAD = STALL (USE A HEAVIER FLYWHEEL)", COL_DIM);
                ui.space(4.0);
            }
            None if self.grid.add_rpm_limit(b, 300.0, false) > 0 => {
                ui.heading("ENGINE SPEED");
                if ui.button("ADD SPEED LIMIT (300 RPM)", false) {
                    let n = self.grid.add_rpm_limit(b, 300.0, true);
                    self.say(format!("SPEED LIMIT ADDED TO {n} INJECTOR RULE(S) - MOVE TARGET RPM"));
                }
                ui.space(4.0);
            }
            None => {}
        }
    }

    fn panel_auto(&mut self, ui: &mut ImUi) {
        if ui.button(if self.program.open { "PROGRAM (TEXT) - OPEN" } else { "PROGRAM (TEXT)" }, self.program.open) {
            if self.program.open {
                self.program.open = false;
            } else {
                self.open_program();
            }
        }
        self.target_rpm_ui(ui);
        if let Some(k) = self.selected_rule.filter(|&k| k < self.grid.automation_rules().len()) {
            self.panel_rule_edit(ui, k);
            ui.space(4.0);
            if ui.button("+ NEW RULE", false) {
                self.selected_rule = None;
            }
            self.rule_list(ui);
            return;
        }
        self.selected_rule = None;
        ui.heading("NEW AUTOMATION RULE");
        ui.text("SENSOR", COL_DIM);
        let sel = SENSOR_KINDS.iter().position(|(k, _)| *k == self.auto.sensor);
        if let Some(i) = ui.choice(&SENSOR_KINDS.iter().map(|k| k.1).collect::<Vec<_>>(), sel, 4) {
            self.auto.sensor = SENSOR_KINDS[i].0;
            let period = if self.auto.period720 { 720.0 } else { 360.0 };
            let (t, f, to) = default_threshold(self.auto.sensor, period, &self.grid);
            (self.auto.threshold, self.auto.from, self.auto.to) = (t, f, to);
            self.auto.stage = AutoStage::Sensor;
        }
        if self.auto.sensor == SensorKind::Angle {
            let mut p = self.auto.period720;
            if ui.checkbox("720 DEG CYCLE (4-STROKE CAM)", &mut p) {
                self.auto.period720 = p;
            }
        }
        let modes = [(ModeKind::Above, "ABOVE"), (ModeKind::Below, "BELOW"), (ModeKind::Window, "WINDOW")];
        let sel = modes.iter().position(|(m, _)| *m == self.auto.mode);
        if let Some(i) = ui.choice(&modes.iter().map(|m| m.1).collect::<Vec<_>>(), sel, 3) {
            self.auto.mode = modes[i].0;
        }
        let (lo, hi, log, unit) = self.threshold_range(self.auto.sensor);
        if self.auto.mode == ModeKind::Window {
            let (f, t) = (self.auto.from, self.auto.to);
            ui.slider("FROM", &mut self.auto.from, lo, hi, log, &format!("{f:.1} {unit}"));
            ui.slider("TO (FROM>TO WRAPS)", &mut self.auto.to, lo, hi, log, &format!("{t:.1} {unit}"));
        } else {
            let t = self.auto.threshold;
            ui.slider("THRESHOLD", &mut self.auto.threshold, lo, hi, log, &format!("{t:.1} {unit}"));
        }
        ui.text("ACTUATOR (ON WHILE CONDITION HOLDS)", COL_DIM);
        let sel = ACT_KINDS.iter().position(|(k, _)| *k == self.auto.act);
        if let Some(i) = ui.choice(&ACT_KINDS.iter().map(|k| k.1).collect::<Vec<_>>(), sel, 3) {
            self.auto.act = ACT_KINDS[i].0;
        }
        match self.auto.act {
            ActKind::Injector => {
                let n = self.auto.nozzle_mm2;
                ui.slider("NOZZLE AREA", &mut self.auto.nozzle_mm2, 0.01, 20.0, true, &format!("{n:.2} MM2"));
                let r = self.auto.rail_bar;
                ui.slider("FUEL PRESSURE", &mut self.auto.rail_bar, 0.2, 2000.0, true, &format!("{r:.1} BAR"));
                let d = self.auto.dose_g;
                ui.slider("DOSE PER CYCLE", &mut self.auto.dose_g, 0.0, 20.0, false, &dose_label(d));
            }
            ActKind::Heater => {
                let k = self.auto.heater_kw;
                ui.slider("POWER (RADIUS = BRUSH)", &mut self.auto.heater_kw, 0.01, 100.0, true, &format!("{k:.2} KW"));
            }
            ActKind::Fan => {
                let s = self.auto.fan_speed;
                ui.slider("AIR SPEED (DIR: R KEY)", &mut self.auto.fan_speed, 0.1, 50.0, true, &format!("{s:.1} M/S"));
            }
            ActKind::Motor => {
                let r = self.auto.motor_rpm;
                ui.slider("MOTOR SPEED", &mut self.auto.motor_rpm, -600.0, 600.0, false, &format!("{r:.0} RPM"));
                let t = self.auto.motor_torque;
                ui.slider("MAX TORQUE", &mut self.auto.motor_torque, 1.0, 100000.0, true, &format!("{t:.0} NM"));
            }
            ActKind::Spark => ui.text("FIRES ONCE WHEN THE CONDITION BECOMES TRUE", COL_DIM),
            ActKind::Clutch => ui.text("ENGAGES A GEAR/BELT/RACK WHILE ACTIVE (CLICK ITS WHEEL)", COL_DIM),
            ActKind::Valve => ui.text("OPEN WHILE ACTIVE (WHOLE CONNECTED VALVE)", COL_DIM),
        }
        ui.checkbox("AND GATE (2ND CONDITION)", &mut self.auto.gate);
        if self.auto.gate {
            let sel = SENSOR_KINDS.iter().position(|(k, _)| *k == self.auto.gate_sensor);
            if let Some(i) = ui.choice(&SENSOR_KINDS.iter().map(|k| k.1).collect::<Vec<_>>(), sel, 4) {
                self.auto.gate_sensor = SENSOR_KINDS[i].0;
                let period = if self.auto.period720 { 720.0 } else { 360.0 };
                self.auto.gate_threshold = default_threshold(self.auto.gate_sensor, period, &self.grid).0;
            }
            if let Some(i) = ui.choice(&["ABOVE", "BELOW"], Some(self.auto.gate_below as usize), 2) {
                self.auto.gate_below = i == 1;
            }
            let (lo, hi, log, unit) = self.threshold_range(self.auto.gate_sensor);
            let t = self.auto.gate_threshold;
            ui.slider("GATE THRESHOLD", &mut self.auto.gate_threshold, lo, hi, log, &format!("{t:.1} {unit}"));
        }
        let step = match self.auto.stage {
            AutoStage::Sensor => {
                if self.auto.sensor.on_body() {
                    ">> CLICK THE SENSOR BODY"
                } else if self.auto.sensor == SensorKind::Time {
                    ">> CLICK ANYWHERE IN THE WORLD"
                } else {
                    ">> CLICK THE SENSOR CELL"
                }
            }
            AutoStage::Actuator(_) => ">> CLICK THE ACTUATOR",
            AutoStage::Gate(..) => ">> CLICK THE GATE SENSOR",
        };
        ui.text(step, COL_HEAD);
        if !matches!(self.auto.stage, AutoStage::Sensor) && ui.button("CANCEL (ESC)", false) {
            self.auto.stage = AutoStage::Sensor;
        }
        self.rule_list(ui);
    }

    fn rule_list(&mut self, ui: &mut ImUi) {
        ui.heading(&format!("{} RULES (CLICK TO EDIT)", self.grid.automation_rules().len()));
        let mut del = None;
        let mut sel = None;
        let n = self.grid.automation_rules().len();
        let budget = ((ui.wh - 50.0 - ui.y) / 13.0).max(0.0) as usize;
        let start = n.saturating_sub(budget);
        for k in start..n {
            let r = self.grid.automation_rules()[k];
            let active = self.grid.automation_rule_active(k);
            let dot = if !r.enabled { [0.6, 0.15, 0.15, 1.0] } else if active { [0.3, 1.0, 0.4, 1.0] } else { [0.3, 0.3, 0.32, 1.0] };
            let txt = if r.enabled { format!("{k} {}", rule_desc(&r)) } else { format!("{k} OFF {}", rule_desc(&r)) };
            match ui.list_row(&txt, Some(dot), if r.enabled { COL_TEXT } else { COL_DIM }, self.selected_rule == Some(k)) {
                Some(RowHit::Delete) => del = Some(k),
                Some(RowHit::Select) => sel = Some(k),
                None => {}
            }
        }
        if let Some(k) = sel {
            self.selected_rule = if self.selected_rule == Some(k) { None } else { Some(k) };
        }
        if let Some(k) = del {
            self.grid.remove_automation_rule(k);
            self.selected_rule = None;
            self.say(format!("RULE {k} DELETED"));
        }
    }

    /// Edycja wybranej reguły: tryb, progi/okno, parametry siłownika i
    /// warunku dodatkowego — zmiany działają od razu (strojenie rozrządu).
    fn panel_rule_edit(&mut self, ui: &mut ImUi, k: usize) {
        let mut r = self.grid.automation_rules()[k];
        let kind = sensor_kind(&r.sensor);
        let (lo, hi, log, unit) = self.threshold_range_for(kind, &r.sensor);
        let to_ui = |v: f32| if kind == SensorKind::Pres { v / 1e5 } else { v };
        let from_ui = |v: f32| if kind == SensorKind::Pres { v * 1e5 } else { v };
        ui.heading(&format!("EDIT RULE {k}"));
        ui.checkbox("RULE ON (UNTICK = SWITCH OFF)", &mut r.enabled);
        let live = self.grid.sensor_value(&r.sensor);
        ui.text(&format!("SENSOR {}  NOW {} {unit}", sensor_desc(&r.sensor), value_desc(&r.sensor, live)), COL_TEXT);
        let active = self.grid.automation_rule_active(k);
        ui.text(&format!("{} -> {}", if active { "ACTIVE" } else { "IDLE" }, rule_desc(&r).split(':').next_back().unwrap_or("")), if active { COL_OK } else { COL_DIM });
        let mode_idx = match r.mode {
            ThresholdMode::ActivateAbove => 0,
            ThresholdMode::ActivateBelow => 1,
            ThresholdMode::Window { .. } => 2,
        };
        if let Some(i) = ui.choice(&["ABOVE", "BELOW", "WINDOW"], Some(mode_idx), 3) {
            r.mode = match i {
                0 => ThresholdMode::ActivateAbove,
                1 => ThresholdMode::ActivateBelow,
                _ => match r.mode {
                    ThresholdMode::Window { .. } => r.mode,
                    _ => ThresholdMode::Window { from: r.threshold, to: r.threshold },
                },
            };
        }
        match r.mode {
            ThresholdMode::Window { from, to } => {
                let (mut f, mut t) = (to_ui(from), to_ui(to));
                { let txt = format!("{f:.1} {unit}"); ui.slider("FROM", &mut f, lo, hi, log, &txt) };
                { let txt = format!("{t:.1} {unit}"); ui.slider("TO (FROM>TO WRAPS)", &mut t, lo, hi, log, &txt) };
                r.mode = ThresholdMode::Window { from: from_ui(f), to: from_ui(t) };
            }
            _ => {
                let mut t = to_ui(r.threshold);
                { let txt = format!("{t:.1} {unit}"); ui.slider("THRESHOLD", &mut t, lo, hi, log, &txt) };
                r.threshold = from_ui(t);
            }
        }
        match &mut r.actuator {
            Actuator::Injector { nozzle_area_mm2, rail_pressure_bar, dose_g, .. } => {
                let (n, rb, d) = (*nozzle_area_mm2, *rail_pressure_bar, *dose_g);
                ui.slider("NOZZLE AREA", nozzle_area_mm2, 0.01, 20.0, true, &format!("{n:.2} MM2"));
                ui.slider("FUEL PRESSURE", rail_pressure_bar, 0.2, 2000.0, true, &format!("{rb:.1} BAR"));
                ui.slider("DOSE PER CYCLE", dose_g, 0.0, 20.0, false, &dose_label(d));
            }
            Actuator::Heater { power_watts, .. } => {
                let mut kw = *power_watts / 1000.0;
                { let txt = format!("{kw:.2} KW"); ui.slider("POWER", &mut kw, 0.01, 100.0, true, &txt) };
                *power_watts = kw * 1000.0;
            }
            Actuator::JointMotor { speed_rad_s, max_torque, .. } => {
                let mut rpm = *speed_rad_s * 60.0 / std::f32::consts::TAU;
                let t = *max_torque;
                { let txt = format!("{rpm:.0} RPM"); ui.slider("MOTOR SPEED", &mut rpm, -600.0, 600.0, false, &txt) };
                ui.slider("MAX TORQUE", max_torque, 1.0, 100000.0, true, &format!("{t:.0} NM"));
                *speed_rad_s = rpm * std::f32::consts::TAU / 60.0;
            }
            Actuator::Pump { vx, vy, .. } => {
                let mut sp = (vx.powi(2) + vy.powi(2)).sqrt();
                let (dx, dy) = if sp > 0.0 { (*vx / sp, *vy / sp) } else { (1.0, 0.0) };
                { let txt = format!("{sp:.1} M/S"); ui.slider("AIR SPEED", &mut sp, 0.1, 50.0, true, &txt) };
                (*vx, *vy) = (dx * sp, dy * sp);
            }
            _ => {}
        }
        if let Some(g) = &mut r.gate {
            let gk = sensor_kind(&g.sensor);
            let (glo, ghi, glog, gunit) = self.threshold_range_for(gk, &g.sensor);
            let scale = if gk == SensorKind::Pres { 1e5 } else { 1.0 };
            let mut t = g.threshold / scale;
            let below = matches!(g.mode, ThresholdMode::ActivateBelow);
            ui.text(&format!("AND {} {}", sensor_desc(&g.sensor), if below { "BELOW" } else { "ABOVE" }), COL_TEXT);
            { let txt = format!("{t:.1} {gunit}"); ui.slider("GATE THRESHOLD", &mut t, glo, ghi, glog, &txt) };
            g.threshold = t * scale;
        }
        if let Some(slot) = self.grid.automation_rule_mut(k) {
            *slot = r;
        }
        match ui.choice(&["DONE", "DELETE"], None, 2) {
            Some(0) => self.selected_rule = None,
            Some(1) => {
                self.grid.remove_automation_rule(k);
                self.selected_rule = None;
                self.say(format!("RULE {k} DELETED"));
            }
            _ => {}
        }
    }

    fn threshold_range_for(&self, kind: SensorKind, sensor: &Sensor) -> (f32, f32, bool, &'static str) {
        if let Sensor::BodyAngle { period_deg, .. } = *sensor {
            return (0.0, period_deg, false, "DEG");
        }
        self.threshold_range(kind)
    }

    fn panel_scene(&mut self, ui: &mut ImUi) {
        ui.heading("SCENE");
        let name = self.save_name.clone();
        if let Some(n) = ui.text_field("NAME (CLICK, TYPE, ENTER)", &name) {
            let n: String = n.trim().chars().map(|c| if c == ' ' { '_' } else { c }).collect();
            if !n.is_empty() {
                self.save_name = n;
            }
        }
        match ui.choice(&["SAVE", "LOAD..."], None, 2) {
            Some(0) => {
                let n = self.save_name.clone();
                self.save_to(&n);
            }
            Some(1) => {
                self.refresh_scene_files();
                self.menu = Some(Menu::Load);
            }
            _ => {}
        }
        if ui.button("QUICK SAVE (F5)", false) {
            self.save_to("quick");
        }
        if ui.button("QUICK LOAD (F9)", false) {
            self.load_from("quick");
        }
        ui.heading("NEW");
        if ui.button("SANDBOX", false) {
            self.set_world(scenes::sandbox_world(), (0, (scenes::SANDBOX_H - VIEWPORT_H) as isize));
            self.say("NEW SANDBOX");
        }
        if ui.button("EMPTY WORLD", false) {
            self.set_world(scenes::empty_world(scenes::SANDBOX_W, scenes::SANDBOX_H), (0, (scenes::SANDBOX_H - VIEWPORT_H) as isize));
            self.say("NEW EMPTY WORLD");
        }
        ui.heading("DEMO ENGINES");
        if ui.button("OTTO (PETROL + SPARK)", false) {
            self.load_engine(false);
        }
        if ui.button("DIESEL (COMPRESSION)", false) {
            self.load_engine(true);
        }
        if ui.button("INLINE-4 ENGINE", false) {
            self.load_demo("inline4");
        }
        if ui.button("ENGINE DRIVING A MACHINE", false) {
            self.load_demo("clutch");
        }
        for (key, label) in [("v2", "V2 ENGINE"), ("boxer", "BOXER ENGINE"), ("compressor", "ENGINE + AIR COMPRESSOR"), ("windmill", "WINDMILL"), ("pump", "WATER PUMP"), ("wheel", "WATER WHEEL"), ("pneumatic", "PNEUMATIC ACTUATOR")] {
            if ui.button(label, false) {
                self.load_demo(key);
            }
        }
        if ui.button("GEARS AND MECHANISMS", false) {
            let (g, cam) = scenes::mechanisms_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("GEARS DEMO: MOTOR -> GEARS -> BELT (CLUTCH AT 4 S), RACK JACK, SPRING");
        }
        ui.text("DEMOS ARE BUILT ONLY FROM PLAYER PARTS - INSPECT THEIR JOINTS AND RULES, CHANGE THEM, OR BUILD YOUR OWN.", COL_DIM);
        ui.space(4.0);
        ui.text(
            &format!(
                "WORLD {}X{}  BODIES {}  JOINTS {}  RULES {}",
                self.grid.width,
                self.grid.height,
                self.grid.rotating_body_count(),
                self.grid.joints().len(),
                self.grid.automation_rules().len()
            ),
            COL_TEXT,
        );
    }

    fn panel_view(&mut self, ui: &mut ImUi) {
        ui.heading("VIEW");
        let modes = [
            (ViewMode::Normal, "NORMAL"),
            (ViewMode::Pressure, "PRESS"),
            (ViewMode::Temperature, "TEMP"),
            (ViewMode::Fuel, "FUEL"),
            (ViewMode::Oxygen, "O2"),
            (ViewMode::Products, "EXHST"),
            (ViewMode::Velocity, "SPEED"),
        ];
        let sel = modes.iter().position(|(m, _)| *m == self.view);
        if let Some(i) = ui.choice(&modes.iter().map(|m| m.1).collect::<Vec<_>>(), sel, 4) {
            self.view = modes[i].0;
        }
        ui.checkbox("SHOW JOINTS", &mut self.show_joints);
        let mut gpu_on = self.grid.gpu_solver_name().is_some();
        let label = match (self.grid.gpu_solver_name(), &self.parked_gpu) {
            (Some(_), _) | (None, Some(_)) => "GPU PRESSURE SOLVER",
            (None, None) => "GPU SOLVER (UNAVAILABLE)",
        };
        if ui.checkbox(label, &mut gpu_on) {
            if gpu_on {
                self.grid.set_gpu_solver(self.parked_gpu.take());
            } else {
                self.parked_gpu = self.grid.take_gpu_solver();
            }
        }
        ui.text("CLICK THE WORLD TO PROBE A CELL (PRESSURE) OR A BODY (RPM).", COL_DIM);
        ui.heading("SIMULATION");
        let mut paused = self.paused;
        if ui.checkbox("PAUSE (SPACE, . = STEP)", &mut paused) {
            self.paused = paused;
        }
        let s = self.sim_speed;
        ui.slider("SPEED", &mut self.sim_speed, 0.0, 3.0, false, &format!("{s:.2}X"));
        let mut g = self.grid.gravity_m_s2;
        let gt = format!("{g:.2}");
        if ui.slider("GRAVITY", &mut g, 0.0, 20.0, false, &gt) {
            self.grid.set_gravity(g);
        }
        let mut p = self.grid.ambient_pressure_pa / 1e5;
        let pt = format!("{p:.2} BAR");
        if ui.slider("AMBIENT PRESSURE", &mut p, 0.05, 3.0, true, &pt) {
            self.grid.set_ambient_pressure(p * 1e5);
        }
    }

    // ── Rysowanie świata i nakładek ──────────────────────────────────────

    pub(crate) fn render_world(&self, rgba: &mut [u8]) {
        self.grid.render_rgba_viewport_mode(rgba, self.cam.0 as usize, self.cam.1 as usize, VIEWPORT_W, VIEWPORT_H, self.view);
        overlay_rotating_bodies(rgba, &self.grid, self.cam.0, self.cam.1, self.selected_body);
        if !self.body_buffer.is_empty() {
            overlay_body_buffer_preview(rgba, &self.body_buffer, self.cam.0, self.cam.1);
        }
    }

    fn world_to_screen(&self, p: (f32, f32), ww: f32, wh: f32) -> (f32, f32) {
        let sx = PANEL_WIDTH_PX + (p.0 - self.cam.0 as f32 + 0.5) * (ww - PANEL_WIDTH_PX) / VIEWPORT_W as f32;
        let sy = (p.1 - self.cam.1 as f32 + 0.5) * wh / VIEWPORT_H as f32;
        (sx, sy)
    }

    /// Nakładki w przestrzeni okna: więzy, oczekujące kliknięcia, HUD.
    pub(crate) fn overlay(&self, v: &mut Vec<UiVertex>, ww: f32, wh: f32) {
        let cell_px = (ww - PANEL_WIDTH_PX) / VIEWPORT_W as f32;
        let th = (cell_px * 0.5).max(2.0);
        if self.show_joints || self.tab == Tab::Joint {
            for k in 0..self.grid.joints().len() {
                let Some((pa, pb)) = self.grid.joint_world_points(k) else { continue };
                let (ax, ay) = self.world_to_screen(pa, ww, wh);
                let (bx, by) = self.world_to_screen(pb, ww, wh);
                match self.grid.joints()[k].kind {
                    JointKind::Revolute { motor, .. } => {
                        let c = if motor.is_some() { [0.3, 1.0, 0.4, 0.9] } else { [1.0, 0.85, 0.2, 0.9] };
                        let s = th * 2.2;
                        push_rect(v, bx - s / 2.0, by - s / 2.0, s, s, c, ww, wh);
                        push_rect(v, bx - s / 4.0, by - s / 4.0, s / 2.0, s / 2.0, [0.1, 0.1, 0.1, 1.0], ww, wh);
                    }
                    JointKind::Prismatic { .. } => {
                        if let Some((dx, dy)) = self.grid.joint_axis_world(k) {
                            let l = 6.0 * cell_px;
                            push_line(v, ax - dx * l, ay - dy * l, ax + dx * l, ay + dy * l, th * 0.6, [0.3, 0.85, 1.0, 0.8], ww, wh);
                        }
                    }
                    JointKind::Distance { .. } => {
                        push_line(v, ax, ay, bx, by, th, [1.0, 0.55, 0.15, 0.9], ww, wh);
                    }
                    JointKind::Weld { .. } => {
                        let s = th * 1.8;
                        push_line(v, bx - s, by - s, bx + s, by + s, th * 0.6, [1.0, 0.3, 0.3, 0.9], ww, wh);
                        push_line(v, bx - s, by + s, bx + s, by - s, th * 0.6, [1.0, 0.3, 0.3, 0.9], ww, wh);
                    }
                    JointKind::Gear { ratio, engaged, .. } => {
                        let jt = self.grid.joints()[k];
                        let c = if engaged { [0.9, 0.5, 1.0, 0.9] } else { [0.5, 0.5, 0.55, 0.6] };
                        if ratio < 0.0 {
                            // Zębatki: przerywana linia między osiami.
                            let n = 10;
                            for i in (0..n).step_by(2) {
                                let (t0, t1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
                                push_line(v, ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1, th * 0.6, c, ww, wh);
                            }
                        } else {
                            // Pasek: zewnętrzne styczne obu kół.
                            let r1 = self.grid.body_radius_cells(jt.body_a.unwrap_or(0)) * cell_px;
                            let r2 = self.grid.body_radius_cells(jt.body_b) * cell_px;
                            let (dx, dy) = (bx - ax, by - ay);
                            let d = (dx * dx + dy * dy).sqrt();
                            if d > (r1 - r2).abs() + 1.0 {
                                let th0 = dy.atan2(dx);
                                let al = ((r1 - r2) / d).clamp(-1.0, 1.0).acos();
                                for sgn in [1.0f32, -1.0] {
                                    let a = th0 + sgn * al;
                                    let (cx, cy) = (a.cos(), a.sin());
                                    push_line(v, ax + r1 * cx, ay + r1 * cy, bx + r2 * cx, by + r2 * cy, th * 0.8, [0.15, 0.15, 0.15, 0.95], ww, wh);
                                    push_line(v, ax + r1 * cx, ay + r1 * cy, bx + r2 * cx, by + r2 * cy, th * 0.3, c, ww, wh);
                                }
                            }
                        }
                    }
                    JointKind::RackPinion { axis, engaged, .. } => {
                        let c = if engaged { [0.4, 1.0, 0.6, 0.9] } else { [0.5, 0.5, 0.55, 0.6] };
                        push_line(v, ax, ay, bx, by, th * 0.4, c, ww, wh);
                        let l = 5.0 * cell_px;
                        push_line(v, bx - axis.0 * l, by - axis.1 * l, bx + axis.0 * l, by + axis.1 * l, th * 0.8, c, ww, wh);
                    }
                    JointKind::Spring { .. } => {
                        // Zygzak między kotwicami.
                        let (dx, dy) = (bx - ax, by - ay);
                        let d = (dx * dx + dy * dy).sqrt().max(1.0);
                        let (px, py) = (-dy / d * th * 1.5, dx / d * th * 1.5);
                        let n = 12;
                        let mut prev = (ax, ay);
                        for i in 1..=n {
                            let t = i as f32 / n as f32;
                            let side = if i == n { 0.0 } else if i % 2 == 0 { 1.0 } else { -1.0 };
                            let p = (ax + dx * t + px * side, ay + dy * t + py * side);
                            push_line(v, prev.0, prev.1, p.0, p.1, th * 0.45, [0.6, 0.9, 1.0, 0.9], ww, wh);
                            prev = p;
                        }
                    }
                }
            }
        }
        // Pierwszy klik narzędzia więzów → linia do kursora.
        if let (Some(((px, py), _)), Some(cur)) = (self.joint.pending, self.cursor_world) {
            if self.tab == Tab::Joint {
                let (ax, ay) = self.world_to_screen((px, py), ww, wh);
                let (bx, by) = self.world_to_screen(cur, ww, wh);
                push_line(v, ax, ay, bx, by, th * 0.6, [1.0, 1.0, 1.0, 0.7], ww, wh);
            }
        }
        // Podgląd przeciąganej figury.
        if let (Some(a), Some((fx, fy))) = (self.drag_start, self.cursor_world) {
            let b = (fx.round() as isize, fy.round() as isize);
            let cells = self.shape_cells(a, b);
            let c = [1.0, 0.85, 0.3, 0.45];
            for (x, y, r) in cells.iter().take(20_000) {
                let (sx, sy) = self.world_to_screen((*x as f32, *y as f32), ww, wh);
                let half = cell_px * (*r as f32 + 0.5);
                push_rect(v, sx - half, sy - half, 2.0 * half, 2.0 * half, c, ww, wh);
            }
        }
        // Cele wybranej reguły: czujnik (żółty) i siłownik (turkus).
        if let Some(r) = self.selected_rule.and_then(|k| self.grid.automation_rules().get(k).copied()) {
            let mark = |v: &mut Vec<UiVertex>, p: (f32, f32), half_cells: f32, c: [f32; 4]| {
                let (sx, sy) = self.world_to_screen(p, ww, wh);
                let s = cell_px * half_cells.max(0.7);
                for (x0, y0, x1, y1) in [(sx - s, sy - s, sx + s, sy - s), (sx - s, sy + s, sx + s, sy + s), (sx - s, sy - s, sx - s, sy + s), (sx + s, sy - s, sx + s, sy + s)] {
                    push_line(v, x0, y0, x1, y1, 2.0, c, ww, wh);
                }
            };
            let sensor_pt = |sn: &Sensor| -> Option<((f32, f32), f32)> {
                match *sn {
                    Sensor::Temperature { x, y } | Sensor::Pressure { x, y } => Some(((x as f32, y as f32), 0.7)),
                    Sensor::LiquidLevel { x, y_top, y_bottom } => Some(((x as f32, (y_top + y_bottom) as f32 / 2.0), (y_bottom - y_top) as f32 / 2.0 + 0.7)),
                    Sensor::BodyAngle { body, .. } | Sensor::BodyRpm { body } | Sensor::BodyPositionX { body } | Sensor::BodyPositionY { body } => {
                        self.grid.body_kinematics(body).map(|(x, y, _, _)| ((x, y), 3.0))
                    }
                    Sensor::JointLength { joint } => self.grid.joint_world_points(joint).map(|(a, b)| (((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0), 1.5)),
                    Sensor::Time => None,
                }
            };
            if let Some((p, sz)) = sensor_pt(&r.sensor) {
                mark(v, p, sz, [1.0, 0.9, 0.2, 0.95]);
            }
            if let Some((p, sz)) = r.gate.and_then(|g| sensor_pt(&g.sensor)) {
                mark(v, p, sz + 0.5, [1.0, 0.6, 0.2, 0.95]);
            }
            let act_pt = match r.actuator {
                Actuator::Clutch { joint } => self.grid.joint_world_points(joint).map(|(_, pb)| (pb, 1.5)),
                Actuator::Valve { x, y } | Actuator::Spark { x, y } | Actuator::Injector { x, y, .. } => Some(((x as f32, y as f32), 0.7)),
                Actuator::Heater { x, y, radius, .. } | Actuator::Pump { x, y, radius, .. } => Some(((x as f32, y as f32), radius as f32 + 0.7)),
                Actuator::JointMotor { joint, .. } => self.grid.joint_world_points(joint).map(|(_, pb)| (pb, 1.5)),
            };
            if let Some((p, sz)) = act_pt {
                mark(v, p, sz, [0.3, 0.95, 1.0, 0.95]);
            }
        }
        // Wybrany więz: biała ramka.
        if let Some((_, pb)) = self.selected_joint.and_then(|k| self.grid.joint_world_points(k)) {
            let (sx, sy) = self.world_to_screen(pb, ww, wh);
            let s = cell_px * 2.0;
            push_line(v, sx - s, sy - s, sx + s, sy - s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
            push_line(v, sx - s, sy + s, sx + s, sy + s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
            push_line(v, sx - s, sy - s, sx - s, sy + s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
            push_line(v, sx + s, sy - s, sx + s, sy + s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
        }
        // Znacznik sondy.
        if let Probe::Cell(x, y) = self.probe {
            let (sx, sy) = self.world_to_screen((x as f32, y as f32), ww, wh);
            let s = cell_px.max(4.0);
            push_rect(v, sx - s, sy - 1.0, 2.0 * s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
            push_rect(v, sx - 1.0, sy - s, 2.0, 2.0 * s, [1.0, 1.0, 1.0, 0.9], ww, wh);
        }
        self.hud(v, ww, wh);
    }

    fn hud(&self, v: &mut Vec<UiVertex>, ww: f32, wh: f32) {
        let x0 = PANEL_WIDTH_PX + 6.0;
        let mut y = 6.0;
        let mut lines: Vec<(String, [f32; 4])> = Vec::new();
        let speed_col = if self.rt_factor < 0.5 * self.sim_speed { COL_WARN } else { COL_TEXT };
        lines.push((
            format!(
                "{}{} SIM {:.2}X REALTIME  TICK {:.0} MS  CHUNKS {}/{}",
                if self.paused { "PAUSED  " } else { "" },
                if self.grid.gpu_solver_name().is_some() { "GPU" } else { "CPU" },
                self.rt_factor,
                self.tick_ms,
                self.grid.active_chunk_stats().0,
                self.grid.active_chunk_stats().1
            ),
            speed_col,
        ));
        if let Some((fx, fy)) = self.cursor_world {
            let (x, y) = (fx.round().max(0.0) as usize, fy.round().max(0.0) as usize);
            if x < self.grid.width && y < self.grid.height {
                let m = self.grid.material_at(x, y);
                let body = self.grid.body_at_world(fx, fy).map(|b| format!(" BODY {b}")).unwrap_or_default();
                lines.push((
                    format!(
                        "{x},{y} {:?}{body}  {:.3} BAR  {:.0} K",
                        m,
                        self.grid.absolute_pressure_at(x, y) / 1e5,
                        self.grid.temperature_at(x, y)
                    ),
                    COL_TEXT,
                ));
            }
        }
        let probe_label = match self.probe {
            Probe::None => None,
            Probe::Cell(x, y) => Some(format!("PROBE {x},{y}: {:.3} BAR", self.probe_value().unwrap_or(0.0))),
            Probe::Body(b) => self.grid.body_kinematics(b).map(|(_, _, ang, w)| {
                format!("BODY {b}: {:.0} RPM  ANGLE {:.0}", w * 60.0 / std::f32::consts::TAU, ang.to_degrees().rem_euclid(720.0))
            }),
        };
        if let Some(l) = &probe_label {
            lines.push((l.clone(), COL_HEAD));
        }
        let wmax = lines.iter().map(|(l, _)| text_width(l, 1.4)).fold(0.0, f32::max).max(220.0);
        let graph_h = if probe_label.is_some() { 60.0 } else { 0.0 };
        push_rect(v, x0 - 4.0, y - 4.0, wmax + 8.0, lines.len() as f32 * 11.0 + graph_h + 6.0, [0.0, 0.0, 0.0, 0.55], ww, wh);
        for (l, c) in &lines {
            draw_text(v, l, x0, y, 1.4, *c, ww, wh);
            y += 11.0;
        }
        if probe_label.is_some() && self.probe_hist.len() > 1 {
            let (gx, gy, gw, gh) = (x0, y + 2.0, wmax, graph_h - 8.0);
            push_rect(v, gx, gy, gw, gh, [0.1, 0.1, 0.12, 0.8], ww, wh);
            let lo = self.probe_hist.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
            let hi = self.probe_hist.iter().copied().fold(f32::NEG_INFINITY, f32::max).max(lo + 1e-3);
            let n = PROBE_HISTORY as f32;
            let mut prev: Option<(f32, f32)> = None;
            for (k, &val) in self.probe_hist.iter().enumerate() {
                let px = gx + k as f32 / n * gw;
                let py = gy + gh - (val - lo) / (hi - lo) * gh;
                if let Some((qx, qy)) = prev {
                    push_line(v, qx, qy, px, py, 1.5, [1.0, 0.8, 0.3, 1.0], ww, wh);
                }
                prev = Some((px, py));
            }
            draw_text(v, &format!("{hi:.2}"), gx + gw - 40.0, gy + 2.0, 1.1, COL_DIM, ww, wh);
            draw_text(v, &format!("{lo:.2}"), gx + gw - 40.0, gy + gh - 8.0, 1.1, COL_DIM, ww, wh);
        }
        let _ = wh;
    }
}

/// Opis dawki wtrysku: 0 = wtrysk ciągły przez okno (dawka maleje z obrotami).
fn dose_label(d: f32) -> String {
    if d <= 0.0 { "OFF - FLOW WHILE OPEN".to_string() } else { format!("{d:.2} G") }
}

fn sensor_desc(s: &Sensor) -> String {
    match *s {
        Sensor::Temperature { x, y } => format!("T@{x},{y}"),
        Sensor::Pressure { x, y } => format!("P@{x},{y}"),
        Sensor::LiquidLevel { x, y_top, .. } => format!("LVL@{x},{y_top}"),
        Sensor::BodyAngle { body, period_deg } => format!("ANG{}#{body}", period_deg as i32),
        Sensor::BodyRpm { body } => format!("RPM#{body}"),
        Sensor::BodyPositionX { body } => format!("X#{body}"),
        Sensor::BodyPositionY { body } => format!("Y#{body}"),
        Sensor::Time => "TIME".to_string(),
        Sensor::JointLength { joint } => format!("LEN J{joint}"),
    }
}

fn value_desc(s: &Sensor, v: f32) -> String {
    match s {
        Sensor::Pressure { .. } => format!("{:.1}", v / 1e5),
        Sensor::LiquidLevel { .. } => format!("{:.2}", v),
        Sensor::Time => format!("{v:.1}"),
        _ => format!("{v:.0}"),
    }
}

fn cond_desc(s: &Sensor, mode: ThresholdMode, threshold: f32) -> String {
    match mode {
        ThresholdMode::ActivateAbove => format!(">{}", value_desc(s, threshold)),
        ThresholdMode::ActivateBelow => format!("<{}", value_desc(s, threshold)),
        ThresholdMode::Window { from, to } => format!(" {}-{}", value_desc(s, from), value_desc(s, to)),
    }
}

fn rule_desc(r: &AutomationRule) -> String {
    let act = match r.actuator {
        Actuator::Clutch { joint } => format!("CLUTCH J{joint}"),
        Actuator::Valve { .. } => "VALVE".to_string(),
        Actuator::Heater { power_watts, .. } => format!("HEAT{:.1}K", power_watts / 1000.0),
        Actuator::Pump { .. } => "FAN".to_string(),
        Actuator::Spark { .. } => "SPARK".to_string(),
        Actuator::Injector { .. } => "INJECT".to_string(),
        Actuator::JointMotor { joint, .. } => format!("MOT J{joint}"),
    };
    let gate = r.gate.map(|g| format!("&{}{}", sensor_desc(&g.sensor), cond_desc(&g.sensor, g.mode, g.threshold))).unwrap_or_default();
    format!("{}{}{}:{act}", sensor_desc(&r.sensor), cond_desc(&r.sensor, r.mode, r.threshold), gate)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn click(app: &mut App, x: f32, y: f32) {
        app.cursor_world = Some((x, y));
        app.world_press();
    }

    fn paint_body(app: &mut App, m: Material, cells: &[(i32, i32)]) {
        for &(x, y) in cells {
            app.body_buffer.insert((x, y), (m, materials::AMBIENT_TEMPERATURE, 0.0));
        }
        app.body_spin = true;
        app.body_fixed = false;
        let msg = commit_body_buffer(&mut app.grid, &mut app.body_buffer, true, false);
        assert!(msg.starts_with("BODY"), "{msg}");
    }

    #[test]
    fn every_tab_builds_and_accepts_clicks() {
        let mut app = App::new();
        app.load_engine(false);
        for (tab, _) in TABS {
            app.tab = tab;
            let mut v = Vec::new();
            app.run_panel(&mut v, UiInput::None, 1280.0, 720.0);
            app.overlay(&mut v, 1280.0, 720.0);
            assert!(v.len() > 100, "tab rendered almost nothing");
            // Klik w każdy wiersz panelu nie może spanikować.
            let mut y = 2.0;
            while y < 700.0 {
                let mut scratch = Vec::new();
                app.run_panel(&mut scratch, UiInput::Press(40.0, y), 1280.0, 720.0);
                app.menu = None;
                y += 7.0;
                app.tab = tab;
            }
        }
    }

    /// Gracz buduje korbę narzędziami: tarcza na przegubie ze światem,
    /// pręt na drugim przegubie, rozrusznik jako reguła automatyki.
    #[test]
    fn player_builds_motorised_crank_with_tools() {
        let mut app = App::new();
        app.set_world(scenes::empty_world(120, 80), (0, 0));
        // Tarcza R=6 wokół (40, 40).
        let disc: Vec<(i32, i32)> = (-6..=6).flat_map(|dy| (-6..=6).map(move |dx| (dx, dy))).filter(|(dx, dy)| dx * dx + dy * dy <= 36).map(|(dx, dy)| (40 + dx, 40 + dy)).collect();
        paint_body(&mut app, Material::Iron, &disc);
        // Belka 3×14 z końcem nachodzącym na tarczę przy (44, 40).
        let bar: Vec<(i32, i32)> = (0..14).flat_map(|dx| (-1..=1).map(move |dy| (44 + dx, 40 + dy))).collect();
        paint_body(&mut app, Material::Aluminium, &bar);
        assert_eq!(app.grid.rotating_body_count(), 2);

        app.tab = Tab::Joint;
        app.joint.tool = JointTool::Pin;
        app.joint.motor = false;
        click(&mut app, 40.0, 40.0); // oś tarczy do świata
        click(&mut app, 45.0, 40.0); // czop: belka + tarcza nałożone
        assert_eq!(app.grid.joints().len(), 2, "{}", app.status);
        assert!(app.grid.joints()[1].body_a.is_some(), "crank pin must join the two bodies");

        app.tab = Tab::Auto;
        app.auto.sensor = SensorKind::Rpm;
        app.auto.mode = ModeKind::Below;
        app.auto.threshold = 1000.0;
        app.auto.act = ActKind::Motor;
        app.auto.motor_rpm = 60.0;
        app.auto.motor_torque = 5000.0;
        app.auto.gate = false;
        click(&mut app, 38.0, 40.0); // czujnik: tarcza
        click(&mut app, 40.0, 40.0); // siłownik: przegub osi
        assert_eq!(app.grid.automation_rules().len(), 1, "{}", app.status);

        for _ in 0..90 {
            app.grid.step(SIM_DT as f32);
        }
        let (_, _, _, w) = app.grid.body_kinematics(0).unwrap();
        let rpm = w * 60.0 / std::f32::consts::TAU;
        assert!(rpm > 30.0, "motor rule should spin the crank, rpm = {rpm}");

        // Usunięcie tarczy zabiera jej więzy i regułę.
        app.tab = Tab::Body;
        app.body_tool = BodyTool::Delete;
        click(&mut app, 38.0, 40.0);
        assert_eq!(app.grid.rotating_body_count(), 1);
        assert!(app.grid.joints().is_empty());
        assert!(app.grid.automation_rules().is_empty());
    }

    #[test]
    fn scene_save_load_roundtrip_through_app() {
        let mut app = App::new();
        app.load_engine(true);
        for _ in 0..5 {
            app.grid.step(SIM_DT as f32);
        }
        let name = "unit_test_roundtrip";
        app.save_to(name);
        assert!(!app.status_warn, "{}", app.status);
        let rules = app.grid.automation_rules().len();
        let joints = app.grid.joints().len();
        app.set_world(scenes::empty_world(50, 50), (0, 0));
        app.load_from(name);
        assert!(!app.status_warn, "{}", app.status);
        assert_eq!(app.grid.automation_rules().len(), rules);
        assert_eq!(app.grid.joints().len(), joints);
        let _ = std::fs::remove_file(App::slot_path(name));
    }

    #[test]
    fn every_menu_page_renders_and_navigates() {
        let mut app = App::new();
        let pages = [Menu::Main, Menu::Save, Menu::Load, Menu::Controls, Menu::Guide(0), Menu::Guide(GUIDE.len() - 1)];
        for page in pages {
            app.menu = Some(page);
            let mut v = Vec::new();
            app.run_menu(&mut v, UiInput::None, 1280.0, 720.0);
            assert!(v.len() > 200, "menu page renders");
            // Klik w każdy wiersz okna (bez QUIT) nie może spanikować.
            let mut y = 40.0;
            while y < 700.0 {
                app.menu = Some(page);
                let mut scratch = Vec::new();
                app.run_menu(&mut scratch, UiInput::Press(640.0, y), 1280.0, 720.0);
                y += 9.0;
            }
        }
        // Przewodnik: NEXT przechodzi dalej.
        assert!(GUIDE.len() >= 6);
    }

    #[test]
    fn typed_value_sets_slider_and_scene_name() {
        use winit::keyboard::KeyCode as K;
        let mut app = App::new();
        app.menu = None;
        app.tab = Tab::Mat;
        // Znajdź wartość suwaka promienia pędzla: klikamy po prawej stronie
        // panelu w kolejnych wierszach, aż zacznie się edycja.
        let mut y = 50.0;
        while y < 700.0 && app.ui.edit.is_none() {
            app.tab = Tab::Mat;
            let mut s = Vec::new();
            app.run_panel(&mut s, UiInput::Press(PANEL_WIDTH_PX - 10.0, y), 1280.0, 720.0);
            y += 2.0;
        }
        assert_eq!(app.tab, Tab::Mat);
        assert!(app.ui.edit.is_some(), "clicking a slider value starts editing");
        // Wpisz 12 i Enter.
        app.ui.edit.as_mut().unwrap().1.clear();
        app.key(K::Digit1, Some("1"));
        app.key(K::Digit2, Some("2"));
        app.key(K::Enter, None);
        let mut s = Vec::new();
        app.run_panel(&mut s, UiInput::None, 1280.0, 720.0);
        assert_eq!(app.brush.radius, 12, "typed value applied");

        // Nazwa sceny w menu SAVE.
        app.menu = Some(Menu::Save);
        let mut y = 40.0;
        while y < 700.0 && app.ui.edit.is_none() {
            let mut s = Vec::new();
            app.run_menu(&mut s, UiInput::Press(640.0, y), 1280.0, 720.0);
            y += 3.0;
            if app.menu != Some(Menu::Save) {
                app.menu = Some(Menu::Save);
            }
        }
        assert!(app.ui.edit.is_some(), "name field editable");
        app.ui.edit.as_mut().unwrap().1.clear();
        for (k, t) in [(K::KeyT, "t"), (K::KeyE, "e"), (K::KeyS, "s"), (K::KeyT, "t")] {
            app.key(k, Some(t));
        }
        app.key(K::Enter, None);
        let mut s = Vec::new();
        app.run_menu(&mut s, UiInput::None, 1280.0, 720.0);
        assert_eq!(app.save_name, "test");
        // Escape zamyka menu (nie wychodzi z gry).
        app.key(K::Escape, None);
        assert_eq!(app.menu, Some(Menu::Main));
        app.key(K::Escape, None);
        assert_eq!(app.menu, None);
        assert!(!app.quit);
    }

    /// Okno programu: klik w pole edycji, klik w świat dopisuje współrzędne,
    /// linia CYL po Enter dodaje cały cylinder (4 reguły); błąd składni
    /// zostawia tekst do poprawienia.
    #[test]
    fn program_window_adds_a_cylinder_from_one_line() {
        let mut app = App::new();
        app.load_engine(false);
        app.menu = None;
        let n0 = app.grid.automation_rules().len();
        app.open_program();
        let (ww, wh) = (1280.0, 720.0);
        let mut v = Vec::new();
        app.draw_program(&mut v, ww, wh);
        // Klik wewnątrz okna jest zużyty (nie trafia w świat ani panel).
        assert!(app.program_press(PANEL_WIDTH_PX + 60.0, wh * 0.7, ww, wh));
        app.program_press_new_line_for_test();
        app.draw_program(&mut v, ww, wh);
        assert!(app.ui.edit.is_some(), "new line field focused");
        app.ui.edit.as_mut().unwrap().1 = "CYL OTTO SHAFT 0 PHASE 360 IN".into();
        // Klik w świat wstawia X,Y komórki pod kursorem.
        app.cursor_world = Some((113.0, 146.0));
        app.world_press();
        assert_eq!(app.ui.edit.as_ref().unwrap().1, "CYL OTTO SHAFT 0 PHASE 360 IN 113,146");
        app.ui.edit.as_mut().unwrap().1.push_str(" EX 125,146 INJ 112,125 PLUG 120,146 MAXRPM 250");
        app.key(winit::keyboard::KeyCode::Enter, None);
        app.draw_program(&mut v, ww, wh);
        assert_eq!(app.grid.automation_rules().len(), n0 + 4, "CYL adds four rules");
        // Błąd składni: nic nie dodaje, tekst wraca do pola.
        app.program_press_new_line_for_test();
        app.draw_program(&mut v, ww, wh);
        app.ui.edit.as_mut().unwrap().1 = "RPM#0<40 MOTOR J0".into();
        app.key(winit::keyboard::KeyCode::Enter, None);
        app.draw_program(&mut v, ww, wh);
        assert_eq!(app.grid.automation_rules().len(), n0 + 4);
        app.draw_program(&mut v, ww, wh); // następna klatka: tekst wraca do pola
        assert_eq!(app.ui.edit.as_ref().map(|e| e.1.as_str()), Some("RPM#0<40 MOTOR J0"), "text kept for fixing");
    }

    #[test]
    fn rules_and_joints_can_be_selected_and_edited_live() {
        let mut app = App::new();
        app.load_engine(false);
        app.menu = None;
        // Bez zaznaczonej bryły (inaczej nad edytorem stoi suwak TARGET RPM).
        app.selected_body = None;
        // Wybór reguły zaworu dolotowego i zmiana okna "FROM" wpisaną liczbą.
        let k = app.grid.automation_rules().iter().position(|r| matches!(r.mode, ThresholdMode::Window { .. }) && matches!(r.actuator, Actuator::Valve { .. })).unwrap();
        app.tab = Tab::Auto;
        app.selected_rule = Some(k);
        let mut v = Vec::new();
        app.run_panel(&mut v, UiInput::None, 1280.0, 720.0);
        app.overlay(&mut v, 1280.0, 720.0);
        // Kliknij wartość pierwszego suwaka edytora (FROM) i wpisz 650.
        let mut y = 40.0;
        while y < 400.0 && app.ui.edit.is_none() {
            let mut s = Vec::new();
            app.run_panel(&mut s, UiInput::Press(PANEL_WIDTH_PX - 10.0, y), 1280.0, 720.0);
            app.tab = Tab::Auto;
            app.selected_rule = Some(k);
            y += 2.0;
        }
        assert!(app.ui.edit.is_some());
        app.ui.edit.as_mut().unwrap().1 = "650".into();
        app.key(winit::keyboard::KeyCode::Enter, None);
        let mut s = Vec::new();
        app.run_panel(&mut s, UiInput::None, 1280.0, 720.0);
        match app.grid.automation_rules()[k].mode {
            ThresholdMode::Window { from, .. } => assert!((from - 650.0).abs() < 1e-3, "from = {from}"),
            _ => panic!("mode changed"),
        }
        // Więz: włączenie silnika przez edytor.
        app.tab = Tab::Joint;
        app.selected_joint = Some(sc_crank(&app));
        let mut s = Vec::new();
        app.run_panel(&mut s, UiInput::None, 1280.0, 720.0);
        app.grid.set_joint_motor(app.selected_joint.unwrap(), Some(Motor { speed_rad_s: 1.0, max_torque: 10.0 }));
        assert!(matches!(app.grid.joints()[app.selected_joint.unwrap()].kind, JointKind::Revolute { motor: Some(_), .. }));
    }

    fn sc_crank(app: &App) -> usize {
        app.grid.joints().iter().position(|j| matches!(j.kind, JointKind::Revolute { .. }) && j.body_a.is_none()).unwrap()
    }


    #[test]
    fn shapes_draw_box_and_line() {
        let mut app = App::new();
        app.set_world(scenes::empty_world(60, 60), (0, 0));
        app.menu = None;
        app.tab = Tab::Mat;
        app.brush.paint = PaintKind::Material(Material::SteelPipe);
        app.brush.radius = 0;
        app.shape = BrushShape::Box;
        app.cursor_world = Some((10.0, 10.0));
        app.world_press();
        app.cursor_world = Some((20.0, 30.0));
        app.world_hold(true, false); // przytrzymanie nie maluje figury
        assert_eq!(app.grid.material_at(10, 10), Material::Empty);
        app.world_release();
        assert_eq!(app.grid.material_at(10, 10), Material::SteelPipe);
        assert_eq!(app.grid.material_at(20, 30), Material::SteelPipe);
        assert_eq!(app.grid.material_at(15, 10), Material::SteelPipe);
        assert_eq!(app.grid.material_at(15, 20), Material::Empty, "box is hollow");
        app.shape = BrushShape::Line;
        app.cursor_world = Some((30.0, 5.0));
        app.world_press();
        app.cursor_world = Some((30.0, 25.0));
        app.world_release();
        assert!((5..=25).all(|y| app.grid.material_at(30, y) == Material::SteelPipe));
        assert_eq!(app.grid.material_at(31, 15), Material::Empty, "1-cell line");
        // Kształt bryły prostokątem.
        app.tab = Tab::Body;
        app.body_tool = BodyTool::Draw;
        app.brush.paint = PaintKind::Material(Material::Iron);
        app.shape = BrushShape::Rect;
        app.cursor_world = Some((40.0, 40.0));
        app.world_press();
        app.cursor_world = Some((49.0, 43.0));
        app.world_release();
        assert_eq!(app.body_buffer.len(), 40);
    }


    /// Komórki dema Otto: świeca, wtryskiwacz, zawór dolotowy (z reguł).
    fn otto_parts(app: &App) -> ((usize, usize), (usize, usize), (usize, usize)) {
        let mut spark = (0, 0);
        let mut inj = (0, 0);
        let mut valve = (0, 0);
        for r in app.grid.automation_rules() {
            match r.actuator {
                Actuator::Spark { x, y } => spark = (x, y),
                Actuator::Injector { x, y, .. } => inj = (x, y),
                Actuator::Valve { x, y } if valve == (0, 0) => valve = (x, y),
                _ => {}
            }
        }
        (spark, inj, valve)
    }

    #[test]
    fn inspect_popups_open_for_every_part_and_can_be_moved_and_closed() {
        let mut app = App::new();
        app.load_engine(false);
        app.menu = None;
        app.win = (1280.0, 720.0);
        app.inspect = true;
        let (spark, inj, valve) = otto_parts(&app);
        for (x, y) in [spark, inj, valve, (60, 30)] {
            app.cursor_world = Some((x as f32, y as f32));
            app.world_press();
        }
        // Bryła (koło zamachowe) i przegub (czop korby przy osi).
        let (bx, by, _, _) = app.grid.body_kinematics(0).unwrap();
        app.cursor_world = Some((bx + 5.0, by + 5.0));
        app.world_press();
        let (_, pb) = app.grid.joint_world_points(0).unwrap();
        app.cursor_world = Some(pb);
        app.world_press();
        assert_eq!(app.popups.len(), 6);
        let kinds: Vec<PopupTarget> = app.popups.iter().map(|p| p.target).collect();
        assert!(kinds.iter().any(|t| matches!(t, PopupTarget::Body(_))));
        assert!(kinds.iter().any(|t| matches!(t, PopupTarget::Joint(_))));
        // Ponowny klik w ten sam element nie dubluje okienka.
        app.cursor_world = Some((spark.0 as f32, spark.1 as f32));
        app.world_press();
        assert_eq!(app.popups.len(), 6);
        assert_eq!(app.popups.last().unwrap().target, PopupTarget::Cell(spark.0, spark.1));
        // Rysowanie wszystkich okienek + próbkowanie po krokach fizyki.
        for _ in 0..3 {
            app.grid.step(SIM_DT as f32);
            app.sample_popups();
        }
        let mut v = Vec::new();
        app.draw_popups(&mut v, 1280.0, 720.0);
        assert!(v.len() > 1000);
        assert!(app.popups.iter().all(|p| p.h > 40.0), "popups measured their height");
        // Przeciąganie za pasek tytułu.
        let top = app.popups.len() - 1;
        let (x, y) = (app.popups[top].x, app.popups[top].y);
        assert!(app.popup_press(x + 20.0, y + 5.0, 1280.0, 720.0));
        app.popup_drag_to(x + 120.0, y + 65.0, 1280.0, 720.0);
        app.popup_drag = None;
        let p = app.popups.last().unwrap();
        assert!((p.x - (x + 100.0)).abs() < 1e-3 && (p.y - (y + 60.0)).abs() < 1e-3);
        // Przycisk reguły w okienku świecy przenosi do edytora reguły.
        let p = app.popups.last().unwrap();
        let (px, py, ph) = (p.x, p.y, p.h);
        let mut yy = py + 16.0;
        while yy < py + ph && app.tab != Tab::Auto {
            app.popup_press(px + 100.0, yy, 1280.0, 720.0);
            yy += 3.0;
        }
        assert_eq!(app.tab, Tab::Auto);
        assert!(app.selected_rule.is_some());
        // Zamknięcie "X".
        let n = app.popups.len();
        let p = app.popups.last().unwrap();
        let (px, py) = (p.x, p.y);
        assert!(app.popup_press(px + popups::POPUP_W - 5.0, py + 5.0, 1280.0, 720.0));
        assert_eq!(app.popups.len(), n - 1);
        // Inspect nie maluje.
        app.tab = Tab::Mat;
        app.cursor_world = Some((50.0, 50.0));
        let before = app.grid.material_at(50, 50);
        app.world_hold(true, false);
        assert_eq!(app.grid.material_at(50, 50), before);
    }

    /// Okienko świecy liczy iskry podczas pracy silnika (wolny, --ignored).
    #[test]
    #[ignore]
    fn spark_popup_counts_sparks() {
        let mut app = App::new();
        app.load_engine(false);
        app.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
        app.inspect = true;
        let (spark, _, _) = otto_parts(&app);
        app.cursor_world = Some((spark.0 as f32, spark.1 as f32));
        app.world_press();
        for _ in 0..240 {
            app.grid.step(SIM_DT as f32);
            app.sample_popups();
        }
        let p = &app.popups[0];
        println!("sparks seen: {}", p.events_seen());
        assert!(p.events_seen() >= 2, "spark plug should fire repeatedly");
    }

}

const CONTROLS_TEXT: &[&str] = &[
    "MOUSE:",
    "LEFT - PAINT / USE THE TOOL OF THE CURRENT TAB",
    "RIGHT - HEAT (IGNITE)    MIDDLE - EXPLOSION",
    "CLICK A NUMBER NEXT TO A SLIDER TO TYPE AN EXACT VALUE",
    "KEYBOARD:",
    "WASD / ARROWS - MOVE CAMERA    TAB - NEXT PANEL",
    "1-9, 0 - MATERIALS    [ ] - BRUSH SIZE    R - FAN DIRECTION",
    "B - BRUSH SHAPE: BRUSH / LINE / RECT / BOX (DRAG TO DRAW)",
    "ENTER - CREATE DRAWN BODY    SPACE - PAUSE    . - ONE STEP",
    "F5 / F9 - QUICK SAVE / LOAD    PGUP/PGDN - AIR PRESSURE",
    "I - INSPECT: CLICK ANY PART (SPARK, INJECTOR, VALVE, SENSOR, GAS, BODY, JOINT) FOR A LIVE WINDOW. DRAG BY TITLE, X CLOSES",
    "ESC - CANCEL TOOL / MENU",
];

/// Przewodnik budowy silnika (tytuł, wiersze; "-" = krok do wykonania).
const GUIDE: &[(&str, &[&str])] = &[
    (
        "A 4-STROKE ENGINE",
        &[
            "AN ENGINE TURNS EXPLOSIONS INTO ROTATION. YOU WILL BUILD: A CYLINDER WITH TWO VALVES, A PISTON, A CRANK (FLYWHEEL + ROD), A FUEL SYSTEM AND A TIMING CONTROLLER.",
            "EVERYTHING IS REAL PHYSICS: IF THE CYLINDER LEAKS, THE TIMING IS WRONG OR THE MIXTURE IS POOR, IT WILL NOT RUN.",
            "TIP: OPEN DEMO OTTO ENGINE AT ANY TIME TO SEE A WORKING EXAMPLE BUILT FROM THE SAME PARTS. ONE CELL = 5 CM.",
            "- START WITH MAIN MENU > NEW EMPTY WORLD.",
        ],
    ),
    (
        "CYLINDER AND HEAD",
        &[
            "- MAT TAB: PICK STEEL, SHAPE LINE, BRUSH SIZE 0. DRAG TWO VERTICAL WALLS ABOUT 20 CELLS APART AND 40 TALL - THE BORE.",
            "- CLOSE THE TOP WITH A STEEL HEAD, BUT LEAVE TWO GAPS 3-4 CELLS WIDE: INTAKE AND EXHAUST PORTS.",
            "- PICK VALVE AND FILL BOTH GAPS. VALVES ARE CLOSED UNTIL A RULE OPENS THEM.",
            "- ABOVE EACH VALVE BUILD A STEEL DUCT (TWO WALLS) LEADING UP TO OPEN AIR.",
            "LEAVE THE BOTTOM OF THE BORE OPEN - THE PISTON AND ROD COME FROM BELOW. USE BRUSH SIZE 0-1 ([ ]) FOR PRECISE WALLS.",
        ],
    ),
    (
        "PISTON",
        &[
            "- MAT TAB: PICK IRON. BODY TAB: DRAW TOOL, SHAPE RECT, ROTATING ON. DRAG A RECTANGLE THAT FILLS THE BORE WIDTH EXACTLY, 4 CELLS TALL, A FEW CELLS BELOW THE HEAD.",
            "- PRESS CREATE (ENTER). IT FALLS - THAT IS FINE FOR NOW.",
            "- JOINT TAB: SLIDE. CLICK THE PISTON, THEN CLICK A POINT STRAIGHT BELOW IT. IT NOW MOVES ONLY UP AND DOWN.",
            "THE SPACE BETWEEN PISTON TOP AND HEAD AT TOP DEAD CENTRE IS THE COMBUSTION CHAMBER. SMALLER = HIGHER COMPRESSION (PETROL ~5-8:1, DIESEL ~15-20:1).",
        ],
    ),
    (
        "CRANK AND FLYWHEEL",
        &[
            "- BODY TAB: DRAW A DISC (RADIUS ~14) BELOW THE CYLINDER, CENTRED UNDER THE BORE. CREATE IT. A HEAVY FLYWHEEL KEEPS THE ENGINE TURNING BETWEEN POWER STROKES.",
            "- JOINT TAB: PIN. CLICK THE DISC CENTRE - IT NOW SPINS ON AN AXLE. BEARING FRICTION IS THE LOAD THE ENGINE DRIVES (DEMO: 600 NM).",
            "- JOINT TAB: ROD. CLICK THE PISTON BOTTOM CENTRE, THEN A POINT ON THE DISC ~12 CELLS FROM ITS CENTRE (THE CRANK PIN). STROKE = 2 X THAT RADIUS.",
            "TURN THE DISC: THE PISTON MUST GO UP AND DOWN WITHOUT HITTING THE HEAD. IF IT HITS, MOVE THE CRANK PIN CLOSER TO THE CENTRE.",
        ],
    ),
    (
        "FUEL SYSTEM",
        &[
            "- BUILD A SMALL STEEL TANK HIGH ABOVE THE ENGINE WITH A VENT HOLE ON TOP, FILL IT WITH PETROL (OR DIESEL).",
            "- RUN A 1-CELL STEEL PIPE FROM THE TANK BOTTOM DOWN TO THE INTAKE DUCT.",
            "- PLACE ONE INJECT CELL IN THE INTAKE DUCT WALL WHERE THE PIPE ENDS: FUEL ENTERS FROM THE PIPE SIDE AND SPRAYS INTO THE AIR SIDE.",
            "DIESEL: PUT THE INJECTOR IN THE HEAD INSTEAD (DIRECT INJECTION) AND FEED IT FROM ABOVE.",
        ],
    ),
    (
        "IGNITION",
        &[
            "- PETROL: PLACE ONE SPARK CELL IN THE HEAD BETWEEN THE VALVES, TOUCHING THE CHAMBER.",
            "- DIESEL: NO SPARK. HIGH COMPRESSION HEATS THE AIR ENOUGH TO IGNITE THE SPRAY. A HEATER RULE (GLOW PLUG) HELPS A COLD START.",
            "PETROL WITH TOO MUCH COMPRESSION WILL KNOCK - IT IGNITES BY ITSELF BEFORE THE SPARK.",
        ],
    ),
    (
        "TIMING (AUTO TAB)",
        &[
            "EACH RULE: SENSOR + CONDITION -> ACTUATOR. USE SENSOR ANGLE ON THE FLYWHEEL WITH THE 720 DEG CYCLE (ONE 4-STROKE CYCLE = 2 TURNS). 0 DEG = WHERE THE FLYWHEEL WAS WHEN CREATED.",
            "- INTAKE VALVE: ANGLE WINDOW 700 -> 200 (WRAPS), ACTUATOR VALVE, CLICK FLYWHEEL THEN INTAKE VALVE.",
            "- EXHAUST VALVE: WINDOW 500 -> 20.",
            "- INJECTOR (PETROL): WINDOW 10 -> 160, NOZZLE 4 MM2, PRESSURE 3 BAR, AND GATE RPM BELOW 300.  SPARK: WINDOW 330 -> 355.",
            "- STARTER: SENSOR RPM, BELOW 40, ACTUATOR MOTOR 60 RPM / 20000 NM, AND GATE TIME BELOW 8 S. CLICK FLYWHEEL, ITS PIN, THEN ANYWHERE. (OR SWITCH THE RULE ON/OFF BY HAND.)",
            "CLICK ANY NUMBER NEXT TO A SLIDER TO TYPE IT EXACTLY. IF YOUR 0 DEG IS ELSEWHERE, WATCH THE PISTON AND SHIFT ALL WINDOWS. AN AND GATE ON RPM LIMITS THE SPEED.",
        ],
    ),
    (
        "MORE MACHINES: GEARS, BELTS, RACKS, SPRINGS",
        &[
            "JOINT TAB HAS TRANSMISSIONS. EACH WHEEL NEEDS ITS OWN PIN (AXLE) FIRST.",
            "- GEAR: CLICK WHEEL 1, THEN WHEEL 2. MESHING GEARS TURN OPPOSITE WAYS; SMALL DRIVES BIG = SLOWER BUT STRONGER.",
            "- BELT: SAME BUT SAME DIRECTION, WHEELS CAN BE FAR APART (PULLEYS, CHAINS).",
            "- RACK: CLICK THE WHEEL, THEN THE RACK WHERE THEY TOUCH. PUT THE RACK ON A SLIDE: ROTATION BECOMES A LINE (JACK, STEERING, LIFT).",
            "- SPRING: CLICK TWO POINTS. STIFFNESS AND DAMPING ARE SET IN THE PANEL.",
            "- CLUTCH (AUTO TAB ACTUATOR): ENGAGE A GEAR/BELT/RACK BY A RULE, E.G. WHEN ENGINE RPM IS ABOVE 200.",
            "TRY MENU > DEMO: GEARS AND MECHANISMS, DEMO: ENGINE DRIVING A MACHINE (BELT + CLUTCH ABOVE 220 RPM) AND DEMO: INLINE-4.",
            "INLINE-4 RECIPE: 4 CYLINDERS, EACH WITH ITS OWN CRANK WHEEL, WHEELS CHAINED 1:1 (BELT). CRANK PINS 0/180/180/0 DEG, TIMING WINDOWS SHIFTED BY 0/540/180/360 DEG (FIRING ORDER 1-3-4-2).",
        ],
    ),
    (
        "MORE DEMOS: V2, BOXER, COMPRESSOR, WINDMILL, PUMP, WATER WHEEL",
        &[
            "V2: TWO CYLINDERS AT 90 DEG ON ONE CRANK PIN (VERTICAL + HORIZONTAL). THE SECOND CYLINDER'S TIMING WINDOWS ARE SHIFTED BY 270 DEG.",
            "BOXER: TWO HORIZONTAL CYLINDERS FACING EACH OTHER ACROSS THE SHAFT. THE RODS GO TO TWO PINS ON OPPOSITE SIDES OF THE FLYWHEEL (180 DEG APART), SO THE PISTONS MOVE IN MIRROR AND SHAKE LESS. TIMING OF THE SECOND CYLINDER SHIFTED BY 360 DEG: ONE FIRES EVERY REVOLUTION.",
            "AIR COMPRESSOR: A SECOND CYLINDER WITHOUT FUEL, DRIVEN BY THE ENGINE THROUGH A 2:1 BELT AND A CLUTCH RULE. NO TIMING RULES: TWO CHECK VALVES (INTAKE LETS AIR DOWN INTO THE CYLINDER, OUTLET LETS IT UP INTO THE TANK) OPEN BY THEMSELVES.",
            "CHECK VALVE (MAT TAB, CHECK): GAS FLOWS ONE WAY ONLY. R ROTATES THE DIRECTION BEFORE PAINTING; THE LIGHT EDGE IS THE OUTLET. OPENS AT +0.01 BAR, CLOSES ON BACKFLOW.",
            "WINDMILL: A FAN ACTUATOR BLOWS THROUGH A DUCT ONTO A BLADED ROTOR; A 1:4 BELT SPEEDS UP THE WORK PULLEY.",
            "WATER PUMP: A MOTOR-DRIVEN PISTON SITS DIRECTLY ON THE WATER. GOING UP IT SUCKS WATER THROUGH THE INLET CHECK VALVE, GOING DOWN IT PUSHES WATER OUT THROUGH THE OUTLET CHECK VALVE UP TO THE TOP TANK.",
            "WATER WHEEL: A FLUME POURS WATER FROM THE TOP TANK INTO THE BUCKETS ON THE RIGHT SIDE OF A WOODEN WHEEL. THE WEIGHT OF THE WATER TURNS IT; THE BUCKETS EMPTY AT THE BOTTOM INTO THE BASIN.",
            "LIQUIDS FOLLOW PRESSURE: AIR PRESSURE PUSHES WATER, SUCTION LIFTS IT, CONNECTED TANKS LEVEL OUT. CHECK VALVES WORK FOR WATER TOO. BODIES DISPLACE WATER: A PISTON PUSHES IT, WOOD FLOATS, WATER FLOWS IN BEHIND A BODY THAT MOVES OUT.",
        ],
    ),
    (
        "PROGRAM YOUR ENGINE AS TEXT",
        &[
            "AUTO TAB > PROGRAM (TEXT) OPENS A WINDOW WITH ALL RULES AS LINES. CLICK A LINE TO EDIT IT, ENTER APPLIES, AN EMPTY LINE DELETES IT.",
            "ONE LINE = ONE RULE:  ANG720#0 700-200 : VALVE 61,192   (ANGLE OF BODY 0 IN A 720 DEG CYCLE, WINDOW 700-200, OPENS THE VALVE AT 61,192).",
            "AND ADDS A SECOND CONDITION:  ANG720#0 10-160 AND RPM#0<300 : INJECT 45,191 NOZ 16 DOSE 6G",
            "A WHOLE CYLINDER IN ONE LINE:  CYL OTTO SHAFT 0 PHASE 0 IN X,Y EX X,Y INJ X,Y DOSE 6G PLUG X,Y MAXRPM 300  (DIESEL: GLOW X,Y INSTEAD OF PLUG).",
            "STARTER IN ONE LINE:  STARTER J0 SHAFT 0 60RPM 20000NM.  MORE CYLINDERS: THE SAME CYL LINE WITH THE OTHER PARTS AND PHASE +180 / +360 / +540.",
            "WHILE TYPING, CLICK THE WORLD: THE CELL X,Y (OR THE BODY NUMBER) IS INSERTED. SHOW SYNTAX IN THE WINDOW LISTS ALL SENSORS AND ACTUATORS.",
            "INJECTOR DOSE: WITH DOSE (G PER CYCLE) THE INJECTOR GIVES THE SAME FUEL AT ANY RPM (LIKE AN INJECTION PUMP). WITHOUT IT, IT SPRAYS WHILE THE WINDOW IS OPEN - LESS FUEL PER CYCLE AT HIGH RPM. THE NOZZLE MUST BE BIG ENOUGH TO DELIVER THE DOSE IN THE WINDOW.",
        ],
    ),
    (
        "MORE MACHINES: PNEUMATICS, GOVERNOR, SPEED CONTROL",
        &[
            "TARGET RPM: SELECT THE FLYWHEEL (BODY TAB, SELECT) AND MOVE THE TARGET RPM SLIDER. IT SETS EVERY 'RPM BELOW' GATE OF THAT SHAFT (AND OF SHAFTS CHAINED TO IT). NO GATE YET? PRESS ADD SPEED LIMIT: IT GATES THE INJECTOR RULES OF THAT SHAFT.",
            "PNEUMATIC ACTUATOR: AIR TANK -> VALVE -> CYLINDER WITH A PISTON ON A SLIDE JOINT. RULE: VALVE OPEN WHILE THE PISTON IS BELOW THE TOP (SENSOR POS Y), GATED BY TIME. A SECOND VALVE TO THE OPEN AIR LETS THE LOAD DOWN.",
            "CENTRIFUGAL GOVERNOR: A DISK DRIVEN BY A BELT FROM THE SHAFT, TWO WEIGHTS ON SLIDE JOINTS POINTING OUT FROM THE DISK (BODY-TO-BODY), EACH PULLED IN BY A SPRING. FASTER = WEIGHTS FURTHER OUT.",
            "SENSOR JOINT LEN (AUTO TAB): CLICK NEAR A SLIDE OR SPRING JOINT; THE VALUE IS THE DISTANCE BETWEEN ITS TWO ENDS IN CELLS. GOVERNOR: GATE THE INJECTOR RULE WITH JOINT LEN BELOW ~3 CELLS.",
        ],
    ),
    (
        "RUN AND DEBUG",
        &[
            "- PRESS F5 TO SAVE, THEN WATCH. THE STARTER TURNS THE CRANK; ONCE IT FIRES, RPM RISES ABOVE 40 AND THE STARTER STOPS.",
            "- PRESS I (INSPECT) AND CLICK THE SPARK PLUG, INJECTOR, VALVES AND THE CHAMBER GAS: EACH OPENS A LIVE WINDOW (SPARK COUNT, SPRAY, OPEN/CLOSED, MIXTURE PHI, GRAPH).",
            "- VIEW TAB: PRESSURE MAP SHOWS COMPRESSION AND THE BANG; FUEL MAP SHOWS THE MIXTURE.",
            "STOP IT LIKE A REAL ENGINE: PLUG THE INTAKE OR EXHAUST WITH STEEL (BOX/LINE SHAPE), CUT THE FUEL (SWITCH THE INJECTOR RULE OFF) OR THE SPARK.",
            "NO FIRE? CHECK: VALVES CLOSED DURING COMPRESSION (LEAK), FUEL REACHING THE CHAMBER (VIEW > FUEL: TOO LEAN WILL NOT LIGHT, TOO RICH FLOODS), SPARK AT THE RIGHT ANGLE.",
            "THE SIMULATION IS HEAVY: THE HUD SHOWS HOW FAST IT RUNS COMPARED TO REAL TIME.",
        ],
    ),
];

fn sensor_kind(s: &Sensor) -> SensorKind {
    match s {
        Sensor::Temperature { .. } => SensorKind::Temp,
        Sensor::Pressure { .. } => SensorKind::Pres,
        Sensor::LiquidLevel { .. } => SensorKind::Level,
        Sensor::BodyAngle { .. } => SensorKind::Angle,
        Sensor::BodyRpm { .. } => SensorKind::Rpm,
        Sensor::BodyPositionX { .. } => SensorKind::PosX,
        Sensor::BodyPositionY { .. } => SensorKind::PosY,
        Sensor::Time => SensorKind::Time,
        Sensor::JointLength { .. } => SensorKind::JointLen,
    }
}
