//! Game state: world, camera, player tools and the tabbed panel.
//!
//! Everything the reference engines are built from (bodies, joints, guides,
//! connecting rods, valves, plugs, injectors, automation rules with angle
//! windows and an extra condition) the player can build and edit with these
//! tools; the reference scenes are only examples.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use crate::materials::{self, composition, Material, SubstanceId};
use crate::scenes;
use crate::simulation::automation::{Actuator, AutomationRule, Gate, Sensor, ThresholdMode};
use crate::simulation::joints::{JointKind, Motor};
use crate::tools::*;
use crate::ui::*;
use crate::simulation::species::{self, Species};
use crate::world::grid::{Grid, ViewMode, WorldBoundary};

mod popups;
mod program_win;
use popups::Popup;
#[cfg(test)]
use popups::PopupTarget;

/// View size [cells]: the world texture on screen.
pub(crate) const VIEWPORT_W: usize = 240;
pub(crate) const VIEWPORT_H: usize = 135;

pub(crate) const SIM_DT: f64 = 1.0 / 60.0;
/// Max physics ticks per frame: with slow physics the game slows down instead
/// of freezing.
const MAX_TICKS_PER_FRAME: u32 = 4;
/// Physics time budget per frame [s]: above it we stop computing further ticks
/// in this frame (window smoothness matters more than catching up).
const PHYSICS_BUDGET_S: f64 = 0.05;
const SPARK_TEMPERATURE: f32 = 1400.0;
const BLAST_RADIUS_CELLS: isize = 6;
const BLAST_ENERGY_J: f32 = 1.0e6;
const PROBE_HISTORY: usize = 240;

/// Saves live in `./scenes` if that folder exists (dev checkout, portable copy),
/// otherwise in the per-user data folder so the game works from any launcher.
fn scene_dir() -> std::path::PathBuf {
    let local = std::path::PathBuf::from("scenes");
    if local.is_dir() {
        return local;
    }
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(std::path::PathBuf::from)
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/share")))
    };
    base.map_or(local, |b| b.join("sandbox_game").join("scenes"))
}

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
    [(Tab::Mat, "Paint"), (Tab::Body, "Bodies"), (Tab::Joint, "Joints"), (Tab::Auto, "Auto"), (Tab::Scene, "Scene"), (Tab::View, "View")];

/// Demos in the menu and the Scene tab: (key, name, short name).
const DEMOS: &[(&str, &str, &str)] = &[
    ("otto", "Otto engine", "Otto"),
    ("diesel", "Diesel engine", "Diesel"),
    ("inline4", "Inline-4 engine", "Inline-4"),
    ("v2", "V2 engine", "V2"),
    ("boxer", "Boxer engine", "Boxer"),
    ("wankel", "Wankel rotary engine", "Wankel"),
    ("clutch", "Engine driving a machine", "Clutch drive"),
    ("compressor", "Engine + air compressor", "Compressor"),
    ("windmill", "Windmill", "Windmill"),
    ("pump", "Water pump", "Water pump"),
    ("wheel", "Water wheel", "Water wheel"),
    ("pneumatic", "Pneumatic actuator", "Pneumatic"),
    ("gears", "Gears and mechanisms", "Gears"),
];

/// UI zoom steps (Ctrl+= / Ctrl+-).
const UI_ZOOM_STEPS: [f32; 8] = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0];
/// How long a status message stays visible [s].
const STATUS_SECS: f32 = 5.0;

/// Brush shape: a circle (continuous painting) or a shape dragged with the mouse
/// from the press point to the release.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum BrushShape {
    Circle,
    Line,
    Rect,
    Box,
}

const SHAPES: [(BrushShape, &str); 4] = [(BrushShape::Circle, "Brush"), (BrushShape::Line, "Line"), (BrushShape::Rect, "Fill"), (BrushShape::Box, "Box")];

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
    (SensorKind::Temp, "Temp"),
    (SensorKind::Pres, "Press"),
    (SensorKind::Level, "Level"),
    (SensorKind::Angle, "Angle"),
    (SensorKind::Rpm, "RPM"),
    (SensorKind::PosX, "Pos X"),
    (SensorKind::PosY, "Pos Y"),
    (SensorKind::Time, "Time"),
    (SensorKind::JointLen, "Length"),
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
    (ActKind::Valve, "Valve"),
    (ActKind::Spark, "Spark"),
    (ActKind::Injector, "Inject"),
    (ActKind::Heater, "Heater"),
    (ActKind::Fan, "Fan"),
    (ActKind::Motor, "Motor"),
    (ActKind::Clutch, "Clutch"),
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
    /// Friction: torque [N·m] for a joint, force [N] for a guide.
    friction: f32,
    motor: bool,
    motor_rpm: f32,
    motor_torque: f32,
    /// First click of two-click tools: the world point and the body under it.
    pending: Option<((f32, f32), Option<usize>)>,
    /// Transmission: ratio from the bodies' radii (auto) or manual.
    auto_ratio: bool,
    ratio: f32,
    /// Spring: stiffness [N/m] and damping [N·s/m].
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
    /// Injection dose per cycle [g] (0: continuous injection over the window).
    dose_g: f32,
    motor_rpm: f32,
    motor_torque: f32,
    gate: bool,
    gate_sensor: SensorKind,
    gate_below: bool,
    gate_threshold: f32,
    stage: AutoStage,
}

/// Menu pages (Esc).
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
    /// Start of the dragged shape [cells].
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
    /// Realtime measurement window: simulation and real time since the last reading [s].
    rt_window: (f64, f64),
    /// Cursor over the world [cells, cell centre = integer].
    pub(crate) cursor_world: Option<(f32, f32)>,
    /// GPU solver detached with the button (kept here so the device is not created
    /// again).
    parked_gpu: Option<Box<crate::simulation::gpu_fluid::GpuFluid>>,
    /// State of the text fields (value editing, scene name).
    pub(crate) ui: UiState,
    pub(crate) menu: Option<Menu>,
    save_name: String,
    scene_files: Vec<String>,
    /// The player chose "Quit".
    pub(crate) quit: bool,
    /// INSPECT tool: a click in the world opens a preview window.
    pub(crate) inspect: bool,
    popups: Vec<Popup>,
    /// Window being dragged: (index, cursor offset within the window).
    pub(crate) popup_drag: Option<(usize, f32, f32)>,
    /// Text automation program window.
    pub(crate) program: program_win::ProgramWin,
    /// Window size [logical px] (last frame).
    pub(crate) win: (f32, f32),
    /// When the status message appeared (the toast fades after STATUS_SECS).
    status_time: Instant,
    /// UI zoom (multiplier of the system scale) and its default value.
    pub(crate) ui_zoom: f32,
    pub(crate) ui_zoom_default: f32,
    /// Panel content scroll for each tab [px] and its maximum.
    panel_scroll: [f32; 6],
    panel_scroll_max: f32,
    /// Menu page content scroll [px], its maximum and the page it applies to.
    menu_scroll: f32,
    menu_scroll_max: f32,
    menu_scroll_page: Option<Menu>,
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
        // No GPU in UI tests (many parallel devices were unreliable).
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
            status: "Esc: menu and build guide · Tab: next panel".into(),
            status_warn: false,
            probe: Probe::None,
            probe_hist: VecDeque::new(),
            selected_body: None,
            selected_rule: None,
            selected_joint: None,
            sim_accumulator: 0.0,
            tick_ms: 0.0,
            rt_factor: 1.0,
            rt_window: (0.0, 0.0),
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
            status_time: Instant::now(),
            ui_zoom: 1.0,
            ui_zoom_default: 1.0,
            panel_scroll: [0.0; 6],
            panel_scroll_max: 0.0,
            menu_scroll: 0.0,
            menu_scroll_max: 0.0,
            menu_scroll_page: None,
        }
    }

    fn say(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_warn = false;
        self.status_time = Instant::now();
    }

    fn warn(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_warn = true;
        self.status_time = Instant::now();
    }

    /// UI zoom: +1 / -1 step, 0 = default.
    pub(crate) fn zoom_ui(&mut self, dir: i32) {
        let cur = UI_ZOOM_STEPS.iter().position(|&z| (z - self.ui_zoom).abs() < 1e-3).unwrap_or(1);
        self.ui_zoom = match dir {
            0 => self.ui_zoom_default,
            d if d > 0 => UI_ZOOM_STEPS[(cur + 1).min(UI_ZOOM_STEPS.len() - 1)],
            _ => UI_ZOOM_STEPS[cur.saturating_sub(1)],
        };
        self.say(format!("Interface size {:.0}%  (Ctrl+= / Ctrl+- / Ctrl+0)", self.ui_zoom * 100.0));
    }

    fn tab_index(&self) -> usize {
        TABS.iter().position(|(t, _)| *t == self.tab).unwrap_or(0)
    }

    /// Mouse wheel [lines, + = up] over the menu, program window or panel.
    pub(crate) fn wheel(&mut self, lines: f32, cx: f32, cy: f32, ww: f32, wh: f32) {
        let step = lines * 3.0 * line_height(TXT);
        if self.menu.is_some() {
            self.menu_scroll = (self.menu_scroll - step).clamp(0.0, self.menu_scroll_max);
        } else if self.program_wheel(lines, cx, cy, ww, wh) {
        } else if cx < PANEL_WIDTH_PX {
            let i = self.tab_index();
            self.panel_scroll[i] = (self.panel_scroll[i] - step).clamp(0.0, self.panel_scroll_max);
        }
    }

    // ── Scene ────────────────────────────────────────────────────────────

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
        scene_dir().join(format!("{name}.sbx"))
    }

    pub(crate) fn save_to(&mut self, name: &str) {
        let path = Self::slot_path(name);
        let res = std::fs::create_dir_all(scene_dir()).and_then(|_| self.grid.save_scene_file(&path, self.cam));
        match res {
            Ok(()) => self.say(format!("Saved {}", path.display())),
            Err(e) => self.warn(format!("Save failed: {e}")),
        }
    }

    pub(crate) fn load_from(&mut self, name: &str) {
        let path = Self::slot_path(name);
        match Grid::load_scene_file(&path) {
            Ok((g, cam)) => {
                self.set_world(g, cam);
                self.say(format!("Loaded {}", path.display()));
            }
            Err(e) => self.warn(format!("Load failed: {e}")),
        }
    }

    /// Start from a command line argument: "otto", "diesel" or a .sbx path.
    pub(crate) fn load_arg(&mut self, arg: &str) {
        if DEMOS.iter().any(|d| d.0 == arg) {
            self.load_demo(arg);
            return;
        }
        match Grid::load_scene_file(std::path::Path::new(arg)) {
            Ok((g, cam)) => {
                self.set_world(g, cam);
                self.say(format!("Loaded {arg}"));
            }
            Err(e) => self.warn(format!("Load failed: {e}")),
        }
    }

    pub(crate) fn set_tab_view(&mut self, tab: Tab, view: ViewMode) {
        self.tab = tab;
        self.view = view;
    }

    /// Loads the demo with the given key from the DEMOS table.
    fn load_demo(&mut self, which: &str) {
        match which {
            "otto" => return self.load_engine(false),
            "diesel" => return self.load_engine(true),
            "gears" => {
                let (g, cam) = scenes::mechanisms_demo();
                self.set_world(g, cam);
                self.show_joints = true;
                self.say("Gears demo: motor → gears → belt (clutch at 4 s), rack jack, spring");
                return;
            }
            _ => {}
        }
        if which == "windmill" {
            let (g, cam) = scenes::windmill_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("Windmill: fans blow on the lower blades, belt ×4 to the work wheel");
            return;
        }
        if which == "pneumatic" {
            let (g, cam) = scenes::pneumatic_actuator_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("Pneumatic actuator: air lifts the weight until the position sensor closes the valve, exhaust at 6 s");
            return;
        }
        if which == "wheel" {
            let (g, cam) = scenes::water_wheel_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("Water wheel: water from the top tank fills the buckets, its weight turns the wheel");
            return;
        }
        if which == "pump" {
            let (g, cam) = scenes::water_pump_demo();
            self.set_world(g, cam);
            self.show_joints = true;
            self.say("Water pump: the piston pushes and sucks water, two check valves lift it to the top tank");
            return;
        }
        let (sc, msg) = match which {
            "inline4" => (scenes::engine_inline4(), "Inline-4: four cylinders on a chained crankshaft, firing order 1-3-4-2"),
            "v2" => (scenes::engine_v2(), "V2 (90° L-twin): vertical + horizontal cylinder on one crank pin"),
            "compressor" => (scenes::engine_compressor(), "Engine + air compressor: belt 2:1, check valves, clutch when RPM > 200 and tank < 4 bar"),
            "boxer" => (scenes::engine_boxer(), "Boxer: two opposed cylinders, crank pins 180° apart, firing every 360°"),
            "wankel" => (scenes::engine_wankel(), "Wankel: triangular rotor on an eccentric shaft, rotor ports, one firing per shaft turn"),
            _ => (scenes::engine_with_clutch(), "Engine + clutch: belt to a loaded wheel engages above 220 RPM"),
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
            "Diesel demo: the starter rule spins the crank, compression ignites"
        } else {
            "Otto demo: the starter rule spins the crank, the spark ignites"
        });
    }

    // ── Physics ──────────────────────────────────────────────────────────

    /// Physics ticks for a frame lasting `frame_dt` [s].
    pub(crate) fn step_frame(&mut self, frame_dt: f64) {
        if self.paused || self.menu.is_some() {
            self.sim_accumulator = 0.0;
            self.rt_factor = 0.0;
            self.rt_window = (0.0, 0.0);
            return;
        }
        // Simulation time = real time × the "Speed" slider (1× by default): the
        // simulation never runs faster than the slider allows; a fast scene waits for
        // the clock (the remainder below one tick carries to the next frame), a slow
        // one slows down without catching up.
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
            // We do not catch up: the game slows down.
            self.sim_accumulator = SIM_DT;
        }
        // Realtime over a ~1 s window (sum of simulation time / sum of real time): the
        // ratio from single frames jumped around (a frame with two ticks after a frame
        // with none) and momentarily showed more than 1×.
        self.rt_window.0 += ticks as f64 * SIM_DT;
        self.rt_window.1 += frame_dt;
        if self.rt_window.1 >= 1.0 {
            // The excess above the slider is just quantisation (the tick remainder from the
            // previous window); on average the simulation does not run faster.
            self.rt_factor = ((self.rt_window.0 / self.rt_window.1) as f32).min(self.sim_speed);
            self.rt_window = (0.0, 0.0);
        }
        if std::env::var_os("SBX_LOG_RT").is_some() {
            // Diagnostics: every ~2 s of realtime, tick and frame.
            static FRAMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let f = FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if f % 30 == 0 {
                eprintln!("rt {:.3} tick {:.1} ms frame {:.1} ms sim t {:.1} s", self.rt_factor, self.tick_ms, frame_dt * 1000.0, self.grid.sim_time_s);
            }
        }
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

    // ── Input ────────────────────────────────────────────────────────────

    /// Key. `text`: the typed character (text fields).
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
                self.say("Cancelled");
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
                self.say(if self.paused { "Paused (Space)" } else { "Running" });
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
                self.say(if self.inspect { "Inspect on: click any part to see how it works" } else { "Inspect off" });
            }
            K::KeyB => {
                let i = SHAPES.iter().position(|(sh, _)| *sh == self.shape).unwrap_or(0);
                self.shape = SHAPES[(i + 1) % SHAPES.len()].0;
                self.say(format!("Brush shape: {}", SHAPES[(i + 1) % SHAPES.len()].1));
            }
            K::KeyR => {
                self.brush.pump_dir = (self.brush.pump_dir + 1) % 4;
                let d = ["Right", "Left", "Down", "Up"][self.brush.pump_dir as usize];
                self.say(format!("Fan / check valve direction: {d}"));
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

    /// Continuous painting (button held), every frame.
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
            return; // INSPECT does not paint; the shape is drawn on release
        }
        let r = self.brush.radius;
        self.stamp(gx, gy, r);
    }

    /// Whether the current tab paints in the world (material or body shape).
    fn draws_in_world(&self) -> bool {
        self.tab == Tab::Mat || (self.tab == Tab::Body && self.body_tool == BodyTool::Draw)
    }

    /// One brush application of radius `r` at (gx, gy): material (MAT) or cells of
    /// the body being drawn (BODY).
    fn stamp(&mut self, gx: isize, gy: isize, r: isize) {
        match self.tab {
            Tab::Mat => self.paint(gx, gy, r),
            Tab::Body if self.body_tool == BodyTool::Draw => {
                let PaintKind::Material(m) = self.brush.paint else {
                    self.warn("Pick a solid material in Paint tab");
                    return;
                };
                if m == Material::Empty {
                    // Eraser: removes from the buffer.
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

    /// Cells of the shape from `a` to `b`: (x, y, application radius).
    fn shape_cells(&self, a: (isize, isize), b: (isize, isize)) -> Vec<(isize, isize, isize)> {
        let r = self.brush.radius;
        let (x0, x1) = (a.0.min(b.0), a.0.max(b.0));
        let (y0, y1) = (a.1.min(b.1), a.1.max(b.1));
        match self.shape {
            BrushShape::Circle => vec![(b.0, b.1, r)],
            BrushShape::Line => {
                // Bresenham, each point with the brush radius (line thickness).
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

    /// Left button release over the world: draws the dragged shape.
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
                // Flow direction from the brush (R rotates), only for new cells (an existing
                // valve in range keeps its direction and state).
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

    /// Single left click in the world (tab tools).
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
                self.say("Probe set");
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
                    self.say(format!("Body {b} {}", if f { "Fixed" } else { "Free" }));
                }
                None => self.warn("No body here"),
            },
            BodyTool::Delete => match hit {
                Some(b) => {
                    self.grid.remove_rotating_body(b);
                    self.selected_body = None;
                    self.probe = Probe::None;
                    self.say(format!("Body {b} deleted (with its joints and rules)"));
                }
                None => self.warn("No body here"),
            },
        }
    }

    fn joint_press(&mut self, fx: f32, fy: f32) {
        let bodies = self.grid.bodies_at_world(fx, fy);
        let top = bodies.last().copied();
        let friction = self.joint.friction;
        match self.joint.tool {
            JointTool::Pin => {
                // Joint at a point: two overlapping bodies → between them; one → to the world.
                let Some(b) = top else {
                    self.warn("Click on a body (or where two bodies overlap)");
                    return;
                };
                let a = if bodies.len() >= 2 { Some(bodies[bodies.len() - 2]) } else { None };
                let motor = self.joint.motor.then_some(Motor {
                    speed_rad_s: self.joint.motor_rpm * std::f32::consts::TAU / 60.0,
                    max_torque: self.joint.motor_torque,
                });
                match self.grid.add_revolute_joint(a, b, (fx, fy), motor, friction) {
                    Some(j) => self.say(format!("Pin J{j}: body {b} to {}", a.map_or("World".to_string(), |a| format!("Body {a}")))),
                    None => self.warn("Pin failed"),
                }
            }
            JointTool::Gear | JointTool::Belt | JointTool::Rack | JointTool::Spring => {
                if let Some(((px, py), first)) = self.joint.pending {
                    self.joint.pending = None;
                    let Some(a) = first else { return };
                    let res = match self.joint.tool {
                        JointTool::Gear | JointTool::Belt => {
                            let Some(b) = top.filter(|&t| t != a) else {
                                self.warn("Second click must be on another body");
                                return;
                            };
                            let mag = if self.joint.auto_ratio {
                                let ra = self.grid.body_radius_cells(a);
                                let rb = self.grid.body_radius_cells(b);
                                ra / rb.max(0.5)
                            } else {
                                self.joint.ratio
                            };
                            // Meshed gears turn in opposite directions, a belt in the same one.
                            let ratio = if self.joint.tool == JointTool::Gear { -mag } else { mag };
                            let name = if self.joint.tool == JointTool::Gear { "Gear" } else { "Belt" };
                            self.grid.add_gear_joint(a, b, ratio).map(|j| format!("{name} J{j}: body {b} turns {:.2}× body {a}", ratio))
                        }
                        JointTool::Rack => {
                            let Some(b) = top.filter(|&t| t != a) else {
                                self.warn("Second click must be on the rack body");
                                return;
                            };
                            // Rack axis: tangent to the wheel at the contact point.
                            let (cx, cy, _, _) = self.grid.body_kinematics(a).unwrap_or((px, py, 0.0, 0.0));
                            let d = (fx - cx, fy - cy);
                            let axis = (-d.1, d.0);
                            self.grid.add_rack_joint(a, b, axis, (fx, fy)).map(|j| format!("Rack J{j}"))
                        }
                        _ => {
                            let b_other = bodies.iter().rev().copied().find(|&t| t != a);
                            match b_other {
                                Some(b) => self.grid.add_spring_joint(Some(a), (px, py), b, (fx, fy), self.joint.stiffness, self.joint.damping),
                                None => self.grid.add_spring_joint(None, (fx, fy), a, (px, py), self.joint.stiffness, self.joint.damping),
                            }
                            .map(|j| format!("Spring J{j}"))
                        }
                    };
                    match res {
                        Some(m) => self.say(m),
                        None => self.warn("Joint failed"),
                    }
                } else {
                    let Some(b) = top else {
                        self.warn("First click must be on a body");
                        return;
                    };
                    self.joint.pending = Some(((fx, fy), Some(b)));
                    self.say(match self.joint.tool {
                        JointTool::Gear | JointTool::Belt => "Now click the second wheel",
                        JointTool::Rack => "Now click the rack where the wheel touches it",
                        _ => "Now click the other end (body or world)",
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
                            self.grid.add_weld_joint(a, b).map(|j| format!("Weld J{j}"))
                        }
                        JointTool::Rod => {
                            let a = bodies.iter().rev().copied().find(|&t| t != b);
                            self.grid.add_distance_joint(a, (fx, fy), b, (px, py)).map(|j| format!("Rod J{j}"))
                        }
                        _ => {
                            // Guide: axis = direction from the first to the second click; relative to
                            // another body under the first click or to the world.
                            let others = self.grid.bodies_at_world(px, py);
                            let a = others.iter().rev().copied().find(|&t| t != b);
                            self.grid
                                .add_prismatic_joint(a, b, (px, py), (fx - px, fy - py), None, friction)
                                .map(|j| format!("Slider J{j}"))
                        }
                    };
                    match res {
                        Some(m) => self.say(m),
                        None => self.warn("Joint failed (same body or zero axis?)"),
                    }
                } else {
                    let Some(b) = top else {
                        self.warn("First click must be on a body");
                        return;
                    };
                    self.joint.pending = Some(((fx, fy), Some(b)));
                    self.say(match self.joint.tool {
                        JointTool::Weld => "Now click the other body (empty = world)",
                        JointTool::Rod => "Now click the other end (body or world)",
                        _ => "Now click along the slide direction",
                    });
                }
            }
            JointTool::Delete => match self.grid.joint_near(fx, fy, 3.0) {
                Some(j) => {
                    self.grid.remove_joint(j);
                    self.say(format!("Joint J{j} deleted"));
                }
                None => self.warn("No joint near"),
            },
        }
    }

    fn make_sensor(&mut self, kind: SensorKind, fx: f32, fy: f32, cx: usize, cy: usize) -> Option<Sensor> {
        if kind.on_body() {
            let Some(body) = self.grid.body_at_world(fx, fy) else {
                self.warn("Click on a body for this sensor");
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
                self.warn("Click near a joint (slide or spring) for this sensor");
                return None;
            };
            return Some(Sensor::JointLength { joint });
        }
        Some(match kind {
            SensorKind::Time => Sensor::Time,
            SensorKind::Temp => Sensor::Temperature { x: cx, y: cy },
            SensorKind::Pres => Sensor::Pressure { x: cx, y: cy },
            _ => {
                // Column from the click down to the first obstacle.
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

    /// Threshold in rule units (pressure: bar → Pa).
    fn rule_units(kind: SensorKind, v: f32) -> f32 {
        if kind == SensorKind::Pres { v * 1e5 } else { v }
    }

    fn auto_press(&mut self, fx: f32, fy: f32, cx: usize, cy: usize) {
        match self.auto.stage {
            AutoStage::Sensor => {
                if let Some(s) = self.make_sensor(self.auto.sensor, fx, fy, cx, cy) {
                    self.auto.stage = AutoStage::Actuator(s);
                    self.say(format!("Sensor {}. Now click the actuator", sensor_desc(&s)));
                }
            }
            AutoStage::Actuator(sensor) => {
                let m = self.grid.material_at(cx, cy);
                let a = &self.auto;
                let act = match a.act {
                    ActKind::Valve => {
                        if !matches!(m, Material::Valve | Material::ValveOpen) {
                            self.warn("Click a valve cell");
                            return;
                        }
                        Actuator::Valve { x: cx, y: cy }
                    }
                    ActKind::Spark => {
                        if m != Material::SparkPlug {
                            self.warn("Click a spark plug cell");
                            return;
                        }
                        Actuator::Spark { x: cx, y: cy }
                    }
                    ActKind::Injector => {
                        if m != Material::Injector {
                            self.warn("Click an injector cell");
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
                            self.warn("Click near a pin joint");
                            return;
                        };
                        Actuator::JointMotor {
                            joint,
                            speed_rad_s: a.motor_rpm * std::f32::consts::TAU / 60.0,
                            max_torque: a.motor_torque,
                        }
                    }
                    ActKind::Clutch => {
                        // Transmission (gear/belt/rack) nearest the click.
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
                            self.warn("Click a wheel of a gear, belt or rack joint");
                            return;
                        };
                        Actuator::Clutch { joint }
                    }
                };
                if self.auto.gate {
                    self.auto.stage = AutoStage::Gate(sensor, act);
                    self.say("Now click the gate sensor target");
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
        self.say(format!("Rule {} added", n - 1));
    }

    // ── UI passes (text field state borrowed for the duration of the pass) ──

    /// Side panel; returns (click consumed, grabbed slider).
    pub(crate) fn run_panel(&mut self, v: &mut Vec<UiVertex>, input: UiInput, ww: f32, wh: f32) -> (bool, Option<u32>) {
        let mut st = std::mem::take(&mut self.ui);
        // Under an open menu the panel does not react to the cursor.
        let cursor = st.cursor;
        if self.menu.is_some() {
            st.cursor = None;
        }
        let r = {
            let mut ui = ImUi::new(v, &mut st, input, ww, wh);
            self.panel(&mut ui);
            (ui.consumed, ui.grabbed_slider)
        };
        st.cursor = cursor;
        self.ui = st;
        r
    }

    /// Menu window above the world (when open).
    pub(crate) fn run_menu(&mut self, v: &mut Vec<UiVertex>, input: UiInput, ww: f32, wh: f32) -> (bool, Option<u32>) {
        let Some(page) = self.menu else { return (false, None) };
        if self.menu_scroll_page != Some(page) {
            self.menu_scroll_page = Some(page);
            self.menu_scroll = 0.0;
        }
        let mut st = std::mem::take(&mut self.ui);
        let (w, h) = match page {
            Menu::Guide(_) | Menu::Controls => (620.0f32.min(ww - 32.0), (wh - 48.0).min(640.0)),
            Menu::Main => (460.0f32.min(ww - 32.0), (wh - 48.0).min(600.0)),
            _ => (380.0f32.min(ww - 32.0), (wh - 48.0).min(560.0)),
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
        let mut files: Vec<(std::time::SystemTime, String)> = std::fs::read_dir(scene_dir())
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

    /// Scrolled middle part of a menu page: from the current `ui.y` to
    /// `bottom - footer` (the footer with buttons stays in place).
    fn menu_body(&mut self, ui: &mut ImUi, bottom: f32, footer: f32, body: impl FnOnce(&mut Self, &mut ImUi)) {
        let top = ui.y;
        ui.begin_scroll(top, bottom - footer, self.menu_scroll);
        body(self, ui);
        self.menu_scroll_max = ui.end_scroll();
        self.menu_scroll = self.menu_scroll.min(self.menu_scroll_max);
        ui.y = bottom - footer + 6.0;
    }

    fn menu_page(&mut self, ui: &mut ImUi, page: Menu, bottom: f32) {
        let footer_rows = |n: usize| n as f32 * (ROW_H + 4.0) + 10.0;
        match page {
            Menu::Main => {
                ui.title("Engine Sandbox");
                self.menu_body(ui, bottom, footer_rows(1), |app, ui| {
                    ui.text("Build machines from real physics: gas, fire, liquids, rigid bodies, joints and automation.", COL_DIM);
                    ui.space(4.0);
                    if ui.button("Continue  (Esc)", true) {
                        app.menu = None;
                    }
                    match ui.choice(&["Build guide", "Controls"], None, 2) {
                        Some(0) => app.menu = Some(Menu::Guide(0)),
                        Some(1) => app.menu = Some(Menu::Controls),
                        _ => {}
                    }
                    ui.heading("New world");
                    match ui.choice(&["Sandbox", "Empty world"], None, 2) {
                        Some(0) => {
                            app.new_world(false);
                            app.menu = None;
                        }
                        Some(1) => {
                            app.new_world(true);
                            app.menu = None;
                        }
                        _ => {}
                    }
                    ui.heading("Demos");
                    let labels: Vec<&str> = DEMOS.iter().map(|d| d.1).collect();
                    if let Some(i) = ui.choice(&labels, None, 2) {
                        app.load_demo(DEMOS[i].0);
                        app.menu = None;
                    }
                    ui.heading("Files");
                    match ui.choice(&["Save scene as…", "Load scene…"], None, 2) {
                        Some(0) => app.menu = Some(Menu::Save),
                        Some(1) => {
                            app.refresh_scene_files();
                            app.menu = Some(Menu::Load);
                        }
                        _ => {}
                    }
                });
                if ui.button("Quit", false) {
                    self.quit = true;
                }
            }
            Menu::Save => {
                ui.title("Save scene");
                ui.text("Click the name, type, press Enter.", COL_DIM);
                let name = self.save_name.clone();
                if let Some(n) = ui.text_field("Name", &name) {
                    let n: String = n.trim().chars().map(|c| if c == ' ' { '_' } else { c }).collect();
                    if !n.is_empty() {
                        self.save_name = n;
                    }
                }
                if ui.button(&format!("Save as {}", self.save_name), true) {
                    let n = self.save_name.clone();
                    self.save_to(&n);
                    self.menu = None;
                }
                if ui.button("Back", false) {
                    self.menu = Some(Menu::Main);
                }
                let status = self.status.clone();
                ui.text(&status, if self.status_warn { COL_WARN } else { COL_OK });
            }
            Menu::Load => {
                ui.title("Load scene");
                self.menu_body(ui, bottom, footer_rows(1), |app, ui| {
                    if app.scene_files.is_empty() {
                        ui.text("No saved scenes yet (scenes folder). Save one with F5 or Save as.", COL_DIM);
                    }
                    let files = app.scene_files.clone();
                    for f in files.iter() {
                        if ui.button(f, false) {
                            app.load_from(f);
                            app.save_name = f.clone();
                            app.menu = None;
                        }
                    }
                });
                if ui.button("Back", false) {
                    self.menu = Some(Menu::Main);
                }
            }
            Menu::Controls => {
                ui.title("Controls");
                self.menu_body(ui, bottom, footer_rows(1), |_, ui| {
                    for line in CONTROLS_TEXT {
                        if line.ends_with(':') {
                            ui.heading(line.trim_end_matches(':'));
                        } else {
                            ui.text(line, COL_TEXT);
                        }
                    }
                });
                if ui.button("Back", false) {
                    self.menu = Some(Menu::Main);
                }
            }
            Menu::Guide(k) => {
                let k = k.min(GUIDE.len() - 1);
                let (title, lines) = GUIDE[k];
                ui.title(title);
                ui.text(&format!("Step {} of {}", k + 1, GUIDE.len()), COL_DIM);
                self.menu_body(ui, bottom, footer_rows(2), |_, ui| {
                    for line in lines.iter() {
                        ui.text(line, if line.starts_with('-') { COL_TEXT } else { COL_DIM });
                        ui.space(2.0);
                    }
                });
                match ui.choice(&["◀ Previous", "Next ▶"], None, 2) {
                    Some(0) => self.menu = Some(Menu::Guide(k.saturating_sub(1))),
                    Some(1) => self.menu = Some(Menu::Guide((k + 1).min(GUIDE.len() - 1))),
                    _ => {}
                }
                match ui.choice(&["Close and build", "Main menu"], None, 2) {
                    Some(0) => self.menu = None,
                    Some(1) => self.menu = Some(Menu::Main),
                    _ => {}
                }
            }
        }
    }

    fn new_world(&mut self, empty: bool) {
        let g = if empty { scenes::empty_world(scenes::SANDBOX_W, scenes::SANDBOX_H) } else { scenes::sandbox_world() };
        self.set_world(g, (0, (scenes::SANDBOX_H - VIEWPORT_H) as isize));
        self.say(if empty { "New empty world" } else { "New sandbox" });
    }

    // ── Panel ────────────────────────────────────────────────────────────

    pub(crate) fn panel(&mut self, ui: &mut ImUi) {
        // Header (fixed): the Inspect tool and the tabs.
        let label = if self.inspect { "Inspect: on  (I)" } else { "Inspect  (I)" };
        if ui.button(label, self.inspect) {
            self.inspect = !self.inspect;
        }
        let labels: Vec<&str> = TABS.iter().map(|(_, l)| *l).collect();
        let sel = TABS.iter().position(|(t, _)| *t == self.tab);
        if let Some(i) = ui.choice(&labels, sel, 3) {
            self.tab = TABS[i].0;
        }
        // Tab content: scrolled with the mouse wheel.
        let top = ui.y;
        let i = self.tab_index();
        self.panel_scroll[i] = self.panel_scroll[i].min(self.panel_scroll_max.max(0.0));
        ui.begin_scroll(top, ui.wh, self.panel_scroll[i]);
        match self.tab {
            Tab::Mat => self.panel_mat(ui),
            Tab::Body => self.panel_body(ui),
            Tab::Joint => self.panel_joint(ui),
            Tab::Auto => self.panel_auto(ui),
            Tab::Scene => self.panel_scene(ui),
            Tab::View => self.panel_view(ui),
        }
        self.panel_scroll_max = ui.end_scroll();
        // Shadow under the header when the content is scrolled.
        if self.panel_scroll[i] > 0.5 {
            push_rect(ui.v, 0.0, top, PANEL_WIDTH_PX - 1.0, 3.0, [0.0, 0.0, 0.0, 0.35], ui.ww, ui.wh);
        }
    }

    fn panel_mat(&mut self, ui: &mut ImUi) {
        ui.heading("Materials");
        let items: Vec<([u8; 4], &str)> = PAINT_OPTIONS[..PAINT_OPTION_COUNT].iter().map(|p| (p.swatch_color(), p.label())).collect();
        let sel = PAINT_OPTIONS[..PAINT_OPTION_COUNT].iter().position(|p| *p == self.brush.paint);
        if let Some(i) = ui.swatches(&items, sel) {
            self.brush.paint = PAINT_OPTIONS[i];
        }
        self.shape_choice(ui);
        let mut r = self.brush.radius as f32;
        if ui.slider("Brush radius", &mut r, 0.0, 30.0, false, &format!("{}", self.brush.radius)) {
            self.brush.radius = r.round() as isize;
        }
        if self.brush.paint == PaintKind::PumpPlace {
            let d = ["Right", "Left", "Down", "Up"][self.brush.pump_dir as usize];
            ui.text(&format!("Fan blows {d} (R rotates)"), COL_TEXT);
        }
        if self.brush.paint == PaintKind::Material(Material::CheckValve) {
            let d = ["Right", "Left", "Down", "Up"][self.brush.pump_dir as usize];
            ui.text(&format!("Check valve lets gas flow {d} only (R rotates). Opens by itself at 0.01 bar, closes on backflow. Light edge = outlet.", ), COL_TEXT);
        }
        ui.heading("Mouse");
        ui.text("Left: paint · Right: heat · Middle: blast", COL_DIM);
        ui.text("Valves open and close, spark plugs and injectors fire only by rules (Auto tab).", COL_DIM);
    }

    fn shape_choice(&mut self, ui: &mut ImUi) {
        let sel = SHAPES.iter().position(|(sh, _)| *sh == self.shape);
        if let Some(i) = ui.choice(&SHAPES.iter().map(|s| s.1).collect::<Vec<_>>(), sel, 4) {
            self.shape = SHAPES[i].0;
        }
        if self.shape != BrushShape::Circle {
            ui.text("Drag from start to end. Line/box thickness = brush size.", COL_DIM);
        }
    }

    fn panel_body(&mut self, ui: &mut ImUi) {
        ui.heading("Rigid bodies");
        let tools = [(BodyTool::Draw, "Draw"), (BodyTool::Select, "Select"), (BodyTool::Fix, "Fix"), (BodyTool::Delete, "Delete")];
        let sel = tools.iter().position(|(t, _)| *t == self.body_tool);
        if let Some(i) = ui.choice(&tools.iter().map(|t| t.1).collect::<Vec<_>>(), sel, 4) {
            self.body_tool = tools[i].0;
        }
        match self.body_tool {
            BodyTool::Draw => {
                ui.text(&format!("Material: {} (Paint tab)", self.brush.paint.label()), COL_TEXT);
                self.shape_choice(ui);
                ui.text("Paint the shape, then Create (or press Enter). Erase removes cells from the shape.", COL_DIM);
                ui.checkbox("Rotating", &mut self.body_spin);
                ui.checkbox("Fixed in place", &mut self.body_fixed);
                let n = self.body_buffer.len();
                if ui.button(&format!("Create body ({n} cells)"), n > 0) {
                    let msg = commit_body_buffer(&mut self.grid, &mut self.body_buffer, self.body_spin, self.body_fixed);
                    self.say(msg);
                }
                if ui.button("Clear shape", false) {
                    self.body_buffer.clear();
                }
            }
            BodyTool::Select => {
                ui.text("Click a body", COL_DIM);
            }
            BodyTool::Fix => ui.text("Click a body to pin it to the world / free it", COL_DIM),
            BodyTool::Delete => ui.text("Click a body to delete it", COL_DIM),
        }
        if let Some(b) = self.selected_body.filter(|&b| b < self.grid.rotating_body_count()) {
            self.target_rpm_ui(ui);
            ui.heading(&format!("Body {b}"));
            if let Some((x, y, ang, w)) = self.grid.body_kinematics(b) {
                ui.text(&format!("{:.1} RPM · mass {:.1} kg", w * 60.0 / std::f32::consts::TAU, self.grid.body_mass_kg(b)), COL_TEXT);
                ui.text(&format!("At {x:.1},{y:.1} · angle {:.0}°", ang.to_degrees().rem_euclid(360.0)), COL_DIM);
            }
            let fixed = self.grid.body_is_fixed(b);
            if ui.button(if fixed { "Unfix" } else { "Fix" }, fixed) {
                self.grid.set_body_fixed(b, !fixed);
            }
            let collides = self.grid.body_collides(b);
            if ui.button(if collides { "Collisions: on" } else { "Collisions: off" }, !collides) {
                self.grid.set_body_collides(b, !collides);
            }
            if !collides {
                ui.text("Passes through walls and bodies, still pushes gas (rotors, seals held by joints)", COL_DIM);
            }
            if ui.button("Delete body", false) {
                self.grid.remove_rotating_body(b);
                self.selected_body = None;
                self.probe = Probe::None;
            }
        }
        ui.text(&format!("{} bodies", self.grid.rotating_body_count()), COL_DIM);
    }

    fn panel_joint(&mut self, ui: &mut ImUi) {
        if let Some(k) = self.selected_joint.filter(|&k| k < self.grid.joints().len()) {
            self.panel_joint_edit(ui, k);
            ui.space(6.0);
        } else {
            self.selected_joint = None;
        }
        ui.heading("Joints");
        let tools = [
            (JointTool::Pin, "Pin"),
            (JointTool::Slide, "Slide"),
            (JointTool::Rod, "Rod"),
            (JointTool::Weld, "Weld"),
            (JointTool::Delete, "Delete"),
            (JointTool::Gear, "Gear"),
            (JointTool::Belt, "Belt"),
            (JointTool::Rack, "Rack"),
            (JointTool::Spring, "Spring"),
        ];
        let sel = tools.iter().position(|(t, _)| *t == self.joint.tool);
        if let Some(i) = ui.choice(&tools.iter().map(|t| t.1).collect::<Vec<_>>(), sel, 3) {
            self.joint.tool = tools[i].0;
            self.joint.pending = None;
        }
        let help = match self.joint.tool {
            JointTool::Pin => "Click a point: pins the body to the world, or two overlapping bodies together (axle, crank pin).",
            JointTool::Slide => "Click the body, then a point along the axis (piston in a cylinder). No rotation.",
            JointTool::Rod => "Click a point on body 1, then on body 2 or world: rigid rod (connecting rod).",
            JointTool::Weld => "Click body 1, then body 2 (empty = world): glues them.",
            JointTool::Delete => "Click near a joint marker.",
            JointTool::Gear => "Meshing gears: click wheel 1, then wheel 2 (each on its own pin). They turn opposite ways, speed ratio = radius ratio.",
            JointTool::Belt => "Belt / chain: click pulley 1, then pulley 2. Same direction, ratio = radius ratio. Can be far apart.",
            JointTool::Rack => "Rack and pinion: click the wheel, then the rack where they touch (rack usually on a slide). Rotation <-> line.",
            JointTool::Spring => "Spring: click a point on a body, then the other end (body or world). Rest length = distance now.",
        };
        ui.text(help, COL_DIM);
        match self.joint.tool {
            JointTool::Pin => {
                let f = self.joint.friction;
                ui.slider("Bearing friction", &mut self.joint.friction, 0.1, 5000.0, true, &format!("{f:.0} Nm"));
                ui.checkbox("Motor", &mut self.joint.motor);
                if self.joint.motor {
                    let r = self.joint.motor_rpm;
                    ui.slider("Motor speed", &mut self.joint.motor_rpm, -600.0, 600.0, false, &format!("{r:.0} RPM"));
                    let t = self.joint.motor_torque;
                    ui.slider("Motor max torque", &mut self.joint.motor_torque, 1.0, 100000.0, true, &format!("{t:.0} Nm"));
                }
            }
            JointTool::Slide => {
                let f = self.joint.friction;
                ui.slider("Slide friction", &mut self.joint.friction, 0.1, 5000.0, true, &format!("{f:.0} N"));
            }
            JointTool::Gear | JointTool::Belt => {
                ui.checkbox("Ratio from wheel sizes", &mut self.joint.auto_ratio);
                if !self.joint.auto_ratio {
                    let r = self.joint.ratio;
                    let txt = format!("{r:.2}X");
                    ui.slider("Speed ratio (wheel 2 / wheel 1)", &mut self.joint.ratio, 0.05, 20.0, true, &txt);
                }
            }
            JointTool::Spring => {
                let k = self.joint.stiffness;
                let txt = format!("{k:.0} N/M");
                ui.slider("Stiffness", &mut self.joint.stiffness, 10.0, 1.0e6, true, &txt);
                let c = self.joint.damping;
                let txt = format!("{c:.0} N·s/m");
                ui.slider("Damping", &mut self.joint.damping, 0.0, 20000.0, false, &txt);
            }
            _ => {}
        }
        if self.joint.pending.is_some() && ui.button("Cancel (Esc)", false) {
            self.joint.pending = None;
        }
        ui.heading(&format!("{} joints (click to edit)", self.grid.joints().len()));
        let mut del = None;
        let mut sel = None;
        for (k, j) in self.grid.joints().iter().enumerate().take(12) {
            let a = j.body_a.map_or("W".to_string(), |a| a.to_string());
            let kind = match j.kind {
                JointKind::Revolute { motor: Some(_), .. } => "PIN+M",
                JointKind::Revolute { .. } => "Pin",
                JointKind::Prismatic { .. } => "Slide",
                JointKind::Distance { .. } => "Rod",
                JointKind::Weld { .. } => "Weld",
                JointKind::Gear { ratio, engaged, .. } => match (ratio < 0.0, engaged) {
                    (true, true) => "Gear",
                    (false, true) => "Belt",
                    _ => "Off",
                },
                JointKind::RackPinion { .. } => "Rack",
                JointKind::Spring { .. } => "Spring",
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
            self.say(format!("Joint J{k} deleted"));
        }
    }

    /// Editing the selected constraint: friction and motor, live.
    fn panel_joint_edit(&mut self, ui: &mut ImUi, k: usize) {
        let j = self.grid.joints()[k];
        ui.heading(&format!("Edit joint J{k}"));
        match j.kind {
            JointKind::Revolute { motor, friction_torque } => {
                ui.text(&format!("Pin: body {} to {}", j.body_b, j.body_a.map_or("World".into(), |a| format!("Body {a}"))), COL_TEXT);
                let mut f = friction_torque;
                let txt = format!("{f:.0} Nm");
                if ui.slider("Bearing friction", &mut f, 0.1, 5000.0, true, &txt) {
                    self.grid.set_joint_friction(k, f);
                }
                let mut on = motor.is_some();
                let m = motor.unwrap_or(Motor { speed_rad_s: self.joint.motor_rpm * std::f32::consts::TAU / 60.0, max_torque: self.joint.motor_torque });
                let mut rpm = m.speed_rad_s * 60.0 / std::f32::consts::TAU;
                let mut tq = m.max_torque;
                let mut changed = ui.checkbox("Motor on", &mut on);
                if on {
                    changed |= { let txt = format!("{rpm:.0} RPM"); ui.slider("Motor speed", &mut rpm, -600.0, 600.0, false, &txt) };
                    changed |= { let txt = format!("{tq:.0} Nm"); ui.slider("Motor max torque", &mut tq, 1.0, 100000.0, true, &txt) };
                }
                if changed {
                    let motor = on.then_some(Motor { speed_rad_s: rpm * std::f32::consts::TAU / 60.0, max_torque: tq });
                    self.grid.set_joint_motor(k, motor);
                }
                ui.text("A rule with actuator motor can switch this motor (starter).", COL_DIM);
            }
            JointKind::Prismatic { friction_force, .. } => {
                ui.text(&format!("Slide: body {}", j.body_b), COL_TEXT);
                let mut f = friction_force;
                let txt = format!("{f:.0} N");
                if ui.slider("Slide friction", &mut f, 0.1, 5000.0, true, &txt) {
                    self.grid.set_joint_friction(k, f);
                }
            }
            JointKind::Distance { length_m } => ui.text(&format!("Rod, length {:.2} m", length_m), COL_TEXT),
            JointKind::Weld { .. } => ui.text("Weld (no parameters)", COL_TEXT),
            JointKind::Gear { ratio, engaged, .. } => {
                ui.text(&format!("{}: body {} turns {:.2}× body {}", if ratio < 0.0 { "Gear" } else { "Belt" }, j.body_b, ratio, j.body_a.unwrap_or(0)), COL_TEXT);
                let mut mag = ratio.abs();
                let txt = format!("{mag:.2}X");
                if ui.slider("Speed ratio", &mut mag, 0.05, 20.0, true, &txt) {
                    self.grid.set_joint_params(k, mag.copysign(ratio), 0.0);
                }
                let mut on = engaged;
                if ui.checkbox("Engaged (clutch)", &mut on) {
                    self.grid.set_joint_engaged(k, on);
                }
                ui.text("Auto: actuator clutch engages it by a rule.", COL_DIM);
            }
            JointKind::RackPinion { radius_m, engaged, .. } => {
                ui.text(&format!("Rack: wheel {} moves body {}, {:.2} m per radian", j.body_a.unwrap_or(0), j.body_b, radius_m.abs()), COL_TEXT);
                let mut on = engaged;
                if ui.checkbox("Engaged (clutch)", &mut on) {
                    self.grid.set_joint_engaged(k, on);
                }
            }
            JointKind::Spring { rest_m, stiffness, damping } => {
                ui.text(&format!("Spring, rest length {rest_m:.2} m"), COL_TEXT);
                let (mut kk, mut cc) = (stiffness, damping);
                let t1 = format!("{kk:.0} N/M");
                let t2 = format!("{cc:.0} N·s/m");
                let ch1 = ui.slider("Stiffness", &mut kk, 10.0, 1.0e6, true, &t1);
                let ch2 = ui.slider("Damping", &mut cc, 0.0, 20000.0, false, &t2);
                if ch1 || ch2 {
                    self.grid.set_joint_params(k, kk, cc);
                }
            }
        }
        match ui.choice(&["Done", "Delete"], None, 2) {
            Some(0) => self.selected_joint = None,
            Some(1) => {
                self.grid.remove_joint(k);
                self.selected_joint = None;
                self.say(format!("Joint J{k} deleted"));
            }
            _ => {}
        }
    }

    fn threshold_range(&self, kind: SensorKind) -> (f32, f32, bool, &'static str) {
        let period = if self.auto.period720 { 720.0 } else { 360.0 };
        match kind {
            SensorKind::Temp => (0.0, 3000.0, false, "K"),
            SensorKind::Pres => (0.01, 200.0, true, "bar"),
            SensorKind::Level => (0.0, 1.0, false, ""),
            SensorKind::Angle => (0.0, period, false, "°"),
            SensorKind::Rpm => (0.0, 3000.0, false, "RPM"),
            SensorKind::PosX => (0.0, self.grid.width as f32, false, ""),
            SensorKind::PosY => (0.0, self.grid.height as f32, false, ""),
            SensorKind::Time => (0.0, 600.0, false, "S"),
            SensorKind::JointLen => (0.0, 100.0, false, "cells"),
        }
    }

    /// Speed control of the selected shaft: a target RPM slider (thresholds of the
    /// "RPM below" gates of its rules) or a button adding such a limit to the
    /// injection rules of the player's engine.
    fn target_rpm_ui(&mut self, ui: &mut ImUi) {
        let Some(b) = self.selected_body.filter(|&b| b < self.grid.rotating_body_count()) else { return };
        match self.grid.rpm_limit(b) {
            Some(mut rpm) => {
                ui.heading("Engine speed");
                let label = format!("{rpm:.0} RPM");
                if ui.slider("Target RPM", &mut rpm, 100.0, 600.0, false, &label) {
                    self.grid.set_rpm_limit(b, rpm.max(1.0));
                }
                ui.text("Injection skips cycles above the target. Too low + heavy load = stall (use a heavier flywheel)", COL_DIM);
                ui.space(4.0);
            }
            None if self.grid.add_rpm_limit(b, 300.0, false) > 0 => {
                ui.heading("Engine speed");
                if ui.button("Add speed limit (300 RPM)", false) {
                    let n = self.grid.add_rpm_limit(b, 300.0, true);
                    self.say(format!("Speed limit added to {n} injector rule(s) - move Target RPM"));
                }
                ui.space(4.0);
            }
            None => {}
        }
    }

    fn panel_auto(&mut self, ui: &mut ImUi) {
        if ui.button(if self.program.open { "Program (text) - open" } else { "Program (text)" }, self.program.open) {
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
            if ui.button("+ New rule", false) {
                self.selected_rule = None;
            }
            self.rule_list(ui);
            return;
        }
        self.selected_rule = None;
        ui.heading("New automation rule");
        ui.text("Sensor", COL_DIM);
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
            if ui.checkbox("720° cycle (4-stroke cam)", &mut p) {
                self.auto.period720 = p;
            }
        }
        let modes = [(ModeKind::Above, "Above"), (ModeKind::Below, "Below"), (ModeKind::Window, "Window")];
        let sel = modes.iter().position(|(m, _)| *m == self.auto.mode);
        if let Some(i) = ui.choice(&modes.iter().map(|m| m.1).collect::<Vec<_>>(), sel, 3) {
            self.auto.mode = modes[i].0;
        }
        let (lo, hi, log, unit) = self.threshold_range(self.auto.sensor);
        if self.auto.mode == ModeKind::Window {
            let (f, t) = (self.auto.from, self.auto.to);
            ui.slider("From", &mut self.auto.from, lo, hi, log, &format!("{f:.1} {unit}"));
            ui.slider("To (from>to wraps)", &mut self.auto.to, lo, hi, log, &format!("{t:.1} {unit}"));
        } else {
            let t = self.auto.threshold;
            ui.slider("Threshold", &mut self.auto.threshold, lo, hi, log, &format!("{t:.1} {unit}"));
        }
        ui.text("Actuator (on while condition holds)", COL_DIM);
        let sel = ACT_KINDS.iter().position(|(k, _)| *k == self.auto.act);
        if let Some(i) = ui.choice(&ACT_KINDS.iter().map(|k| k.1).collect::<Vec<_>>(), sel, 3) {
            self.auto.act = ACT_KINDS[i].0;
        }
        match self.auto.act {
            ActKind::Injector => {
                let n = self.auto.nozzle_mm2;
                ui.slider("Nozzle area", &mut self.auto.nozzle_mm2, 0.01, 20.0, true, &format!("{n:.2} mm2"));
                let r = self.auto.rail_bar;
                ui.slider("Fuel pressure", &mut self.auto.rail_bar, 0.2, 2000.0, true, &format!("{r:.1} bar"));
                let d = self.auto.dose_g;
                ui.slider("Dose per cycle", &mut self.auto.dose_g, 0.0, 20.0, false, &dose_label(d));
            }
            ActKind::Heater => {
                let k = self.auto.heater_kw;
                ui.slider("Power (radius = brush)", &mut self.auto.heater_kw, 0.01, 100.0, true, &format!("{k:.2} kW"));
            }
            ActKind::Fan => {
                let s = self.auto.fan_speed;
                ui.slider("Air speed (dir: R key)", &mut self.auto.fan_speed, 0.1, 50.0, true, &format!("{s:.1} m/s"));
            }
            ActKind::Motor => {
                let r = self.auto.motor_rpm;
                ui.slider("Motor speed", &mut self.auto.motor_rpm, -600.0, 600.0, false, &format!("{r:.0} RPM"));
                let t = self.auto.motor_torque;
                ui.slider("Max torque", &mut self.auto.motor_torque, 1.0, 100000.0, true, &format!("{t:.0} Nm"));
            }
            ActKind::Spark => ui.text("Fires once when the condition becomes true", COL_DIM),
            ActKind::Clutch => ui.text("Engages a gear/belt/rack while active (click its wheel)", COL_DIM),
            ActKind::Valve => ui.text("Open while active (whole connected valve)", COL_DIM),
        }
        ui.checkbox("AND gate (2nd condition)", &mut self.auto.gate);
        if self.auto.gate {
            let sel = SENSOR_KINDS.iter().position(|(k, _)| *k == self.auto.gate_sensor);
            if let Some(i) = ui.choice(&SENSOR_KINDS.iter().map(|k| k.1).collect::<Vec<_>>(), sel, 4) {
                self.auto.gate_sensor = SENSOR_KINDS[i].0;
                let period = if self.auto.period720 { 720.0 } else { 360.0 };
                self.auto.gate_threshold = default_threshold(self.auto.gate_sensor, period, &self.grid).0;
            }
            if let Some(i) = ui.choice(&["Above", "Below"], Some(self.auto.gate_below as usize), 2) {
                self.auto.gate_below = i == 1;
            }
            let (lo, hi, log, unit) = self.threshold_range(self.auto.gate_sensor);
            let t = self.auto.gate_threshold;
            ui.slider("Gate threshold", &mut self.auto.gate_threshold, lo, hi, log, &format!("{t:.1} {unit}"));
        }
        let step = match self.auto.stage {
            AutoStage::Sensor => {
                if self.auto.sensor.on_body() {
                    ">> Click the sensor body"
                } else if self.auto.sensor == SensorKind::Time {
                    ">> Click anywhere in the world"
                } else {
                    ">> Click the sensor cell"
                }
            }
            AutoStage::Actuator(_) => ">> Click the actuator",
            AutoStage::Gate(..) => ">> Click the gate sensor",
        };
        ui.text(step, COL_HEAD);
        if !matches!(self.auto.stage, AutoStage::Sensor) && ui.button("Cancel (Esc)", false) {
            self.auto.stage = AutoStage::Sensor;
        }
        self.rule_list(ui);
    }

    fn rule_list(&mut self, ui: &mut ImUi) {
        ui.heading(&format!("{} rules (click to edit)", self.grid.automation_rules().len()));
        let mut del = None;
        let mut sel = None;
        let n = self.grid.automation_rules().len();
        let budget = ((ui.wh - 50.0 - ui.y) / 13.0).max(0.0) as usize;
        let start = n.saturating_sub(budget);
        for k in start..n {
            let r = self.grid.automation_rules()[k];
            let active = self.grid.automation_rule_active(k);
            let dot = if !r.enabled { [0.6, 0.15, 0.15, 1.0] } else if active { [0.3, 1.0, 0.4, 1.0] } else { [0.3, 0.3, 0.32, 1.0] };
            let txt = if r.enabled { format!("{k} {}", rule_desc(&r)) } else { format!("{k} off {}", rule_desc(&r)) };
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
            self.say(format!("Rule {k} deleted"));
        }
    }

    /// Editing the selected rule: mode, thresholds/window, actuator and extra
    /// condition parameters; changes take effect immediately (timing tuning).
    fn panel_rule_edit(&mut self, ui: &mut ImUi, k: usize) {
        let mut r = self.grid.automation_rules()[k];
        let kind = sensor_kind(&r.sensor);
        let (lo, hi, log, unit) = self.threshold_range_for(kind, &r.sensor);
        let to_ui = |v: f32| if kind == SensorKind::Pres { v / 1e5 } else { v };
        let from_ui = |v: f32| if kind == SensorKind::Pres { v * 1e5 } else { v };
        ui.heading(&format!("Edit rule {k}"));
        ui.checkbox("Rule on (untick = switch off)", &mut r.enabled);
        let live = self.grid.sensor_value(&r.sensor);
        ui.text(&format!("Sensor {}  now {} {unit}", sensor_desc(&r.sensor), value_desc(&r.sensor, live)), COL_TEXT);
        let active = self.grid.automation_rule_active(k);
        ui.text(&format!("{} -> {}", if active { "Active" } else { "Idle" }, rule_desc(&r).split(':').next_back().unwrap_or("")), if active { COL_OK } else { COL_DIM });
        let mode_idx = match r.mode {
            ThresholdMode::ActivateAbove => 0,
            ThresholdMode::ActivateBelow => 1,
            ThresholdMode::Window { .. } => 2,
        };
        if let Some(i) = ui.choice(&["Above", "Below", "Window"], Some(mode_idx), 3) {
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
                { let txt = format!("{f:.1} {unit}"); ui.slider("From", &mut f, lo, hi, log, &txt) };
                { let txt = format!("{t:.1} {unit}"); ui.slider("To (from>to wraps)", &mut t, lo, hi, log, &txt) };
                r.mode = ThresholdMode::Window { from: from_ui(f), to: from_ui(t) };
            }
            _ => {
                let mut t = to_ui(r.threshold);
                { let txt = format!("{t:.1} {unit}"); ui.slider("Threshold", &mut t, lo, hi, log, &txt) };
                r.threshold = from_ui(t);
            }
        }
        match &mut r.actuator {
            Actuator::Injector { nozzle_area_mm2, rail_pressure_bar, dose_g, .. } => {
                let (n, rb, d) = (*nozzle_area_mm2, *rail_pressure_bar, *dose_g);
                ui.slider("Nozzle area", nozzle_area_mm2, 0.01, 20.0, true, &format!("{n:.2} mm2"));
                ui.slider("Fuel pressure", rail_pressure_bar, 0.2, 2000.0, true, &format!("{rb:.1} bar"));
                ui.slider("Dose per cycle", dose_g, 0.0, 20.0, false, &dose_label(d));
            }
            Actuator::Heater { power_watts, .. } => {
                let mut kw = *power_watts / 1000.0;
                { let txt = format!("{kw:.2} kW"); ui.slider("Power", &mut kw, 0.01, 100.0, true, &txt) };
                *power_watts = kw * 1000.0;
            }
            Actuator::JointMotor { speed_rad_s, max_torque, .. } => {
                let mut rpm = *speed_rad_s * 60.0 / std::f32::consts::TAU;
                let t = *max_torque;
                { let txt = format!("{rpm:.0} RPM"); ui.slider("Motor speed", &mut rpm, -600.0, 600.0, false, &txt) };
                ui.slider("Max torque", max_torque, 1.0, 100000.0, true, &format!("{t:.0} Nm"));
                *speed_rad_s = rpm * std::f32::consts::TAU / 60.0;
            }
            Actuator::Pump { vx, vy, .. } => {
                let mut sp = (vx.powi(2) + vy.powi(2)).sqrt();
                let (dx, dy) = if sp > 0.0 { (*vx / sp, *vy / sp) } else { (1.0, 0.0) };
                { let txt = format!("{sp:.1} m/s"); ui.slider("Air speed", &mut sp, 0.1, 50.0, true, &txt) };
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
            ui.text(&format!("AND {} {}", sensor_desc(&g.sensor), if below { "Below" } else { "Above" }), COL_TEXT);
            { let txt = format!("{t:.1} {gunit}"); ui.slider("Gate threshold", &mut t, glo, ghi, glog, &txt) };
            g.threshold = t * scale;
        }
        if let Some(slot) = self.grid.automation_rule_mut(k) {
            *slot = r;
        }
        match ui.choice(&["Done", "Delete"], None, 2) {
            Some(0) => self.selected_rule = None,
            Some(1) => {
                self.grid.remove_automation_rule(k);
                self.selected_rule = None;
                self.say(format!("Rule {k} deleted"));
            }
            _ => {}
        }
    }

    fn threshold_range_for(&self, kind: SensorKind, sensor: &Sensor) -> (f32, f32, bool, &'static str) {
        if let Sensor::BodyAngle { period_deg, .. } = *sensor {
            return (0.0, period_deg, false, "°");
        }
        self.threshold_range(kind)
    }

    fn panel_scene(&mut self, ui: &mut ImUi) {
        ui.heading("Scene");
        let name = self.save_name.clone();
        if let Some(n) = ui.text_field("Name (click, type, Enter)", &name) {
            let n: String = n.trim().chars().map(|c| if c == ' ' { '_' } else { c }).collect();
            if !n.is_empty() {
                self.save_name = n;
            }
        }
        match ui.choice(&["Save", "Load…"], None, 2) {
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
        match ui.choice(&["Quick save F5", "Quick load F9"], None, 2) {
            Some(0) => self.save_to("quick"),
            Some(1) => self.load_from("quick"),
            _ => {}
        }
        ui.heading("New world");
        match ui.choice(&["Sandbox", "Empty"], None, 2) {
            Some(0) => self.new_world(false),
            Some(1) => self.new_world(true),
            _ => {}
        }
        ui.heading("Demos");
        let labels: Vec<&str> = DEMOS.iter().map(|d| d.2).collect();
        if let Some(i) = ui.choice(&labels, None, 2) {
            self.load_demo(DEMOS[i].0);
        }
        ui.text("Demos are built only from player parts: inspect their joints and rules, change them, or build your own.", COL_DIM);
        ui.heading("This world");
        ui.text(&format!("Size {} × {} cells", self.grid.width, self.grid.height), COL_TEXT);
        ui.text(
            &format!("{} bodies · {} joints · {} rules", self.grid.rotating_body_count(), self.grid.joints().len(), self.grid.automation_rules().len()),
            COL_TEXT,
        );
    }

    fn panel_view(&mut self, ui: &mut ImUi) {
        ui.heading("View");
        let modes = [
            (ViewMode::Normal, "Normal"),
            (ViewMode::Pressure, "Pressure"),
            (ViewMode::Temperature, "Heat"),
            (ViewMode::Fuel, "Fuel"),
            (ViewMode::Oxygen, "O2"),
            (ViewMode::Products, "Exhaust"),
            (ViewMode::Velocity, "Speed"),
        ];
        let sel = modes.iter().position(|(m, _)| *m == self.view);
        if let Some(i) = ui.choice(&modes.iter().map(|m| m.1).collect::<Vec<_>>(), sel, 3) {
            self.view = modes[i].0;
        }
        ui.checkbox("Show joints", &mut self.show_joints);
        let mut gpu_on = self.grid.gpu_solver_name().is_some();
        let label = match (self.grid.gpu_solver_name(), &self.parked_gpu) {
            (Some(_), _) | (None, Some(_)) => "GPU pressure solver",
            (None, None) => "GPU solver (unavailable)",
        };
        if ui.checkbox(label, &mut gpu_on) {
            if gpu_on {
                self.grid.set_gpu_solver(self.parked_gpu.take());
            } else {
                self.parked_gpu = self.grid.take_gpu_solver();
            }
        }
        ui.text("Click the world to probe a cell (pressure) or a body (RPM).", COL_DIM);
        ui.heading("Simulation");
        let mut paused = self.paused;
        if ui.checkbox("Pause (Space)", &mut paused) {
            self.paused = paused;
        }
        if self.paused {
            ui.text("Press . to advance one step.", COL_DIM);
        }
        let s = self.sim_speed;
        ui.slider("Speed", &mut self.sim_speed, 0.0, 3.0, false, &format!("{s:.2}×"));
        let mut g = self.grid.gravity_m_s2;
        let gt = format!("{g:.2} m/s2");
        if ui.slider("Gravity", &mut g, 0.0, 20.0, false, &gt) {
            self.grid.set_gravity(g);
        }
        let mut p = self.grid.ambient_pressure_pa / 1e5;
        let pt = format!("{p:.2} bar");
        if ui.slider("Ambient pressure", &mut p, 0.05, 3.0, true, &pt) {
            self.grid.set_ambient_pressure(p * 1e5);
        }
        let mut sealed = self.grid.world_boundary() == WorldBoundary::Sealed;
        if ui.checkbox("Sealed world edges", &mut sealed) {
            self.grid.set_world_boundary(if sealed { WorldBoundary::Sealed } else { WorldBoundary::OpenAtmosphere });
        }
        ui.text(if sealed { "No gas or heat crosses the map edge." } else { "Map edge is open atmosphere." }, COL_DIM);
        ui.heading(&format!("Interface size {:.0}%", self.ui_zoom * 100.0));
        match ui.choice(&["Smaller", "Default", "Larger"], None, 3) {
            Some(0) => self.zoom_ui(-1),
            Some(1) => self.zoom_ui(0),
            Some(2) => self.zoom_ui(1),
            _ => {}
        }
        ui.text("Shortcuts: Ctrl+=  Ctrl+-  Ctrl+0", COL_DIM);
    }

    // ── Drawing the world and overlays ──────────────────────────────────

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

    /// Overlays in window space: constraints, pending clicks, HUD.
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
                            // Gears: a dashed line between the axles.
                            let n = 10;
                            for i in (0..n).step_by(2) {
                                let (t0, t1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
                                push_line(v, ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1, th * 0.6, c, ww, wh);
                            }
                        } else {
                            // Belt: the outer tangents of both wheels.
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
                        // Zigzag between the anchors.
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
        // First click of a constraint tool → a line to the cursor.
        if let (Some(((px, py), _)), Some(cur)) = (self.joint.pending, self.cursor_world) {
            if self.tab == Tab::Joint {
                let (ax, ay) = self.world_to_screen((px, py), ww, wh);
                let (bx, by) = self.world_to_screen(cur, ww, wh);
                push_line(v, ax, ay, bx, by, th * 0.6, [1.0, 1.0, 1.0, 0.7], ww, wh);
            }
        }
        // Preview of the dragged shape.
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
        // Targets of the selected rule: sensor (yellow) and actuator (teal).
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
        // Selected constraint: white frame.
        if let Some((_, pb)) = self.selected_joint.and_then(|k| self.grid.joint_world_points(k)) {
            let (sx, sy) = self.world_to_screen(pb, ww, wh);
            let s = cell_px * 2.0;
            push_line(v, sx - s, sy - s, sx + s, sy - s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
            push_line(v, sx - s, sy + s, sx + s, sy + s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
            push_line(v, sx - s, sy - s, sx - s, sy + s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
            push_line(v, sx + s, sy - s, sx + s, sy + s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
        }
        // Probe marker.
        if let Probe::Cell(x, y) = self.probe {
            let (sx, sy) = self.world_to_screen((x as f32, y as f32), ww, wh);
            let s = cell_px.max(4.0);
            push_rect(v, sx - s, sy - 1.0, 2.0 * s, 2.0, [1.0, 1.0, 1.0, 0.9], ww, wh);
            push_rect(v, sx - 1.0, sy - s, 2.0, 2.0 * s, [1.0, 1.0, 1.0, 0.9], ww, wh);
        }
        self.hud(v, ww, wh);
    }

    fn hud(&self, v: &mut Vec<UiVertex>, ww: f32, wh: f32) {
        let x0 = PANEL_WIDTH_PX + 8.0;
        let lh = line_height(TXT);
        // Simulation status bar (top-left corner of the world).
        let stopped = self.paused || self.menu.is_some();
        let slow = !stopped && self.rt_factor < 0.5 * self.sim_speed;
        let (chunks_on, chunks) = self.grid.active_chunk_stats();
        let parts: Vec<(String, [f32; 4])> = vec![
            (if stopped { "‖ Paused".to_string() } else { "▶ Running".to_string() }, if stopped { COL_HEAD } else { COL_OK }),
            (if stopped { format!("speed {:.2}×", self.sim_speed) } else { format!("{:.2}× realtime", self.rt_factor) }, if slow { COL_WARN } else { COL_TEXT }),
            (format!("tick {:.0} ms", self.tick_ms), COL_DIM),
            (if self.grid.gpu_solver_name().is_some() { "GPU".to_string() } else { "CPU".to_string() }, COL_DIM),
            (format!("chunks {chunks_on}/{chunks}"), COL_DIM),
        ];
        let sep = "  ·  ";
        let total: f32 = parts.iter().map(|(t, _)| text_width(t, TXT)).sum::<f32>() + text_width(sep, TXT) * (parts.len() - 1) as f32 + char_width(TXT) * 0.0;
        let bar_h = lh + 6.0;
        push_rect(v, x0 - 4.0, 6.0, total + 12.0, bar_h, theme::HUD_BG, ww, wh);
        let mut x = x0 + 2.0;
        let ty = 6.0 + (bar_h - cap_height(TXT)) / 2.0;
        for (k, (t, c)) in parts.iter().enumerate() {
            if k > 0 {
                draw_text(v, sep, x, ty, TXT, COL_DIM, ww, wh);
                x += text_width(sep, TXT);
            }
            draw_text(v, t, x, ty, TXT, *c, ww, wh);
            x += text_width(t, TXT);
        }
        // Probe: value and chart under the bar.
        let probe_label = match self.probe {
            Probe::None => None,
            Probe::Cell(x, y) => Some(format!("Probe {x},{y}: {:.3} bar", self.probe_value().unwrap_or(0.0))),
            Probe::Body(b) => self.grid.body_kinematics(b).map(|(_, _, ang, w)| {
                format!("Body {b}: {:.0} RPM · angle {:.0}°", w * 60.0 / std::f32::consts::TAU, ang.to_degrees().rem_euclid(720.0))
            }),
        };
        if let Some(l) = &probe_label {
            let (gx, gy, gw) = (x0 - 4.0, 6.0 + bar_h + 4.0, text_width(l, TXT).max(240.0) + 12.0);
            let gh = 64.0;
            push_rect(v, gx, gy, gw, lh + 8.0 + gh, theme::HUD_BG, ww, wh);
            draw_text(v, l, gx + 6.0, gy + 5.0, TXT, COL_HEAD, ww, wh);
            let hist: Vec<f32> = self.probe_hist.iter().copied().collect();
            draw_graph(v, gx + 6.0, gy + lh + 4.0, gw - 12.0, gh - 2.0, &hist, Some(0.0), ww, wh);
        }
        // Cell under the cursor: a tooltip next to the cursor.
        if let (Some((fx, fy)), None) = (self.cursor_world, self.menu) {
            let (x, y) = (fx.round().max(0.0) as usize, fy.round().max(0.0) as usize);
            if x < self.grid.width && y < self.grid.height {
                let m = self.grid.material_at(x, y);
                let mut lines = vec![(format!("{} · {x},{y}", material_name(m)), COL_TEXT)];
                lines.push((format!("{:.3} bar · {:.0} K", self.grid.absolute_pressure_at(x, y) / 1e5, self.grid.temperature_at(x, y)), COL_DIM));
                if let Some(b) = self.grid.body_at_world(fx, fy) {
                    lines.push((format!("Body {b}"), COL_HEAD));
                }
                let w = lines.iter().map(|(l, _)| text_width(l, TXT)).fold(0.0, f32::max) + 12.0;
                let h = lines.len() as f32 * lh + 8.0;
                let (sx, sy) = self.world_to_screen((fx, fy), ww, wh);
                let mut bx = sx + 18.0;
                let mut by = sy + 18.0;
                if bx + w > ww - 4.0 {
                    bx = sx - 18.0 - w;
                }
                if by + h > wh - 4.0 {
                    by = sy - 18.0 - h;
                }
                push_rect(v, bx, by, w, h, theme::HUD_BG, ww, wh);
                for (k, (l, c)) in lines.iter().enumerate() {
                    draw_text(v, l, bx + 6.0, by + 5.0 + k as f32 * lh, TXT, *c, ww, wh);
                }
            }
        }
        // Status message (toast) above the bottom edge of the world, fades out.
        let age = self.status_time.elapsed().as_secs_f32();
        let life = if self.status_warn { STATUS_SECS * 1.6 } else { STATUS_SECS };
        if !self.status.is_empty() && age < life {
            let alpha = ((life - age) / 0.6).clamp(0.0, 1.0);
            let world_w = ww - PANEL_WIDTH_PX;
            let max_w = (world_w - 80.0).clamp(160.0, 720.0);
            let lines = wrap(&self.status, chars_fitting(max_w - 30.0, TXT).max(8));
            let w = lines.iter().map(|l| text_width(l, TXT)).fold(0.0, f32::max) + 34.0;
            let h = lines.len() as f32 * lh + 12.0;
            let (tx, ty) = (PANEL_WIDTH_PX + (world_w - w) / 2.0, wh - h - 18.0);
            let mut bg = theme::HUD_BG;
            bg[3] *= alpha * 1.1;
            push_rect(v, tx, ty, w, h, bg, ww, wh);
            let mut dot = if self.status_warn { COL_WARN } else { COL_OK };
            dot[3] = alpha;
            push_rect(v, tx, ty, 3.0, h, dot, ww, wh);
            push_rect(v, tx + 12.0, ty + h / 2.0 - 3.0, 6.0, 6.0, dot, ww, wh);
            let mut col = COL_TEXT;
            col[3] = alpha;
            for (k, l) in lines.iter().enumerate() {
                draw_text(v, l, tx + 24.0, ty + 7.0 + k as f32 * lh, TXT, col, ww, wh);
            }
        }
    }
}

/// Readable material name: "SteelPipe" → "Steel pipe".
pub(crate) fn material_name(m: Material) -> String {
    let raw = format!("{m:?}");
    let mut out = String::new();
    for (i, c) in raw.chars().enumerate() {
        if i > 0 && c.is_ascii_uppercase() {
            out.push(' ');
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

/// Injection dose label: 0 = continuous injection over the window (the dose falls with rpm).
fn dose_label(d: f32) -> String {
    if d <= 0.0 { "Off - flow while open".to_string() } else { format!("{d:.2} g") }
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
        Actuator::Heater { power_watts, .. } => format!("HEAT{:.1}KW", power_watts / 1000.0),
        Actuator::Pump { .. } => "FAN".to_string(),
        Actuator::Spark { .. } => "SPARK".to_string(),
        Actuator::Injector { .. } => "INJECT".to_string(),
        Actuator::JointMotor { joint, .. } => format!("MOTOR J{joint}"),
    };
    let gate = r.gate.map(|g| format!("&{}{}", sensor_desc(&g.sensor), cond_desc(&g.sensor, g.mode, g.threshold))).unwrap_or_default();
    format!("{}{}{}:{act}", sensor_desc(&r.sensor), cond_desc(&r.sensor, r.mode, r.threshold), gate)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The simulation does not outrun the clock: for any frame times, simulation
    /// time ≤ real time × the "Speed" slider (+ one tick of remainder).
    #[test]
    fn simulation_never_runs_faster_than_the_speed_slider_allows() {
        for speed in [1.0f32, 0.5, 2.0] {
            let mut app = App::new();
            app.set_world(scenes::empty_world(60, 40), (0, 0));
            app.sim_speed = speed;
            app.menu = None;
            app.paused = false;
            let t0 = app.grid.sim_time_s;
            let mut real = 0.0f64;
            // Frames from 1 ms (fast monitor, light scene) to 120 ms.
            let pattern = [0.001, 0.004, 0.0069, 0.0167, 0.002, 0.033, 0.0005, 0.12, 0.008, 0.0167];
            for k in 0..600 {
                let dt = pattern[k % pattern.len()];
                app.step_frame(dt);
                real += dt;
                let sim = app.grid.sim_time_s - t0;
                assert!(sim <= real * speed as f64 + SIM_DT + 1e-9, "speed {speed}: simulation {sim:.4} s got ahead of the clock {real:.4} s");
            }
            let sim = app.grid.sim_time_s - t0;
            // A light scene keeps up (except for 120 ms frames, of which at most a few
            // ticks remain without catching up).
            assert!(sim > 0.5 * real * speed as f64, "speed {speed}: symulacja stoi ({sim:.3} s z {real:.3} s)");
            println!("speed {speed}: sim {sim:.3} s / real {real:.3} s, meter {:.3}×", app.rt_factor);
            assert!(app.rt_factor <= speed + 1e-3, "speed {speed}: pasek pokazuje {}× realtime", app.rt_factor);
        }
    }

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
        assert!(msg.starts_with("Body"), "{msg}");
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
            // A click on every panel row must not panic.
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

    /// The player builds a crank with the tools: a disc on a joint to the world, a
    /// rod on a second joint, a starter as an automation rule.
    #[test]
    fn player_builds_motorised_crank_with_tools() {
        let mut app = App::new();
        app.set_world(scenes::empty_world(120, 80), (0, 0));
        // Disc R=6 around (40, 40).
        let disc: Vec<(i32, i32)> = (-6..=6).flat_map(|dy| (-6..=6).map(move |dx| (dx, dy))).filter(|(dx, dy)| dx * dx + dy * dy <= 36).map(|(dx, dy)| (40 + dx, 40 + dy)).collect();
        paint_body(&mut app, Material::Iron, &disc);
        // A 3×14 beam with its end overlapping the disc at (44, 40).
        let bar: Vec<(i32, i32)> = (0..14).flat_map(|dx| (-1..=1).map(move |dy| (44 + dx, 40 + dy))).collect();
        paint_body(&mut app, Material::Aluminium, &bar);
        assert_eq!(app.grid.rotating_body_count(), 2);

        app.tab = Tab::Joint;
        app.joint.tool = JointTool::Pin;
        app.joint.motor = false;
        click(&mut app, 40.0, 40.0); // disc axle to the world
        click(&mut app, 45.0, 40.0); // crank pin: beam + disc overlapping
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
        click(&mut app, 38.0, 40.0); // sensor: the disc
        click(&mut app, 40.0, 40.0); // actuator: the axle joint
        assert_eq!(app.grid.automation_rules().len(), 1, "{}", app.status);

        for _ in 0..90 {
            app.grid.step(SIM_DT as f32);
        }
        let (_, _, _, w) = app.grid.body_kinematics(0).unwrap();
        let rpm = w * 60.0 / std::f32::consts::TAU;
        assert!(rpm > 30.0, "motor rule should spin the crank, rpm = {rpm}");

        // Removing the disc takes its constraints and rule with it.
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
            // A click on every window row (except QUIT) must not panic.
            let mut y = 40.0;
            while y < 700.0 {
                app.menu = Some(page);
                let mut scratch = Vec::new();
                app.run_menu(&mut scratch, UiInput::Press(640.0, y), 1280.0, 720.0);
                y += 9.0;
            }
        }
        // Guide: NEXT moves on.
        assert!(GUIDE.len() >= 6);
    }

    #[test]
    fn typed_value_sets_slider_and_scene_name() {
        use winit::keyboard::KeyCode as K;
        let mut app = App::new();
        app.menu = None;
        app.tab = Tab::Mat;
        // Find the brush radius slider value: we click on the right side of the panel
        // in successive rows until editing starts.
        let mut y = 50.0;
        while y < 700.0 && app.ui.edit.is_none() {
            app.tab = Tab::Mat;
            let mut s = Vec::new();
            app.run_panel(&mut s, UiInput::Press(PANEL_WIDTH_PX - 10.0, y), 1280.0, 720.0);
            y += 2.0;
        }
        assert_eq!(app.tab, Tab::Mat);
        assert!(app.ui.edit.is_some(), "clicking a slider value starts editing");
        // Type 12 and Enter.
        app.ui.edit.as_mut().unwrap().1.clear();
        app.key(K::Digit1, Some("1"));
        app.key(K::Digit2, Some("2"));
        app.key(K::Enter, None);
        let mut s = Vec::new();
        app.run_panel(&mut s, UiInput::None, 1280.0, 720.0);
        assert_eq!(app.brush.radius, 12, "typed value applied");

        // Scene name in the SAVE menu.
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
        // Escape closes the menu (does not quit the game).
        app.key(K::Escape, None);
        assert_eq!(app.menu, Some(Menu::Main));
        app.key(K::Escape, None);
        assert_eq!(app.menu, None);
        assert!(!app.quit);
    }

    /// Program window: a click in the edit field, a click in the world appends
    /// coordinates, a CYL line after Enter adds a whole cylinder (4 rules); a syntax
    /// error leaves the text to be fixed.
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
        // A click inside the window is consumed (does not reach the world or panel).
        assert!(app.program_press(PANEL_WIDTH_PX + 60.0, wh * 0.7, ww, wh));
        app.program_press_new_line_for_test();
        app.draw_program(&mut v, ww, wh);
        assert!(app.ui.edit.is_some(), "new line field focused");
        app.ui.edit.as_mut().unwrap().1 = "CYL OTTO SHAFT 0 PHASE 360 IN".into();
        // A click in the world inserts X,Y of the cell under the cursor.
        app.cursor_world = Some((113.0, 146.0));
        app.world_press();
        assert_eq!(app.ui.edit.as_ref().unwrap().1, "CYL OTTO SHAFT 0 PHASE 360 IN 113,146");
        app.ui.edit.as_mut().unwrap().1.push_str(" EX 125,146 INJ 112,125 PLUG 120,146 MAXRPM 250");
        app.key(winit::keyboard::KeyCode::Enter, None);
        app.draw_program(&mut v, ww, wh);
        assert_eq!(app.grid.automation_rules().len(), n0 + 4, "CYL adds four rules");
        // Syntax error: nothing is added, the text goes back to the field.
        app.program_press_new_line_for_test();
        app.draw_program(&mut v, ww, wh);
        app.ui.edit.as_mut().unwrap().1 = "RPM#0<40 MOTOR J0".into();
        app.key(winit::keyboard::KeyCode::Enter, None);
        app.draw_program(&mut v, ww, wh);
        assert_eq!(app.grid.automation_rules().len(), n0 + 4);
        app.draw_program(&mut v, ww, wh); // next frame: the text goes back to the field
        assert_eq!(app.ui.edit.as_ref().map(|e| e.1.as_str()), Some("RPM#0<40 MOTOR J0"), "text kept for fixing");
    }

    #[test]
    fn rules_and_joints_can_be_selected_and_edited_live() {
        let mut app = App::new();
        app.load_engine(false);
        app.menu = None;
        // No body selected (otherwise the TARGET RPM slider sits above the editor).
        app.selected_body = None;
        // Selecting the intake valve rule and changing the "FROM" window by typing a number.
        let k = app.grid.automation_rules().iter().position(|r| matches!(r.mode, ThresholdMode::Window { .. }) && matches!(r.actuator, Actuator::Valve { .. })).unwrap();
        app.tab = Tab::Auto;
        app.selected_rule = Some(k);
        let mut v = Vec::new();
        app.run_panel(&mut v, UiInput::None, 1280.0, 720.0);
        app.overlay(&mut v, 1280.0, 720.0);
        // Click the value of the editor's first slider (FROM) and type 650.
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
        // Constraint: switching the motor on through the editor.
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
        app.world_hold(true, false); // holding does not draw the shape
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
        // Body shape as a rectangle.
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


    /// Otto demo cells: plug, injector, intake valve (from the rules).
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
        // Body (flywheel) and joint (crank pin near the axle).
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
        // Clicking the same element again does not duplicate the window.
        app.cursor_world = Some((spark.0 as f32, spark.1 as f32));
        app.world_press();
        assert_eq!(app.popups.len(), 6);
        assert_eq!(app.popups.last().unwrap().target, PopupTarget::Cell(spark.0, spark.1));
        // Drawing all windows + sampling after physics steps.
        for _ in 0..3 {
            app.grid.step(SIM_DT as f32);
            app.sample_popups();
        }
        let mut v = Vec::new();
        app.draw_popups(&mut v, 1280.0, 720.0);
        assert!(v.len() > 1000);
        assert!(app.popups.iter().all(|p| p.h > 40.0), "popups measured their height");
        // Dragging by the title bar.
        let top = app.popups.len() - 1;
        let (x, y) = (app.popups[top].x, app.popups[top].y);
        assert!(app.popup_press(x + 20.0, y + 5.0, 1280.0, 720.0));
        app.popup_drag_to(x + 120.0, y + 65.0, 1280.0, 720.0);
        app.popup_drag = None;
        let p = app.popups.last().unwrap();
        assert!((p.x - (x + 100.0)).abs() < 1e-3 && (p.y - (y + 60.0)).abs() < 1e-3);
        // A rule button in the plug window goes to the rule editor.
        let p = app.popups.last().unwrap();
        let (px, py, ph) = (p.x, p.y, p.h);
        let mut yy = py + 16.0;
        while yy < py + ph && app.tab != Tab::Auto {
            app.popup_press(px + 100.0, yy, 1280.0, 720.0);
            yy += 3.0;
        }
        assert_eq!(app.tab, Tab::Auto);
        assert!(app.selected_rule.is_some());
        // Closing with "X".
        let n = app.popups.len();
        let p = app.popups.last().unwrap();
        let (px, py) = (p.x, p.y);
        assert!(app.popup_press(px + popups::POPUP_W - 5.0, py + 5.0, 1280.0, 720.0));
        assert_eq!(app.popups.len(), n - 1);
        // Inspect does not paint.
        app.tab = Tab::Mat;
        app.cursor_world = Some((50.0, 50.0));
        let before = app.grid.material_at(50, 50);
        app.world_hold(true, false);
        assert_eq!(app.grid.material_at(50, 50), before);
    }

    /// Scene tab in a short window: the wheel scrolls to the last demo, and a click
    /// on it (after scrolling) loads the scene.
    #[test]
    fn scene_tab_scrolls_to_the_last_demo_and_loads_it() {
        let mut app = App::new();
        app.menu = None;
        app.tab = Tab::Scene;
        let (ww, wh) = (900.0, 360.0);
        let mut v = Vec::new();
        app.run_panel(&mut v, UiInput::None, ww, wh);
        assert!(app.panel_scroll_max > 0.0, "scene tab overflows a short window");
        for _ in 0..60 {
            app.wheel(-1.0, 40.0, 200.0, ww, wh);
            let mut v = Vec::new();
            app.run_panel(&mut v, UiInput::None, ww, wh);
        }
        let i = app.tab_index();
        assert!(app.panel_scroll[i] > 0.0 && (app.panel_scroll[i] - app.panel_scroll_max).abs() < 1e-3);
        // From the bottom (both columns of the demo grid): the first button hit is the
        // last demo.
        let mut y = wh - 2.0;
        while y > 0.0 && !app.status.starts_with("Gears demo") {
            for fx in [0.75, 0.25] {
                if app.status.starts_with("Gears demo") {
                    break;
                }
                let mut s = Vec::new();
                app.run_panel(&mut s, UiInput::Press(PANEL_WIDTH_PX * fx, y), ww, wh);
                app.tab = Tab::Scene;
            }
            y -= 3.0;
        }
        assert!(app.status.starts_with("Gears demo"), "status: {}", app.status);
        // The wheel over the world does not scroll the panel.
        let before = app.panel_scroll;
        app.wheel(1.0, PANEL_WIDTH_PX + 50.0, 200.0, ww, wh);
        assert_eq!(app.panel_scroll, before);
    }

    #[test]
    fn every_demo_in_the_table_loads() {
        for (key, label, short) in DEMOS {
            let mut app = App::new();
            app.load_demo(key);
            assert!(!app.status_warn, "{label}: {}", app.status);
            assert!(app.grid.rotating_body_count() > 0, "{label} has no bodies");
            assert!(text_width(short, TXT) <= text_width(label, TXT));
        }
    }

    /// Wankel in the game loop: TARGET RPM slider set from the panel to 550, frames
    /// with physics, panel and world drawing; the game does not hang, there is no
    /// NaN, the engine spins near the target (slow, --ignored).
    #[test]
    #[ignore]
    fn wankel_at_550_rpm_runs_in_the_game_loop() {
        use winit::keyboard::KeyCode as K;
        let target: f32 = std::env::var("DIAG_TARGET").ok().and_then(|s| s.parse().ok()).unwrap_or(550.0);
        let mut app = App::new();
        app.menu = None;
        app.grid.set_gpu_solver(crate::simulation::gpu_fluid::GpuFluid::new().map(Box::new));
        app.load_arg("wankel");
        let fly = app.selected_body.expect("demo selects the flywheel");
        app.tab = Tab::Body;
        // Click the "Target RPM" slider value and type the target.
        let mut y = 40.0;
        while y < 700.0 && app.ui.edit.is_none() {
            app.tab = Tab::Body;
            let mut s = Vec::new();
            app.run_panel(&mut s, UiInput::Press(PANEL_WIDTH_PX - 10.0, y), 1280.0, 720.0);
            y += 2.0;
        }
        assert!(app.ui.edit.is_some(), "target RPM value is editable");
        app.ui.edit.as_mut().unwrap().1.clear();
        for ch in format!("{target:.0}").chars() {
            let k = match ch { '0' => K::Digit0, '1' => K::Digit1, '2' => K::Digit2, '3' => K::Digit3, '4' => K::Digit4, '5' => K::Digit5, '6' => K::Digit6, _ => K::Digit9 };
            app.key(k, Some(&ch.to_string()));
        }
        app.key(K::Enter, None);
        let mut s = Vec::new();
        app.run_panel(&mut s, UiInput::None, 1280.0, 720.0);
        assert_eq!(app.grid.rpm_limit(fly).map(|r| r.round()), Some(target.round()), "slider set the target");
        let mut rgba = vec![0u8; VIEWPORT_W * VIEWPORT_H * 4];
        let mut tail = Vec::new();
        let (mut worst_ms, ticks) = (0.0f32, 14 * 60);
        while app.grid.sim_time_s < ticks as f64 / 60.0 {
            let t0 = std::time::Instant::now();
            app.step_frame(SIM_DT);
            app.render_world(&mut rgba);
            let mut s = Vec::new();
            app.run_panel(&mut s, UiInput::None, 1280.0, 720.0);
            worst_ms = worst_ms.max(t0.elapsed().as_secs_f32() * 1000.0);
            let (x, y, a, w) = app.grid.body_kinematics(fly).unwrap();
            assert!(x.is_finite() && y.is_finite() && a.is_finite() && w.is_finite(), "flywheel NaN at {:.2}s", app.grid.sim_time_s);
            let rpm = w * 60.0 / std::f32::consts::TAU;
            if app.grid.sim_time_s > 10.0 { tail.push(rpm); }
        }
        let mean = tail.iter().sum::<f32>() / tail.len().max(1) as f32;
        println!("wankel target {target}: last 4 s {mean:.0} rpm, worst frame {worst_ms:.0} ms, NaN repairs {}", app.grid.nan_repairs);
        assert!(mean > 0.75 * target && mean < 1.25 * target, "near the target: {mean}");
    }

    /// The plug window counts sparks while the engine runs (slow, --ignored).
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
    "Mouse:",
    "Left - paint / use the tool of the current tab",
    "Right - heat (ignite)    middle - explosion",
    "Click a number next to a slider to type an exact value",
    "Keyboard:",
    "WASD / arrows - move camera    Tab - next panel",
    "1-9, 0 - materials    [ ] - brush size    R - fan direction",
    "B - brush shape: brush / line / fill / box (drag to draw)",
    "Enter - create drawn body    Space - pause    . - one step",
    "F5 / F9 - quick save / load    PgUp/PgDn - air pressure",
    "I - inspect: click any part (spark, injector, valve, sensor, gas, body, joint) for a live window. Drag by title, × closes",
    "Esc - cancel tool / menu",
];

/// Engine building guide (title, lines; "-" = a step to do).
const GUIDE: &[(&str, &[&str])] = &[
    (
        "A 4-stroke engine",
        &[
            "An engine turns explosions into rotation. You will build: a cylinder with two valves, a piston, a crank (flywheel + rod), a fuel system and a timing controller.",
            "Everything is real physics: if the cylinder leaks, the timing is wrong or the mixture is poor, it will not run.",
            "Tip: open the Otto engine demo at any time to see a working example built from the same parts. One cell = 5 cm.",
            "- Start with Main menu > Empty world.",
        ],
    ),
    (
        "Cylinder and head",
        &[
            "- Paint tab: pick Steel pipe, shape Line, brush size 0. Drag two vertical walls about 20 cells apart and 40 tall - the bore.",
            "- Close the top with a steel head, but leave two gaps 3-4 cells wide: intake and exhaust ports.",
            "- Pick Valve and fill both gaps. Valves are closed until a rule opens them.",
            "- Above each valve build a steel duct (two walls) leading up to open air.",
            "Leave the bottom of the bore open - the piston and rod come from below. Use brush size 0-1 ([ ]) for precise walls.",
        ],
    ),
    (
        "Piston",
        &[
            "- Paint tab: pick Iron. Bodies tab: Draw tool, shape Fill, Rotating on. Drag a rectangle that fills the bore width exactly, 4 cells tall, a few cells below the head.",
            "- Press Create (Enter). It falls - that is fine for now.",
            "- Joints tab: Slide. Click the piston, then click a point straight below it. It now moves only up and down.",
            "The Space between piston top and head at top dead centre is the combustion chamber. Smaller = higher compression (petrol ~5-8:1, diesel ~15-20:1).",
        ],
    ),
    (
        "Crank and flywheel",
        &[
            "- Bodies tab: draw a disc (radius ~14) below the cylinder, centred under the bore. Create it. A heavy flywheel keeps the engine turning between power strokes.",
            "- Joints tab: Pin. Click the disc centre - it now spins on an axle. Bearing friction is the load the engine drives (demo: 600 Nm).",
            "- Joints tab: Rod. Click the piston bottom centre, then a point on the disc ~12 cells from its centre (the crank pin). Stroke = 2 × that radius.",
            "Turn the disc: the piston must go up and down without hitting the head. If it hits, move the crank pin closer to the centre.",
        ],
    ),
    (
        "Fuel system",
        &[
            "- Build a small steel tank high above the engine with a vent hole on top, fill it with petrol (or diesel).",
            "- Run a 1-cell steel pipe from the tank bottom down to the intake duct.",
            "- Place one Injector cell in the intake duct wall where the pipe ends: fuel enters from the pipe side and sprays into the air side.",
            "Diesel: put the injector in the head instead (direct injection) and feed it from above.",
        ],
    ),
    (
        "Ignition",
        &[
            "- Petrol: place one Spark plug cell in the head between the valves, touching the chamber.",
            "- Diesel: no spark. High compression heats the air enough to ignite the spray. A heater rule (glow plug) helps a cold start.",
            "Petrol with too much compression will knock - it ignites by itself before the spark.",
        ],
    ),
    (
        "Timing (Auto tab)",
        &[
            "Each rule: sensor + condition -> actuator. Use sensor Angle on the flywheel with the 720° cycle (one 4-stroke cycle = 2 turns). 0° = where the flywheel was when created.",
            "- Intake valve: angle window 700 -> 200 (wraps), actuator Valve, click flywheel then intake valve.",
            "- Exhaust valve: window 500 -> 20.",
            "- Injector (petrol): window 10 -> 160, nozzle 4 mm2, pressure 3 bar, and gate RPM below 300.  Spark: window 330 -> 355.",
            "- Starter: sensor RPM, below 40, actuator motor 60 RPM / 20000 Nm, and gate time below 8 s. Click flywheel, its pin, then anywhere. (Or switch the rule on/off by hand.)",
            "Click any number next to a slider to type it exactly. If your 0° is elsewhere, watch the piston and shift all windows. An and gate on RPM limits the speed.",
        ],
    ),
    (
        "More machines: gears, belts, racks, springs",
        &[
            "Joints tab has transmissions. Each wheel needs its own pin (axle) first.",
            "- Gear: click wheel 1, then wheel 2. Meshing gears turn opposite ways; small drives big = slower but stronger.",
            "- Belt: same but same direction, wheels can be far apart (pulleys, chains).",
            "- Rack: click the wheel, then the rack where they touch. Put the rack on a slide: rotation becomes a line (jack, steering, lift).",
            "- Spring: click two points. Stiffness and damping are set in the panel.",
            "- Clutch (Auto tab actuator): engage a gear/belt/rack by a rule, e.g. when engine RPM is above 200.",
            "Try the demos in the menu: Gears and mechanisms, Engine driving a machine (belt + clutch above 220 RPM) and Inline-4.",
            "Inline-4 recipe: 4 cylinders, each with its own crank wheel, wheels chained 1:1 (belt). Crank pins 0/180/180/0°, timing windows shifted by 0/540/180/360° (firing order 1-3-4-2).",
        ],
    ),
    (
        "More demos: V2, boxer, compressor, windmill, pump, water wheel",
        &[
            "V2: two cylinders at 90° on one crank pin (vertical + horizontal). The second cylinder's timing windows are shifted by 270°.",
            "Boxer: two horizontal cylinders facing each other across the shaft. The rods go to two pins on opposite sides of the flywheel (180° apart), so the pistons move in mirror and shake less. Timing of the second cylinder shifted by 360°: one fires every revolution.",
            "Air compressor: a second cylinder without fuel, driven by the engine through a 2:1 belt and a clutch rule. No timing rules: two check valves (intake lets air down into the cylinder, outlet lets it up into the tank) open by themselves.",
            "Check valve (Paint tab, Check valve): gas flows one way only. R rotates the direction before painting; the light edge is the outlet. Opens at +0.01 bar, closes on backflow.",
            "Windmill: a fan actuator blows through a duct onto a bladed rotor; a 1:4 belt speeds up the work pulley.",
            "Water pump: a motor-driven piston sits directly on the water. Going up it sucks water through the inlet check valve, going down it pushes water out through the outlet check valve up to the top tank.",
            "Water wheel: a flume pours water from the top tank into the buckets on the right side of a wooden wheel. The weight of the water turns it; the buckets empty at the bottom into the basin.",
            "Liquids follow pressure: air pressure pushes water, suction lifts it, connected tanks level out. Check valves work for water too. Bodies displace water: a piston pushes it, wood floats, water flows in behind a body that moves out.",
        ],
    ),
    (
        "Program your engine as text",
        &[
            "Auto tab > Program (text) opens a window with all rules as lines. Click a line to edit it, Enter applies, an empty line deletes it.",
            "One line = one rule:  ANG720#0 700-200 : VALVE 61,192   (angle of body 0 in a 720° cycle, window 700-200, opens the valve at 61,192).",
            "AND adds a second condition:  ANG720#0 10-160 AND RPM#0<300 : INJECT 45,191 NOZ 16 DOSE 6G",
            "A whole cylinder in one line:  CYL OTTO SHAFT 0 PHASE 0 IN X,Y EX X,Y INJ X,Y DOSE 6G PLUG X,Y MAXRPM 300  (diesel: GLOW X,Y instead of PLUG).",
            "Starter in one line:  STARTER J0 SHAFT 0 60RPM 20000NM.  More cylinders: the same CYL line with the other parts and PHASE +180 / +360 / +540.",
            "While typing, click the world: the cell X,Y (or the body number) is inserted. Show syntax in the window lists all sensors and actuators.",
            "Injector dose: with dose (g per cycle) the injector gives the same fuel at any RPM (like an injection pump). Without it, it sprays while the window is open - less fuel per cycle at high RPM. The nozzle must be big enough to deliver the dose in the window.",
        ],
    ),
    (
        "More machines: pneumatics, governor, speed control",
        &[
            "Target RPM: select the flywheel (Bodies tab, select) and move the target RPM slider. It sets every 'RPM below' gate of that shaft (and of shafts chained to it). No gate yet? Press Add speed limit: it gates the injector rules of that shaft.",
            "Pneumatic actuator: air tank -> valve -> cylinder with a piston on a slide joint. Rule: valve open while the piston is below the top (sensor Pos Y), gated by time. A second valve to the open air lets the load down.",
            "Centrifugal governor: a disk driven by a belt from the shaft, two weights on slide joints pointing out from the disk (body-to-body), each pulled in by a spring. Faster = weights further out.",
            "Sensor Length (Auto tab): click near a slide or spring joint; the value is the distance between its two ends in cells. Governor: gate the injector rule with Length below ~3 cells.",
        ],
    ),
    (
        "Run and debug",
        &[
            "- Press F5 to save, then watch. The starter turns the crank; once it fires, RPM rises above 40 and the starter stops.",
            "- Press I (Inspect) and click the spark plug, injector, valves and the chamber gas: each opens a live window (spark count, spray, open/closed, mixture phi, graph).",
            "- View tab: pressure map shows compression and the bang; fuel map shows the mixture.",
            "Stop it like a real engine: plug the intake or exhaust with steel (box/line shape), cut the fuel (switch the injector rule off) or the spark.",
            "No fire? Check: valves closed during compression (leak), fuel reaching the chamber (View > Fuel: too lean will not light, too rich floods), spark at the right angle.",
            "The simulation is heavy: the HUD shows how fast it runs compared to real time.",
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
