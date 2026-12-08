//! Preview windows (INSPECT tool): clicking a world element opens a separate,
//! draggable window with its current state (spark plug: is it sparking, how many
//! times, temperature nearby; injector, valve, sensor, gas, body, joint), with a
//! chart and buttons to edit the rules that drive it.

use std::collections::VecDeque;

use super::*;

pub(crate) const POPUP_W: f32 = 300.0;
const TITLE_H: f32 = WINDOW_TITLE_H;
const HISTORY: usize = 180;
const MAX_POPUPS: usize = 8;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum PopupTarget {
    Cell(usize, usize),
    Body(usize),
    Joint(usize),
}

pub(crate) struct Popup {
    pub(crate) target: PopupTarget,
    pub(crate) x: f32,
    pub(crate) y: f32,
    /// Height from the previous frame (the layout measures itself).
    pub(crate) h: f32,
    hist: VecDeque<f32>,
    /// Previous state of the driving rules (edges: counting sparks/injections).
    prev_active: Vec<bool>,
    events: u32,
    last_event_s: Option<f64>,
}

/// Rules whose actuator acts on cell (x, y); for a valve, the whole connected
/// group of valve cells.
fn actuator_rules(grid: &Grid, x: usize, y: usize) -> Vec<usize> {
    let m = grid.material_at(x, y);
    let valve_group: Vec<(usize, usize)> = if matches!(m, Material::Valve | Material::ValveOpen) {
        let mut group = vec![(x, y)];
        let mut k = 0;
        while k < group.len() && group.len() < 256 {
            let (cx, cy) = group[k];
            k += 1;
            for (nx, ny) in [(cx.wrapping_sub(1), cy), (cx + 1, cy), (cx, cy.wrapping_sub(1)), (cx, cy + 1)] {
                if nx < grid.width && ny < grid.height && matches!(grid.material_at(nx, ny), Material::Valve | Material::ValveOpen) && !group.contains(&(nx, ny)) {
                    group.push((nx, ny));
                }
            }
        }
        group
    } else {
        Vec::new()
    };
    grid.automation_rules()
        .iter()
        .enumerate()
        .filter(|(_, r)| match r.actuator {
            Actuator::Valve { x: ax, y: ay } => valve_group.contains(&(ax, ay)),
            Actuator::Spark { x: ax, y: ay } | Actuator::Injector { x: ax, y: ay, .. } => (ax, ay) == (x, y),
            Actuator::Heater { x: ax, y: ay, radius, .. } | Actuator::Pump { x: ax, y: ay, radius, .. } => {
                (ax as isize - x as isize).abs() <= radius && (ay as isize - y as isize).abs() <= radius
            }
            Actuator::JointMotor { .. } | Actuator::Clutch { .. } => false,
        })
        .map(|(k, _)| k)
        .collect()
}

/// Rules whose sensor (or condition) reads cell (x, y).
fn sensor_rules(grid: &Grid, x: usize, y: usize) -> Vec<usize> {
    let reads = |s: &Sensor| match *s {
        Sensor::Temperature { x: sx, y: sy } | Sensor::Pressure { x: sx, y: sy } => (sx, sy) == (x, y),
        Sensor::LiquidLevel { x: sx, y_top, y_bottom } => sx == x && (y_top..=y_bottom).contains(&y),
        _ => false,
    };
    grid.automation_rules()
        .iter()
        .enumerate()
        .filter(|(_, r)| reads(&r.sensor) || r.gate.is_some_and(|g| reads(&g.sensor)))
        .map(|(k, _)| k)
        .collect()
}

/// Rules about a body (sensor or condition on it, motor of its joint).
fn body_rules(grid: &Grid, b: usize) -> Vec<usize> {
    let on = |s: &Sensor| matches!(*s, Sensor::BodyAngle { body, .. } | Sensor::BodyRpm { body } | Sensor::BodyPositionX { body } | Sensor::BodyPositionY { body } if body == b);
    grid.automation_rules()
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            on(&r.sensor)
                || r.gate.is_some_and(|g| on(&g.sensor))
                || matches!(r.actuator, Actuator::JointMotor { joint, .. } if grid.joints().get(joint).is_some_and(|j| j.body_b == b || j.body_a == Some(b)))
        })
        .map(|(k, _)| k)
        .collect()
}

fn neighbours(grid: &Grid, x: usize, y: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    [(x as isize - 1, y as isize), (x as isize + 1, y as isize), (x as isize, y as isize - 1), (x as isize, y as isize + 1)]
        .into_iter()
        .filter(move |&(nx, ny)| nx >= 0 && ny >= 0 && (nx as usize) < grid.width && (ny as usize) < grid.height)
        .map(|(nx, ny)| (nx as usize, ny as usize))
}

fn fuel_density(grid: &Grid, x: usize, y: usize) -> f32 {
    [Species::Gasoline, Species::Diesel, Species::Ethanol, Species::GasolineMist, Species::DieselMist, Species::EthanolMist]
        .iter()
        .map(|&s| grid.species_at(x, y, s))
        .sum()
}

impl Popup {
    pub(crate) fn new(target: PopupTarget, x: f32, y: f32) -> Self {
        Self { target, x, y, h: 80.0, hist: VecDeque::new(), prev_active: Vec::new(), events: 0, last_event_s: None }
    }

    fn rules(&self, grid: &Grid) -> Vec<usize> {
        match self.target {
            PopupTarget::Cell(x, y) => {
                let mut r = actuator_rules(grid, x, y);
                for k in sensor_rules(grid, x, y) {
                    if !r.contains(&k) {
                        r.push(k);
                    }
                }
                r
            }
            PopupTarget::Body(b) => body_rules(grid, b),
            PopupTarget::Joint(j) => grid
                .automation_rules()
                .iter()
                .enumerate()
                .filter(|(_, r)| matches!(r.actuator, Actuator::JointMotor { joint, .. } | Actuator::Clutch { joint } if joint == j))
                .map(|(k, _)| k)
                .collect(),
        }
    }

    /// The window's main quantity (chart) and its label.
    fn metric(&self, grid: &Grid) -> (f32, &'static str) {
        match self.target {
            PopupTarget::Cell(x, y) => {
                let m = grid.material_at(x, y);
                match m {
                    Material::SparkPlug => (neighbours(grid, x, y).map(|(nx, ny)| grid.temperature_at(nx, ny)).fold(0.0, f32::max), "Gas T next to plug [K]"),
                    Material::Injector => (neighbours(grid, x, y).map(|(nx, ny)| fuel_density(grid, nx, ny)).fold(0.0, f32::max) * 1000.0, "Fuel in spray [g/m3]"),
                    Material::Valve | Material::ValveOpen => (if m == Material::ValveOpen { 1.0 } else { 0.0 }, "Open (1) / closed (0)"),
                    Material::CheckValve | Material::CheckValveOpen => match grid.check_valve_state(x, y) {
                        Some(st) => ((st.p_in - st.p_out) / 1e5, "Inlet - outlet [bar]"),
                        None => (0.0, "Inlet - outlet [bar]"),
                    },
                    _ => {
                        if let Some(&k) = sensor_rules(grid, x, y).first() {
                            let r = grid.automation_rules()[k];
                            let v = grid.sensor_value(&r.sensor);
                            return (if matches!(r.sensor, Sensor::Pressure { .. }) { v / 1e5 } else { v }, "Sensor value");
                        }
                        if materials::properties(m).is_gas {
                            (grid.absolute_pressure_at(x, y) / 1e5, "Pressure [bar]")
                        } else {
                            (grid.temperature_at(x, y), "Temperature [K]")
                        }
                    }
                }
            }
            PopupTarget::Body(b) => (grid.body_kinematics(b).map(|k| k.3 * 60.0 / std::f32::consts::TAU).unwrap_or(0.0), "RPM"),
            PopupTarget::Joint(j) => {
                let b = grid.joints().get(j).map(|jt| jt.body_b).unwrap_or(0);
                (grid.body_kinematics(b).map(|k| k.3 * 60.0 / std::f32::consts::TAU).unwrap_or(0.0), "RPM of joined body")
            }
        }
    }

    /// Sample after a physics tick: chart and rule edges (sparks, injections, openings).
    pub(crate) fn sample(&mut self, grid: &Grid) {
        let (v, _) = self.metric(grid);
        self.hist.push_back(v);
        while self.hist.len() > HISTORY {
            self.hist.pop_front();
        }
        let rules = self.rules(grid);
        let active: Vec<bool> = rules.iter().map(|&k| grid.automation_rule_active(k)).collect();
        if active.len() == self.prev_active.len() {
            let rising = active.iter().zip(&self.prev_active).any(|(&a, &p)| a && !p);
            if rising {
                self.events += 1;
                self.last_event_s = Some(grid.sim_time_s);
            }
        }
        self.prev_active = active;
    }

    #[allow(dead_code)]
    pub(crate) fn events_seen(&self) -> u32 {
        self.events
    }

    /// Whether the element still exists (the body/joint may have been removed).
    pub(crate) fn valid(&self, grid: &Grid) -> bool {
        match self.target {
            PopupTarget::Cell(x, y) => x < grid.width && y < grid.height,
            PopupTarget::Body(b) => b < grid.rotating_body_count(),
            PopupTarget::Joint(j) => j < grid.joints().len(),
        }
    }
}

impl App {
    /// INSPECT tool click: body > joint > cell.
    pub(crate) fn inspect_at(&mut self, fx: f32, fy: f32, ww: f32, wh: f32) {
        let target = if let Some(j) = self.grid.joint_near(fx, fy, 1.5) {
            PopupTarget::Joint(j)
        } else if let Some(b) = self.grid.body_at_world(fx, fy) {
            PopupTarget::Body(b)
        } else {
            let (x, y) = (fx.round().max(0.0) as usize, fy.round().max(0.0) as usize);
            PopupTarget::Cell(x.min(self.grid.width - 1), y.min(self.grid.height - 1))
        };
        if let Some(k) = self.popups.iter().position(|p| p.target == target) {
            // Already open: bring to front.
            let p = self.popups.remove(k);
            self.popups.push(p);
            return;
        }
        let (sx, sy) = self.world_to_screen((fx, fy), ww, wh);
        let x = (sx + 30.0).min(ww - POPUP_W - 4.0).max(PANEL_WIDTH_PX + 4.0);
        let y = (sy - 40.0).clamp(4.0, (wh - 120.0).max(4.0));
        if self.popups.len() >= MAX_POPUPS {
            self.popups.remove(0);
        }
        self.popups.push(Popup::new(target, x, y));
    }

    pub(crate) fn sample_popups(&mut self) {
        let grid = &self.grid;
        self.popups.retain(|p| p.valid(grid));
        for p in &mut self.popups {
            p.sample(grid);
        }
    }

    fn popup_target_point(&self, t: PopupTarget) -> Option<(f32, f32)> {
        match t {
            PopupTarget::Cell(x, y) => Some((x as f32, y as f32)),
            PopupTarget::Body(b) => self.grid.body_kinematics(b).map(|k| (k.0, k.1)),
            PopupTarget::Joint(j) => self.grid.joint_world_points(j).map(|(_, pb)| pb),
        }
    }

    /// Left click: did it hit a window (from the top)? Handles closing, start of
    /// dragging and buttons in the content.
    pub(crate) fn popup_press(&mut self, cx: f32, cy: f32, ww: f32, wh: f32) -> bool {
        for k in (0..self.popups.len()).rev() {
            let (x, y, h) = (self.popups[k].x, self.popups[k].y, self.popups[k].h);
            if cx < x || cx >= x + POPUP_W || cy < y || cy >= y + h {
                continue;
            }
            if cy < y + TITLE_H {
                if cx >= x + POPUP_W - TITLE_H {
                    self.popups.remove(k);
                } else {
                    self.popup_drag = Some((k, cx - x, cy - y));
                    let p = self.popups.remove(k);
                    self.popups.push(p);
                    self.popup_drag = Some((self.popups.len() - 1, cx - x, cy - y));
                }
                return true;
            }
            let mut scratch = Vec::new();
            self.run_popup(k, &mut scratch, UiInput::Press(cx, cy), ww, wh);
            return true;
        }
        false
    }

    pub(crate) fn popup_drag_to(&mut self, cx: f32, cy: f32, ww: f32, wh: f32) {
        if let Some((k, ox, oy)) = self.popup_drag {
            if let Some(p) = self.popups.get_mut(k) {
                p.x = (cx - ox).clamp(0.0, ww - POPUP_W);
                p.y = (cy - oy).clamp(0.0, wh - TITLE_H);
            }
        }
    }

    /// Draws all windows (with lines to their elements).
    pub(crate) fn draw_popups(&mut self, v: &mut Vec<UiVertex>, ww: f32, wh: f32) {
        // The cursor highlights only the topmost window under it.
        let cursor = self.ui.cursor;
        let top = cursor.and_then(|(cx, cy)| self.popups.iter().rposition(|p| cx >= p.x && cx < p.x + POPUP_W && cy >= p.y && cy < p.y + p.h));
        for k in 0..self.popups.len() {
            self.ui.cursor = if Some(k) == top { cursor } else { None };
            self.run_popup(k, v, UiInput::None, ww, wh);
        }
        self.ui.cursor = cursor;
    }

    fn run_popup(&mut self, k: usize, v: &mut Vec<UiVertex>, input: UiInput, ww: f32, wh: f32) {
        let (x, y, h, target) = {
            let p = &self.popups[k];
            (p.x, p.y, p.h, p.target)
        };
        // Line to the element.
        if let Some(pt) = self.popup_target_point(target) {
            let (sx, sy) = self.world_to_screen(pt, ww, wh);
            let (ax, ay) = (if sx < x { x } else { x + POPUP_W }, y + TITLE_H / 2.0);
            push_line(v, ax, ay, sx, sy, 1.5, [1.0, 1.0, 1.0, 0.45], ww, wh);
            push_frame(v, sx - 3.0, sy - 3.0, 6.0, 6.0, [1.0, 1.0, 1.0, 0.85], [0.0, 0.0, 0.0, 0.7], ww, wh);
        }
        // Frame, background, title bar with "×".
        let title = self.popup_title(target);
        let close_hov = self.ui.cursor.is_some_and(|(cx, cy)| cx >= x + POPUP_W - TITLE_H && cx < x + POPUP_W && cy >= y && cy < y + TITLE_H);
        if close_hov {
            self.ui.hot = true;
        }
        draw_window_frame(v, x, y, POPUP_W, h, Some(&title), close_hov, ww, wh);
        let mut st = std::mem::take(&mut self.ui);
        let new_h = {
            let mut ui = ImUi::floating(v, &mut st, input, ww, wh, x, y + TITLE_H, POPUP_W, 20_000 + k as u32 * 100);
            self.popup_body(&mut ui, k);
            ui.y - y + 4.0
        };
        self.ui = st;
        if let Some(p) = self.popups.get_mut(k) {
            p.h = new_h;
        }
    }

    fn popup_title(&self, t: PopupTarget) -> String {
        match t {
            PopupTarget::Cell(x, y) => {
                let m = self.grid.material_at(x, y);
                let name = match m {
                    Material::SparkPlug => "Spark plug".to_string(),
                    Material::Injector => "Injector".to_string(),
                    Material::Valve | Material::ValveOpen => "Valve".to_string(),
                    Material::CheckValve | Material::CheckValveOpen => "Check valve".to_string(),
                    Material::Pump => "Fan".to_string(),
                    _ if !sensor_rules(&self.grid, x, y).is_empty() => "Sensor".to_string(),
                    m if materials::properties(m).is_gas => "Gas".to_string(),
                    m => format!("{m:?}").to_uppercase(),
                };
                format!("{name} {x},{y}")
            }
            PopupTarget::Body(b) => format!("Body {b}"),
            PopupTarget::Joint(j) => format!("Joint J{j}"),
        }
    }

    fn popup_body(&mut self, ui: &mut ImUi, k: usize) {
        let target = self.popups[k].target;
        let g = &self.grid;
        let mut lines: Vec<(String, [f32; 4])> = Vec::new();
        match target {
            PopupTarget::Cell(x, y) => {
                let m = g.material_at(x, y);
                let acts = actuator_rules(g, x, y);
                let any_active = acts.iter().any(|&r| g.automation_rule_active(r));
                match m {
                    Material::SparkPlug => {
                        lines.push((if any_active { "Sparking now".into() } else { "Idle".into() }, if any_active { COL_HEAD } else { COL_DIM }));
                        let p = &self.popups[k];
                        let ago = p.last_event_s.map(|t| format!("{:.2} s ago", g.sim_time_s - t)).unwrap_or_else(|| "-".into());
                        lines.push((format!("Sparks seen: {}   last: {ago}", p.events), COL_TEXT));
                        let tmax = neighbours(g, x, y).map(|(nx, ny)| g.temperature_at(nx, ny)).fold(0.0, f32::max);
                        lines.push((format!("Gas next to plug: {tmax:.0} K"), COL_TEXT));
                        if acts.is_empty() {
                            lines.push(("No rule fires this plug - add one in the Auto tab (actuator Spark)".into(), COL_WARN));
                        }
                    }
                    Material::Injector => {
                        lines.push((if any_active { "Spraying".into() } else { "Closed".into() }, if any_active { COL_HEAD } else { COL_DIM }));
                        for &r in &acts {
                            if let Actuator::Injector { nozzle_area_mm2, rail_pressure_bar, .. } = g.automation_rules()[r].actuator {
                                lines.push((format!("Nozzle {nozzle_area_mm2:.2} mm2, fuel {rail_pressure_bar:.1} bar"), COL_TEXT));
                            }
                        }
                        let supply = neighbours(g, x, y).any(|(nx, ny)| matches!(g.material_at(nx, ny), Material::Gasoline | Material::Diesel));
                        lines.push((if supply { "Fuel supply: ok".into() } else { "Fuel supply: empty - no liquid fuel touching".into() }, if supply { COL_OK } else { COL_WARN }));
                        let spray = neighbours(g, x, y).map(|(nx, ny)| fuel_density(g, nx, ny)).fold(0.0, f32::max);
                        lines.push((format!("Fuel in spray cell: {:.1} g/m3", spray * 1000.0), COL_TEXT));
                        let p = &self.popups[k];
                        lines.push((format!("Injections seen: {}", p.events), COL_TEXT));
                    }
                    Material::Valve | Material::ValveOpen => {
                        let open = m == Material::ValveOpen;
                        lines.push((if open { "Open".into() } else { "Closed".into() }, if open { COL_OK } else { COL_DIM }));
                        // Pressure on both sides of the valve group (vertical).
                        let (mut top, mut bot) = (y, y);
                        while top > 0 && matches!(g.material_at(x, top - 1), Material::Valve | Material::ValveOpen) {
                            top -= 1;
                        }
                        while bot + 1 < g.height && matches!(g.material_at(x, bot + 1), Material::Valve | Material::ValveOpen) {
                            bot += 1;
                        }
                        if top > 0 && bot + 1 < g.height {
                            lines.push((format!("Above {:.2} bar / below {:.2} bar", g.absolute_pressure_at(x, top - 1) / 1e5, g.absolute_pressure_at(x, bot + 1) / 1e5), COL_TEXT));
                        }
                        lines.push((format!("Openings seen: {}", self.popups[k].events), COL_TEXT));
                        if acts.is_empty() {
                            lines.push(("No rule opens this valve - it stays closed".into(), COL_WARN));
                        }
                    }
                    Material::CheckValve | Material::CheckValveOpen => {
                        if let Some(st) = g.check_valve_state(x, y) {
                            lines.push((if st.open { "Open - gas flows through".into() } else { "Closed".into() }, if st.open { COL_OK } else { COL_DIM }));
                            let d = ["Right", "Left", "Down", "Up"][st.dir as usize];
                            lines.push((format!("Lets gas flow {d} only ({} cells)", st.cells.len()), COL_TEXT));
                            if st.p_in > 0.0 && st.p_out > 0.0 {
                                lines.push((format!("Inlet {:.3} bar / outlet {:.3} bar", st.p_in / 1e5, st.p_out / 1e5), COL_TEXT));
                                lines.push((format!("Flow through outlet: {:.1} m/s", st.flow), COL_TEXT));
                            } else {
                                lines.push(("Needs gas on both sides (inlet behind, outlet at the light edge)".into(), COL_WARN));
                            }
                            lines.push((format!("Opens at +{:.2} bar, closes when flow reverses", crate::world::grid::check_valves::CHECK_VALVE_CRACK_PA / 1e5), COL_DIM));
                        }
                    }
                    _ => {
                        if materials::properties(m).is_gas {
                            let gas_t = g.temperature_at(x, y);
                            lines.push((format!("{:.3} bar  {gas_t:.0} K", g.absolute_pressure_at(x, y) / 1e5), COL_TEXT));
                            let (vx, vy) = g.velocity_at(x, y);
                            lines.push((format!("Flow {:.1} m/s", (vx * vx + vy * vy).sqrt()), COL_TEXT));
                            let mut comp: Vec<(f32, Species)> = species::ALL_SPECIES.iter().map(|&s| (g.species_at(x, y, s), s)).filter(|(v, _)| *v > 0.0).collect();
                            let total: f32 = comp.iter().map(|c| c.0).sum();
                            comp.sort_by(|a, b| b.0.total_cmp(&a.0));
                            let txt: Vec<String> = comp.iter().take(4).map(|(v, s)| format!("{:?} {:.0}%", s, 100.0 * v / total.max(1e-12))).collect();
                            lines.push((txt.join(" ").to_uppercase(), COL_DIM));
                            let o2 = g.species_at(x, y, Species::O2);
                            let fuel = fuel_density(g, x, y);
                            if fuel > 1e-6 && o2 > 0.0 {
                                let phi = fuel / (o2 / 0.233) * 15.0;
                                let hint = if phi < 0.6 { "Too lean to burn" } else if phi > 3.0 { "Too rich" } else { "Burnable" };
                                lines.push((format!("Mixture phi {phi:.2} - {hint}"), if (0.6..=3.0).contains(&phi) { COL_OK } else { COL_WARN }));
                            }
                        } else {
                            lines.push((format!("{:?}  {:.0} K", m, g.temperature_at(x, y)).to_uppercase(), COL_TEXT));
                        }
                        for r in sensor_rules(g, x, y) {
                            let rule = g.automation_rules()[r];
                            let v = g.sensor_value(&rule.sensor);
                            lines.push((format!("Sensor of rule {r}: now {}", value_desc(&rule.sensor, v)), COL_HEAD));
                        }
                    }
                }
            }
            PopupTarget::Body(b) => {
                if let Some((px, py, ang, w)) = g.body_kinematics(b) {
                    lines.push((format!("{:.0} RPM   angle {:.0} / 720: {:.0}", w * 60.0 / std::f32::consts::TAU, ang.to_degrees().rem_euclid(360.0), ang.to_degrees().rem_euclid(720.0)), COL_HEAD));
                    lines.push((format!("Mass {:.1} kg  at {px:.1},{py:.1}{}", g.body_mass_kg(b), if g.body_is_fixed(b) { "  Fixed" } else if !g.body_collides(b) { "  No collision" } else { "" }), COL_TEXT));
                    let joints = g.joints().iter().filter(|j| j.body_b == b || j.body_a == Some(b)).count();
                    lines.push((format!("Joints {joints}"), COL_TEXT));
                }
            }
            PopupTarget::Joint(j) => {
                if let Some(jt) = g.joints().get(j) {
                    let txt = match jt.kind {
                        JointKind::Revolute { motor, friction_torque } => format!(
                            "Pin, friction {friction_torque:.0} Nm, motor {}",
                            motor.map(|m| format!("On {:.0} RPM {:.0} Nm", m.speed_rad_s * 60.0 / std::f32::consts::TAU, m.max_torque)).unwrap_or_else(|| "Off".into())
                        ),
                        JointKind::Prismatic { friction_force, .. } => format!("Slide, friction {friction_force:.0} N"),
                        JointKind::Distance { length_m } => format!("Rod {length_m:.2} m"),
                        JointKind::Weld { .. } => "Weld".into(),
                        JointKind::Gear { ratio, engaged, .. } => format!(
                            "{} ratio {ratio:.2}×, {}",
                            if ratio < 0.0 { "Gear" } else { "Belt" },
                            if engaged { "Engaged" } else { "Disengaged" }
                        ),
                        JointKind::RackPinion { radius_m, engaged, .. } => {
                            format!("Rack {:.2} m/rad, {}", radius_m.abs(), if engaged { "Engaged" } else { "Disengaged" })
                        }
                        JointKind::Spring { rest_m, stiffness, damping } => format!("Spring K {stiffness:.0} N/m, C {damping:.0}, rest {rest_m:.2} m"),
                    };
                    lines.push((txt, COL_TEXT));
                    lines.push((format!("Body {} to {}", jt.body_b, jt.body_a.map_or("World".into(), |a| format!("Body {a}"))), COL_DIM));
                }
            }
        }
        for (l, c) in &lines {
            ui.text(l, *c);
        }
        // Chart of the main quantity.
        let (_, label) = self.popups[k].metric(&self.grid);
        let hist: Vec<f32> = self.popups[k].hist.iter().copied().collect();
        ui.graph(label, &hist);
        // Driving / reading rules, with an edit button.
        let rules = self.popups[k].rules(&self.grid);
        let mut edit = None;
        for r in rules.iter().take(4) {
            let rule = self.grid.automation_rules()[*r];
            let on = self.grid.automation_rule_active(*r);
            let label = format!("{}Rule {r}: {}", if on { "* " } else { "" }, rule_desc(&rule));
            if ui.button(&label, on) {
                edit = Some(*r);
            }
        }
        if let Some(r) = edit {
            self.tab = Tab::Auto;
            self.selected_rule = Some(r);
            self.say(format!("Editing rule {r}"));
        }
    }
}
