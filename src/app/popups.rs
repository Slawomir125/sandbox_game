//! Okienka podglądu (narzędzie INSPECT): klik w element świata otwiera
//! osobne, przeciągane okienko z jego bieżącym stanem — świeca (czy iskrzy,
//! ile razy, temperatura obok), wtryskiwacz, zawór, czujnik, gaz, bryła,
//! przegub — z wykresem i przyciskami do edycji sterujących nim reguł.

use std::collections::VecDeque;

use super::*;

pub(crate) const POPUP_W: f32 = 230.0;
const TITLE_H: f32 = 14.0;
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
    /// Wysokość z poprzedniej klatki (układ mierzy się sam).
    pub(crate) h: f32,
    hist: VecDeque<f32>,
    /// Poprzedni stan reguł sterujących (zbocza: liczenie iskier/wtrysków).
    prev_active: Vec<bool>,
    events: u32,
    last_event_s: Option<f64>,
}

/// Reguły, których siłownik działa na komórkę (x, y) — dla zaworu cała
/// spójna grupa komórek zaworu.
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

/// Reguły, których czujnik (lub warunek) czyta komórkę (x, y).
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

/// Reguły dotyczące bryły (czujnik lub warunek na niej, silnik jej przegubu).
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

    /// Główna wielkość okienka (wykres) i jej opis.
    fn metric(&self, grid: &Grid) -> (f32, &'static str) {
        match self.target {
            PopupTarget::Cell(x, y) => {
                let m = grid.material_at(x, y);
                match m {
                    Material::SparkPlug => (neighbours(grid, x, y).map(|(nx, ny)| grid.temperature_at(nx, ny)).fold(0.0, f32::max), "GAS T NEXT TO PLUG [K]"),
                    Material::Injector => (neighbours(grid, x, y).map(|(nx, ny)| fuel_density(grid, nx, ny)).fold(0.0, f32::max) * 1000.0, "FUEL IN SPRAY [G/M3]"),
                    Material::Valve | Material::ValveOpen => (if m == Material::ValveOpen { 1.0 } else { 0.0 }, "OPEN (1) / CLOSED (0)"),
                    Material::CheckValve | Material::CheckValveOpen => match grid.check_valve_state(x, y) {
                        Some(st) => ((st.p_in - st.p_out) / 1e5, "INLET - OUTLET [BAR]"),
                        None => (0.0, "INLET - OUTLET [BAR]"),
                    },
                    _ => {
                        if let Some(&k) = sensor_rules(grid, x, y).first() {
                            let r = grid.automation_rules()[k];
                            let v = grid.sensor_value(&r.sensor);
                            return (if matches!(r.sensor, Sensor::Pressure { .. }) { v / 1e5 } else { v }, "SENSOR VALUE");
                        }
                        if materials::properties(m).is_gas {
                            (grid.absolute_pressure_at(x, y) / 1e5, "PRESSURE [BAR]")
                        } else {
                            (grid.temperature_at(x, y), "TEMPERATURE [K]")
                        }
                    }
                }
            }
            PopupTarget::Body(b) => (grid.body_kinematics(b).map(|k| k.3 * 60.0 / std::f32::consts::TAU).unwrap_or(0.0), "RPM"),
            PopupTarget::Joint(j) => {
                let b = grid.joints().get(j).map(|jt| jt.body_b).unwrap_or(0);
                (grid.body_kinematics(b).map(|k| k.3 * 60.0 / std::f32::consts::TAU).unwrap_or(0.0), "RPM OF JOINED BODY")
            }
        }
    }

    /// Próbka po ticku fizyki: wykres i zbocza reguł (iskry, wtryski, otwarcia).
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

    /// Czy element jeszcze istnieje (bryła/przegub mogły zostać usunięte).
    pub(crate) fn valid(&self, grid: &Grid) -> bool {
        match self.target {
            PopupTarget::Cell(x, y) => x < grid.width && y < grid.height,
            PopupTarget::Body(b) => b < grid.rotating_body_count(),
            PopupTarget::Joint(j) => j < grid.joints().len(),
        }
    }
}

impl App {
    /// Klik narzędziem INSPECT: bryła > przegub > komórka.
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
            // Już otwarte — na wierzch.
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

    /// Klik LPM: czy trafił w któreś okienko (od wierzchu). Obsługuje
    /// zamknięcie, początek przeciągania i przyciski w treści.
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

    /// Rysuje wszystkie okienka (z liniami do elementów).
    pub(crate) fn draw_popups(&mut self, v: &mut Vec<UiVertex>, ww: f32, wh: f32) {
        for k in 0..self.popups.len() {
            self.run_popup(k, v, UiInput::None, ww, wh);
        }
    }

    fn run_popup(&mut self, k: usize, v: &mut Vec<UiVertex>, input: UiInput, ww: f32, wh: f32) {
        let (x, y, h, target) = {
            let p = &self.popups[k];
            (p.x, p.y, p.h, p.target)
        };
        // Linia do elementu.
        if let Some(pt) = self.popup_target_point(target) {
            let (sx, sy) = self.world_to_screen(pt, ww, wh);
            let (ax, ay) = (if sx < x { x } else { x + POPUP_W }, y + TITLE_H / 2.0);
            push_line(v, ax, ay, sx, sy, 1.5, [1.0, 1.0, 1.0, 0.5], ww, wh);
            push_rect(v, sx - 3.0, sy - 3.0, 6.0, 6.0, [1.0, 1.0, 1.0, 0.8], ww, wh);
        }
        // Ramka, tło, pasek tytułu z "X".
        push_rect(v, x - 1.0, y - 1.0, POPUP_W + 2.0, h + 2.0, [0.45, 0.50, 0.58, 1.0], ww, wh);
        push_rect(v, x, y, POPUP_W, h, [0.06, 0.07, 0.09, 0.96], ww, wh);
        push_rect(v, x, y, POPUP_W, TITLE_H, [0.18, 0.26, 0.40, 1.0], ww, wh);
        let title = self.popup_title(target);
        draw_text(v, &title, x + 4.0, y + 4.0, 1.2, [1.0, 1.0, 1.0, 1.0], ww, wh);
        push_rect(v, x + POPUP_W - TITLE_H, y, TITLE_H, TITLE_H, [0.50, 0.18, 0.18, 1.0], ww, wh);
        draw_text(v, "X", x + POPUP_W - TITLE_H + 4.5, y + 4.0, 1.2, [1.0, 0.9, 0.9, 1.0], ww, wh);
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
                    Material::SparkPlug => "SPARK PLUG".to_string(),
                    Material::Injector => "INJECTOR".to_string(),
                    Material::Valve | Material::ValveOpen => "VALVE".to_string(),
                    Material::CheckValve | Material::CheckValveOpen => "CHECK VALVE".to_string(),
                    Material::Pump => "FAN".to_string(),
                    _ if !sensor_rules(&self.grid, x, y).is_empty() => "SENSOR".to_string(),
                    m if materials::properties(m).is_gas => "GAS".to_string(),
                    m => format!("{m:?}").to_uppercase(),
                };
                format!("{name} {x},{y}")
            }
            PopupTarget::Body(b) => format!("BODY {b}"),
            PopupTarget::Joint(j) => format!("JOINT J{j}"),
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
                        lines.push((if any_active { "SPARKING NOW".into() } else { "IDLE".into() }, if any_active { COL_HEAD } else { COL_DIM }));
                        let p = &self.popups[k];
                        let ago = p.last_event_s.map(|t| format!("{:.2} S AGO", g.sim_time_s - t)).unwrap_or_else(|| "-".into());
                        lines.push((format!("SPARKS SEEN: {}   LAST: {ago}", p.events), COL_TEXT));
                        let tmax = neighbours(g, x, y).map(|(nx, ny)| g.temperature_at(nx, ny)).fold(0.0, f32::max);
                        lines.push((format!("GAS NEXT TO PLUG: {tmax:.0} K"), COL_TEXT));
                        if acts.is_empty() {
                            lines.push(("NO RULE FIRES THIS PLUG - ADD ONE IN AUTO (ACTUATOR SPARK)".into(), COL_WARN));
                        }
                    }
                    Material::Injector => {
                        lines.push((if any_active { "SPRAYING".into() } else { "CLOSED".into() }, if any_active { COL_HEAD } else { COL_DIM }));
                        for &r in &acts {
                            if let Actuator::Injector { nozzle_area_mm2, rail_pressure_bar, .. } = g.automation_rules()[r].actuator {
                                lines.push((format!("NOZZLE {nozzle_area_mm2:.2} MM2, FUEL {rail_pressure_bar:.1} BAR"), COL_TEXT));
                            }
                        }
                        let supply = neighbours(g, x, y).any(|(nx, ny)| matches!(g.material_at(nx, ny), Material::Gasoline | Material::Diesel));
                        lines.push((if supply { "FUEL SUPPLY: OK".into() } else { "FUEL SUPPLY: EMPTY - NO LIQUID FUEL TOUCHING".into() }, if supply { COL_OK } else { COL_WARN }));
                        let spray = neighbours(g, x, y).map(|(nx, ny)| fuel_density(g, nx, ny)).fold(0.0, f32::max);
                        lines.push((format!("FUEL IN SPRAY CELL: {:.1} G/M3", spray * 1000.0), COL_TEXT));
                        let p = &self.popups[k];
                        lines.push((format!("INJECTIONS SEEN: {}", p.events), COL_TEXT));
                    }
                    Material::Valve | Material::ValveOpen => {
                        let open = m == Material::ValveOpen;
                        lines.push((if open { "OPEN".into() } else { "CLOSED".into() }, if open { COL_OK } else { COL_DIM }));
                        // Ciśnienie po obu stronach grupy zaworu (pion).
                        let (mut top, mut bot) = (y, y);
                        while top > 0 && matches!(g.material_at(x, top - 1), Material::Valve | Material::ValveOpen) {
                            top -= 1;
                        }
                        while bot + 1 < g.height && matches!(g.material_at(x, bot + 1), Material::Valve | Material::ValveOpen) {
                            bot += 1;
                        }
                        if top > 0 && bot + 1 < g.height {
                            lines.push((format!("ABOVE {:.2} BAR / BELOW {:.2} BAR", g.absolute_pressure_at(x, top - 1) / 1e5, g.absolute_pressure_at(x, bot + 1) / 1e5), COL_TEXT));
                        }
                        lines.push((format!("OPENINGS SEEN: {}", self.popups[k].events), COL_TEXT));
                        if acts.is_empty() {
                            lines.push(("NO RULE OPENS THIS VALVE - IT STAYS CLOSED".into(), COL_WARN));
                        }
                    }
                    Material::CheckValve | Material::CheckValveOpen => {
                        if let Some(st) = g.check_valve_state(x, y) {
                            lines.push((if st.open { "OPEN - GAS FLOWS THROUGH".into() } else { "CLOSED".into() }, if st.open { COL_OK } else { COL_DIM }));
                            let d = ["RIGHT", "LEFT", "DOWN", "UP"][st.dir as usize];
                            lines.push((format!("LETS GAS FLOW {d} ONLY ({} CELLS)", st.cells.len()), COL_TEXT));
                            if st.p_in > 0.0 && st.p_out > 0.0 {
                                lines.push((format!("INLET {:.3} BAR / OUTLET {:.3} BAR", st.p_in / 1e5, st.p_out / 1e5), COL_TEXT));
                                lines.push((format!("FLOW THROUGH OUTLET: {:.1} M/S", st.flow), COL_TEXT));
                            } else {
                                lines.push(("NEEDS GAS ON BOTH SIDES (INLET BEHIND, OUTLET AT THE LIGHT EDGE)".into(), COL_WARN));
                            }
                            lines.push((format!("OPENS AT +{:.2} BAR, CLOSES WHEN FLOW REVERSES", crate::world::grid::check_valves::CHECK_VALVE_CRACK_PA / 1e5), COL_DIM));
                        }
                    }
                    _ => {
                        if materials::properties(m).is_gas {
                            let gas_t = g.temperature_at(x, y);
                            lines.push((format!("{:.3} BAR  {gas_t:.0} K", g.absolute_pressure_at(x, y) / 1e5), COL_TEXT));
                            let (vx, vy) = g.velocity_at(x, y);
                            lines.push((format!("FLOW {:.1} M/S", (vx * vx + vy * vy).sqrt()), COL_TEXT));
                            let mut comp: Vec<(f32, Species)> = species::ALL_SPECIES.iter().map(|&s| (g.species_at(x, y, s), s)).filter(|(v, _)| *v > 0.0).collect();
                            let total: f32 = comp.iter().map(|c| c.0).sum();
                            comp.sort_by(|a, b| b.0.total_cmp(&a.0));
                            let txt: Vec<String> = comp.iter().take(4).map(|(v, s)| format!("{:?} {:.0}%", s, 100.0 * v / total.max(1e-12))).collect();
                            lines.push((txt.join(" ").to_uppercase(), COL_DIM));
                            let o2 = g.species_at(x, y, Species::O2);
                            let fuel = fuel_density(g, x, y);
                            if fuel > 1e-6 && o2 > 0.0 {
                                let phi = fuel / (o2 / 0.233) * 15.0;
                                let hint = if phi < 0.6 { "TOO LEAN TO BURN" } else if phi > 3.0 { "TOO RICH" } else { "BURNABLE" };
                                lines.push((format!("MIXTURE PHI {phi:.2} - {hint}"), if (0.6..=3.0).contains(&phi) { COL_OK } else { COL_WARN }));
                            }
                        } else {
                            lines.push((format!("{:?}  {:.0} K", m, g.temperature_at(x, y)).to_uppercase(), COL_TEXT));
                        }
                        for r in sensor_rules(g, x, y) {
                            let rule = g.automation_rules()[r];
                            let v = g.sensor_value(&rule.sensor);
                            lines.push((format!("SENSOR OF RULE {r}: NOW {}", value_desc(&rule.sensor, v)), COL_HEAD));
                        }
                    }
                }
            }
            PopupTarget::Body(b) => {
                if let Some((px, py, ang, w)) = g.body_kinematics(b) {
                    lines.push((format!("{:.0} RPM   ANGLE {:.0} / 720: {:.0}", w * 60.0 / std::f32::consts::TAU, ang.to_degrees().rem_euclid(360.0), ang.to_degrees().rem_euclid(720.0)), COL_HEAD));
                    lines.push((format!("MASS {:.1} KG  AT {px:.1},{py:.1}{}", g.body_mass_kg(b), if g.body_is_fixed(b) { "  FIXED" } else { "" }), COL_TEXT));
                    let joints = g.joints().iter().filter(|j| j.body_b == b || j.body_a == Some(b)).count();
                    lines.push((format!("JOINTS {joints}"), COL_TEXT));
                }
            }
            PopupTarget::Joint(j) => {
                if let Some(jt) = g.joints().get(j) {
                    let txt = match jt.kind {
                        JointKind::Revolute { motor, friction_torque } => format!(
                            "PIN, FRICTION {friction_torque:.0} NM, MOTOR {}",
                            motor.map(|m| format!("ON {:.0} RPM {:.0} NM", m.speed_rad_s * 60.0 / std::f32::consts::TAU, m.max_torque)).unwrap_or_else(|| "OFF".into())
                        ),
                        JointKind::Prismatic { friction_force, .. } => format!("SLIDE, FRICTION {friction_force:.0} N"),
                        JointKind::Distance { length_m } => format!("ROD {length_m:.2} M"),
                        JointKind::Weld { .. } => "WELD".into(),
                        JointKind::Gear { ratio, engaged, .. } => format!(
                            "{} RATIO {ratio:.2}X, {}",
                            if ratio < 0.0 { "GEAR" } else { "BELT" },
                            if engaged { "ENGAGED" } else { "DISENGAGED" }
                        ),
                        JointKind::RackPinion { radius_m, engaged, .. } => {
                            format!("RACK {:.2} M/RAD, {}", radius_m.abs(), if engaged { "ENGAGED" } else { "DISENGAGED" })
                        }
                        JointKind::Spring { rest_m, stiffness, damping } => format!("SPRING K {stiffness:.0} N/M, C {damping:.0}, REST {rest_m:.2} M"),
                    };
                    lines.push((txt, COL_TEXT));
                    lines.push((format!("BODY {} TO {}", jt.body_b, jt.body_a.map_or("WORLD".into(), |a| format!("BODY {a}"))), COL_DIM));
                }
            }
        }
        for (l, c) in &lines {
            ui.text(l, *c);
        }
        // Wykres głównej wielkości.
        let (_, label) = self.popups[k].metric(&self.grid);
        let hist: Vec<f32> = self.popups[k].hist.iter().copied().collect();
        ui.graph(label, &hist);
        // Reguły sterujące / czytające — przycisk edycji.
        let rules = self.popups[k].rules(&self.grid);
        let mut edit = None;
        for r in rules.iter().take(4) {
            let rule = self.grid.automation_rules()[*r];
            let on = self.grid.automation_rule_active(*r);
            let label = format!("{}RULE {r}: {}", if on { "* " } else { "" }, rule_desc(&rule));
            if ui.button(&label, on) {
                edit = Some(*r);
            }
        }
        if let Some(r) = edit {
            self.tab = Tab::Auto;
            self.selected_rule = Some(r);
            self.say(format!("EDITING RULE {r}"));
        }
    }
}
