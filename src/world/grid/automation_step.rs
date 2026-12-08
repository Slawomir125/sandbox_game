//! Automation: reading sensors and driving actuators.

use super::*;
use crate::simulation::automation::{Gate, ThresholdMode};

/// Highest temperature of a heating element (glow plug, heater) [K].
pub const HEATER_MAX_T: f32 = 1300.0;

impl Grid {
    // ---------------------------------------------------------------
    // Pipeline phase 3 (specification, section 9): automation,
    // reading sensors, switching actuators
    // ---------------------------------------------------------------

    pub fn add_automation_rule(&mut self, rule: AutomationRule) {
        self.automation_rules.push(rule);
        self.automation_prev.push(false);
    }

    /// Inserts a rule at position `idx` (text program: a macro in place of the
    /// edited line).
    pub fn insert_automation_rule(&mut self, idx: usize, rule: AutomationRule) {
        let idx = idx.min(self.automation_rules.len());
        self.automation_rules.insert(idx, rule);
        self.automation_prev.insert(idx, false);
    }

    pub fn automation_rules(&self) -> &[AutomationRule] {
        &self.automation_rules
    }

    /// Edit an existing rule (UI: live tuning of thresholds and windows).
    pub fn automation_rule_mut(&mut self, idx: usize) -> Option<&mut AutomationRule> {
        self.automation_rules.get_mut(idx)
    }

    /// Bodies coupled to `body` by engaged transmissions (chain, belt, rack) with
    /// the ratio |ω_b| / |ω_body|; `body` itself with 1.0.
    fn rpm_linked_bodies(&self, body: usize) -> Vec<(usize, f32)> {
        use crate::simulation::joints::JointKind;
        let mut out = vec![(body, 1.0f32)];
        let mut k = 0;
        while k < out.len() {
            let (b, f) = out[k];
            for j in &self.joints {
                let JointKind::Gear { ratio, engaged: true, .. } = j.kind else { continue };
                let Some(a) = j.body_a else { continue };
                let r = ratio.abs().max(1e-6);
                let next = if a == b { Some((j.body_b, f * r)) } else if j.body_b == b { Some((a, f / r)) } else { None };
                if let Some((n, fr)) = next {
                    if !out.iter().any(|&(o, _)| o == n) {
                        out.push((n, fr));
                    }
                }
            }
            k += 1;
        }
        out
    }

    /// Speed limit gate: "RPM of body `b` below the threshold".
    fn is_rpm_limit_gate(g: &Gate, b: usize) -> bool {
        matches!(g.sensor, Sensor::BodyRpm { body } if body == b) && matches!(g.mode, ThresholdMode::ActivateBelow)
    }

    /// Target speed of shaft `body` [rpm]: the threshold of the first "RPM below"
    /// gate of this body or a body coupled to it (converted through the ratio).
    /// None: the shaft has no speed limit.
    pub fn rpm_limit(&self, body: usize) -> Option<f32> {
        let linked = self.rpm_linked_bodies(body);
        self.automation_rules.iter().find_map(|r| {
            let g = r.gate?;
            linked.iter().find(|&&(b, _)| Self::is_rpm_limit_gate(&g, b)).map(|&(_, f)| g.threshold / f)
        })
    }

    /// Sets the shaft's target speed: thresholds of all "RPM below" gates of body
    /// `body` and bodies coupled to it (through the ratio). Returns the number of
    /// changed rules.
    pub fn set_rpm_limit(&mut self, body: usize, rpm: f32) -> usize {
        let linked = self.rpm_linked_bodies(body);
        let mut n = 0;
        for r in &mut self.automation_rules {
            let Some(g) = r.gate.as_mut() else { continue };
            if let Some(&(_, f)) = linked.iter().find(|&&(b, _)| Self::is_rpm_limit_gate(g, b)) {
                g.threshold = rpm * f;
                n += 1;
            }
        }
        n
    }

    /// Adds a speed limit to the player's engine: injection rules driven by the
    /// crank angle of `body` (or a shaft coupled to it) without a gate get the gate
    /// "RPM of this shaft below `rpm`". Returns the number of rules (`apply` =
    /// false: only counts, changes nothing).
    pub fn add_rpm_limit(&mut self, body: usize, rpm: f32, apply: bool) -> usize {
        let linked = self.rpm_linked_bodies(body);
        let mut n = 0;
        for r in &mut self.automation_rules {
            if r.gate.is_some() || !matches!(r.actuator, Actuator::Injector { .. }) {
                continue;
            }
            let Sensor::BodyAngle { body: b, .. } = r.sensor else { continue };
            if let Some(&(_, f)) = linked.iter().find(|&&(l, _)| l == b) {
                if apply {
                    r.gate = Some(Gate { sensor: Sensor::BodyRpm { body: b }, threshold: rpm * f, mode: ThresholdMode::ActivateBelow });
                }
                n += 1;
            }
        }
        n
    }

    /// Current sensor value (UI preview).
    pub fn sensor_value(&self, sensor: &Sensor) -> f32 {
        self.read_sensor(sensor)
    }

    /// Whether the rule was active in the last step (UI preview).
    pub fn automation_rule_active(&self, idx: usize) -> bool {
        self.automation_prev.get(idx).copied().unwrap_or(false)
    }

    pub fn remove_automation_rule(&mut self, idx: usize) {
        if idx < self.automation_rules.len() {
            // A removed joint motor rule must not leave the motor switched on.
            if let Actuator::JointMotor { joint, .. } = self.automation_rules[idx].actuator {
                if self.automation_prev[idx] {
                    self.set_joint_motor(joint, None);
                }
            }
            self.automation_rules.remove(idx);
            self.automation_prev.remove(idx);
        }
    }

    pub fn step_automation(&mut self, dt: f32) {
        let rules = self.automation_rules.clone();
        for (k, rule) in rules.iter().enumerate() {
            let value = self.read_sensor(&rule.sensor);
            let gate_ok = rule
                .gate
                .is_none_or(|g| g.mode.is_active(self.read_sensor(&g.sensor), g.threshold));
            let active = rule.enabled && gate_ok && rule.mode.is_active(value, rule.threshold);
            let rising = active && !self.automation_prev[k];
            self.automation_prev[k] = active;
            if let Actuator::Injector { x, y, nozzle_area_mm2, rail_pressure_bar, dose_g } = rule.actuator {
                if dose_g > 0.0 {
                    if active {
                        let cap = self.dose_this_step(rule, dose_g, dt);
                        self.inject_fuel(x, y, nozzle_area_mm2, rail_pressure_bar, dt, cap);
                    }
                    continue;
                }
            }
            self.apply_actuator_edge(&rule.actuator, active, rising, dt);
        }
    }

    pub(super) fn read_sensor(&self, sensor: &Sensor) -> f32 {
        match *sensor {
            Sensor::Temperature { x, y } => self.temperature_at(x, y),
            Sensor::Pressure { x, y } => self.absolute_pressure_at(x, y),
            Sensor::LiquidLevel { x, y_top, y_bottom } => {
                let (lo, hi) = (y_top.min(y_bottom), y_top.max(y_bottom));
                let total = hi - lo + 1;
                let filled = (lo..=hi).filter(|&y| is_liquid(self.material_at(x, y))).count();
                filled as f32 / total as f32
            }
            Sensor::BodyAngle { body, period_deg } => self
                .rotating_bodies
                .get(body)
                .map(|b| b.angle.to_degrees().rem_euclid(period_deg.max(1.0)))
                .unwrap_or(0.0),
            Sensor::BodyRpm { body } => self
                .rotating_bodies
                .get(body)
                .map(|b| b.angular_vel * 60.0 / std::f32::consts::TAU)
                .unwrap_or(0.0),
            Sensor::BodyPositionX { body } => self.rotating_bodies.get(body).map(|b| b.pos_x).unwrap_or(0.0),
            Sensor::BodyPositionY { body } => self.rotating_bodies.get(body).map(|b| b.pos_y).unwrap_or(0.0),
            Sensor::Time => self.sim_time_s as f32,
            Sensor::JointLength { joint } => self
                .joint_world_points(joint)
                .map(|((ax, ay), (bx, by))| ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt())
                .unwrap_or(0.0),
        }
    }

    /// Actuator without edge information (for tests / simple calls).
    #[allow(dead_code)]
    pub(super) fn apply_actuator(&mut self, actuator: &Actuator, active: bool, dt: f32) {
        self.apply_actuator_edge(actuator, active, active, dt);
    }

    pub(super) fn apply_actuator_edge(&mut self, actuator: &Actuator, active: bool, rising: bool, dt: f32) {
        match *actuator {
            Actuator::Valve { x, y } => self.set_valve_group(x, y, active),
            Actuator::Heater { x, y, radius, power_watts } => {
                if !active {
                    return;
                }
                self.wake_rect(x as isize - radius, y as isize - radius, x as isize + radius, y as isize + radius);
                let (xi, yi) = (x as isize, y as isize);
                let mut targets: Vec<usize> = Vec::new();
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        if dx * dx + dy * dy > radius * radius {
                            continue;
                        }
                        let (nx, ny) = (xi + dx, yi + dy);
                        if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height {
                            targets.push(self.idx(nx as usize, ny as usize));
                        }
                    }
                }
                if targets.is_empty() {
                    return;
                }
                // Heater = an element at most HEATER_MAX_T hot: equal power per cell, but no
                // cell exceeds the element temperature; the surplus goes to the others (gas,
                // with its small capacity, quickly reaches the limit; the rest of the energy
                // goes into water/walls). Energy is conserved as long as some cell is below
                // the limit.
                let caps: Vec<f64> = targets.iter().map(|&i| self.cell_heat_capacity(i)).collect();
                let mut open: Vec<usize> = (0..targets.len()).filter(|&k| caps[k] > 0.0 && self.temperature[targets[k]] < HEATER_MAX_T).collect();
                let mut energy = power_watts as f64 * dt as f64;
                for _ in 0..8 {
                    if open.is_empty() || energy <= 0.0 {
                        break;
                    }
                    let share = energy / open.len() as f64;
                    let mut next = Vec::with_capacity(open.len());
                    for &k in &open {
                        let i = targets[k];
                        let room = (HEATER_MAX_T - self.temperature[i]) as f64 * caps[k];
                        if share >= room {
                            self.temperature[i] = HEATER_MAX_T;
                            energy -= room;
                        } else {
                            self.temperature[i] += (share / caps[k]) as f32;
                            energy -= share;
                            next.push(k);
                        }
                    }
                    open = next;
                }
            }
            Actuator::Pump { x, y, radius, vx, vy } => {
                if !active {
                    return;
                }
                self.wake_rect(x as isize - radius, y as isize - radius, x as isize + radius, y as isize + radius);
                let (xi, yi) = (x as isize, y as isize);
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        if dx * dx + dy * dy > radius * radius {
                            continue;
                        }
                        let (nx, ny) = (xi + dx, yi + dy);
                        if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height {
                            let i = self.idx(nx as usize, ny as usize);
                            if properties(self.material[i]).is_gas {
                                self.set_cell_face_velocity(nx as usize, ny as usize, vx, vy);
                            }
                        }
                    }
                }
            }
            Actuator::Spark { x, y } => {
                if rising {
                    self.fire_spark(x, y);
                }
            }
            Actuator::Injector { x, y, nozzle_area_mm2, rail_pressure_bar, .. } => {
                if active {
                    self.inject_fuel(x, y, nozzle_area_mm2, rail_pressure_bar, dt, None);
                }
            }
            Actuator::JointMotor { joint, speed_rad_s, max_torque } => {
                let motor = active.then_some(crate::simulation::joints::Motor { speed_rad_s, max_torque });
                self.set_joint_motor(joint, motor);
            }
            Actuator::Clutch { joint } => self.set_joint_engaged(joint, active),
        }
    }

    /// Opens/closes the connected group of valve cells containing (x, y).
    pub fn set_valve_group(&mut self, x: usize, y: usize, open: bool) {
        let start = self.idx(x, y);
        if !matches!(self.material[start], Material::Valve | Material::ValveOpen) {
            return;
        }
        let mut group = vec![start];
        let mut seen = std::collections::HashSet::new();
        seen.insert(start);
        let mut k = 0;
        while k < group.len() && group.len() < 256 {
            let i = group[k];
            k += 1;
            let (cx, cy) = ((i % self.width) as isize, (i / self.width) as isize);
            for (nx, ny) in [(cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)] {
                if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                    continue;
                }
                let n = ny as usize * self.width + nx as usize;
                if matches!(self.material[n], Material::Valve | Material::ValveOpen) && seen.insert(n) {
                    group.push(n);
                }
            }
        }
        // A closed valve keeps its gas pocket (the cells are a wall for the flow, but
        // the gas in them neither vanishes nor is pushed into neighbours); opening only
        // unblocks the faces. Mass is conserved, with no artificial pressure spikes
        // (previously opening made a near vacuum in the valve, and filling it violently
        // produced ~30 bar).
        for i in group {
            match (self.material[i], open) {
                (Material::Valve, true) => {
                    self.fuel_fraction[i] = 0.0;
                    self.open_valve_cell(i, Material::ValveOpen);
                }
                (Material::ValveOpen, false) => self.close_valve_cell(i, Material::Valve),
                _ => {}
            }
        }
    }

    /// A valve cell becomes permeable (`open`: the open material).
    pub(super) fn open_valve_cell(&mut self, i: usize, open: Material) {
        let (cx, cy) = (i % self.width, i / self.width);
        self.material[i] = open;
        self.phi_prev[i] = 1.0 - self.body_fraction[i];
        if species::total_density(&self.gas[i]) <= 1e-9 {
            // An emptied valve pocket (a placed valve holds ambient air, `set_material`):
            // gas from the neighbours, mass conserved.
            self.gas[i] = species::NO_GAS;
            self.fill_to_neighbour_density(i);
        }
        self.pressure[i] = self.cell_gas_pressure(i) as f32;
        self.pressure_solved[i] = self.pressure[i];
        self.wake_cell(cx, cy);
    }

    /// A valve cell becomes a wall (the gas in it stays as a pocket).
    pub(super) fn close_valve_cell(&mut self, i: usize, closed: Material) {
        let (cx, cy) = (i % self.width, i / self.width);
        self.material[i] = closed;
        self.set_cell_face_velocity(cx, cy, 0.0, 0.0);
        self.wake_cell(cx, cy);
    }

    /// Hot ignition kernel in the gas by the plug: the gas is brought to 1500 K
    /// (energy computed from its heat capacity) and marked as ignited.
    pub fn fire_spark(&mut self, x: usize, y: usize) {
        const KERNEL_T: f32 = 1500.0;
        let (xi, yi) = (x as isize, y as isize);
        for (nx, ny) in [(xi - 1, yi), (xi + 1, yi), (xi, yi - 1), (xi, yi + 1)] {
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                continue;
            }
            let n = self.idx(nx as usize, ny as usize);
            if !self.gas_open(n) {
                continue;
            }
            let t = self.temperature[n];
            if t < KERNEL_T {
                // Exactly: E(1500 K) − E(T) (c_v rises with temperature).
                let de = species::internal_energy(&self.gas[n], KERNEL_T as f64)
                    - species::internal_energy(&self.gas[n], t as f64);
                self.add_gas_energy(n, de * combustion::CELL_VOLUME_M3 as f64);
            }
            self.ignition_progress[n] = self.ignition_progress[n].max(1.0);
            self.wake_cell(nx as usize, ny as usize);
        }
    }

    /// Injection dose for this step [kg]: the part of the per-cycle dose
    /// proportional to the angle the shaft turned in the step relative to the width
    /// of the rule's angle window; over the whole window exactly `dose_g`,
    /// regardless of rpm. A rule without a crank angle window: dose spread over 0.1 s.
    fn dose_this_step(&self, rule: &AutomationRule, dose_g: f32, dt: f32) -> Option<f64> {
        let dose = dose_g as f64 * 1e-3;
        if let (Sensor::BodyAngle { body, period_deg }, ThresholdMode::Window { from, to }) = (rule.sensor, rule.mode) {
            let period = period_deg.max(1.0);
            let width = if from <= to { to - from } else { period - from + to };
            let omega_deg = self.rotating_bodies.get(body).map(|b| b.angular_vel.abs().to_degrees()).unwrap_or(0.0);
            if width > 0.0 {
                return Some(dose * (omega_deg * dt / width).min(1.0) as f64);
            }
        }
        Some(dose * (dt / 0.1).min(1.0) as f64)
    }

    /// Injection: liquid fuel from the adjacent cell → droplets in the adjacent gas.
    /// `cap`: most fuel this step [kg] (the dose; None: nozzle only).
    fn inject_fuel(&mut self, x: usize, y: usize, nozzle_area_mm2: f32, rail_pressure_bar: f32, dt: f32, cap: Option<f64>) {
        const DISCHARGE_COEFFICIENT: f64 = 0.7;
        let (xi, yi) = (x as isize, y as isize);
        let mut supply = None;
        let mut target = None;
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let (nx, ny) = (xi + dx, yi + dy);
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                continue;
            }
            let n = self.idx(nx as usize, ny as usize);
            if matches!(self.material[n], Material::Gasoline | Material::Diesel) && supply.is_none() {
                supply = Some((n, dx, dy));
            }
        }
        let Some((s, sdx, sdy)) = supply else { return };
        // Nozzle on the side opposite the supply, and if there is no gas there, any
        // gaseous neighbour.
        let mut candidates = vec![(-sdx, -sdy)];
        candidates.extend([(-1, 0), (1, 0), (0, -1), (0, 1)]);
        for (dx, dy) in candidates {
            let (nx, ny) = (xi + dx, yi + dy);
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                continue;
            }
            let n = self.idx(nx as usize, ny as usize);
            if self.gas_open(n) {
                target = Some(n);
                break;
            }
        }
        let Some(t) = target else { return };
        let fuel = self.material[s];
        let rho_l = properties(fuel).density as f64;
        let dp = rail_pressure_bar as f64 * 1.0e5 - self.cell_gas_pressure(t);
        if dp <= 0.0 {
            return; // back pressure in the cylinder higher than the injection pressure
        }
        let area = nozzle_area_mm2 as f64 * 1.0e-6;
        let mdot = DISCHARGE_COEFFICIENT * area * (2.0 * rho_l * dp).sqrt();
        let v = combustion::CELL_VOLUME_M3 as f64;
        let available = self.fuel_fraction[s].max(0.0) as f64 * rho_l * v;
        let m = (mdot * dt as f64).min(available).min(cap.unwrap_or(f64::INFINITY));
        if m <= 0.0 {
            return;
        }
        self.fuel_fraction[s] -= (m / (rho_l * v)) as f32;
        let mist = if fuel == Material::Gasoline { Species::GasolineMist } else { Species::DieselMist };
        let t_fuel = self.temperature[s] as f64;
        self.add_species_mass(t, mist, m, t_fuel, 0.0);
        if self.fuel_fraction[s] < 1e-4 {
            self.convert_to_gas_from_neighbors(s);
        }
        self.wake_cell(x, y);
    }
}
