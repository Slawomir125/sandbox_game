//! Automatyka: odczyt czujników i sterowanie siłownikami.

use super::*;

impl Grid {
    // ---------------------------------------------------------------
    // Faza 3 pipeline (specyfikacja, sekcja 9): automatyka —
    // odczyt czujników, przełączanie siłowników
    // ---------------------------------------------------------------

    pub fn add_automation_rule(&mut self, rule: AutomationRule) {
        self.automation_rules.push(rule);
    }

    pub fn step_automation(&mut self, dt: f32) {
        // Reguły skopiowane na bok: apply_actuator potrzebuje &mut self, więc
        // trzymanie pożyczonego &self.automation_rules podczas iteracji by
        // się z tym pogryzło. Wszystkie warianty tu są Copy, więc to tanie.
        let rules = self.automation_rules.clone();
        for rule in &rules {
            let value = self.read_sensor(&rule.sensor);
            let active = rule.mode.is_active(value, rule.threshold);
            self.apply_actuator(&rule.actuator, active, dt);
        }
    }

    pub(super) fn read_sensor(&self, sensor: &Sensor) -> f32 {
        match *sensor {
            Sensor::Temperature { x, y } => self.temperature_at(x, y),
            Sensor::Pressure { x, y } => self.absolute_pressure_at(x, y),
            Sensor::LiquidLevel { x, y_top, y_bottom } => {
                let (lo, hi) = (y_top.min(y_bottom), y_top.max(y_bottom));
                let total = hi - lo + 1;
                let filled = (lo..=hi).filter(|&y| self.material_at(x, y) == Material::Water).count();
                filled as f32 / total as f32
            }
        }
    }

    pub(super) fn apply_actuator(&mut self, actuator: &Actuator, active: bool, dt: f32) {
        match *actuator {
            Actuator::Valve { x, y } => {
                if active {
                    self.set_material(x, y, Material::Wall);
                } else if self.material_at(x, y) == Material::Wall {
                    // Otwórz TYLKO jeśli to zawór tu wcześniej postawił Wall —
                    // nie ruszamy ściany, która i tak tam zawsze była.
                    self.set_material(x, y, Material::Empty);
                }
            }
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
                        if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height
                        {
                            targets.push(self.idx(nx as usize, ny as usize));
                        }
                    }
                }
                if targets.is_empty() {
                    return;
                }
                let power_per_cell = power_watts / targets.len() as f32;
                for i in targets {
                    let props = properties(self.material[i]);
                    let mass = props.density * combustion::CELL_VOLUME_M3;
                    let heat_capacity = mass * props.specific_heat;
                    if heat_capacity > 0.0 {
                        self.temperature[i] += power_per_cell * dt / heat_capacity;
                    }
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
                        if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height
                        {
                            let i = self.idx(nx as usize, ny as usize);
                            if properties(self.material[i]).is_gas {
                                self.velocity_x[i] = vx;
                                self.velocity_y[i] = vy;
                            }
                        }
                    }
                }
            }
        }
    }
}
