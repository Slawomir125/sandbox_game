//! Rendering of the grid state into an RGBA buffer.

use super::*;

/// Diagnostic world view (maps of gas fields).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewMode {
    Normal,
    Pressure,
    Temperature,
    Fuel,
    Oxygen,
    Products,
    Velocity,
}

impl Grid {
    /// Display colour of a single cell, split out of render_rgba so the logic is
    /// shared with render_rgba_viewport (the "large canvas + camera" step) without
    /// duplication.
    pub(super) fn cell_color(&self, i: usize, visual_smoke_scale: f32) -> [u8; 4] {
        match self.material[i] {
            Material::Water => {
                let base = composition::weighted_liquid_color(&self.composition[i]);
                crate::materials::tint_with_heat(base, self.temperature[i])
            }
            m @ (Material::ValveOpen | Material::CheckValveOpen) => {
                // Open valve: gas colour mixed with the valve colour.
                let g = self.gas_color(i, visual_smoke_scale);
                let v = self.check_valve_tint(i, properties(m).base_color);
                [((g[0] as u16 + v[0] as u16) / 2) as u8, ((g[1] as u16 + v[1] as u16) / 2) as u8, ((g[2] as u16 + v[2] as u16) / 2) as u8, 255]
            }
            Material::CheckValve => {
                let c = crate::materials::color_for(Material::CheckValve, self.temperature[i]);
                self.check_valve_tint(i, c)
            }
            m if properties(m).is_gas => self.gas_color(i, visual_smoke_scale),
            _ => crate::materials::color_for(self.material[i], self.temperature[i]),
        }
    }

    /// Check valve: the outlet-side edge is lighter (shows the direction).
    fn check_valve_tint(&self, i: usize, c: [u8; 4]) -> [u8; 4] {
        if !matches!(self.material[i], Material::CheckValve | Material::CheckValveOpen) {
            return c;
        }
        let dir = self.fuel_fraction[i].round().clamp(0.0, 3.0) as u8;
        let (dx, dy) = super::check_valves::direction_offset(dir);
        let (x, y) = ((i % self.width) as isize + dx, (i / self.width) as isize + dy);
        let outlet_edge = x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height
            || !matches!(self.material[y as usize * self.width + x as usize], Material::CheckValve | Material::CheckValveOpen);
        if outlet_edge {
            [c[0].saturating_add(70), c[1].saturating_add(70), c[2].saturating_add(50), c[3]]
        } else {
            c
        }
    }

    /// Gas cell colour: air background, smoke (CO₂/H₂O grey, soot black), mist
    /// (white), glow of hot gas and flame.
    fn gas_color(&self, i: usize, visual_smoke_scale: f32) -> [u8; 4] {
        let g = &self.gas[i];
        let t = self.temperature[i];
        let base = crate::materials::color_for(Material::Empty, AMBIENT_TEMPERATURE);
        let mut c = [base[0] as f32, base[1] as f32, base[2] as f32];
        // Smoke: combustion products lighten towards grey, soot darkens.
        let products = g[Species::CO2 as usize] + g[Species::H2O as usize];
        let smoke = (products / visual_smoke_scale).min(1.0) * 0.5;
        for ch in c.iter_mut() {
            *ch += (120.0 - *ch) * smoke;
        }
        let soot = (g[Species::Soot as usize] * 2000.0).min(0.9);
        for ch in c.iter_mut() {
            *ch *= 1.0 - soot;
        }
        // Mist (droplets): white.
        let mist = g[Species::WaterMist as usize]
            + g[Species::EthanolMist as usize]
            + g[Species::GasolineMist as usize]
            + g[Species::DieselMist as usize];
        let fog = (mist * 20.0).min(0.85);
        for ch in c.iter_mut() {
            *ch += (235.0 - *ch) * fog;
        }
        // Glow: hot gas from ~700 K (dark red → yellow-white at ~2000 K and above),
        // clearly visible in the cylinder after ignition.
        if t > 700.0 {
            let glow_t = crate::materials::tint_with_heat([0, 0, 0, 255], t);
            let k = ((t - 700.0) / 900.0).clamp(0.0, 1.0) * 0.95;
            for (ch, &gl) in c.iter_mut().zip(glow_t.iter()) {
                *ch += (gl as f32 - *ch) * k;
            }
        }
        // Flame front (cells where a reaction is happening right now): bright
        // orange-yellow, regardless of temperature.
        if self.heat_release[i] > 1.0e5 {
            let flame = (self.heat_release[i] / 5.0e6).sqrt().clamp(0.35, 1.0);
            let fc = [255.0, 190.0, 60.0];
            for (ch, f) in c.iter_mut().zip(fc) {
                *ch += (f - *ch) * flame;
            }
        }
        [c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8, 255]
    }

    /// Renders the WHOLE world; assumes `out` is exactly width×height×4 bytes.
    #[allow(dead_code)] // superseded by render_rgba_viewport in main.rs (large canvas + camera), kept for tests/smaller scenarios
    pub fn render_rgba(&self, out: &mut [u8]) {
        self.render_rgba_viewport(out, 0, 0, self.width, self.height);
    }

    /// Renders only the RECTANGLE [cam_x..cam_x+vp_w) × [cam_y..cam_y+vp_h) into a
    /// buffer of size vp_w×vp_h×4. This is the actual render of the "large canvas +
    /// camera" step: the world (`self`) can be much larger than what reaches the
    /// screen, so we colour only the visible part instead of everything (an
    /// incidental but real performance win, even before the proper chunking of
    /// step 9). Camera coordinates are clamped to the world bounds; the caller
    /// (main.rs) clamps them anyway, this is just extra safety.
    pub fn render_rgba_viewport(&self, out: &mut [u8], cam_x: usize, cam_y: usize, vp_w: usize, vp_h: usize) {
        self.render_rgba_viewport_mode(out, cam_x, cam_y, vp_w, vp_h, ViewMode::Normal);
    }

    /// Value of the diagnostic view field in a gas cell, scaled to [0, 1] (or
    /// [−1, 1] for pressure: a bipolar map).
    fn view_value(&self, i: usize, mode: ViewMode) -> f32 {
        let g = &self.gas[i];
        let log01 = |v: f32, lo: f32, hi: f32| ((v.max(lo) / lo).ln() / (hi / lo).ln()).clamp(0.0, 1.0);
        match mode {
            ViewMode::Normal => 0.0,
            ViewMode::Pressure => {
                let dp = self.pressure[i] - self.ambient_pressure_row((i / self.width) as isize) as f32;
                // ±10 Pa … ±10 bar, logarithmic.
                dp.signum() * log01(dp.abs().max(10.0), 10.0, 1.0e6) * (dp.abs() > 10.0) as u8 as f32
            }
            ViewMode::Temperature => ((self.temperature[i] - 250.0) / 2750.0).clamp(0.0, 1.0),
            ViewMode::Fuel => {
                let f = g[Species::Gasoline as usize]
                    + g[Species::Diesel as usize]
                    + g[Species::Ethanol as usize]
                    + g[Species::GasolineMist as usize]
                    + g[Species::DieselMist as usize]
                    + g[Species::EthanolMist as usize];
                if f <= 1e-5 { 0.0 } else { log01(f, 1e-5, 1.0) }
            }
            ViewMode::Oxygen => (species::mass_fraction(g, Species::O2) as f32 / species::AIR_MASS_FRACTION_O2 as f32).clamp(0.0, 1.0),
            ViewMode::Products => {
                let p = g[Species::CO2 as usize] + g[Species::H2O as usize] + 50.0 * g[Species::Soot as usize];
                if p <= 1e-4 { 0.0 } else { log01(p, 1e-4, 2.0) }
            }
            ViewMode::Velocity => {
                let (vx, vy) = self.velocity_at(i % self.width, i / self.width);
                let v = (vx * vx + vy * vy).sqrt();
                if v <= 0.1 { 0.0 } else { log01(v, 0.1, 300.0) }
            }
        }
    }

    /// Diagnostic view colour: gas by the colour map, everything else dimmed.
    fn view_color(&self, i: usize, mode: ViewMode, visual_smoke_scale: f32) -> [u8; 4] {
        if mode == ViewMode::Normal {
            return self.cell_color(i, visual_smoke_scale);
        }
        let m = self.material[i];
        let is_gas = properties(m).is_gas && self.gas_open(i);
        let temp_view = mode == ViewMode::Temperature;
        if !is_gas && !temp_view {
            let c = self.cell_color(i, visual_smoke_scale);
            return [c[0] / 3, c[1] / 3, c[2] / 3, 255];
        }
        let v = self.view_value(i, mode);
        if mode == ViewMode::Pressure {
            // Blue (underpressure), black (ambient), red/yellow.
            let a = v.abs();
            return if v >= 0.0 {
                [(60.0 + 195.0 * a) as u8, (220.0 * (a - 0.5).max(0.0) * 2.0) as u8, 20, 255]
            } else {
                [20, (120.0 * a) as u8, (60.0 + 195.0 * a) as u8, 255]
            };
        }
        // Approximate "inferno" map: black → purple → red → yellow → white.
        let stops: [(f32, [f32; 3]); 5] = [
            (0.0, [8.0, 8.0, 20.0]),
            (0.3, [90.0, 20.0, 110.0]),
            (0.6, [210.0, 60.0, 40.0]),
            (0.85, [250.0, 190.0, 40.0]),
            (1.0, [255.0, 255.0, 230.0]),
        ];
        let mut c = stops[4].1;
        for k in 0..4 {
            let (t0, c0) = stops[k];
            let (t1, c1) = stops[k + 1];
            if v <= t1 {
                let f = ((v - t0) / (t1 - t0)).clamp(0.0, 1.0);
                c = [c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f];
                break;
            }
        }
        if !is_gas {
            // Temperature view: solids/liquids dimmed, but on the scale.
            c = [c[0] * 0.6 + 30.0, c[1] * 0.6 + 30.0, c[2] * 0.6 + 30.0];
        }
        [c[0] as u8, c[1] as u8, c[2] as u8, 255]
    }

    pub fn render_rgba_viewport_mode(&self, out: &mut [u8], cam_x: usize, cam_y: usize, vp_w: usize, vp_h: usize, mode: ViewMode) {
        let visual_smoke_scale = ambient_o2_density();
        let cam_x = cam_x.min(self.width.saturating_sub(1));
        let cam_y = cam_y.min(self.height.saturating_sub(1));
        for vy in 0..vp_h {
            let wy = cam_y + vy;
            for vx in 0..vp_w {
                let wx = cam_x + vx;
                let out_i = (vy * vp_w + vx) * 4;
                let c = if wx < self.width && wy < self.height {
                    self.view_color(self.idx(wx, wy), mode, visual_smoke_scale)
                } else {
                    [0, 0, 0, 255] // outside the world bounds; should not happen with correct camera clamping
                };
                out[out_i..out_i + 4].copy_from_slice(&c);
            }
        }
    }
}
