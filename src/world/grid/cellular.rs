//! Cellular automaton: falling liquids and granular solids, levelling of liquids.

use super::*;

impl Grid {
    // ---------------------------------------------------------------
    // Pipeline phase 2: cellular automaton (gravity)
    // ---------------------------------------------------------------

    /// Gravity step for liquids (Water/Gasoline/LiquidNitrogen).
    /// Called 3× per tick from main.rs: gives liquids 3× the effective flow speed
    /// without speeding up solids. The simplest and most effective cure for "jelly"
    /// water: water can cross 3 cells in one tick.
    pub fn step_gravity_liquid(&mut self) {
        let prefer_left = self.tick % 2 == 0;
        for y in (0..self.height).rev() {
            for raw_x in 0..self.width {
                let x = if prefer_left { raw_x } else { self.width - 1 - raw_x };
                self.step_cell_liquid(x, y);
            }
        }
    }

    /// Communicating vessels (old name): liquid flow driven by the pressure
    /// difference, see `step_liquid_pressure_flow`.
    #[cfg(test)]
    pub fn step_liquid_pressure_equalize(&mut self) {
        self.step_liquid_pressure_flow();
    }

    /// Gravity step for solids (Sand/Ash/Rubble/Gunpowder/Coal).
    /// Called 1× per tick.
    pub fn step_gravity_solid(&mut self) {
        self.tick += 1;
        let prefer_left = self.tick % 2 == 0;
        for y in (0..self.height).rev() {
            for raw_x in 0..self.width {
                let x = if prefer_left { raw_x } else { self.width - 1 - raw_x };
                self.step_cell_solid(x, y);
            }
        }
    }

    /// Backward-compatible wrapper called by test code.
    #[cfg(test)]
    pub fn step_gravity(&mut self) {
        self.step_gravity_solid();
        for _ in 0..3 { self.step_gravity_liquid(); }
    }

    // ── Phase 1 (TODO): FallingBody, gravity objects, translation only ──

    pub(super) fn step_cell_liquid(&mut self, x: usize, y: usize) {
        let base_i = self.idx(x, y);
        if !self.process_mask[base_i] { return; }
        if self.falling_body_mask[base_i] { return; } // patrz simulation::falling_body
        if self.rotating_body_mask[base_i] { return; } // patrz simulation::rotating_body
        let m = self.material_at(x, y);
        let is_liquid = crate::materials::is_liquid(m);
        if !is_liquid { return; }

        let props = properties(m);
        let (xi, yi) = (x as isize, y as isize);

        // Spada pionowo
        if self.target_open(m, xi, yi + 1) {
            self.swap_all(xi, yi, xi, yi + 1);
            return;
        }

        let prefer_left = (x as u64 + y as u64 + self.tick) % 2 == 0;
        let (dx1, dx2) = if prefer_left { (-1isize, 1isize) } else { (1isize, -1isize) };

        // Skok po skosie
        for dx in [dx1, dx2] {
            if self.target_open(m, xi + dx, yi + 1) {
                self.swap_all(xi, yi, xi + dx, yi + 1);
                return;
            }
        }

        // Sideways spreading: we scan up to 3 cells each way.
        // Liquid under pressure (water under water) flows several cells per tick,
        // a more natural behaviour than at most 1 cell/tick.
        let water_above = self.count_liquid_above(xi, yi, 5);
        let max_spread = (1 + water_above / 2).min(3) as isize;

        for dx in [dx1, dx2] {
            let mut moved = false;
            for reach in 1..=max_spread {
                let tx = xi + dx * reach;
                if !self.target_open_gas(tx, yi) { break; } // blocked: we do not pass through walls or bodies
                if reach == max_spread || !self.target_open_gas(tx + dx, yi) {
                    // This is the farthest reachable empty target (or the scan limit)
                    self.swap_all(xi, yi, tx, yi);
                    moved = true;
                    break;
                }
            }
            if moved { return; }
        }

        // Gasoline floats on water (density 700 < 1000), handled by can_displace.
        // LiquidNitrogen is also mobile, same behaviour.
        let _ = props; // suppress unused
    }

    pub(super) fn step_cell_solid(&mut self, x: usize, y: usize) {
        let i = self.idx(x, y);
        if !self.process_mask[i] { return; }
        if self.falling_body_mask[i] { return; } // patrz simulation::falling_body
        if self.rotating_body_mask[i] { return; } // patrz simulation::rotating_body
        let m = self.material_at(x, y);
        // Granular only: sand, ash, rubble, gunpowder
        let is_solid_granule = matches!(m, Material::Sand | Material::Ash | Material::Rubble | Material::Gunpowder);
        if !is_solid_granule { return; }

        let (xi, yi) = (x as isize, y as isize);
        if self.target_open(m, xi, yi + 1) {
            self.swap_all(xi, yi, xi, yi + 1);
            return;
        }

        let prefer_left = (x as u64 + y as u64 + self.tick) % 2 == 0;
        let (dx1, dx2) = if prefer_left { (-1isize, 1isize) } else { (1isize, -1isize) };

        for dx in [dx1, dx2] {
            if self.target_open(m, xi + dx, yi + 1) {
                self.swap_all(xi, yi, xi + dx, yi + 1);
                return;
            }
        }
    }

    /// Counts liquid cells directly above (x,y), to compute the hydrostatic
    /// pressure for sideways spreading.
    pub(super) fn count_liquid_above(&self, x: isize, y: isize, max_depth: usize) -> usize {
        let mut count = 0;
        for d in 1..=max_depth as isize {
            let cy = y - d;
            if cy < 0 { break; }
            let m = self.material_i(x, cy);
            if crate::materials::is_liquid(m) {
                count += 1;
            } else {
                break; // a gap: stop counting
            }
        }
        count
    }

    /// Gas that liquid/granular material may enter (not an open valve: swapping
    /// places would move the valve itself).
    pub(super) fn open_for_movers(m: Material) -> bool {
        properties(m).is_gas && !crate::materials::is_open_valve(m)
    }

    /// Whether cell (x, y) accepts the moving material: it may be displaced and it
    /// is not under a body (a body is a wall for liquids/granulars; otherwise liquid
    /// would fall under the body, and the empty gas from under the body would reach
    /// open air as a vacuum).
    fn target_open(&self, mover: Material, x: isize, y: isize) -> bool {
        Self::can_displace(mover, self.material_i(x, y)) && !self.body_masked(x, y)
    }

    fn target_open_gas(&self, x: isize, y: isize) -> bool {
        Self::open_for_movers(self.material_i(x, y)) && !self.body_masked(x, y)
    }

    fn body_masked(&self, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            return false;
        }
        let i = y as usize * self.width + x as usize;
        self.rotating_body_mask[i] || self.falling_body_mask[i]
    }

    pub(super) fn can_displace(mover: Material, other: Material) -> bool {
        if properties(other).is_gas {
            return Self::open_for_movers(other);
        }
        let other_props = properties(other);
        other_props.movable && properties(mover).density > other_props.density
    }

    pub(super) fn swap_all(&mut self, x1: isize, y1: isize, x2: isize, y2: isize) {
        // Always in bounds: swap_all is only called after can_displace, and
        // material_i outside the grid returns Wall, for which can_displace is false.
        let i1 = self.idx(x1 as usize, y1 as usize);
        let i2 = self.idx(x2 as usize, y2 as usize);
        self.material.swap(i1, i2);
        self.temperature.swap(i1, i2);
        self.gas.swap(i1, i2);
        self.fuel_fraction.swap(i1, i2);
        self.pressure.swap(i1, i2);
        // The solved pressure travels with the gas: forces on bodies read it also in
        // sleeping chunks, where the gas step does not refresh it.
        self.pressure_solved.swap(i1, i2);
        self.latent_energy_buffer.swap(i1, i2);
        self.composition.swap(i1, i2);
        self.ignition_progress.swap(i1, i2);
        self.heat_release.swap(i1, i2);
    }
}
