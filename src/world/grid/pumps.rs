//! Pumps: moving gas and liquid.

use super::*;

impl Grid {
    // ---------------------------------------------------------------
    // Pump: an active block injecting velocity into neighbouring gas/liquid
    // ---------------------------------------------------------------

    pub fn step_pumps(&mut self) {
        // Gas velocity injected by the pump every tick.
        // 30 m/s > damping threshold (DAMPING=0.97 → terminal velocity = 30/(60·0.03) = 16.7 m/s)
        // Enough to keep a steady flow even against wall resistance.
        const PUMP_GAS_V: f32 = 30.0;
        /// Fraction of gas moved from inlet to outlet every tick (compression).
        const PUMP_GAS_FRACTION_PER_TICK: f32 = 0.05;

        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.material[i] != Material::Pump { continue; }
                let dir = self.fuel_fraction[i].round() as u8;
                let (dvx, dvy, ddx, ddy): (f32, f32, isize, isize) = match dir {
                    0 => ( PUMP_GAS_V,  0.0,  1,  0),
                    1 => (-PUMP_GAS_V,  0.0, -1,  0),
                    2 => ( 0.0,  PUMP_GAS_V,  0,  1),
                    _ => ( 0.0, -PUMP_GAS_V,  0, -1),
                };
                let (xi, yi) = (x as isize, y as isize);

                // Apply velocity to ALL neighbouring gas cells (not only those in the pump
                // direction): pressure spreads in every direction.
                for (nx, ny) in [(xi-1,yi),(xi+1,yi),(xi,yi-1),(xi,yi+1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height { continue; }
                    let n_i = self.idx(nx as usize, ny as usize);
                    if properties(self.material[n_i]).is_gas {
                        self.set_cell_face_velocity(nx as usize, ny as usize, dvx, dvy);
                    }
                }

                // Real compression: the pump moves MOLES from the cell behind it (suction)
                // to the cell in front of it (delivery), not just velocity. This is what lets
                // it build real overpressure in a closed tank, and one pumping the other way
                // (sucking from a closed chamber) acts as a local vacuum pump, lowering the
                // pressure and the boiling point there.
                let (intake_x, intake_y) = (xi - ddx, yi - ddy);
                let (outlet_x, outlet_y) = (xi + ddx, yi + ddy);
                let in_bounds = |x: isize, y: isize| {
                    x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height
                };
                if in_bounds(intake_x, intake_y) && in_bounds(outlet_x, outlet_y) {
                    let intake_i = self.idx(intake_x as usize, intake_y as usize);
                    let outlet_i = self.idx(outlet_x as usize, outlet_y as usize);
                    if properties(self.material[intake_i]).is_gas
                        && properties(self.material[outlet_i]).is_gas
                    {
                        self.move_gas(intake_i, outlet_i, PUMP_GAS_FRACTION_PER_TICK);
                    }
                }

                // For liquid: direct CA push. If the cell in the pump direction is liquid,
                // move it further (1 CA step per tick).
                let nx_pump = xi + ddx;
                let ny_pump = yi + ddy;
                if nx_pump >= 0 && ny_pump >= 0 && (nx_pump as usize) < self.width && (ny_pump as usize) < self.height {
                    let n_i = self.idx(nx_pump as usize, ny_pump as usize);
                    let nm = self.material[n_i];
                    if crate::materials::is_liquid(nm) {
                        let target_x = nx_pump + ddx;
                        let target_y = ny_pump + ddy;
                        if target_x >= 0 && target_y >= 0 && (target_x as usize) < self.width && (target_y as usize) < self.height {
                            let t_i = self.idx(target_x as usize, target_y as usize);
                            if properties(self.material[t_i]).is_gas {
                                self.swap_all(nx_pump, ny_pump, target_x, target_y);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Set the direction of a pump or check valve (0=right 1=left 2=down 3=up).
    pub fn set_pump_direction(&mut self, x: usize, y: usize, dir: u8) {
        if matches!(self.material_at(x, y), Material::Pump | Material::CheckValve | Material::CheckValveOpen) {
            self.wake_cell(x, y);
            let i = self.idx(x, y);
            self.fuel_fraction[i] = dir as f32;
        }
    }
}
