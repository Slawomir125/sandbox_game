//! FallingBody: falling bodies (translation only).

use super::*;

impl Grid {
    /// Creates a new, active `FallingBody` from the list of cells supplied by the UI
    /// (the drawing buffer with the "gravity" checkbox on; collecting clicks into
    /// the buffer is the UI phase, outside this module's scope, see the comment in
    /// `simulation::falling_body`). `anchor_x`/`anchor_y` is the initial anchor
    /// position IN CELLS.
    ///
    /// Returns `false` (and does nothing) when `cells` is empty, exceeds
    /// `MAX_FALLING_BODY_CELLS`, or the limit of simultaneous bodies
    /// (`MAX_FALLING_BODIES`) is already reached; see TODO, "Limits".
    pub fn spawn_falling_body(
        &mut self,
        anchor_x: f32,
        anchor_y: f32,
        cells: Vec<FallingBodyCellSpec>,
    ) -> bool {
        if cells.is_empty() || cells.len() > MAX_FALLING_BODY_CELLS {
            return false;
        }
        if self.falling_bodies.len() >= MAX_FALLING_BODIES {
            return false;
        }
        let body = FallingBody::new(anchor_x, anchor_y, cells);
        // We write the cells into the grid RIGHT AWAY (see the architecture in
        // simulation::falling_body); without it the first tick would find the body
        // "invisible" until its own step_falling_bodies call.
        self.write_falling_body_cells(&body, &[]);
        self.falling_bodies.push(body);
        true
    }

    /// How many active (not yet petrified) bodies, for tests/UI.
    #[allow(dead_code)]
    pub fn falling_body_count(&self) -> usize {
        self.falling_bodies.len()
    }

    /// A body (or the liquid it displaced) occupies a cell: its gas is pushed into
    /// the neighbouring gas, it does not vanish.
    pub(super) fn falling_body_write_cell(&mut self, x: usize, y: usize, m: Material, temperature: f32, fuel_fraction: f32) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        let have = species::total_density(&self.gas[i]);
        if have > 0.0 && !self.push_gas_out(i) {
            self.exchange_with_open_neighbors(i, -have);
        }
        self.material[i] = m;
        self.temperature[i] = temperature;
        self.fuel_fraction[i] = fuel_fraction;
        self.gas[i] = species::NO_GAS;
    }

    /// A body frees a cell: empty for now, with no gas; after the body is written at
    /// its new place, gas from the neighbours fills it (`write_falling_body_cells`).
    pub(super) fn falling_body_clear_cell(&mut self, x: usize, y: usize) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.material[i] = Material::Empty;
        self.temperature[i] = AMBIENT_TEMPERATURE;
        self.fuel_fraction[i] = 0.0;
        self.gas[i] = species::NO_GAS;
    }

    /// Indices of the grid cells occupied by the body at its CURRENT (rounded down)
    /// position, with the body cell parameters.
    fn falling_body_footprint<'a>(&self, body: &'a FallingBody) -> impl Iterator<Item = (usize, &'a FallingBodyCellSpec)> + 'a {
        let (w, h) = (self.width as isize, self.height as isize);
        let ax = body.pos_x.floor() as isize;
        let ay = body.pos_y.floor() as isize;
        body.cells.iter().filter_map(move |cell| {
            let (wx, wy) = (ax + cell.dx as isize, ay + cell.dy as isize);
            // Outside the grid: the collision with Wall should have ruled this out earlier.
            (wx >= 0 && wy >= 0 && wx < w && wy < h).then(|| ((wy * w + wx) as usize, cell))
        })
    }

    /// Writes ALL body cells into the grid at its CURRENT position + wakes the
    /// relevant chunks. `vacated`: cells freed in this move
    /// (`clear_falling_body_cells`); those outside the new imprint are first filled
    /// by gas from the neighbours, then the body pushes the gas out of the cells it
    /// occupies (gas mass conserved). Does not check collisions: the caller
    /// (spawn/step) is responsible for the target cells being free.
    pub(super) fn write_falling_body_cells(&mut self, body: &FallingBody, vacated: &[usize]) {
        let footprint: Vec<(usize, FallingBodyCellSpec)> = self.falling_body_footprint(body).map(|(i, c)| (i, *c)).collect();
        for &i in vacated {
            // (Displaced liquid may already have taken the freed cell.)
            if self.material[i] == Material::Empty && !footprint.iter().any(|&(j, _)| j == i) {
                self.fill_to_neighbour_density(i);
            }
        }
        for (i, cell) in footprint {
            self.falling_body_write_cell(i % self.width, i / self.width, cell.material, cell.temperature, cell.fuel_fraction);
        }
    }

    /// Clears ALL body cells from the grid (sets them to Empty) at its CURRENT
    /// position; called BEFORE a move attempt, so the collision test does not see
    /// the body's own old cells as an obstacle (TODO: "skipping cells belonging to
    /// the same object").
    /// Returns the freed cells (to fill with gas after the body is written).
    pub(super) fn clear_falling_body_cells(&mut self, body: &FallingBody) -> Vec<usize> {
        let cells: Vec<usize> = self.falling_body_footprint(body).map(|(i, _)| i).collect();
        for &i in &cells {
            self.falling_body_clear_cell(i % self.width, i / self.width);
        }
        cells
    }

    /// Would ALL body cells fit in the world at anchor (ax, ay)? Liquid is
    /// "permeable" (the body displaces it, see TODO "Entering water"); anything else
    /// but Empty blocks. Call ONLY when this body's own cells are already cleared
    /// from the grid (see `clear_falling_body_cells`), otherwise the body would
    /// collide with itself.
    pub(super) fn falling_body_fits_at(&self, body: &FallingBody, ax: isize, ay: isize) -> bool {
        for cell in &body.cells {
            let wx = ax + cell.dx as isize;
            let wy = ay + cell.dy as isize;
            let m = self.material_i(wx, wy); // Wall outside the grid: blocks correctly
            let displaceable = m == Material::Empty
                || crate::materials::is_liquid(m);
            if !displaceable {
                return false;
            }
        }
        true
    }

    /// Moves the body anchor along ONE axis, cell by cell, up to `target` or the
    /// first collision (TODO: "per-axis collision test (X, Y separately)").
    /// `fixed_other`: the current INTEGER position on the other axis, held constant
    /// for the whole call; implements "X first, then Y", not diagonal motion in one
    /// step. Returns (new_position, blocked).
    pub(super) fn falling_body_step_axis(
        &self,
        body: &FallingBody,
        current: f32,
        target: f32,
        fixed_other: isize,
        is_x_axis: bool,
    ) -> (f32, bool) {
        let start_i = current.floor() as isize;
        let target_i = target.floor() as isize;
        if target_i == start_i {
            return (target, false); // the same cell step: just the fraction, no collision test
        }
        let step = if target_i > start_i { 1 } else { -1 };
        let mut cur_i = start_i;
        loop {
            if cur_i == target_i {
                return (target, false);
            }
            let next_i = cur_i + step;
            let (ax, ay) = if is_x_axis { (next_i, fixed_other) } else { (fixed_other, next_i) };
            if !self.falling_body_fits_at(body, ax, ay) {
                return (cur_i as f32, true); // blocked: we stay at the last free integer position
            }
            cur_i = next_i;
        }
    }

    /// See `step_falling_bodies`: called AFTER the move, BEFORE writing the body's
    /// new cells, so it still sees the real contents of the target cells. TODO:
    /// "Entering water: remove covered Water cells, slightly disturb the neighbours
    /// (random shift into empty spots)".
    pub(super) fn falling_body_displace_liquid(&mut self, body: &FallingBody) {
        let ax = body.pos_x.floor() as isize;
        let ay = body.pos_y.floor() as isize;
        const NEIGHBORS: [(isize, isize); 8] =
            [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
        for cell in &body.cells {
            let wx = ax + cell.dx as isize;
            let wy = ay + cell.dy as isize;
            if wx < 0 || wy < 0 || wx as usize >= self.width || wy as usize >= self.height {
                continue;
            }
            let m = self.material_i(wx, wy);
            if !crate::materials::is_liquid(m) {
                continue;
            }
            let displaced_temp = self.temperature[self.idx(wx as usize, wy as usize)];
            // The nearest free (Empty) neighbour within radius 1: a simple, deterministic
            // walk instead of an RNG (Grid does not hold a random number generator as a
            // field yet). If densely packed liquid leaves no free spot, this one cell of
            // mass simply vanishes; an acceptable simplification (the TODO talks about a
            // "slight disturbance", not strict mass conservation).
            for (ddx, ddy) in NEIGHBORS {
                let nx = wx + ddx;
                let ny = wy + ddy;
                if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                    continue;
                }
                if self.material_i(nx, ny) == Material::Empty {
                    self.falling_body_write_cell(nx as usize, ny as usize, m, displaced_temp, 0.0);
                    break;
                }
            }
        }
    }

    /// Phase 1 (TODO): integrates gravity + motion of all active `FallingBody`s,
    /// handles entering water and petrification at rest.
    /// PLACE IN THE GAME LOOP: before `step_gravity_liquid`/`step_gravity_solid`, so
    /// that `falling_body_mask` is current when those steps run, and so water
    /// displaced this tick can start spreading in the same tick.
    pub fn step_falling_bodies(&mut self, dt: f32) {
        self.falling_body_mask.iter_mut().for_each(|b| *b = false);
        if self.falling_bodies.is_empty() {
            return;
        }

        let mut bodies = std::mem::take(&mut self.falling_bodies);
        let mut still_falling = Vec::with_capacity(bodies.len());

        for mut body in bodies.drain(..) {
            let vacated = self.clear_falling_body_cells(&body);

            body.vel_y += self.gravity_m_s2 * dt;
            if body.vel_y > TERMINAL_VELOCITY_M_S {
                body.vel_y = TERMINAL_VELOCITY_M_S;
            } else if body.vel_y < -TERMINAL_VELOCITY_M_S {
                body.vel_y = -TERMINAL_VELOCITY_M_S;
            }

            // Normal force: if the body has support directly below it RIGHT NOW, gravity is
            // cancelled immediately. Without it vel_y would grow forever, and its effect on
            // the position would show only lazily, when the fractional part of the position
            // finally crossed a cell boundary (see `falling_body_step_axis`, the "same cell
            // step" branch). That gave a sawtooth velocity trace: it grew until the
            // boundary was crossed, then reset to zero and the cycle started over;
            // `rest_ticks` never reached `REST_TICKS`, because the velocity in a given tick
            // was almost always above `REST_SPEED_M_S`, even though the body visually stood
            // still. Checking support BEFORE integrating the position removes the effect at
            // its source instead of patching the symptom.
            let cur_ax = body.pos_x.floor() as isize;
            let cur_ay = body.pos_y.floor() as isize;
            if body.vel_y >= 0.0 && !self.falling_body_fits_at(&body, cur_ax, cur_ay + 1) {
                body.vel_y = 0.0;
            }

            let cell_size = heat::CELL_SIZE_M;
            let target_x = body.pos_x + body.vel_x * dt / cell_size;
            let (new_pos_x, blocked_x) =
                self.falling_body_step_axis(&body, body.pos_x, target_x, cur_ay, true);
            body.pos_x = new_pos_x;
            if blocked_x { body.vel_x = 0.0; }
            let new_ax = body.pos_x.floor() as isize;

            let target_y = body.pos_y + body.vel_y * dt / cell_size;
            let (new_pos_y, blocked_y) =
                self.falling_body_step_axis(&body, body.pos_y, target_y, new_ax, false);
            body.pos_y = new_pos_y;
            if blocked_y { body.vel_y = 0.0; }

            self.falling_body_displace_liquid(&body);
            self.write_falling_body_cells(&body, &vacated);

            let ax = body.pos_x.floor() as isize;
            let ay = body.pos_y.floor() as isize;
            for cell in &body.cells {
                let wx = ax + cell.dx as isize;
                let wy = ay + cell.dy as isize;
                if wx >= 0 && wy >= 0 && (wx as usize) < self.width && (wy as usize) < self.height {
                    let i = self.idx(wx as usize, wy as usize);
                    self.falling_body_mask[i] = true;
                }
            }

            let speed = (body.vel_x * body.vel_x + body.vel_y * body.vel_y).sqrt();
            if speed < REST_SPEED_M_S {
                body.rest_ticks += 1;
            } else {
                body.rest_ticks = 0;
            }

            if body.rest_ticks < REST_TICKS {
                still_falling.push(body);
            }
            // Petrification (rest_ticks >= REST_TICKS): the cells are ALREADY in
            // grid.material (written above), nothing more to do except stop tracking the
            // body. Its falling_body_mask goes back to `false` from the next tick
            // (recomputed from scratch at the start of this function), so
            // step_cell_solid/step_cell_liquid take over those cells right away if the
            // material qualifies.
        }

        self.falling_bodies = still_falling;
    }

    // ── Faza 2 (TODO): RotatingBody — swobodna rotacja ──────────────────
}
