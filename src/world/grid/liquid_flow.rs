//! Pressure-driven liquid flow and displacement of liquid by bodies.
//!
//! Liquid is incompressible and moves by a cellular automaton (gravity), but
//! that way it does not feel gas pressure by itself. Here, for each connected
//! liquid reservoir (liquid + open valves as connectors), we compute at every
//! liquid–gas boundary the pressure reduced to a common level:
//! p_ref = p_gas − ρ·g·y. At equilibrium p_ref is equal everywhere
//! (communicating vessels, also under different gas pressures); a difference
//! moves liquid from the boundary with the highest p_ref (the gas pushes, e.g. a
//! pressurised tank, a high surface) to the one with the lowest (underpressure,
//! a low empty spot). The target's gas cell moves to the source's place (the
//! bubble returns to the surface); the mass of both fluids is conserved.
//!
//! Valves: a closed one blocks, an open one connects both ways, a check valve
//! only in its direction (for liquid it acts like a reed valve: the flow itself
//! opens it, so the direction matters, not the open state).

use super::*;
use std::collections::VecDeque;

/// Max liquid cell transfers per reservoir per tick (≈ flow resistance).
const MAX_TRANSFERS_PER_TICK: usize = 12;
/// Reservoirs larger than this (cells) are skipped (search cost).
const MAX_REGION_CELLS: usize = 12_000;
/// Vapour pressure above cold water [Pa]; gas thinner than this (a void about
/// to be flooded by liquid) is not an evaporation target.
pub const CAVITATION_PRESSURE_PA: f64 = 2_300.0;
/// Number of gas cells over which gas displaced by liquid (or drawn in to replace
/// liquid) is spread.
const SPREAD_CELLS: usize = 16;

fn is_valve_cell(m: Material) -> bool {
    matches!(m, Material::ValveOpen | Material::CheckValve | Material::CheckValveOpen)
}

impl Grid {
    pub(super) fn cell_body_masked(&self, i: usize) -> bool {
        self.rotating_body_mask[i] || self.falling_body_mask[i]
    }

    /// Whether liquid can pass from cell `a` to the neighbouring `b` (step (dx, dy)).
    /// Check valve cells pass only in their direction.
    fn liquid_step_allowed(&self, a: usize, b: usize, dx: isize, dy: isize) -> bool {
        for c in [a, b] {
            if matches!(self.material[c], Material::CheckValve | Material::CheckValveOpen) {
                let dir = self.fuel_fraction[c].round().clamp(0.0, 3.0) as u8;
                if super::check_valves::direction_offset(dir) != (dx, dy) {
                    return false;
                }
            }
        }
        true
    }

    /// A node liquid of a given kind flows through: that liquid or an open valve /
    /// check valve (a connector). A body blocks.
    fn liquid_passable(&self, i: usize, liquid: Material) -> bool {
        if self.cell_body_masked(i) {
            return false;
        }
        let m = self.material[i];
        m == liquid || is_valve_cell(m)
    }

    pub(super) fn neighbors4(&self, i: usize) -> impl Iterator<Item = (usize, isize, isize)> + '_ {
        let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
        let (w, h) = (self.width as isize, self.height as isize);
        [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)].into_iter().filter_map(move |(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            (nx >= 0 && ny >= 0 && nx < w && ny < h).then(|| ((ny * w + nx) as usize, dx, dy))
        })
    }

    /// A gas cell liquid can flow into (not a valve, not under a body).
    fn liquid_target_gas(&self, i: usize) -> bool {
        let m = self.material[i];
        properties(m).is_gas && !is_valve_cell(m) && !self.cell_body_masked(i) && self.gas_open(i)
    }

    /// Pressure reduced to level y = 0 for a boundary in gas cell `g`.
    fn liquid_p_ref(&self, g: usize, rho: f64) -> f64 {
        let y = (g / self.width) as f64;
        self.pressure[g] as f64 - rho * self.gravity_m_s2 as f64 * y * heat::CELL_SIZE_M as f64
    }

    /// Hole: a void left by liquid that a body has already moved out of; a liquid target.
    pub(super) fn is_hole(&self, i: usize) -> bool {
        self.material[i] == Material::BodyVoid && !self.cell_body_masked(i)
    }

    /// A target liquid can flow into: gas (see `liquid_target_gas`) or a hole.
    fn liquid_target(&self, i: usize) -> bool {
        self.liquid_target_gas(i) || self.is_hole(i)
    }

    /// Target p_ref: a hole has vapour pressure (cavitation: it sucks liquid).
    fn target_p_ref(&self, t: usize, rho: f64) -> f64 {
        if self.is_hole(t) {
            let y = (t / self.width) as f64;
            CAVITATION_PRESSURE_PA - rho * self.gravity_m_s2 as f64 * y * heat::CELL_SIZE_M as f64
        } else {
            self.liquid_p_ref(t, rho)
        }
    }

    /// Liquid reservoirs (liquid cells + valve connectors) in the processed area;
    /// too large ones skipped.
    fn liquid_regions(&self) -> Vec<(Material, Vec<usize>)> {
        let n = self.width * self.height;
        let mut seen = vec![false; n];
        let mut out = Vec::new();
        for seed in 0..n {
            if seen[seed] || !self.process_mask[seed] {
                continue;
            }
            let liquid = self.material[seed];
            if !is_liquid(liquid) || self.cell_body_masked(seed) {
                continue;
            }
            let mut region = vec![seed];
            seen[seed] = true;
            let mut k = 0;
            let mut too_big = false;
            while k < region.len() {
                let i = region[k];
                k += 1;
                for (nb, _, _) in self.neighbors4(i) {
                    if !seen[nb] && self.liquid_passable(nb, liquid) {
                        seen[nb] = true;
                        region.push(nb);
                    }
                }
                if region.len() > MAX_REGION_CELLS {
                    too_big = true;
                    break;
                }
            }
            if !too_big {
                out.push((liquid, region));
            }
        }
        out
    }

    /// Called once per tick, after the liquid automaton.
    pub fn step_liquid_pressure_flow(&mut self) {
        for v in self.liquid_pending_chunks.iter_mut() {
            *v = false;
        }
        let regions = self.refresh_liquid_refs();
        for (liquid, region) in regions {
            let mut moved = 0;
            while moved < MAX_TRANSFERS_PER_TICK && self.liquid_transfer_once(&region, liquid) {
                moved += 1;
            }
            if moved == MAX_TRANSFERS_PER_TICK {
                // More left to transfer: the reservoir's chunks do not go to sleep (liquid at
                // rest alone looks inactive).
                for &i in &region {
                    let c = self.chunk_of(i % self.width, i / self.width);
                    self.liquid_pending_chunks[c] = true;
                }
            }
        }
        // Fresh hydrostatics for the forces on bodies in the next tick.
        self.refresh_liquid_refs();
    }

    /// One liquid cell transfer in reservoir `region` (if there is a pressure
    /// difference). Returns whether anything was moved.
    fn liquid_transfer_once(&mut self, region: &[usize], liquid: Material) -> bool {
        let rho = properties(liquid).density as f64;
        let cs = heat::CELL_SIZE_M as f64;
        let g = self.gravity_m_s2 as f64;
        // Boundaries: (liquid, gas, p_ref).
        let mut sources: Vec<(usize, usize, f64)> = Vec::new();
        let mut min_ref = f64::MAX;
        let mut targets = 0usize;
        for &i in region {
            if self.material[i] != liquid {
                continue;
            }
            for (nb, _, _) in self.neighbors4(i) {
                if self.liquid_target_gas(nb) {
                    let r = self.liquid_p_ref(nb, rho);
                    sources.push((i, nb, r));
                    min_ref = min_ref.min(r);
                    targets += 1;
                } else if self.is_hole(nb) {
                    min_ref = min_ref.min(self.target_p_ref(nb, rho));
                    targets += 1;
                }
            }
        }
        if sources.is_empty() || targets < 2 {
            return false;
        }
        let threshold = 1.5 * rho * g * cs;
        sources.sort_by(|a, b| b.2.total_cmp(&a.2));
        if sources[0].2 - min_ref <= threshold {
            return false;
        }
        // Sources from the strongest pusher: a directed search from the liquid cell at
        // the source to the weakest reachable target. A source lying in an already
        // searched part (the same part of the system behind valves) is skipped; later
        // attempts check other sections.
        let mut covered: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut tried = 0;
        for &(src_liq, _src_gas, src_ref) in &sources {
            if src_ref - min_ref <= threshold || tried >= 8 {
                break;
            }
            if covered.contains(&src_liq) {
                continue;
            }
            tried += 1;
            let (best, visited) = self.liquid_best_target(src_liq, liquid, rho);
            if let Some((dst_gas, extra)) = best {
                let d_ref = self.target_p_ref(dst_gas, rho);
                if src_ref - d_ref > threshold + extra {
                    self.move_liquid_cell(src_liq, dst_gas);
                    return true;
                }
            }
            covered.extend(visited);
        }
        false
    }

    /// Directed BFS from liquid cell `from`: the weakest (lowest p_ref) reachable
    /// gas target. Returns (target, extra threshold: opening check valves on the way).
    fn liquid_best_target(&self, from: usize, liquid: Material, rho: f64) -> (Option<(usize, f64)>, Vec<usize>) {
        let mut seen = std::collections::HashMap::new();
        let mut q = VecDeque::new();
        seen.insert(from, false);
        q.push_back(from);
        let mut best: Option<(usize, f64, bool)> = None;
        while let Some(i) = q.pop_front() {
            let via_check = seen[&i];
            for (nb, dx, dy) in self.neighbors4(i) {
                if !self.liquid_step_allowed(i, nb, dx, dy) {
                    continue;
                }
                // Target: gas next to liquid (not next to the valve itself: liquid flows into
                // gas from a liquid cell or from a valve outlet).
                if nb != from && self.liquid_target(nb) {
                    let r = self.target_p_ref(nb, rho);
                    if best.is_none_or(|(_, br, _)| r < br) {
                        best = Some((nb, r, via_check));
                    }
                    continue;
                }
                if seen.contains_key(&nb) || !self.liquid_passable(nb, liquid) {
                    continue;
                }
                let check = via_check || matches!(self.material[nb], Material::CheckValve | Material::CheckValveOpen);
                seen.insert(nb, check);
                q.push_back(nb);
                if seen.len() > MAX_REGION_CELLS {
                    break;
                }
            }
        }
        let best = best.map(|(t, _, via)| (t, if via { super::check_valves::CHECK_VALVE_CRACK_PA as f64 } else { 0.0 }));
        (best, seen.into_keys().collect())
    }

    /// Liquid from cell `liq` into gas cell `gas`; the target's gas goes to the
    /// liquid's place (a bubble). Both cells woken, the target's faces zeroed.
    fn move_liquid_cell(&mut self, liq: usize, gas: usize) {
        let (lx, ly) = ((liq % self.width) as isize, (liq / self.width) as isize);
        let (gx, gy) = ((gas % self.width) as isize, (gas / self.width) as isize);
        if self.is_hole(gas) {
            // Hole flooded with liquid; at the source's place (next to gas): gas.
            self.material[gas] = self.material[liq];
            self.temperature[gas] = self.temperature[liq];
            self.fuel_fraction[gas] = self.fuel_fraction[liq];
            self.composition[gas] = self.composition[liq];
            self.material[liq] = Material::Empty;
            self.fuel_fraction[liq] = 0.0;
            self.composition[liq] = crate::materials::composition::EMPTY_COMPOSITION;
            self.gas[liq] = species::NO_GAS;
        } else {
            self.swap_all(lx, ly, gx, gy);
        }
        self.set_cell_face_velocity(gx as usize, gy as usize, 0.0, 0.0);
        self.phi_prev[liq] = 1.0 - self.body_fraction[liq];
        // The place freed by the liquid is filled by gas from the neighbourhood (which
        // expands), not a moved void: vacuum next to pressurised gas gave a violent
        // inflow with overshoot in the solver. Gas is drawn from a dozen or so of the
        // nearest cells (not only the neighbours, which got momentary underpressure
        // next to bodies).
        let near = self.gas_neighbourhood(liq, SPREAD_CELLS);
        if !near.is_empty() {
            let rho_ref = near.iter().map(|&n| self.cell_gas_density(n)).sum::<f64>() / near.len() as f64;
            let have = species::total_density(&self.gas[liq]);
            if rho_ref > have {
                if have <= 0.0 {
                    self.temperature[liq] = self.temperature[near[0]];
                }
                let stored: f64 = near.iter().map(|&n| species::total_density(&self.gas[n])).sum();
                if stored > 0.0 {
                    let frac = ((rho_ref - have) / stored).min(0.5) as f32;
                    for &n in &near {
                        self.move_gas(n, liq, frac);
                        self.pressure[n] = self.cell_gas_pressure(n) as f32;
                    }
                }
            }
            self.pressure[liq] = self.cell_gas_pressure(liq) as f32;
            self.pressure_solved[liq] = self.pressure[liq];
        }
        self.wake_cell(lx as usize, ly as usize);
        self.wake_cell(gx as usize, gy as usize);
    }

    /// Vacuum next to gas: a gas cell with (almost) no mass whose open neighbours
    /// have normal density; left behind by liquid and bodies (uncoverings, cell
    /// swaps). For the solver it is a pressure jump to zero, and the violent inflow
    /// overshot (single cells ~40 kg/m³, tens of MPa). In reality gas fills it at
    /// once, so it gets gas from a dozen or so of the nearest cells (ambient density
    /// × open volume).
    pub(super) fn fill_vacuum_cells(&mut self) {
        let n = self.width * self.height;
        // Candidates (an almost empty gas cell) are searched in parallel: a typical
        // scene has none, and a full scan cost ~1 ms per substep. The condition is
        // checked again below, on the current state.
        let me = &*self;
        // Density (NaN: a cell closed to gas) once per cell.
        let dens: Vec<f64> = (0..n).into_par_iter().map(|i| if me.gas_open(i) { species::total_density(&me.gas[i]) } else { f64::NAN }).collect();
        let is_vacuum = |i: usize| -> bool {
            if dens[i].is_nan() || !me.process_mask[i] {
                return false;
            }
            let have = dens[i];
            let phi = me.cell_phi(i) as f64;
            let (mut sum, mut cnt) = (0.0f64, 0usize);
            for (nb, _, _) in me.neighbors4(i) {
                if !dens[nb].is_nan() {
                    sum += dens[nb] / me.cell_phi(nb) as f64;
                    cnt += 1;
                }
            }
            cnt > 0 && have < 0.05 * phi * sum / cnt as f64
        };
        let candidates: Vec<usize> = (0..n).into_par_iter().filter(|&i| is_vacuum(i)).collect();
        for i in candidates {
            if !self.gas_open(i) {
                continue;
            }
            let have = species::total_density(&self.gas[i]);
            let phi = self.cell_phi(i) as f64;
            let (mut sum, mut cnt) = (0.0f64, 0usize);
            for (nb, _, _) in self.neighbors4(i) {
                if self.gas_open(nb) {
                    sum += species::total_density(&self.gas[nb]) / self.cell_phi(nb) as f64;
                    cnt += 1;
                }
            }
            if cnt == 0 || have >= 0.05 * phi * sum / cnt as f64 {
                continue;
            }
            // Next to a body underpressure is physical (piston suction: the solver computes
            // it from the volume change φ − φ_prev); filling with gas leaking through cut
            // cells weakened the pumps.
            if self.body_fraction[i] > 0.0 || self.neighbors4(i).any(|(nb, _, _)| self.body_fraction[nb] > 0.0) {
                continue;
            }
            let near = self.gas_neighbourhood(i, SPREAD_CELLS);
            if near.is_empty() {
                continue;
            }
            let rho_ref = near.iter().map(|&k| species::total_density(&self.gas[k]) / self.cell_phi(k) as f64).sum::<f64>() / near.len() as f64;
            let stored: f64 = near.iter().map(|&k| species::total_density(&self.gas[k])).sum();
            if stored <= 0.0 {
                continue;
            }
            if have <= 0.0 {
                self.temperature[i] = self.temperature[near[0]];
            }
            let frac = ((rho_ref * phi - have) / stored).clamp(0.0, 0.5) as f32;
            for &k in &near {
                self.move_gas(k, i, frac);
                self.pressure[k] = self.cell_gas_pressure(k) as f32;
            }
            self.phi_prev[i] = self.cell_phi(i);
            self.pressure[i] = self.cell_gas_pressure(i) as f32;
            self.pressure_solved[i] = self.pressure[i];
        }
    }

    /// Gas from a cell being flooded by liquid into the one neighbour best connected
    /// to the rest of the gas (most open neighbours; on a tie, upwards). Returns
    /// false when the gas has no outlet (the cell cannot be a target).
    pub(super) fn push_gas_out(&mut self, t: usize) -> bool {
        if self.gas_outlet(t).is_none() {
            return false;
        }
        // Spread over the nearest gas neighbourhood: pushed into one neighbour it gave
        // a momentary ~2 bar next to a body (force kicks).
        let near = self.gas_neighbourhood(t, SPREAD_CELLS);
        let k = near.len();
        for (c, &n) in near.iter().enumerate() {
            let rem = 1.0 - c as f32 / k as f32;
            self.move_gas(t, n, (1.0 / k as f32 / rem.max(1e-6)).min(1.0));
        }
        self.gas[t] = species::NO_GAS;
        // Pressure right away (not only after the gas step): further displacements in
        // the same substep see the compressed pocket and pick another target; otherwise
        // a small pocket collapsed into one cell (tens of bar).
        for &n in &near {
            self.pressure[n] = self.cell_gas_pressure(n) as f32;
        }
        true
    }

    /// Up to `max` nearest gas cells connected to cell `t` (BFS over open gas,
    /// without cells under a body and valves; without `t` itself).
    fn gas_neighbourhood(&self, t: usize, max: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut q = VecDeque::new();
        seen.insert(t);
        q.push_back(t);
        while let Some(c) = q.pop_front() {
            for (nb, _, _) in self.neighbors4(c) {
                if seen.contains(&nb) || !self.gas_open(nb) || self.cell_body_masked(nb) || is_valve_cell(self.material[nb]) {
                    continue;
                }
                seen.insert(nb);
                out.push(nb);
                if out.len() >= max {
                    return out;
                }
                q.push_back(nb);
            }
        }
        out
    }

    fn gas_outlet(&self, t: usize) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (nb, _dx, dy) in self.neighbors4(t) {
            if !self.gas_open(nb) || self.cell_body_masked(nb) || is_valve_cell(self.material[nb]) {
                continue;
            }
            let conn = self.neighbors4(nb).filter(|&(m, _, _)| m != t && self.gas_open(m)).count() * 2 + usize::from(dy < 0);
            if best.is_none_or(|(_, c)| conn > c) {
                best = Some((nb, conn));
            }
        }
        best.map(|(n, _)| n)
    }

    /// A body has taken liquid cell `i`: the liquid moves (through liquid and
    /// valves, following their direction) to a hole, first one from the same move
    /// (`holes`, flowing around), and when none is in range, to the nearest gas
    /// with an outlet. The cell becomes a void (`BodyVoid`). Returns false on a
    /// hydraulic lock (the liquid stays under the body).
    pub(super) fn displace_liquid_from(&mut self, i: usize, holes: &mut std::collections::HashSet<usize>) -> bool {
        let liquid = self.material[i];
        let rho = properties(liquid).density as f64;
        let mut seen = std::collections::HashSet::new();
        let mut q = VecDeque::new();
        seen.insert(i);
        q.push_back(i);
        let (mut hole_any, mut gas_t) = (None, None);
        let mut target = None;
        'bfs: while let Some(c) = q.pop_front() {
            for (nb, dx, dy) in self.neighbors4(c) {
                if !self.liquid_step_allowed(c, nb, dx, dy) || seen.contains(&nb) {
                    continue;
                }
                if self.is_hole(nb) {
                    if holes.contains(&nb) {
                        target = Some(nb);
                        break 'bfs;
                    }
                    hole_any.get_or_insert(nb);
                    continue;
                }
                if self.liquid_target_gas(nb) {
                    // Liquid goes where it is easiest: the lowest p_ref (the free surface), not the
                    // nearest gas; a small pocket trapped next to a body would be compressed forever.
                    let r = self.liquid_p_ref(nb, rho);
                    if gas_t.is_none_or(|(_, br)| r < br) && self.gas_outlet(nb).is_some() {
                        gas_t = Some((nb, r));
                    }
                    continue;
                }
                if !(self.liquid_passable(nb, liquid) || self.material[nb] == liquid) {
                    continue;
                }
                seen.insert(nb);
                q.push_back(nb);
                if seen.len() > MAX_REGION_CELLS {
                    break 'bfs;
                }
            }
        }
        let Some(t) = target.or(hole_any).or(gas_t.map(|(n, _)| n)) else { return false };
        holes.remove(&t);
        let (tx, ty) = (t % self.width, t / self.width);
        if !self.is_hole(t) && !self.push_gas_out(t) {
            return false;
        }
        self.material[t] = liquid;
        self.temperature[t] = self.temperature[i];
        self.fuel_fraction[t] = self.fuel_fraction[i];
        self.composition[t] = self.composition[i];
        self.gas[t] = species::NO_GAS;
        self.pressure[t] = 0.0;
        self.pressure_solved[t] = 0.0;
        self.set_cell_face_velocity(tx, ty, 0.0, 0.0);
        self.wake_cell(tx, ty);
        self.material[i] = Material::BodyVoid;
        self.fuel_fraction[i] = 0.0;
        self.composition[i] = crate::materials::composition::EMPTY_COMPOSITION;
        self.gas[i] = species::NO_GAS;
        self.pressure[i] = 0.0;
        self.pressure_solved[i] = 0.0;
        self.wake_cell(i % self.width, i / self.width);
        true
    }

    /// Hole `h` behind a body is flooded at once with liquid from the nearest free
    /// surface connected by liquid (water flows in behind an emerging body, the
    /// surface drops). Returns false when the liquid has no access; then it is a
    /// real void (cavitation, piston suction).
    pub(super) fn fill_hole_from_surface(&mut self, h: usize) -> bool {
        let Some(liquid) = self.neighbors4(h).map(|(n, _, _)| self.material[n]).find(|&m| is_liquid(m)) else { return false };
        let rho = properties(liquid).density as f64;
        let mut seen = std::collections::HashSet::new();
        let mut q = VecDeque::new();
        seen.insert(h);
        q.push_back(h);
        let mut source = None;
        'bfs: while let Some(c) = q.pop_front() {
            for (nb, dx, dy) in self.neighbors4(c) {
                // Liquid flows nb → c (backwards along the search direction).
                if seen.contains(&nb) || !self.liquid_step_allowed(nb, c, -dx, -dy) || !self.liquid_passable(nb, liquid) {
                    continue;
                }
                seen.insert(nb);
                if self.material[nb] == liquid {
                    // Source: liquid next to gas (gas takes its place) that pushes harder than the
                    // void sucks.
                    let gas = self.neighbors4(nb).map(|(g, _, _)| g).find(|&g| self.liquid_target_gas(g));
                    if let Some(g) = gas {
                        if self.liquid_p_ref(g, rho) > self.target_p_ref(h, rho) {
                            source = Some(nb);
                            break 'bfs;
                        }
                    }
                }
                q.push_back(nb);
                if seen.len() > MAX_REGION_CELLS {
                    break 'bfs;
                }
            }
        }
        let Some(src) = source else { return false };
        self.move_liquid_cell(src, h);
        true
    }

    /// Hydrostatics: p_ref of each reservoir and the gas pressure above it (medians
    /// of the gas boundaries; boundaries next to bodies skipped if there are others,
    /// since next to a moving body the gas has momentary spikes), and for each body
    /// touching liquid: (p_ref, density, gas p) of that liquid; voids under a body
    /// get the pressure of the surrounding liquid.
    pub(super) fn refresh_liquid_refs(&mut self) -> Vec<(Material, Vec<usize>)> {
        let n = self.width * self.height;
        if self.liquid_ref.len() != n {
            self.liquid_ref = vec![f32::NAN; n];
            self.liquid_gas_p = vec![f32::NAN; n];
        }
        for v in self.liquid_ref.iter_mut() {
            *v = f32::NAN;
        }
        let regions = self.liquid_regions();
        // Liquid level only from boundaries with large gas areas: a small pocket next to
        // a body (compressed or expanded by the body's motion) gave a group of water a
        // pressure of 10–40 bar.
        // Bodies wet in the previous refresh (dry ones, e.g. engine pistons in gas
        // only, cost no search).
        let wet: Vec<usize> = (0..self.rotating_bodies.len()).filter(|&b| self.body_liquid.get(b).is_some_and(|l| l.0.is_finite())).collect();
        let pockets = if wet.is_empty() { vec![0u8; n] } else { self.small_gas_pockets(&wet) };
        // Hydrostatics only for supported liquid: a liquid cell with gas below falls (a
        // stream from a gutter), so it is not part of the reservoir's surface, and its
        // sides inflated the p_ref median of the water in the scoop it falls into. The
        // reservoir is split into groups connected without such cells.
        let mut in_region = vec![false; n];
        let mut done = vec![false; n];
        for (liquid, region) in &regions {
            let rho = properties(*liquid).density as f64;
            let falling = |g: &Self, i: usize| g.material[i] == *liquid && i + g.width < n && g.liquid_target_gas(i + g.width);
            for &i in region {
                in_region[i] = true;
            }
            for &start in region {
                if done[start] || falling(self, start) {
                    continue;
                }
                let mut group = vec![start];
                done[start] = true;
                let mut k = 0;
                while k < group.len() {
                    let c = group[k];
                    k += 1;
                    for (nb, _, _) in self.neighbors4(c) {
                        if in_region[nb] && !done[nb] && !falling(self, nb) {
                            done[nb] = true;
                            group.push(nb);
                        }
                    }
                }
                // Boundaries in three classes: away from bodies, next to a body in a clean cell,
                // in a cell cut by a body (gas there is sometimes momentarily compressed); the
                // first non-empty one is taken.
                let mut tiers: [(Vec<f64>, Vec<f64>); 3] = Default::default();
                for &i in &group {
                    if self.material[i] != *liquid {
                        continue;
                    }
                    for (nb, _, _) in self.neighbors4(i) {
                        if self.liquid_target_gas(nb) && pockets[nb] != 2 {
                            let tier = if self.body_fraction[nb] > 0.0 {
                                2
                            } else if self.neighbors4(nb).any(|(m, _, _)| self.body_fraction[m] > 0.0) {
                                1
                            } else {
                                0
                            };
                            tiers[tier].0.push(self.liquid_p_ref(nb, rho));
                            tiers[tier].1.push(self.pressure[nb] as f64);
                        }
                    }
                }
                let k = (0..3).find(|&k| !tiers[k].0.is_empty()).unwrap_or(0);
                let (mut refs, mut gas_p) = std::mem::take(&mut tiers[k]);
                let median = |v: &mut Vec<f64>| -> f32 {
                    if v.is_empty() {
                        return f32::NAN;
                    }
                    let mid = v.len() / 2;
                    v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                    v[mid] as f32
                };
                let (r, pg) = (median(&mut refs), median(&mut gas_p));
                for &i in &group {
                    self.liquid_ref[i] = r;
                    self.liquid_gas_p[i] = pg;
                }
            }
            for &i in region {
                in_region[i] = false;
            }
        }
        let nb_bodies = self.rotating_bodies.len();
        let mut acc = vec![(0.0f64, 0.0f64, 0.0f64, 0usize); nb_bodies];
        for k in 0..self.body_cells_touched.len() {
            let i = self.body_cells_touched[k];
            let b = self.body_owner[i];
            if !self.rotating_body_mask[i] || b < 0 || b as usize >= nb_bodies {
                continue;
            }
            for (nb, _, _) in self.neighbors4(i) {
                let m = self.material[nb];
                if is_liquid(m) && !self.cell_body_masked(nb) && self.liquid_ref[nb].is_finite() {
                    let a = &mut acc[b as usize];
                    a.0 += self.liquid_ref[nb] as f64;
                    a.1 += properties(m).density as f64;
                    a.2 += self.liquid_gas_p[nb] as f64;
                    a.3 += 1;
                }
            }
        }
        self.body_liquid = acc
            .iter()
            .map(|&(r, rho, pg, c)| if c > 0 { ((r / c as f64) as f32, (rho / c as f64) as f32, (pg / c as f64) as f32) } else { (f32::NAN, 0.0, 0.0) })
            .collect();
        regions
    }
}
