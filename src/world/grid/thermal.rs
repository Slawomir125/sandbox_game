//! Heat conduction, combustion (solid fuels and vapours in gas), radiation.

use super::*;
use crate::simulation::combustion::{GasFuel, GAS_FUELS};

/// Turbulent Prandtl number (heat conduction by eddies).
const TURBULENT_PRANDTL: f64 = 0.85;

/// Heat transfer coefficient in nucleate boiling [W/(m²·K)], orders of magnitude
/// more than conduction through the liquid alone.
fn boiling_htc(m: Material) -> f64 {
    match m {
        Material::Water => 5_000.0,
        Material::Gasoline | Material::Diesel => 2_000.0,
        Material::LiquidNitrogen => 1_500.0,
        _ => 0.0,
    }
}

/// Thermal conductivity of air as a function of temperature [W/(m·K)] (power-law
/// fit to tables, 200–2000 K).
fn air_conductivity(t: f64) -> f64 {
    0.0257 * (t.max(50.0) / 293.15).powf(0.8)
}

/// Heat step profile [ns]: body→grid, diffusion, grid→body, solid combustion, gas combustion.
pub(crate) static HEAT_NS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

impl Grid {
    #[allow(dead_code)] // the full heat step at once (tests)
    pub fn step_heat_and_combustion(&mut self, dt: f32) {
        self.step_heat_conduction(dt);
        self.step_all_combustion(dt);
    }

    /// Heat conduction with exchange with bodies. Slow compared to gas (explicit
    /// scheme with a stability limit), so in `Grid::step` once per tick, not in
    /// every body substep.
    pub(super) fn step_heat_conduction(&mut self, dt: f32) {
        let mut t = std::time::Instant::now();
        let mut lap = |k: usize| {
            let now = std::time::Instant::now();
            HEAT_NS[k].fetch_add((now - t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            t = now;
        };
        self.body_temps_to_grid();
        lap(0);
        self.diffuse_temperature(dt);
        lap(1);
        self.grid_temps_to_bodies();
        lap(2);
    }

    /// Solid and gas combustion (in every substep: spark and valves).
    pub(super) fn step_all_combustion(&mut self, dt: f32) {
        for (hr, &p) in self.heat_release.iter_mut().zip(&self.process_mask) {
            if p {
                *hr = 0.0;
            }
        }
        let mut t = std::time::Instant::now();
        let mut lap = |k: usize| {
            let now = std::time::Instant::now();
            HEAT_NS[k].fetch_add((now - t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            t = now;
        };
        self.step_combustion(dt);
        lap(3);
        self.step_gas_combustion(dt);
        lap(4);
    }

    /// Cell heat capacity [J/K].
    pub(super) fn cell_heat_capacity(&self, i: usize) -> f64 {
        let v = combustion::CELL_VOLUME_M3 as f64;
        let m = self.material[i];
        if self.rotating_body_mask[i] {
            let p = properties(self.body_material_at_cell(i).unwrap_or(Material::Wall));
            return p.density as f64 * p.specific_heat as f64 * v;
        }
        let p = properties(m);
        if p.is_gas {
            (species::heat_capacity_cv(&self.gas[i], self.temperature[i] as f64) * v).max(1e-6)
        } else if is_liquid(m) {
            p.density as f64 * p.specific_heat as f64 * v * (self.fuel_fraction[i] as f64).clamp(0.01, 1.0)
        } else {
            p.density as f64 * p.specific_heat as f64 * v
        }
    }

    /// Cell conductivity [W/(m·K)]; for gas molecular + turbulent.
    fn cell_conductivity(&self, i: usize) -> f64 {
        if self.rotating_body_mask[i] {
            return properties(self.body_material_at_cell(i).unwrap_or(Material::Wall)).thermal_conductivity as f64;
        }
        let m = self.material[i];
        let p = properties(m);
        if p.is_gas {
            let t = self.temperature[i] as f64;
            let nu_t = if self.process_mask[i] { self.pressure_scratch.nu_t[i] as f64 } else { 0.0 };
            let cp_vol = species::heat_capacity_cp(&self.gas[i], t);
            air_conductivity(t) + cp_vol * nu_t / TURBULENT_PRANDTL
        } else {
            p.thermal_conductivity as f64
        }
    }

    /// (capacity, conductivity, boiling point or NaN): like `cell_heat_capacity` +
    /// `cell_conductivity` + `liquid_boiling_point`, but for gas in one pass over
    /// the species.
    fn cell_thermal_props(&self, i: usize) -> (f64, f64, f64) {
        if !self.rotating_body_mask[i] && properties(self.material[i]).is_gas {
            let v = combustion::CELL_VOLUME_M3 as f64;
            let t = self.temperature[i] as f64;
            let (cv, cp_vol) = species::heat_capacities(&self.gas[i], t);
            let nu_t = if self.process_mask[i] { self.pressure_scratch.nu_t[i] as f64 } else { 0.0 };
            return ((cv * v).max(1e-6), air_conductivity(t) + cp_vol * nu_t / TURBULENT_PRANDTL, f64::NAN);
        }
        (self.cell_heat_capacity(i), self.cell_conductivity(i), self.liquid_boiling_point(i).unwrap_or(f64::NAN))
    }

    /// Conduction records for the card (`TransportInput::heat`): per cell (T or −1:
    /// from the gas state, capacity, conductivity, boiling T or −1, boiling htc);
    /// needs a fresh `body_temps_to_grid`. Gas in an open cell: capacity −1 (the
    /// card computes it from the composition). Properties only for processed cells,
    /// as in `diffuse_temperature`.
    pub(super) fn gpu_heat_records(&self) -> Vec<[f32; 5]> {
        let (w, h) = (self.width, self.height);
        let og = &self.open_gas_scratch;
        let mut body_t = vec![false; w * h];
        for &i in &self.body_temp_cells {
            body_t[i] = true;
        }
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                // The card takes an open cell's T from the gas state after transport (−1),
                // unless the CPU writes a body's T into it (`body_temps_to_grid`).
                let t = if og[i] && !body_t[i] { -1.0 } else { self.temperature[i] };
                if og[i] && !self.rotating_body_mask[i] && properties(self.material[i]).is_gas {
                    return [t, -1.0, 0.0, -1.0, 0.0];
                }
                let (x, y) = (i % w, i / w);
                let near = self.process_mask[i]
                    || (x > 0 && self.process_mask[i - 1])
                    || (x + 1 < w && self.process_mask[i + 1])
                    || (y > 0 && self.process_mask[i - w])
                    || (y + 1 < h && self.process_mask[i + w]);
                if !near {
                    return [t, 1.0, 0.0, -1.0, 0.0];
                }
                let (c, k, boil) = self.cell_thermal_props(i);
                let (boil, htc) = if boil.is_nan() { (-1.0, 0.0) } else { (boil as f32, boiling_htc(self.material[i]) as f32) };
                [t, c as f32, k as f32, boil, htc]
            })
            .collect()
    }

    /// Boiling point of the liquid in a cell at the row's ambient pressure (for
    /// switching to the boiling coefficient).
    fn liquid_boiling_point(&self, i: usize) -> Option<f64> {
        if !is_liquid(self.material[i]) {
            return None;
        }
        let p = self.local_headspace_pressure_pa(i) as f64;
        self.liquid_boiling_point_at(i, p)
    }

    /// Heat conduction between neighbouring cells (explicit scheme, conserves
    /// energy: face conductivity is symmetric).
    pub(super) fn diffuse_temperature(&mut self, dt: f32) {
        let w = self.width;
        let h = self.height;
        let dx = heat::CELL_SIZE_M as f64;
        let dtd = dt as f64;
        // Cell properties (capacity, conductivity, boiling point) computed ONCE per
        // cell; previously each cell also computed them for its 4 neighbours (5× the
        // same work, including sums over 12 species).
        let n = w * h;
        let mut props = std::mem::take(&mut self.heat_props_scratch);
        props.resize(n, (0.0, 0.0, f64::NAN));
        {
            let this = &*self;
            props.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                for (x, pr) in row.iter_mut().enumerate() {
                    let i = y * w + x;
                    let near = this.process_mask[i]
                        || (x > 0 && this.process_mask[i - 1])
                        || (x + 1 < w && this.process_mask[i + 1])
                        || (y > 0 && this.process_mask[i - w])
                        || (y + 1 < h && this.process_mask[i + w]);
                    if near {
                        *pr = this.cell_thermal_props(i);
                    }
                }
            });
        }
        let mut out = std::mem::take(&mut self.temp_scratch);
        let this = &*self;
        let props_ref = &props;
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let t_self = this.temperature[i];
                *o = t_self;
                if !this.process_mask[i] {
                    continue;
                }
                let (c_i, k_i, boil_raw) = props_ref[i];
                let boil_i = (!boil_raw.is_nan()).then_some(boil_raw);
                let mut flux = 0.0f64;
                for (nx, ny) in [(x as isize - 1, y as isize), (x as isize + 1, y as isize), (x as isize, y as isize - 1), (x as isize, y as isize + 1)] {
                    let outside = nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h;
                    if outside && this.world_boundary == WorldBoundary::Sealed {
                        continue; // a sealed world boundary conducts no heat
                    }
                    let (t_n, k_n, c_n, boil_n, m_n) =
                        if outside {
                            // Outside the world: ambient air (a reservoir).
                            (AMBIENT_TEMPERATURE as f64, air_conductivity(AMBIENT_TEMPERATURE as f64), f64::INFINITY, None, Material::Empty)
                        } else {
                            let n = ny as usize * w + nx as usize;
                            let (c_n, k_n, b_n) = props_ref[n];
                            (this.temperature[n] as f64, k_n, c_n, (!b_n.is_nan()).then_some(b_n), this.material[n])
                        };
                    let ts = t_self as f64;
                    let mut g = heat::harmonic_mean(k_i as f32, k_n as f32) as f64 * dx;
                    // Boiling: liquid at the boiling point, warmer neighbour.
                    if let Some(tb) = boil_i {
                        if ts >= tb - 0.5 && t_n > ts {
                            g = g.max(boiling_htc(this.material[i]) * dx * dx);
                        }
                    }
                    if let Some(tb) = boil_n {
                        if t_n >= tb - 0.5 && ts > t_n {
                            g = g.max(boiling_htc(m_n) * dx * dx);
                        }
                    }
                    // Stability of the explicit scheme (symmetric, so energy is still conserved).
                    g = g.min(0.2 * c_i.min(c_n) / dtd);
                    flux += g * (t_n - ts);
                }
                *o = (t_self as f64 + dtd * flux / c_i) as f32;
            }
        });
        self.temp_scratch = std::mem::replace(&mut self.temperature, out);
        self.heat_props_scratch = props;
    }

    /// Combustion of solid fuels (wood, coal, plastic) with oxygen from the
    /// neighbouring gas, gunpowder detonation, cooling of burning fuel by water.
    /// Liquid fuels burn as vapour in the gas (`step_gas_combustion`).
    pub(super) fn step_combustion(&mut self, dt: f32) {
        // Extinction computed from the O₂ mass FRACTION (concentration), not density:
        // hot gas next to a flame is several times thinner.
        let extinguish_o2_fraction =
            (species::AIR_MASS_FRACTION_O2 as f32) * combustion::OXYGEN_EXTINGUISH_FRACTION;
        let flame_t = self.flame_target_k;

        // ── Water cools a burning solid ──────────────────────────────────
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] || self.material[i] != Material::Water {
                    continue;
                }
                let (xi, yi) = (x as isize, y as isize);
                for (nx, ny) in [(xi - 1, yi), (xi + 1, yi), (xi, yi - 1), (xi, yi + 1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                        continue;
                    }
                    let n_i = self.idx(nx as usize, ny as usize);
                    let m = self.material[n_i];
                    if properties(m).flammable && !is_liquid(m) && self.fuel_fraction[n_i] > 0.0 {
                        let water_hc = properties(Material::Water).specific_heat
                            * properties(Material::Water).density
                            * combustion::CELL_VOLUME_M3;
                        let fuel_hc = properties(m).specific_heat * properties(m).density * combustion::CELL_VOLUME_M3;
                        let quench_power = 3000.0; // W: water boiling on a hot surface
                        let energy = quench_power * dt;
                        let max_cool = fuel_hc * (self.temperature[n_i] - AMBIENT_TEMPERATURE);
                        let actual = energy.min(max_cool).max(0.0);
                        if fuel_hc > 0.0 {
                            self.temperature[n_i] -= actual / fuel_hc;
                        }
                        if water_hc > 0.0 {
                            self.temperature[i] += actual / water_hc;
                        }
                    }
                }
            }
        }

        // ── Solid fuels and gunpowder ────────────────────────────────────
        let mut detonations: Vec<(isize, isize, f32, f32)> = Vec::new();
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] {
                    continue;
                }
                let m = self.material[i];
                let fuel_props = properties(m);
                if !fuel_props.flammable || is_liquid(m) || self.fuel_fraction[i] <= 0.0 {
                    continue;
                }
                if self.temperature[i] < fuel_props.ignition_temperature {
                    continue;
                }
                let fuel_cell_mass = fuel_props.density * combustion::CELL_VOLUME_M3;

                if m == Material::Gunpowder {
                    // Gunpowder contains its own oxidiser: the whole mass reacts at once.
                    // ~43% of the mass becomes gas (CO₂, N₂), the rest is solid residue.
                    let burned = self.fuel_fraction[i] * fuel_cell_mass;
                    let energy = burned * fuel_props.fuel_energy_density;
                    self.temperature[i] = self.temperature[i].max(1500.0);
                    self.fuel_fraction[i] = 0.0;
                    self.material[i] = Material::Ash;
                    detonations.push((x as isize, y as isize, energy, burned * 0.43));
                    continue;
                }

                let kinetic_max_kg = fuel_cell_mass / combustion::KINETIC_MAX_BURN_SECONDS * dt;
                let (xi, yi) = (x as isize, y as isize);
                // Oxygen taken along 4 axes up to O2_INTAKE_RADIUS_CELLS, up to the first
                // obstacle.
                const MAX_INTAKE: usize = 4 * 2;
                let mut air_neighbors = [usize::MAX; MAX_INTAKE];
                let mut n_air = 0usize;
                let mut available_o2_mass = 0.0f32;
                let mut best_o2 = 0.0f32;
                let r = combustion::O2_INTAKE_RADIUS_CELLS;
                'intake: for &(ddx, ddy) in &[(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    for step in 1..=r {
                        let (nx, ny) = (xi + (ddx * step) as isize, yi + (ddy * step) as isize);
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                            break;
                        }
                        let n_i = self.idx(nx as usize, ny as usize);
                        if !self.gas_open(n_i) {
                            break;
                        }
                        let o2 = self.gas[n_i][Species::O2 as usize];
                        available_o2_mass += o2 * combustion::CELL_VOLUME_M3;
                        best_o2 = best_o2.max(species::mass_fraction(&self.gas[n_i], Species::O2) as f32);
                        if n_air >= MAX_INTAKE {
                            break 'intake;
                        }
                        air_neighbors[n_air] = n_i;
                        n_air += 1;
                    }
                }
                if n_air == 0 || best_o2 < extinguish_o2_fraction {
                    continue;
                }
                let o2_lim = available_o2_mass / fuel_props.oxygen_required_per_kg_fuel.max(1e-6);
                let fuel_available_kg = self.fuel_fraction[i] * fuel_cell_mass;
                let fuel_burned = kinetic_max_kg.min(o2_lim).min(fuel_available_kg).max(0.0);
                if fuel_burned <= 0.0 {
                    continue;
                }
                // Mass: fuel + O₂ → CO₂ + H₂O + soot (into the gas). Soot carbon does not
                // oxidise in the flame: less O₂ and CO₂ (it burns out later in hot gas,
                // `react_gas_cell`).
                let co2_fraction = combustion::co2_mass_fraction_of_products(m);
                let full_o2 = fuel_burned * fuel_props.oxygen_required_per_kg_fuel;
                let full_products = fuel_burned + full_o2;
                let soot_kg = (fuel_burned * combustion::soot_yield_of_solid(m)).min(full_products * co2_fraction * 12.0 / 44.0);
                let o2_consumed = full_o2 - soot_kg * 32.0 / 12.0;
                let co2_kg = full_products * co2_fraction - soot_kg * 44.0 / 12.0;
                let h2o_kg = full_products * (1.0 - co2_fraction);
                let share = 1.0 / n_air as f32;
                let v = combustion::CELL_VOLUME_M3;
                // Oxygen equally from the neighbours; what a neighbour lacks, the others give
                // (clipping to the content without redistributing the rest took less than the
                // products count, so the gas gained mass). Combustion is limited by `o2_lim`,
                // so there is enough oxygen in total.
                let mut takes = [0.0f32; MAX_INTAKE];
                let mut need = o2_consumed / v;
                for _ in 0..n_air {
                    let open_n = (0..n_air).filter(|&k| self.gas[air_neighbors[k]][Species::O2 as usize] - takes[k] > 0.0).count();
                    if need <= 0.0 || open_n == 0 {
                        break;
                    }
                    let per = need / open_n as f32;
                    for k in 0..n_air {
                        let left = self.gas[air_neighbors[k]][Species::O2 as usize] - takes[k];
                        if left > 0.0 {
                            let t = per.min(left);
                            takes[k] += t;
                            need -= t;
                        }
                    }
                }
                for (k, &n_i) in air_neighbors[..n_air].iter().enumerate() {
                    let g = &mut self.gas[n_i];
                    let take = takes[k];
                    g[Species::O2 as usize] -= take;
                    g[Species::CO2 as usize] += co2_kg * share / v;
                    g[Species::H2O as usize] += h2o_kg * share / v;
                    g[Species::Soot as usize] += soot_kg * share / v;
                }
                // Energy: most is released in the flame (in the gas); without the heat of
                // combustion of the carbon that became soot.
                let heat_j = fuel_burned * fuel_props.fuel_energy_density - soot_kg * combustion::SOOT_LHV as f32;
                let to_gas = heat_j * combustion::FLAME_HEAT_FRACTION_TO_GAS;
                for &n_i in &air_neighbors[..n_air] {
                    self.add_gas_energy(n_i, (to_gas * share) as f64);
                    self.heat_release[n_i] += to_gas * share / (v * dt);
                }
                let hc = fuel_cell_mass * fuel_props.specific_heat;
                let delta_t = (heat_j - to_gas) / hc.max(1.0);
                self.temperature[i] = heat::apply_combustion_heating(self.temperature[i], delta_t, flame_t);
                self.fuel_fraction[i] -= fuel_burned / fuel_cell_mass;
                if self.fuel_fraction[i] <= 0.0 {
                    self.fuel_fraction[i] = 0.0;
                    self.material[i] = Material::Ash;
                    self.temperature[i] = self.temperature[i].max(400.0);
                }
            }
        }

        for (sx, sy, energy, gas_kg) in detonations {
            self.release_detonation_gas(sx, sy, gas_kg);
            self.inject_blast(sx, sy, 3, energy);
        }
    }

    /// Gaseous detonation products (CO₂ ~60%, N₂ ~40%) spread in the gas around.
    fn release_detonation_gas(&mut self, cx: isize, cy: isize, gas_kg: f32) {
        let radius = 3isize;
        let mut cells = Vec::new();
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let (x, y) = (cx + dx, cy + dy);
                if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
                    continue;
                }
                let i = self.idx(x as usize, y as usize);
                if self.gas_open(i) {
                    cells.push(i);
                }
            }
        }
        if cells.is_empty() {
            return;
        }
        let per = gas_kg as f64 / cells.len() as f64;
        for i in cells {
            let t = self.temperature[i] as f64;
            self.add_species_mass(i, Species::CO2, per * 0.6, t, 0.0);
            self.add_species_mass(i, Species::N2, per * 0.4, t, 0.0);
        }
    }

    /// Combustion of fuel vapours in gas: Westbrook–Dryer kinetics (with chemistry
    /// substeps), auto-ignition via the Livengood–Wu integral, soot oxidation.
    /// Each cell independently (in parallel).
    pub(super) fn step_gas_combustion(&mut self, dt: f32) {
        let pm = &self.process_mask;
        let material = &self.material;
        let rotating = &self.rotating_body_mask;
        let dtd = dt as f64;
        self.gas
            .par_iter_mut()
            .zip(self.temperature.par_iter_mut())
            .zip(self.ignition_progress.par_iter_mut())
            .zip(self.heat_release.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((g, t), ign), hr))| {
                if !pm[i] {
                    return;
                }
                if !properties(material[i]).is_gas || rotating[i] {
                    *hr = 0.0;
                    *ign = 0.0;
                    return;
                }
                let q = react_gas_cell(g, t, ign, dtd);
                // Heat from solid fuels (step_combustion, same tick) is already in `hr`; we
                // add to it.
                *hr += (q / dtd) as f32;
            });
    }

    /// Thermal radiation (Stefan–Boltzmann) from hot cells to solids and liquids
    /// within range (gas is transparent; it emits only thanks to CO₂/H₂O/soot).
    /// Intensity falls as 1/r².
    pub fn step_radiation(&mut self, dt: f32) {
        let sigma = heat::SIGMA as f64;
        let thresh = heat::RADIATION_THRESHOLD_K;
        let dx = heat::CELL_SIZE_M as f64;
        let range = heat::RADIATION_MAX_RANGE_CELLS;
        let dtd = dt as f64;
        self.body_temps_to_grid();
        // Once per step: which cells are gas (transparent) and the in-range offsets
        // with 1/r² falloff, for the loop over a hot cell's neighbours.
        let gas_open: Vec<bool> = (0..self.width * self.height).into_par_iter().map(|i| self.gas_open(i)).collect();
        let offsets: Vec<(isize, isize, f64)> = (-range..=range)
            .flat_map(|dy| (-range..=range).map(move |dx| (dx, dy)))
            .filter(|&(dx, dy)| (dx, dy) != (0, 0) && dx * dx + dy * dy <= range * range)
            .map(|(dx, dy)| {
                let d2 = (dx * dx + dy * dy) as f64;
                (dx as isize, dy as isize, if d2 > 1.0 { 1.0 / d2 } else { 1.0 })
            })
            .collect();

        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] || self.temperature[i] < thresh {
                    continue;
                }
                let eps_hot = if gas_open[i] {
                    let g = &self.gas[i];
                    let products = g[Species::CO2 as usize] + g[Species::H2O as usize];
                    let base = if products > 0.01 { 0.05 } else { 0.0 };
                    (base + 200.0 * g[Species::Soot as usize] as f64).min(0.3)
                } else {
                    heat::RADIATION_EMISSIVITY as f64
                };
                if eps_hot <= 0.0 {
                    continue;
                }
                let c_hot = self.cell_heat_capacity(i);
                let (xi, yi) = (x as isize, y as isize);
                for &(dx_off, dy, falloff) in &offsets {
                    let (nx, ny) = (xi + dx_off, yi + dy);
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                        continue;
                    }
                    let n_i = self.idx(nx as usize, ny as usize);
                    if gas_open[n_i] {
                        continue; // gas does not absorb
                    }
                    let t_hot = self.temperature[i] as f64;
                    let t_cold = self.temperature[n_i] as f64;
                    if t_cold >= t_hot {
                        continue;
                    }
                    let q = eps_hot * heat::RADIATION_EMISSIVITY as f64 * sigma * (t_hot.powi(4) - t_cold.powi(4));
                    let energy = q * dx * dx * dtd * falloff;
                    let c_cold = self.cell_heat_capacity(n_i);
                    // We do not go past temperature equalisation.
                    let max_e = (t_hot - t_cold) * c_hot * c_cold / (c_hot + c_cold);
                    let e = energy.min(max_e);
                    self.temperature[n_i] += (e / c_cold) as f32;
                    self.temperature[i] -= (e / c_hot) as f32;
                }
            }
        }
        self.grid_temps_to_bodies();
    }
}

/// Reactions in one gas cell; returns the released heat [J/m³].
pub(super) fn react_gas_cell(g: &mut GasState, t: &mut f32, ign: &mut f32, dt: f64) -> f64 {
    let o2 = g[Species::O2 as usize];
    let has_fuel = GAS_FUELS.iter().any(|f| g[f.vapor as usize] > 1e-7);
    let has_soot = g[Species::Soot as usize] > 0.0;
    if !(has_fuel && o2 > 1e-7) && !(has_soot && o2 > 1e-7 && *t > 1300.0) {
        if !has_fuel {
            *ign = 0.0;
        }
        return 0.0;
    }
    let mut tk = *t as f64;

    // Livengood–Wu integral (pre-ignition chemistry).
    if has_fuel {
        if tk > combustion::AUTOIGNITION_MIN_T_K {
            let p = species::pressure(g, tk);
            let n_tot = species::molar_concentration(g).max(1e-12);
            let mut tau_min = f64::INFINITY;
            for f in GAS_FUELS {
                let x = g[f.vapor as usize] as f64 / species::props(f.vapor).molar_mass / n_tot;
                if x > 1e-3 {
                    tau_min = tau_min.min(f.ignition_delay.tau(p, tk));
                }
            }
            if tau_min.is_finite() {
                *ign = (*ign as f64 + dt / tau_min).min(2.0) as f32;
            }
        } else if *ign < 1.0 {
            // Pre-ignition chemistry decays in cold gas; an ignition already started
            // (spark, ≥1) continues while there is fuel.
            *ign = 0.0;
        }
    }

    let active = tk >= combustion::FLAME_REACTION_T_K || *ign >= 1.0;
    let mut q_total = 0.0f64;
    if active && has_fuel {
        let mut rem = dt;
        let max_it = 64;
        for it in 0..max_it {
            if rem <= 0.0 {
                break;
            }
            let rates = wd_rates(g, tk);
            let o2_rate: f64 = GAS_FUELS.iter().zip(rates.iter()).map(|(f, r)| r * f.o2_per_kg).sum();
            let q_rate: f64 = GAS_FUELS.iter().zip(rates.iter()).map(|(f, r)| r * f.lhv).sum();
            if q_rate <= 0.0 {
                break;
            }
            let mut h = rem;
            for (f, r) in GAS_FUELS.iter().zip(rates.iter()) {
                if *r > 0.0 {
                    h = h.min(0.25 * g[f.vapor as usize] as f64 / r);
                }
            }
            if o2_rate > 0.0 {
                h = h.min(0.25 * g[Species::O2 as usize] as f64 / o2_rate);
            }
            let cv = species::heat_capacity_cv(g, tk).max(1e-9);
            h = h.min(150.0 * cv / q_rate);
            // Substep count limit: the rest is split evenly.
            h = h.max(rem / (max_it - it) as f64);
            let e0 = species::internal_energy(g, tk);
            let q = apply_reaction(g, &rates, h);
            q_total += q;
            tk = species::temperature_from_energy(g, e0 + q).max(1.0);
            rem -= h;
        }
    }

    // Soot oxidation in hot gas with oxygen.
    if g[Species::Soot as usize] > 0.0 && tk > 1300.0 && g[Species::O2 as usize] > 0.0 {
        let e0 = species::internal_energy(g, tk);
        let soot = g[Species::Soot as usize] as f64;
        let mut ds = soot * (20.0 * dt).min(1.0);
        ds = ds.min(g[Species::O2 as usize] as f64 * 12.0 / 32.0);
        g[Species::Soot as usize] = (soot - ds) as f32;
        g[Species::O2 as usize] -= (ds * 32.0 / 12.0) as f32;
        g[Species::CO2 as usize] += (ds * 44.0 / 12.0) as f32;
        let q = ds * combustion::SOOT_LHV;
        q_total += q;
        tk = species::temperature_from_energy(g, e0 + q).max(1.0);
    }
    *t = tk as f32;
    q_total
}

/// Reaction rates [kg of fuel/(m³·s)] for each gaseous fuel.
fn wd_rates(g: &GasState, t: f64) -> [f64; 3] {
    let mut out = [0.0; 3];
    let c_o2 = g[Species::O2 as usize] as f64 / species::props(Species::O2).molar_mass * 1e-6;
    if c_o2 <= 0.0 {
        return out;
    }
    for (k, f) in GAS_FUELS.iter().enumerate() {
        let rho_f = g[f.vapor as usize] as f64;
        if rho_f <= 0.0 {
            continue;
        }
        let m_f = species::props(f.vapor).molar_mass;
        let c_f = rho_f / m_f * 1e-6;
        let k_arr = f.wd_a * (-f.wd_ea_j_mol / (species::R_UNIVERSAL * t)).exp();
        let omega_mol = k_arr * c_f.powf(f.wd_fuel_exp) * c_o2.powf(f.wd_o2_exp);
        out[k] = omega_mol * m_f * 1e6;
    }
    out
}

/// Runs the reactions for time h; returns the released heat [J/m³].
fn apply_reaction(g: &mut GasState, rates: &[f64; 3], h: f64) -> f64 {
    let mut dm = [0.0f64; 3];
    let mut o2_need = 0.0;
    for (k, f) in GAS_FUELS.iter().enumerate() {
        dm[k] = (rates[k] * h).min(g[f.vapor as usize] as f64);
        o2_need += dm[k] * f.o2_per_kg;
    }
    let o2 = g[Species::O2 as usize] as f64;
    if o2_need > o2 && o2_need > 0.0 {
        let s = o2 / o2_need;
        for d in dm.iter_mut() {
            *d *= s;
        }
    }
    let mut q = 0.0;
    for (k, f) in GAS_FUELS.iter().enumerate() {
        let d = dm[k];
        if d <= 0.0 {
            continue;
        }
        q += burn_fuel(g, f, d);
    }
    q
}

fn burn_fuel(g: &mut GasState, f: &GasFuel, d: f64) -> f64 {
    let soot = d * f.soot_yield;
    let o2_used = d * f.o2_per_kg - soot * 32.0 / 12.0;
    let co2 = d * f.co2_per_kg - soot * 44.0 / 12.0;
    g[f.vapor as usize] = (g[f.vapor as usize] as f64 - d).max(0.0) as f32;
    g[Species::O2 as usize] = (g[Species::O2 as usize] as f64 - o2_used).max(0.0) as f32;
    g[Species::CO2 as usize] += co2 as f32;
    g[Species::H2O as usize] += (d * f.h2o_per_kg) as f32;
    g[Species::Soot as usize] += soot as f32;
    d * f.lhv - soot * combustion::SOOT_LHV
}
