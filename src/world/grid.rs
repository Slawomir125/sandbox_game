//! World grid: state of all cells (SoA) + tracking of active chunks.
//! Physics lives in the submodules (`thermal`, `fluid`, `phase`, `cellular`, …),
//! each as a separate `impl Grid` block.

use crate::materials::composition::{self, Composition, SubstanceId, EMPTY_COMPOSITION};
use crate::materials::{is_liquid, properties, Material, AMBIENT_TEMPERATURE};
use crate::simulation::automation::{Actuator, AutomationRule, Sensor};
use crate::simulation::falling_body::{
    FallingBody, FallingBodyCellSpec, MAX_FALLING_BODIES, MAX_FALLING_BODY_CELLS,
    REST_SPEED_M_S, REST_TICKS, TERMINAL_VELOCITY_M_S,
};
use crate::simulation::joints::Joint;
use crate::simulation::rotating_body::{
    RotatingBody, RotatingBodyCell, RotatingBodyCellSpec, MAX_ROTATING_BODIES, MAX_ROTATING_BODY_CELLS,
    RESTITUTION, SLEEP_ANGULAR_SPEED_RAD_S, SLEEP_LINEAR_SPEED_M_S, SLEEP_TICKS,
};
use crate::simulation::species::{self, GasState, Species};
use crate::simulation::{combustion, heat, pressure};
use rayon::prelude::*;
use ledger::Stage;

mod thermal;
mod fluid;
mod phase;
mod cellular;
mod falling;
mod rotating;
mod joint_solver;
mod pumps;
pub mod check_valves;
mod liquid_flow;
mod automation_step;
mod render;
mod sanitize;
mod ledger;
pub use render::ViewMode;
mod scene_io;
#[cfg(test)]
mod tests;

/// Roadmap step 9: "dirty chunks". The world is split into squares of this
/// size; a physics tick processes ONLY the chunks where something is actually
/// happening (plus a 1-chunk halo ring around them, so diffusion/advection can
/// correctly "enter" a neighbouring calm area). 32 cells is a deliberate safety
/// margin: the maximum advection by the velocity field at MAX_SPEED_M_S=50 and
/// SIM_DT=1/60 gives ~17 cells/tick in the extreme case (right after a shock
/// wave); 32 > 17 with headroom, so bilinear sampling never reaches outside the
/// area processed this tick.
const CHUNK_SIZE: usize = 32;

pub struct Grid {
    pub width: usize,
    pub height: usize,
    material: Vec<Material>,
    temperature: Vec<f32>,
    temp_scratch: Vec<f32>,
    /// Thermal properties of cells computed once per diffusion step.
    heat_props_scratch: Vec<(f64, f64, f64)>,
    /// Fraction of remaining fuel (0..1), only for Material::Wood.
    fuel_fraction: Vec<f32>,
    /// J: latent heat accumulated while ice melts.
    latent_energy_buffer: Vec<f32>,
    /// Water/ethanol liquid composition (mass fractions), meaningful only for
    /// Material::Water. For other materials: EMPTY_COMPOSITION.
    composition: Vec<Composition>,
    /// Livengood–Wu integral of the fuel vapour auto-ignition delay (≥1 → ignition).
    ignition_progress: Vec<f32>,
    /// Power released by combustion in a gas cell in the last tick [W/m³] (flame
    /// rendering, diagnostics).
    heat_release: Vec<f32>,
    /// Automation rules (step 8): sensor -> threshold -> actuator.
    automation_rules: Vec<AutomationRule>,
    /// Activity state of each rule in the previous tick (signal edges).
    automation_prev: Vec<bool>,
    /// Gas composition: partial densities of the species [kg/m³] (see
    /// `simulation::species`). Non-zero only in gas cells.
    gas: Vec<GasState>,
    /// Gas velocity on vertical faces (x axis), (width+1)×height [m/s].
    face_u: Vec<f32>,
    /// Gas velocity on horizontal faces (y axis, +y down), width×(height+1).
    face_v: Vec<f32>,
    face_u_scratch: Vec<f32>,
    face_v_scratch: Vec<f32>,
    /// Absolute pressure of gas cells [Pa] (from the equation of state, after the
    /// last gas step): diagnostics/sensors/destruction.
    pressure: Vec<f32>,
    /// Highest absolute cell pressure during the last gas step [Pa]. The implicit
    /// 1/60 s step evens out a blast wave within one tick (a real front travels
    /// ~5 m in that time), so the load on walls is computed from the peak within the
    /// step, not from its final state.
    pressure_peak: Vec<f32>,
    /// Pressure from the implicit solve of the last gas step [Pa] (without transient
    /// transport overshoots), for the forces on bodies.
    pressure_solved: Vec<f32>,
    /// Hydrostatic ambient pressure per row -1..=height (index y+1).
    p_amb_row: Vec<f64>,
    /// Gas solver working buffers.
    pressure_scratch: fluid::PressureScratch,
    /// Pressure solver on the GPU (None = CPU). Not part of the scene state.
    gpu: Option<Box<crate::simulation::gpu_fluid::GpuFluid>>,
    /// Scratch: the cell lets gas through (gas and not occupied by a body).
    open_gas_scratch: Vec<bool>,
    /// Global solver parameters, changeable on the fly (specification, section 5:
    /// "Ambient pressure, gravity... changeable from the config/UI").
    pub ambient_pressure_pa: f32,
    pub gravity_m_s2: f32,
    /// Target flame temperature [K], driven by a slider in the UI.
    /// Default 1200K (wood/coal), can be raised to 3000K for a more intense fire.
    pub flame_target_k: f32,
    tick: u64,
    /// Simulation time since the scene started [s] (TIME sensor).
    pub(crate) sim_time_s: f64,

    // ── Step 9: dirty-chunk tracking ───────────────────────────────────────
    chunks_x: usize,
    chunks_y: usize,
    /// Per-chunk "active" state, kept between ticks. ALL true by default (see
    /// `Grid::new`): as long as nobody calls `begin_tick`/`end_tick`, the engine
    /// behaves EXACTLY as before step 9 (the full grid every tick). This is
    /// deliberate: unit tests call single `step_*` directly, without the game loop,
    /// and must get the unchanged, always-active behaviour.
    chunk_active: Vec<bool>,
    /// The set of chunks processed IN THIS tick = chunk_active expanded by a 1-chunk
    /// halo (computed by `begin_tick`, consumed by `end_tick`).
    process_chunks: Vec<bool>,
    /// Per-cell version of `process_chunks`: this is the array the physics loops
    /// query (cheaper than computing chunk_index() for each cell separately).
    process_mask: Vec<bool>,
    /// Per chunk: whether step_liquid_pressure_equalize has UNFINISHED work in this
    /// chunk (a reservoir with water still not levelled, more than the transfer
    /// limit per tick). end_tick MUST take this into account; otherwise
    /// cell_is_active (which knows nothing about global levelling, only about the
    /// local CA) puts the chunk to sleep as soon as locally "nothing falls" (which
    /// for densely packed water can be after 1-2 ticks), permanently stopping the
    /// levelling halfway.
    liquid_pending_chunks: Vec<bool>,

    // ── Phase 1: FallingBody (gravity objects, translation only) ───────────
    falling_bodies: Vec<FallingBody>,
    /// Recomputed from scratch at the start of `step_falling_bodies`, EVERY tick,
    /// not maintained incrementally. `true` = the cell currently belongs to some
    /// active body; `step_cell_solid`/`step_cell_liquid` must check this and skip
    /// such a cell (see the comment in `simulation::falling_body`).
    falling_body_mask: Vec<bool>,

    // ── Phase 2: RotatingBody (free rotation, NEVER goes back to grid.material) ──
    rotating_bodies: Vec<RotatingBody>,
    /// Like `falling_body_mask`, but for `RotatingBody`. NOTE (a scope limitation of
    /// this pass, see `simulation::rotating_body`): honoured only by
    /// `step_cell_solid`/`step_cell_liquid`, NOT by the pressure solver/heat/gas
    /// diffusion, which still treat cells occupied by a rotating body as ordinary
    /// empty air. Deliberately left as a known limitation, not an oversight.
    rotating_body_mask: Vec<bool>,

    // ── Constraints between bodies ─────────────────────────────────────
    joints: Vec<Joint>,
    /// Fraction of the cell occupied by bodies (0..1, rasterisation with supersampling).
    body_fraction: Vec<f32>,
    /// Open volume the cell's gas occupies after the last gas step (φ before the
    /// bodies moved this tick). A body's motion changes the geometry (φ), and the
    /// difference φ − φ_prev enters the pressure equation as a divergence source;
    /// the solver distributes the compression, not local jumps.
    phi_prev: Vec<f32>,
    /// Override of the body substep limits (max substeps, max surface displacement
    /// per substep [cells]), for fidelity measurements.
    pub(crate) substep_override: Option<(usize, f32)>,
    /// Conduction of the next substep already computed right after transport (in
    /// `step_pressure`, on the card or on the CPU).
    pub(crate) heat_done_ahead: bool,
    /// `step_pressure` may compute the next substep's conduction.
    pub(crate) heat_ahead_allowed: bool,
    /// Cells into which the last `body_temps_to_grid` wrote a body's T.
    pub(crate) body_temp_cells: Vec<usize>,
    /// Liquid pressure reduced to y = 0 for the cell's reservoir (p = liquid_ref +
    /// ρ·g·y) and the gas pressure above it; NaN: unknown. Transient (every tick in
    /// `step_liquid_pressure_flow`).
    liquid_ref: Vec<f32>,
    liquid_gas_p: Vec<f32>,
    /// For each body: (p_ref, density, gas p) of the liquid it is submerged in
    /// (NaN/0: does not touch liquid). Transient.
    body_liquid: Vec<(f32, f32, f32)>,
    /// Pressure of small gas pockets enclosed by liquid next to wet bodies, used in
    /// the forces on bodies (NaN: ordinary gas). Transient.
    bubble_p: Vec<f32>,
    /// How many times the guard repaired non-physical values (NaN/∞), diagnostics.
    pub(crate) nan_repairs: u64,
    /// Gas ledger audit per tick stage (diagnostics; `None`: off).
    pub(crate) audit: Option<Box<ledger::StageAudit>>,
    /// What lies beyond the world boundary (a scene setting).
    pub(crate) world_boundary: WorldBoundary,
    /// Body with the largest share in the cell (−1 = none).
    body_owner: Vec<i16>,
    /// Cells occupied in the last rasterisation (for fast clearing).
    body_cells_touched: Vec<usize>,
}

/// World boundary: open atmosphere (gas and heat exchanged with infinite
/// surroundings at ambient pressure and temperature) or a sealed wall, in which
/// case only the player, reactions and phase changes change the amount of gas in
/// the world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WorldBoundary {
    #[default]
    OpenAtmosphere,
    Sealed,
}

/// Time [ns] of `Grid::step` stages (profiling): before the substeps,
/// snapshot/vacuum, heat, gas, bodies, automation+valves, sanitize,
/// radiation/phases/destruction, liquid, rest.
pub(crate) static TICK_NS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

impl Grid {
    pub fn new(width: usize, height: usize) -> Self {
        let chunks_x = width.div_ceil(CHUNK_SIZE);
        let chunks_y = height.div_ceil(CHUNK_SIZE);
        let mut grid = Self {
            width,
            height,
            chunks_x,
            chunks_y,
            // Everything active at the start; see the comment at the chunk_active field.
            chunk_active: vec![true; chunks_x * chunks_y],
            process_chunks: vec![true; chunks_x * chunks_y],
            process_mask: vec![true; width * height],
            liquid_pending_chunks: vec![false; chunks_x * chunks_y],
            material: vec![Material::Empty; width * height],
            temperature: vec![AMBIENT_TEMPERATURE; width * height],
            temp_scratch: vec![AMBIENT_TEMPERATURE; width * height],
            heat_props_scratch: Vec::new(),
            fuel_fraction: vec![0.0; width * height],
            latent_energy_buffer: vec![0.0; width * height],
            composition: vec![EMPTY_COMPOSITION; width * height],
            ignition_progress: vec![0.0; width * height],
            heat_release: vec![0.0; width * height],
            automation_rules: Vec::new(),
            automation_prev: Vec::new(),
            gas: vec![species::NO_GAS; width * height],
            face_u: vec![0.0; (width + 1) * height],
            face_v: vec![0.0; width * (height + 1)],
            face_u_scratch: vec![0.0; (width + 1) * height],
            face_v_scratch: vec![0.0; width * (height + 1)],
            pressure: vec![0.0; width * height],
            pressure_peak: vec![0.0; width * height],
            pressure_solved: vec![0.0; width * height],
            p_amb_row: Vec::new(),
            pressure_scratch: fluid::PressureScratch::new(width * height),
            gpu: None,
            open_gas_scratch: vec![true; width * height],
            ambient_pressure_pa: pressure::DEFAULT_AMBIENT_PRESSURE_PA,
            gravity_m_s2: pressure::DEFAULT_GRAVITY_M_S2,
            flame_target_k: heat::DEFAULT_FLAME_TARGET_TEMP_K,
            tick: 0,
            sim_time_s: 0.0,
            falling_bodies: Vec::new(),
            falling_body_mask: vec![false; width * height],
            rotating_bodies: Vec::new(),
            rotating_body_mask: vec![false; width * height],
            joints: Vec::new(),
            body_fraction: vec![0.0; width * height],
            body_owner: vec![-1; width * height],
            phi_prev: vec![1.0; width * height],
            substep_override: None,
            heat_done_ahead: false,
            heat_ahead_allowed: false,
            body_temp_cells: Vec::new(),
            liquid_ref: vec![f32::NAN; width * height],
            liquid_gas_p: vec![f32::NAN; width * height],
            body_liquid: Vec::new(),
            bubble_p: Vec::new(),
            nan_repairs: 0,
            audit: None,
            world_boundary: WorldBoundary::default(),
            body_cells_touched: Vec::new(),
        };
        grid.rebuild_ambient_profile();
        for y in 0..height {
            let air = grid.ambient_gas_row(y as isize);
            let p = grid.ambient_pressure_row(y as isize) as f32;
            for x in 0..width {
                let i = y * width + x;
                grid.gas[i] = air;
                grid.pressure[i] = p;
                grid.pressure_peak[i] = p;
                grid.pressure_solved[i] = p;
            }
        }
        grid
    }

    #[inline]
    fn idx(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    // ---------------------------------------------------------------
    // Step 9: dirty-chunk tracking, the public API for main.rs (game loop)
    // + internal "wake" called by every method that modifies the grid state
    // outside the gated pipeline (player painting, automation actuators).
    // ---------------------------------------------------------------

    #[inline]
    fn chunk_of(&self, x: usize, y: usize) -> usize {
        (y / CHUNK_SIZE) * self.chunks_x + (x / CHUNK_SIZE)
    }

    /// Wakes the chunk containing (x,y). Safe for coordinates outside the grid
    /// (no-op).
    pub fn wake_cell(&mut self, x: usize, y: usize) {
        if x < self.width && y < self.height {
            let c = self.chunk_of(x, y);
            self.chunk_active[c] = true;
        }
    }

    /// Wakes all chunks overlapping the rectangle [x0..=x1]×[y0..=y1] (coordinates
    /// may be outside the grid/negative: clipped). Used for player interactions
    /// covering an area (shock wave), so as not to call wake_cell per cell.
    pub fn wake_rect(&mut self, x0: isize, y0: isize, x1: isize, y1: isize) {
        let (x0, x1) = (x0.min(x1), x0.max(x1));
        let (y0, y1) = (y0.min(y1), y0.max(y1));
        if x1 < 0 || y1 < 0 || x0 as isize >= self.width as isize || y0 as isize >= self.height as isize {
            return;
        }
        let x0 = x0.max(0) as usize;
        let y0 = y0.max(0) as usize;
        let x1 = (x1.max(0) as usize).min(self.width - 1);
        let y1 = (y1.max(0) as usize).min(self.height - 1);
        let (cx0, cx1) = (x0 / CHUNK_SIZE, x1 / CHUNK_SIZE);
        let (cy0, cy1) = (y0 / CHUNK_SIZE, y1 / CHUNK_SIZE);
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                self.chunk_active[cy * self.chunks_x + cx] = true;
            }
        }
    }

    /// Whether cell `i` still has "energy to discharge" and should keep its chunk
    /// active. Checks exactly the same motion conditions as
    /// step_cell_liquid/step_cell_solid (vertical fall, diagonal, and for liquids
    /// also sideways spreading), so a fully settled pile of sand or a flat water
    /// surface correctly goes to sleep.
    fn cell_has_fall_potential(&self, x: usize, y: usize, m: Material) -> bool {
        let (xi, yi) = (x as isize, y as isize);
        let is_liquid = crate::materials::is_liquid(m);
        let dirs: &[(isize, isize)] = if is_liquid {
            &[(0, 1), (-1, 1), (1, 1), (-1, 0), (1, 0)]
        } else {
            &[(0, 1), (-1, 1), (1, 1)]
        };
        dirs.iter()
            .any(|&(dx, dy)| Self::can_displace(m, self.material_i(xi + dx, yi + dy)))
    }

    /// Whether cell `i` is "active" (has something still changing), used by
    /// `end_tick` to decide whether its chunk stays alive for the next tick.
    /// Deliberately conservative (it is easy to err by sleeping too early, hard to
    /// notice an error by sleeping too late).
    fn cell_is_active(&self, i: usize) -> bool {
        // VEL_EPS raised from 0.01 → 0.1 m/s (Phase 0, profiling): at 0.01 even a
        // negligible, visually imperceptible convective return current kept ~86% of the
        // map "active" forever with an ordinary single fire (measured: 98494/98550
        // active cells were active SOLELY because of velocity, not
        // temperature/pressure/oxygen/smoke), so the pressure solver never really went
        // to sleep. 0.1 m/s is still very slow motion (on the order of gentle
        // breathing, far below the lightest breeze of ~1 m/s), and in the same
        // measurement it does NOT yet start masking real pressure phenomena (histogram
        // of activity causes: pressure=58 at this threshold vs. pressure=1910 at 0.2;
        // 0.2 was already starting to freeze what looks like real pressure waves, so
        // the most aggressive value from the measurement was deliberately NOT chosen).
        // Effect on a gameplay-like scene (two small fires): 86%→39% active chunks,
        // 82.6ms→53.1ms/tick. If in practice it turns out too aggressive (visible
        // "freezing" of long-range smoke/heat trails), it is the first thing to turn
        // back down.
        const VEL_EPS: f32 = 0.3;
        const TEMP_EPS: f32 = 0.25;
        const PRESSURE_EPS: f32 = 1.0;
        /// Density of a non-air species above which the gas counts as "still mixing"
        /// [kg/m³].
        const FOREIGN_SPECIES_EPS: f32 = 1e-4;
        /// Deviation of the O₂ mass fraction from the air composition.
        const O2_FRACTION_EPS: f64 = 1e-4;
        let (x, y) = (i % self.width, i / self.width);
        let face_max = self.face_u[self.u_idx(x, y)]
            .abs()
            .max(self.face_u[self.u_idx(x + 1, y)].abs())
            .max(self.face_v[self.v_idx(x, y)].abs())
            .max(self.face_v[self.v_idx(x, y + 1)].abs());
        if face_max > VEL_EPS {
            return true;
        }
        if (self.temperature[i] - AMBIENT_TEMPERATURE).abs() > TEMP_EPS {
            return true;
        }
        if self.latent_energy_buffer[i] != 0.0 {
            return true;
        }
        let m = self.material[i];
        if properties(m).is_gas {
            // Motion is forced only by a pressure DIFFERENCE between neighbours (above
            // hydrostatic), not by a constant shift of the level; gas resting in a sealed
            // tank or a flat pressure "hill" far from the engine needs no computing.
            // PRESSURE_EPS ≈ the difference that would accelerate air by ~VEL_EPS in one
            // tick: Δp = VEL_EPS·ρ·Δx/Δt ≈ 0.3·1.2·0.05·60 ≈ 1 Pa.
            let dev = self.pressure[i] - self.ambient_pressure_row(y as isize) as f32;
            let (w, h) = (self.width, self.height);
            let neighbours = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for n in neighbours.into_iter().flatten() {
                if !properties(self.material[n]).is_gas {
                    continue;
                }
                let dev_n = self.pressure[n] - self.ambient_pressure_row((n / w) as isize) as f32;
                if (dev - dev_n).abs() > PRESSURE_EPS {
                    return true;
                }
            }
            let g = &self.gas[i];
            // Everything except N₂/O₂ (products, vapours, soot, mist) is still
            // mixing/settling.
            if g[Species::H2O as usize..].iter().any(|&r| r > FOREIGN_SPECIES_EPS) {
                return true;
            }
            if (species::mass_fraction(g, Species::O2) - species::AIR_MASS_FRACTION_O2).abs() > O2_FRACTION_EPS {
                return true;
            }
        }
        if self.heat_release[i] > 0.0 || self.ignition_progress[i] > 0.0 {
            return true;
        }
        // A pump itself never has a deviating temperature/velocity (its NEIGHBOURS get
        // the injected velocity); without this exception its chunk would fall asleep,
        // step_pumps would stop running for it, and the pump would "switch off"
        // permanently despite its set working direction.
        if m == Material::Pump {
            return true;
        }
        if properties(m).movable && self.cell_has_fall_potential(x, y, m) {
            return true;
        }
        false
    }

    /// Called ONCE at the start of a tick (before the step_* pipeline), only by the
    /// game loop in main.rs. Expands `chunk_active` (the state before the tick) by a
    /// 1-chunk halo and stores the result as `process_mask`, which all the optimised
    /// physics loops below query.
    pub fn begin_tick(&mut self) {
        let (cx_n, cy_n) = (self.chunks_x, self.chunks_y);
        let mut process = vec![false; cx_n * cy_n];
        for cy in 0..cy_n {
            for cx in 0..cx_n {
                if !self.chunk_active[cy * cx_n + cx] {
                    continue;
                }
                let (dy0, dy1) = (cy.saturating_sub(1), (cy + 1).min(cy_n - 1));
                let (dx0, dx1) = (cx.saturating_sub(1), (cx + 1).min(cx_n - 1));
                for ny in dy0..=dy1 {
                    for nx in dx0..=dx1 {
                        process[ny * cx_n + nx] = true;
                    }
                }
            }
        }
        for y in 0..self.height {
            let cy = y / CHUNK_SIZE;
            let row = y * self.width;
            for x in 0..self.width {
                self.process_mask[row + x] = process[cy * cx_n + x / CHUNK_SIZE];
            }
        }
        self.process_chunks = process;
    }

    /// Called ONCE at the end of a tick (after the whole step_* pipeline), only by
    /// the game loop. For each chunk processed this tick it checks whether it still
    /// has an "active" cell (see `cell_is_active`) and sets `chunk_active` for the
    /// next tick accordingly. Chunks outside this tick's set stay unchanged (nothing
    /// could have touched them, since they were not processed).
    pub fn end_tick(&mut self) {
        let cx_n = self.chunks_x;
        for cy in 0..self.chunks_y {
            for cx in 0..cx_n {
                let c = cy * cx_n + cx;
                if !self.process_chunks[c] {
                    continue;
                }
                let x0 = cx * CHUNK_SIZE;
                let y0 = cy * CHUNK_SIZE;
                let x1 = (x0 + CHUNK_SIZE).min(self.width);
                let y1 = (y0 + CHUNK_SIZE).min(self.height);
                let mut active = false;
                'scan: for y in y0..y1 {
                    let row = y * self.width;
                    for x in x0..x1 {
                        if self.cell_is_active(row + x) {
                            active = true;
                            break 'scan;
                        }
                    }
                }
                self.chunk_active[c] = active || self.liquid_pending_chunks[c];
            }
        }
    }

    /// A full simulation tick (step order as in the game).
    ///
    /// When bodies move fast, the tick is split into substeps so that no body
    /// surface moves by more than half a cell per gas step (an engine piston at
    /// 150 rpm is ~3 cells per tick); each substep has heat/combustion, gas, bodies
    /// and automation (the time resolution of valves and sparks also grows).
    pub fn step(&mut self, dt: f32) {
        let mut t = std::time::Instant::now();
        let mut lap = |k: usize| {
            let now = std::time::Instant::now();
            TICK_NS[k].fetch_add((now - t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            t = now;
        };
        let n = self.body_substeps_needed(dt);
        let h = dt / n as f32;
        self.begin_tick();
        if !self.rotating_bodies.is_empty() && self.material.iter().any(|&m| is_liquid(m)) {
            // Liquid hydrostatics for the forces on bodies from the first substep.
            self.refresh_liquid_refs();
        }
        self.sim_time_s += dt as f64;
        let wet_bodies = !self.rotating_bodies.is_empty() && self.material.iter().any(|&m| is_liquid(m));
        lap(0);

        for sub in 0..n {
            if wet_bodies {
                self.fill_vacuum_cells();
            }
            self.audit_stage(Stage::Vacuum);
            let before = self.body_snapshots();
            lap(1);
            // Conduction in every substep: once per tick (with the full Δt) broke the
            // ignition of the inline four (accept_inline4_runs). Usually already computed
            // right after the previous substep's transport (`heat_done_ahead`; without a
            // gas step, here).
            if !std::mem::take(&mut self.heat_done_ahead) {
                self.step_heat_conduction(h);
            }
            self.step_all_combustion(h);
            self.audit_stage(Stage::Combustion);
            lap(2);
            // Conduction of the next substep right after transport, but not in the last one
            // (the state does not cross the tick boundary: scene saving).
            self.heat_ahead_allowed = sub + 1 < n;
            self.step_pressure(h);
            self.heat_ahead_allowed = false;
            self.audit_stage(Stage::Diffusion);
            lap(3);
            self.step_rotating_bodies(h);
            self.audit_stage(Stage::Bodies);
            lap(4);
            self.step_automation(h);
            self.step_check_valves();
            self.audit_stage(Stage::Automation);
            lap(5);
            self.nan_repairs += self.sanitize_non_finite(&before) as u64;
            self.audit_stage(Stage::Sanitize);
            lap(6);
        }
        self.step_radiation(dt);
        self.step_phase_transitions(dt);
        self.step_destruction();
        self.audit_stage(Stage::Phase);
        self.step_falling_bodies(dt);
        self.audit_stage(Stage::Falling);
        lap(7);
        for _ in 0..3 {
            self.step_gravity_liquid();
        }
        // Communicating vessels and flow from the gas pressure difference (the old
        // levelling by gravity alone fought against the gas pressure).
        self.step_liquid_pressure_flow();
        self.audit_stage(Stage::Liquid);
        lap(8);
        self.step_gravity_solid();
        self.step_pumps();
        self.audit_stage(Stage::Solids);
        self.end_tick();
        lap(9);
    }

    /// Number of tick substeps resulting from the fastest body surface.
    /// (Body rasterisation is smooth, `RotatingBody::inside_smooth`, so tangential
    /// motion of the edge barely changes cell occupancy.)
    /// Number of tick substeps: a body surface should move along its normal by
    /// ≤ 0.5 cell per substep. Only the normal component counts (it pushes gas); a
    /// rotating disc barely changes cell occupancy. Normals smoothed over
    /// neighbouring edge points (radius ~2 cells), so raster stairs do not pretend
    /// to be moving walls.
    pub(crate) fn body_substeps_needed(&self, dt: f32) -> usize {
        // Substep limit (SBX_MAX_SUBSTEPS, for experiments).
        static MAX_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let mut max_substeps = MAX_OVERRIDE.get_or_init(|| std::env::var("SBX_MAX_SUBSTEPS").ok().and_then(|v| v.parse().ok())).unwrap_or(8);
        /// Limit for bodies without collision: with too large a step, sweeping the cells
        /// at the wall blows the gas apart (NaN in the whole world).
        const MAX_SUBSTEPS_SLIDING: usize = 32;
        /// Max surface displacement (along the normal) per substep [cells].
        const BODY_MAX_SHIFT_CELLS: f32 = 0.5;
        let mut max_shift = BODY_MAX_SHIFT_CELLS;
        if let Some((n, sh)) = self.substep_override {
            max_substeps = n;
            max_shift = sh;
        }
        let cs = heat::CELL_SIZE_M;
        // Predicted angular and linear velocity: a motor can accelerate a body from
        // zero to its speed this tick, and gears and racks pass it on; the substeps
        // must account for that in advance.
        let nb = self.rotating_bodies.len();
        let mut w_pred: Vec<f32> = self.rotating_bodies.iter().map(|b| b.angular_vel.abs()).collect();
        let mut v_pred: Vec<f32> = vec![0.0; nb];
        for j in &self.joints {
            if let crate::simulation::joints::JointKind::Revolute { motor: Some(m), .. } = j.kind {
                let rel = m.speed_rad_s.abs() + j.body_a.map(|a| w_pred[a]).unwrap_or(0.0);
                w_pred[j.body_b] = w_pred[j.body_b].max(rel);
            }
        }
        for _ in 0..3 {
            for j in &self.joints {
                match j.kind {
                    crate::simulation::joints::JointKind::Gear { ratio, engaged: true, .. } => {
                        if let Some(a) = j.body_a {
                            let r = ratio.abs().max(1e-3);
                            w_pred[j.body_b] = w_pred[j.body_b].max(r * w_pred[a]);
                            w_pred[a] = w_pred[a].max(w_pred[j.body_b] / r);
                        }
                    }
                    crate::simulation::joints::JointKind::RackPinion { radius_m, engaged: true, .. } => {
                        if let Some(a) = j.body_a {
                            v_pred[j.body_b] = v_pred[j.body_b].max(radius_m.abs() * w_pred[a]);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut v_max = 0.0f32;
        let mut v_slide = 0.0f32;
        for (bi, b) in self.rotating_bodies.iter().enumerate() {
            if b.sleeping || b.fixed {
                continue;
            }
            let w_eff = if b.angular_vel >= 0.0 { w_pred[bi] } else { -w_pred[bi] };
            v_max = v_max.max(v_pred[bi]);
            for &(lx, ly, _, _) in &b.surface_points {
                let Some((nx, ny)) = b.shape_normal(lx, ly, cs) else { continue };
                let (wnx, wny) = b.rotate(nx, ny);
                let (rx, ry) = b.rotate(lx, ly);
                let (vx, vy) = (b.vel_x - w_eff * ry, b.vel_y + w_eff * rx);
                v_max = v_max.max((vx * wnx + vy * wny).abs());
                if b.no_collide {
                    // A body without collision slides tightly along a wall (a Wankel rotor): its
                    // sharp edges sweep the cells at the wall also with tangential motion, so the
                    // full velocity counts.
                    v_slide = v_slide.max((vx * vx + vy * vy).sqrt());
                }
            }
        }
        let n = |v: f32| (v * dt / (max_shift * cs)).ceil() as usize;
        n(v_max).clamp(1, max_substeps).max(n(v_slide).min(MAX_SUBSTEPS_SLIDING))
    }

    /// Diagnostics for the game loop: (number of active chunks, total number of
    /// chunks). Useful to show in the UI/console, to see how much dirty-chunk
    /// tracking really relieves the engine in a specific player scene.
    pub fn world_boundary(&self) -> WorldBoundary {
        self.world_boundary
    }

    /// Changes the world boundary (a scene setting); wakes the whole world so the gas
    /// at the boundary feels the new condition right away.
    pub fn set_world_boundary(&mut self, boundary: WorldBoundary) {
        if self.world_boundary != boundary {
            self.world_boundary = boundary;
            self.wake_rect(0, 0, self.width as isize - 1, self.height as isize - 1);
        }
    }

    /// Attaches (or detaches) the GPU pressure solver.
    pub fn set_gpu_solver(&mut self, gpu: Option<Box<crate::simulation::gpu_fluid::GpuFluid>>) {
        self.gpu = gpu;
    }

    pub fn take_gpu_solver(&mut self) -> Option<Box<crate::simulation::gpu_fluid::GpuFluid>> {
        self.gpu.take()
    }

    pub fn gpu_solver_name(&self) -> Option<&str> {
        self.gpu.as_ref().map(|g| g.adapter_name.as_str())
    }

    pub fn active_chunk_stats(&self) -> (usize, usize) {
        (self.chunk_active.iter().filter(|&&a| a).count(), self.chunk_active.len())
    }

    pub fn material_at(&self, x: usize, y: usize) -> Material {
        self.material[self.idx(x, y)]
    }

    #[allow(dead_code)] // data API: used in tests, eventually also for sensors (step 8)
    pub fn temperature_at(&self, x: usize, y: usize) -> f32 {
        self.temperature[self.idx(x, y)]
    }

    #[allow(dead_code)]
    pub fn oxygen_at(&self, x: usize, y: usize) -> f32 {
        self.gas[self.idx(x, y)][Species::O2 as usize]
    }

    #[allow(dead_code)]
    pub fn smoke_at(&self, x: usize, y: usize) -> f32 {
        let g = &self.gas[self.idx(x, y)];
        g[Species::CO2 as usize] + g[Species::Soot as usize]
    }

    /// Partial density of a species in a cell [kg/m³].
    #[allow(dead_code)]
    pub fn species_at(&self, x: usize, y: usize, s: Species) -> f32 {
        self.gas[self.idx(x, y)][s as usize]
    }

    #[allow(dead_code)]
    pub fn fuel_fraction_at(&self, x: usize, y: usize) -> f32 {
        self.fuel_fraction[self.idx(x, y)]
    }

    #[allow(dead_code)]
    pub fn composition_at(&self, x: usize, y: usize) -> Composition {
        self.composition[self.idx(x, y)]
    }

    #[allow(dead_code)]
    pub fn velocity_at(&self, x: usize, y: usize) -> (f32, f32) {
        self.cell_velocity(x, y)
    }

    #[allow(dead_code)]
    pub fn pressure_at(&self, x: usize, y: usize) -> f32 {
        // Overpressure relative to the hydrostatic ambient in this row (difference
        // computed in f64: absolute values are ~1e5 Pa).
        let i = self.idx(x, y);
        let p = if properties(self.material[i]).is_gas {
            self.cell_gas_pressure(i)
        } else {
            self.local_headspace_pressure_pa(i) as f64
        };
        (p - self.ambient_pressure_row(y as isize)) as f32
    }

    /// Absolute pressure [Pa]: for gas from the equation of state, for
    /// liquids/solids the gas pressure above them (the head).
    pub fn absolute_pressure_at(&self, x: usize, y: usize) -> f32 {
        let i = self.idx(x, y);
        if properties(self.material[i]).is_gas {
            self.cell_gas_pressure(i) as f32
        } else {
            self.local_headspace_pressure_pa(i)
        }
    }

    /// Change of the global solver parameters on the fly (spec section 5:
    /// "changeable from the config/UI"). Lower clamps guard against physically
    /// meaningless values (zero/negative absolute pressure, negative gravity).
    pub fn set_ambient_pressure(&mut self, pa: f32) {
        self.ambient_pressure_pa = pa.max(100.0);
        self.rebuild_ambient_profile();
        // The world edges (atmosphere) changed: we wake the boundary.
        let (w, h) = (self.width as isize, self.height as isize);
        self.wake_rect(0, 0, w - 1, 0);
        self.wake_rect(0, h - 1, w - 1, h - 1);
        self.wake_rect(0, 0, 0, h - 1);
        self.wake_rect(w - 1, 0, w - 1, h - 1);
    }

    pub fn set_gravity(&mut self, g: f32) {
        self.gravity_m_s2 = g.max(0.0);
        self.rebuild_ambient_profile();
        self.wake_rect(0, 0, self.width as isize - 1, self.height as isize - 1);
    }

    #[cfg(test)]
    fn set_velocity_for_test(&mut self, x: usize, y: usize, vx: f32, vy: f32) {
        self.set_cell_face_velocity(x, y, vx, vy);
    }

    /// Whether the chunk containing (x, y) is active FOR THE NEXT tick (the
    /// `chunk_active` state set by the last `end_tick`), for testing the sleeping/
    /// waking of a specific area without guessing thresholds.
    #[cfg(test)]
    fn chunk_active_at_for_test(&self, x: usize, y: usize) -> bool {
        let cx = x / CHUNK_SIZE;
        let cy = y / CHUNK_SIZE;
        self.chunk_active[cy * self.chunks_x + cx]
    }

    /// Divergence of the cell's face velocities [1/s].
    #[cfg(test)]
    fn measure_divergence_for_test(&self, x: usize, y: usize) -> f32 {
        let dx = heat::CELL_SIZE_M;
        (self.face_u[self.u_idx(x + 1, y)] - self.face_u[self.u_idx(x, y)]
            + self.face_v[self.v_idx(x, y + 1)]
            - self.face_v[self.v_idx(x, y)])
            / dx
    }

    /// Sets a cell's material and resets all fields to a state consistent with the
    /// new material: placing a new material is a different "particle", it should not
    /// inherit the glow/fuel/oxygen of what was here before.
    pub fn set_material(&mut self, x: usize, y: usize, m: Material) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.material[i] = m;
        self.temperature[i] = match m {
            Material::Ice => 273.0,              // ice always starts cold
            Material::LiquidNitrogen => 77.0,    // LN2 always starts ultra-cold
            _ => AMBIENT_TEMPERATURE,
        };
        // fuel_fraction: solid fuel: the remaining fuel fraction; liquid: the cell fill
        // (1 = full).
        self.fuel_fraction[i] = if properties(m).flammable || is_liquid(m) { 1.0 } else { 0.0 };
        self.latent_energy_buffer[i] = 0.0;
        self.ignition_progress[i] = 0.0;
        self.heat_release[i] = 0.0;
        self.composition[i] = match m {
            Material::Water => composition::pure(SubstanceId::Water),
            _ => EMPTY_COMPOSITION,
        };
        // Gas: a new gas cell gets gas at this row's ambient pressure (air, and for
        // steam pure water vapour); a closed valve gets an air pocket (opening uncovers
        // it); any other non-gas carries no gas.
        let p_amb = self.ambient_pressure_row(y as isize);
        let t = self.temperature[i] as f64;
        let holds_air = properties(m).is_gas || matches!(m, Material::Valve | Material::CheckValve);
        self.gas[i] = if holds_air { species::air_state(p_amb, t) } else { species::NO_GAS };
        self.pressure[i] = if properties(m).is_gas { p_amb as f32 } else { 0.0 };
        self.pressure_peak[i] = self.pressure[i];
        self.pressure_solved[i] = self.pressure[i];
        if !properties(m).is_gas {
            // A new obstacle: we zero the cell's face velocities.
            self.set_cell_face_velocity(x, y, 0.0, 0.0);
        }
    }

    /// Places liquid with a given, arbitrary composition (step 7), e.g. mash for a
    /// still (a mixture of water and ethanol). `paint_circle` always places PURE
    /// water; this is a separate method so as not to burden the most common, simple
    /// case with an optional composition parameter.
    pub fn paint_liquid_mixture(&mut self, cx: isize, cy: isize, radius: isize, mix: Composition) {
        self.wake_rect(cx - radius, cy - radius, cx + radius, cy + radius);
        self.paint_circle(cx, cy, radius, Material::Water);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
                    let i = self.idx(x as usize, y as usize);
                    self.composition[i] = mix;
                }
            }
        }
    }

    /// Sets the gas composition and temperature in a gas cell (starting scenes, e.g.
    /// a boiler with pressurised steam). `gas`: species densities [kg/m³].
    pub fn set_gas_state(&mut self, x: usize, y: usize, gas: GasState, t: f32) {
        let i = self.idx(x, y);
        if !properties(self.material[i]).is_gas {
            return;
        }
        self.gas[i] = gas;
        self.temperature[i] = t;
        let p = self.cell_gas_pressure(i) as f32;
        self.pressure[i] = p;
        self.pressure_solved[i] = p;
        self.wake_cell(x, y);
    }

    pub fn set_temperature(&mut self, x: usize, y: usize, t: f32) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.temperature[i] = t;
    }

    /// Sets the oxygen concentration directly, mainly for tests (e.g. simulating a
    /// "smoky cellar" without waiting for diffusion).
    #[allow(dead_code)]
    pub fn set_oxygen(&mut self, x: usize, y: usize, o2_density: f32) {
        // Changes the oxygen while keeping the pressure: the missing/excess mass is made
        // up molarly with nitrogen.
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        let mo2 = species::props(Species::O2).molar_mass;
        let mn2 = species::props(Species::N2).molar_mass;
        let d_o2 = o2_density - self.gas[i][Species::O2 as usize];
        self.gas[i][Species::O2 as usize] = o2_density.max(0.0);
        let dn2 = -(d_o2 as f64) / mo2 * mn2;
        let n2 = &mut self.gas[i][Species::N2 as usize];
        *n2 = (*n2 as f64 + dn2).max(0.0) as f32;
    }

    /// Neighbour material for the gravity motion logic: outside the grid = Wall (the
    /// world is a closed box). A different boundary condition than in gas/heat
    /// diffusion (there, outside the grid is open atmosphere, not stone).
    fn material_i(&self, x: isize, y: isize) -> Material {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            Material::Wall
        } else {
            self.material_at(x as usize, y as usize)
        }
    }

    pub fn paint_circle(&mut self, cx: isize, cy: isize, radius: isize, m: Material) {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
                    self.set_material(x as usize, y as usize, m);
                }
            }
        }
    }

    /// "Spark": raises the temperature within a radius without changing the material.
    /// The only ignition source: fire is an energy state of wood in contact with air,
    /// not a separate, placeable substance.
    pub fn heat_circle(&mut self, cx: isize, cy: isize, radius: isize, temperature: f32) {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
                    self.set_temperature(x as usize, y as usize, temperature);
                }
            }
        }
    }
}

/// O₂ density in ambient air at standard conditions [kg/m³].
fn ambient_o2_density() -> f32 {
    (species::air_density(pressure::DEFAULT_AMBIENT_PRESSURE_PA as f64, AMBIENT_TEMPERATURE as f64)
        * species::AIR_MASS_FRACTION_O2) as f32
}

fn bilerp(a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32) -> f32 {
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
}
