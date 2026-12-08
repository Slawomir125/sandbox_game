//! `FallingBody` (Phase 1 of the gravity objects TODO plan): loose, translation
//! ONLY bodies (rubble, logs), no rotation; that comes with `RotatingBody` in
//! Phase 2. This module holds the data definitions; the physics step
//! (`Grid::step_falling_bodies`) lives in `world::grid`, because it needs direct
//! access to the grid's SoA fields (material/temperature/...); the same split of
//! responsibility as `simulation::automation` (formulas/data here, applied to
//! the grid there).
//!
//! Architecture (a decision made during implementation; the TODO did not settle
//! it explicitly): the body's cells are written to `grid.material` ALL THE TIME
//! (also in flight, not only after petrification). Thanks to that, rendering,
//! gas/heat diffusion and flames "just work" on a falling object with no special
//! case: a burning log really burns and heats its surroundings WHILE falling,
//! which is a realism bonus, not just a simplification. Consequence:
//! `step_cell_solid`/`step_cell_liquid` (independent, single-cell CA) must skip
//! cells belonging to an active body (`Grid::falling_body_mask`), otherwise they
//! would fight the rigid body motion for control of the same cells; hence this
//! field on `Grid`, recomputed every tick in `step_falling_bodies` BEFORE either
//! of those steps runs.
//!
//! Petrification (todo: "write the cells back to grid.material") is cheap with
//! this architecture: the cells are already there (written every tick), so
//! petrification is simply removal from the list of active bodies; nothing else
//! needs rewriting.

use crate::materials::Material;

/// One body cell, in coordinates RELATIVE to the body anchor
/// (`FallingBody::pos_x/pos_y`, rounded down to an integer). The same type
/// serves as the public input to `Grid::spawn_falling_body` (the UI supplies the
/// list of painted cells from the drawing session) and as the internal storage
/// format; there is no reason for two separate types.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct FallingBodyCellSpec {
    pub dx: i32,
    pub dy: i32,
    pub material: Material,
    /// K, frozen at the moment the drawing is committed (e.g. hot, freshly molten
    /// glass can start falling while still hot).
    pub temperature: f32,
    /// 0..1, meaningless for non-flammable materials (see
    /// `properties(m).flammable`), but stored uniformly.
    pub fuel_fraction: f32,
}

/// An active, falling body. Fields are private to the module: the only way to
/// create/mutate it is `Grid::spawn_falling_body`/`Grid::step_falling_bodies`,
/// so the invariant "body cells == what is in grid.material at that position"
/// can never be broken from outside.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct FallingBody {
    pub(crate) cells: Vec<FallingBodyCellSpec>,
    /// Body anchor in CELLS (not metres), continuous: cell `cell` with offset
    /// (dx,dy) is in the world at (floor(pos_x)+dx, floor(pos_y)+dy). Motion is
    /// integrated continuously, collision/writing to the grid snaps to the nearest
    /// integer position (see the comment in the `Phase 2` TODO about the same rule
    /// for the angle).
    pub(crate) pos_x: f32,
    pub(crate) pos_y: f32,
    /// m/s: PHYSICAL velocity (not cells/tick); conversion to cells divides by
    /// `heat::CELL_SIZE_M` when integrating the position.
    pub(crate) vel_x: f32,
    pub(crate) vel_y: f32,
    /// How many consecutive ticks the speed was below `REST_SPEED_M_S`. Reset to 0
    /// on EVERY tick where the speed exceeds the threshold: "rest" requires the
    /// condition to hold CONTINUOUSLY, not just momentarily.
    pub(crate) rest_ticks: u32,
}

impl FallingBody {
    pub(crate) fn new(anchor_x: f32, anchor_y: f32, cells: Vec<FallingBodyCellSpec>) -> Self {
        Self {
            cells,
            pos_x: anchor_x,
            pos_y: anchor_y,
            vel_x: 0.0,
            vel_y: 0.0,
            rest_ticks: 0,
        }
    }
}

/// Max simultaneous active bodies, analogous to `MAX_BODY_CELLS` for water (see
/// `step_gravity_liquid`), so that one unruly drawing session (or scripted
/// spawning) cannot degrade performance without bound.
pub const MAX_FALLING_BODIES: usize = 64;
/// Max cells per ONE body: the same order of magnitude as `MAX_BODY_CELLS` for
/// connected regions of water.
pub const MAX_FALLING_BODY_CELLS: usize = 6_000;

/// Terminal falling speed: an approximation of air drag (the same kind of
/// simplification as `MAX_SPEED_M_S` for gas damping in `step_pressure`).
/// Without it a body falling from a great height would accelerate forever,
/// forcing more and more steps in the "1 cell per step" collision test loop
/// (see `Grid::step_falling_body_axis`); and at this game's scale (a map of a
/// few to a dozen or so metres) the real terminal speed of falling rubble would
/// not be reached anyway, so this is no compromise on realism.
pub const TERMINAL_VELOCITY_M_S: f32 = 15.0;
/// |v| threshold below which a tick counts towards `rest_ticks`.
pub const REST_SPEED_M_S: f32 = 0.05;
/// How many consecutive ticks below `REST_SPEED_M_S` before the body petrifies.
/// 30 ticks = 0.5s at 60Hz: long enough to tell real rest from a momentary stop
/// at the dead point of a bounce (Phase 1 has no bounces, but future Phases 2/3
/// may reuse the same constant).
pub const REST_TICKS: u32 = 30;
