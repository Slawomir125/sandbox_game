//! Rigid bodies (step 6, M3/M4): any shape made of cells, free motion and
//! rotation, contacts with terrain and other bodies (impulses with Coulomb
//! friction), constraints (`simulation::joints`), forces from gas and liquid.
//!
//! A body NEVER goes into `grid.material`: the grid sees it through fractional
//! cell occupancy (rasterisation with supersampling), which the gas treats as a
//! reduced cell volume (smooth compression under a piston).
//!
//! The physics step (`Grid::step_rotating_bodies`) lives in
//! `world::grid::rotating`, because it needs the terrain to generate contacts.

use crate::materials::Material;

/// Input to `Grid::spawn_rotating_body`: a body cell in integer coordinates
/// relative to any anchor. The centre of mass is computed automatically.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct RotatingBodyCellSpec {
    pub dx: i32,
    pub dy: i32,
    pub material: Material,
    pub temperature: f32,
    #[allow(dead_code)] // fuel of the body cell; bodies do not burn yet
    pub fuel_fraction: f32,
}

/// Body cell: position of the cell centre relative to the centre of mass [m] in
/// the body frame (at angle 0), material and its own temperature.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct RotatingBodyCell {
    pub local_x_m: f32,
    pub local_y_m: f32,
    pub material: Material,
    pub temperature: f32,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RotatingBody {
    pub(crate) cells: Vec<RotatingBodyCell>,
    /// Shape on the local integer grid (coordinates as in the cell spec):
    /// `bmp[(y−min_y)·w + (x−min_x)]` = cell index or −1.
    pub(crate) bmp_min: (i32, i32),
    pub(crate) bmp_w: i32,
    pub(crate) bmp_h: i32,
    pub(crate) bmp: Vec<i32>,
    /// Centre of mass in local grid coordinates (cells).
    pub(crate) com_local: (f32, f32),
    /// Contact sample points: centres of the exposed faces of boundary cells
    /// (local, metres from the centre of mass) + the outward normal.
    pub(crate) surface_points: Vec<(f32, f32, f32, f32)>,
    /// Circumscribed circle radius [cells], for the broad phase.
    pub(crate) bounding_radius_cells: f32,

    /// Centre of mass [world cells], continuous.
    pub(crate) pos_x: f32,
    pub(crate) pos_y: f32,
    /// [rad]
    pub(crate) angle: f32,
    /// [m/s], [rad/s]
    pub(crate) vel_x: f32,
    pub(crate) vel_y: f32,
    pub(crate) angular_vel: f32,

    pub(crate) mass_kg: f32,
    pub(crate) moment_of_inertia: f32,
    /// Force [N] and torque [N·m] from gas/liquid, computed after the gas step and
    /// acting for the whole next tick.
    pub(crate) force: (f32, f32),
    pub(crate) torque: f32,
    /// Fluid drag (quadratic): F = −K·|v|·v, τ = −K_ω·|ω|·ω; K computed from the
    /// body's area submerged in liquid/gas (½·ρ·C_d·A).
    pub(crate) drag_k: f32,
    pub(crate) drag_k_ang: f32,
    /// Mass and moment of inertia added by the liquid [kg, kg·m²]: a body
    /// accelerating in liquid also accelerates the liquid around it (C_a = 1 × mass
    /// of displaced liquid). Inertia only; the weight is unchanged.
    pub(crate) added_mass: f32,
    pub(crate) added_inertia: f32,
    /// Static body (infinite mass), e.g. bolted to the ground.
    pub(crate) fixed: bool,
    /// No collision: the body passes through terrain and other bodies (has no
    /// contacts with them), but still displaces gas and liquid. For parts guided
    /// tightly by constraints inside a housing (Wankel rotor, seals): the clearance
    /// needed so contacts do not fight the constraints would leak. Saved in the
    /// scene separately (`SceneExt`), so the body format is unchanged.
    #[serde(skip)]
    pub(crate) no_collide: bool,

    pub(crate) sleep_ticks: u32,
    pub(crate) sleeping: bool,
}

impl RotatingBody {
    pub(crate) fn inv_mass(&self) -> f32 {
        if self.fixed || self.mass_kg <= 0.0 { 0.0 } else { 1.0 / self.mass_kg }
    }

    pub(crate) fn inv_inertia(&self) -> f32 {
        if self.fixed || self.moment_of_inertia <= 1e-12 { 0.0 } else { 1.0 / self.moment_of_inertia }
    }

    /// Local point [m from the centre of mass] → world [cells].
    pub(crate) fn local_to_world_cells(&self, lx: f32, ly: f32, cell_size: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        (self.pos_x + (lx * c - ly * s) / cell_size, self.pos_y + (lx * s + ly * c) / cell_size)
    }

    /// World point [cells] → local [m from the centre of mass].
    pub(crate) fn world_cells_to_local(&self, wx: f32, wy: f32, cell_size: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        let dx = (wx - self.pos_x) * cell_size;
        let dy = (wy - self.pos_y) * cell_size;
        (dx * c + dy * s, -dx * s + dy * c)
    }

    /// Whether a local point [m from the centre of mass] lies inside the body;
    /// returns the cell index.
    pub(crate) fn cell_at_local(&self, lx: f32, ly: f32, cell_size: f32) -> Option<usize> {
        let gx = (self.com_local.0 + lx / cell_size).round() as i32;
        let gy = (self.com_local.1 + ly / cell_size).round() as i32;
        let ix = gx - self.bmp_min.0;
        let iy = gy - self.bmp_min.1;
        if ix < 0 || iy < 0 || ix >= self.bmp_w || iy >= self.bmp_h {
            return None;
        }
        let v = self.bmp[(iy * self.bmp_w + ix) as usize];
        (v >= 0).then_some(v as usize)
    }

    /// Smooth shape for rasterisation: bilinear interpolation of cell occupancy (1
    /// at a body cell centre, 0 outside), inside where ≥ 0.5. The boundary is a
    /// polyline with chamfered corners instead of stairs, so a rotating disc barely
    /// changes the grid's cell occupancy (stairs "swept" cells and forced small
    /// substeps).
    pub(crate) fn inside_smooth(&self, lx: f32, ly: f32, cell_size: f32) -> bool {
        self.shape_field(lx, ly, cell_size) >= 0.5
    }

    /// Shape field: bilinear interpolation of cell occupancy (0..1).
    pub(crate) fn shape_field(&self, lx: f32, ly: f32, cell_size: f32) -> f32 {
        let gx = self.com_local.0 + lx / cell_size;
        let gy = self.com_local.1 + ly / cell_size;
        let (fx, fy) = (gx.floor(), gy.floor());
        let (tx, ty) = (gx - fx, gy - fy);
        let occ = |x: i32, y: i32| -> f32 {
            let ix = x - self.bmp_min.0;
            let iy = y - self.bmp_min.1;
            if ix < 0 || iy < 0 || ix >= self.bmp_w || iy >= self.bmp_h {
                return 0.0;
            }
            if self.bmp[(iy * self.bmp_w + ix) as usize] >= 0 { 1.0 } else { 0.0 }
        };
        let (x0, y0) = (fx as i32, fy as i32);
        occ(x0, y0) * (1.0 - tx) * (1.0 - ty) + occ(x0 + 1, y0) * tx * (1.0 - ty) + occ(x0, y0 + 1) * (1.0 - tx) * ty + occ(x0 + 1, y0 + 1) * tx * ty
    }

    /// Outward normal of the smooth shape at a local point (−∇field, central
    /// differences ±0.5 cell). A circle: radial; gear teeth: along the tooth sides.
    pub(crate) fn shape_normal(&self, lx: f32, ly: f32, cell_size: f32) -> Option<(f32, f32)> {
        let e = 0.5 * cell_size;
        let gx = self.shape_field(lx + e, ly, cell_size) - self.shape_field(lx - e, ly, cell_size);
        let gy = self.shape_field(lx, ly + e, cell_size) - self.shape_field(lx, ly - e, cell_size);
        let len = (gx * gx + gy * gy).sqrt();
        (len > 1e-6).then(|| (-gx / len, -gy / len))
    }

    /// Coarse classification of a world cell centred at local point (lx, ly):
    /// Some(true): fully inside the smooth shape, Some(false): fully outside, None:
    /// boundary (needs sampling). A world cell reaches ≤ 0.71 cell from its centre
    /// at any rotation, so a 4×4 block of map cells around floor(g) is enough.
    pub(crate) fn coarse_class(&self, lx: f32, ly: f32, cell_size: f32) -> Option<bool> {
        let gx = (self.com_local.0 + lx / cell_size).floor() as i32;
        let gy = (self.com_local.1 + ly / cell_size).floor() as i32;
        let (mut any_in, mut any_out) = (false, false);
        for y in gy - 1..=gy + 2 {
            for x in gx - 1..=gx + 2 {
                let ix = x - self.bmp_min.0;
                let iy = y - self.bmp_min.1;
                let occ = ix >= 0 && iy >= 0 && ix < self.bmp_w && iy < self.bmp_h && self.bmp[(iy * self.bmp_w + ix) as usize] >= 0;
                if occ { any_in = true } else { any_out = true }
                if any_in && any_out {
                    return None;
                }
            }
        }
        Some(any_in)
    }

    /// Vector rotated from the body frame to the world.
    pub(crate) fn rotate(&self, x: f32, y: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        (x * c - y * s, x * s + y * c)
    }

    /// Velocity of a body point with arm r [m, in the world] from the centre of mass.
    pub(crate) fn point_velocity(&self, rx: f32, ry: f32) -> (f32, f32) {
        (self.vel_x - self.angular_vel * ry, self.vel_y + self.angular_vel * rx)
    }
}

/// Max simultaneous bodies.
pub const MAX_ROTATING_BODIES: usize = 64;
/// Max cells per body.
pub const MAX_ROTATING_BODY_CELLS: usize = 4_000;

/// Body physics substeps per tick (constraints and contacts computed in each).
pub const BODY_SUBSTEPS: usize = 8;
/// Impulse solver iterations per substep.
pub const SOLVER_ITERATIONS: usize = 10;
/// Drag coefficient of a body face in fluid (a flat face ⟂ to the flow).
pub const DRAG_COEFFICIENT: f32 = 1.0;
/// Coulomb friction coefficient in contacts.
pub const CONTACT_FRICTION: f32 = 0.5;
/// Contact restitution (0 = inelastic).
pub const RESTITUTION: f32 = 0.1;
/// Below this impact speed [m/s] restitution is skipped (prevents resting
/// bodies from jittering).
pub const RESTITUTION_THRESHOLD_M_S: f32 = 0.5;
/// Position correction (Baumgarte): fraction of the error removed per substep.
pub const BAUMGARTE: f32 = 0.2;
/// Allowed penetration without correction [m].
pub const PENETRATION_SLOP_M: f32 = 0.005;

pub const SLEEP_LINEAR_SPEED_M_S: f32 = 0.02;
pub const SLEEP_ANGULAR_SPEED_RAD_S: f32 = 0.02;
pub const SLEEP_TICKS: u32 = 60;
