//! Rigid bodies: creation, physics step (substeps, contacts, constraints),
//! rasterisation into the grid.

use super::*;
use crate::simulation::rotating_body::{
    BAUMGARTE, BODY_SUBSTEPS, CONTACT_FRICTION, PENETRATION_SLOP_M, RESTITUTION_THRESHOLD_M_S,
    SOLVER_ITERATIONS,
};

/// Point contact: body `a` pushed along `n` away from an obstacle (terrain or
/// body `b`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Contact {
    pub a: usize,
    pub b: Option<usize>,
    /// Arms from the centres of mass to the contact point [m, in the world].
    pub ra: (f32, f32),
    pub rb: (f32, f32),
    pub n: (f32, f32),
    pub depth_m: f32,
    pub normal_mass: f32,
    pub tangent_mass: f32,
    pub velocity_target: f32,
    pub lambda_n: f32,
    pub lambda_t: f32,
}

/// Contact manifold: up to 2 points of one (body, obstacle) pair with a common
/// normal; normal impulses solved as a block (2×2 LCP as in Box2D), so a
/// symmetric impact gives a symmetric response.
#[derive(Clone, Copy, Debug)]
pub(super) struct Manifold {
    pub a: usize,
    pub b: Option<usize>,
    pub n: (f32, f32),
    pub pts: [Contact; 2],
    pub count: usize,
}

/// Rasterisation supersampling (per axis).
const RASTER_SAMPLES: usize = 8;

#[inline]
fn cross(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    ax * by - ay * bx
}

impl Grid {
    /// Creates a body from cells (anchor = top-left corner in the world). Returns
    /// the body index or None (limits, empty list, zero mass).
    pub fn spawn_rotating_body(
        &mut self,
        anchor_x: f32,
        anchor_y: f32,
        cells: Vec<RotatingBodyCellSpec>,
    ) -> Option<usize> {
        if cells.is_empty() || cells.len() > MAX_ROTATING_BODY_CELLS {
            return None;
        }
        if self.rotating_bodies.len() >= MAX_ROTATING_BODIES {
            return None;
        }
        let cell_size = heat::CELL_SIZE_M;
        let cell_volume = combustion::CELL_VOLUME_M3;

        let mut total_mass = 0.0f32;
        let mut com_dx = 0.0f32;
        let mut com_dy = 0.0f32;
        for c in &cells {
            let m = properties(c.material).density * cell_volume;
            total_mass += m;
            com_dx += m * c.dx as f32;
            com_dy += m * c.dy as f32;
        }
        if total_mass <= 0.0 {
            return None;
        }
        com_dx /= total_mass;
        com_dy /= total_mass;

        // Shape bitmap.
        let min_x = cells.iter().map(|c| c.dx).min().unwrap();
        let max_x = cells.iter().map(|c| c.dx).max().unwrap();
        let min_y = cells.iter().map(|c| c.dy).min().unwrap();
        let max_y = cells.iter().map(|c| c.dy).max().unwrap();
        let bw = max_x - min_x + 1;
        let bh = max_y - min_y + 1;
        let mut bmp = vec![-1i32; (bw * bh) as usize];
        for (k, c) in cells.iter().enumerate() {
            bmp[((c.dy - min_y) * bw + (c.dx - min_x)) as usize] = k as i32;
        }
        let occupied = |x: i32, y: i32| -> bool {
            let (ix, iy) = (x - min_x, y - min_y);
            ix >= 0 && iy >= 0 && ix < bw && iy < bh && bmp[(iy * bw + ix) as usize] >= 0
        };

        let mut body_cells = Vec::with_capacity(cells.len());
        let mut inertia = 0.0f32;
        let mut max_r2 = 0.0f32;
        let mut surface_points = Vec::new();
        for c in &cells {
            let lx = (c.dx as f32 - com_dx) * cell_size;
            let ly = (c.dy as f32 - com_dy) * cell_size;
            let m = properties(c.material).density * cell_volume;
            // Moment of inertia of a square of side s: m·(r² + s²/6).
            inertia += m * (lx * lx + ly * ly + cell_size * cell_size / 6.0);
            max_r2 = max_r2.max(lx * lx + ly * ly);
            body_cells.push(RotatingBodyCell {
                local_x_m: lx,
                local_y_m: ly,
                material: c.material,
                temperature: c.temperature,
            });
            for (ddx, ddy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                if !occupied(c.dx + ddx, c.dy + ddy) {
                    let h = 0.5 * cell_size;
                    // The face centre and two points near its ends (edges and corners also touch
                    // the terrain).
                    for t in [-0.4f32, 0.0, 0.4] {
                        let (px, py) = if ddx != 0 {
                            (lx + ddx as f32 * h, ly + t * cell_size)
                        } else {
                            (lx + t * cell_size, ly + ddy as f32 * h)
                        };
                        surface_points.push((px, py, ddx as f32, ddy as f32));
                    }
                }
            }
        }
        let bounding_radius_cells = max_r2.sqrt() / cell_size + 1.0;

        self.rotating_bodies.push(RotatingBody {
            cells: body_cells,
            bmp_min: (min_x, min_y),
            bmp_w: bw,
            bmp_h: bh,
            bmp,
            com_local: (com_dx, com_dy),
            surface_points,
            bounding_radius_cells,
            pos_x: anchor_x + com_dx,
            pos_y: anchor_y + com_dy,
            angle: 0.0,
            vel_x: 0.0,
            vel_y: 0.0,
            angular_vel: 0.0,
            mass_kg: total_mass,
            moment_of_inertia: inertia,
            force: (0.0, 0.0),
            torque: 0.0,
            drag_k: 0.0,
            drag_k_ang: 0.0,
            added_mass: 0.0,
            added_inertia: 0.0,
            fixed: false,
            no_collide: false,
            sleep_ticks: 0,
            sleeping: false,
        });
        let idx = self.rotating_bodies.len() - 1;
        self.rasterize_bodies_impl(true, true);
        Some(idx)
    }

    /// Pins (fixes to the world) or frees a body.
    /// Turns the body's collisions with terrain and other bodies on/off (it always
    /// displaces gas and liquid).
    pub fn set_body_collides(&mut self, idx: usize, collides: bool) {
        if let Some(b) = self.rotating_bodies.get_mut(idx) {
            b.no_collide = !collides;
            b.sleeping = false;
            b.sleep_ticks = 0;
        }
    }

    pub fn body_collides(&self, idx: usize) -> bool {
        self.rotating_bodies.get(idx).is_some_and(|b| !b.no_collide)
    }

    pub fn set_body_fixed(&mut self, idx: usize, fixed: bool) {
        if let Some(b) = self.rotating_bodies.get_mut(idx) {
            b.fixed = fixed;
            b.vel_x = 0.0;
            b.vel_y = 0.0;
            b.angular_vel = 0.0;
            b.sleeping = false;
        }
    }

    /// Draws bodies into the view buffer by the inverse method: each view cell in a
    /// body's bounds asks which body cell covers it; no holes when rotated. `tint`
    /// gets the body index and colour, returns the final colour.
    pub fn render_bodies_viewport(
        &self,
        out: &mut [u8],
        cam: (isize, isize),
        vp_w: usize,
        vp_h: usize,
        tint: impl Fn(usize, [u8; 4]) -> [u8; 4],
    ) {
        let cs = heat::CELL_SIZE_M;
        for (bi, body) in self.rotating_bodies.iter().enumerate() {
            let r = body.bounding_radius_cells.ceil() as isize + 1;
            let (cx, cy) = (body.pos_x.round() as isize, body.pos_y.round() as isize);
            for wy in (cy - r).max(cam.1)..=(cy + r).min(cam.1 + vp_h as isize - 1) {
                for wx in (cx - r).max(cam.0)..=(cx + r).min(cam.0 + vp_w as isize - 1) {
                    let (lx, ly) = body.world_cells_to_local(wx as f32, wy as f32, cs);
                    let Some(ci) = body.cell_at_local(lx, ly, cs) else { continue };
                    let c = &body.cells[ci];
                    let color = tint(bi, crate::materials::color_for(c.material, c.temperature));
                    let i = ((wy - cam.1) as usize * vp_w + (wx - cam.0) as usize) * 4;
                    out[i..i + 4].copy_from_slice(&color);
                }
            }
        }
    }

    /// Cells of all bodies to draw: (x, y, material, temperature, body).
    #[allow(dead_code)]
    pub fn rotating_body_render_cells_owned(&self) -> Vec<(usize, usize, Material, f32, usize)> {
        let mut out = Vec::new();
        let cs = heat::CELL_SIZE_M;
        for (bi, body) in self.rotating_bodies.iter().enumerate() {
            for c in &body.cells {
                let (wx, wy) = body.local_to_world_cells(c.local_x_m, c.local_y_m, cs);
                let (wx, wy) = (wx.round() as isize, wy.round() as isize);
                if wx >= 0 && wy >= 0 && (wx as usize) < self.width && (wy as usize) < self.height {
                    out.push((wx as usize, wy as usize, c.material, c.temperature, bi));
                }
            }
        }
        out
    }

    pub fn rotating_body_count(&self) -> usize {
        self.rotating_bodies.len()
    }

    /// All bodies containing a world point [cells] (UI tools: a joint where two
    /// bodies overlap connects them to each other).
    pub fn bodies_at_world(&self, wx: f32, wy: f32) -> Vec<usize> {
        let cs = heat::CELL_SIZE_M;
        (0..self.rotating_bodies.len())
            .filter(|&i| {
                let b = &self.rotating_bodies[i];
                let (lx, ly) = b.world_cells_to_local(wx, wy, cs);
                b.cell_at_local(lx, ly, cs).is_some()
            })
            .collect()
    }

    /// A body's "working" radius [cells]: the mean distance of boundary points from
    /// the centre of mass (for a gear ≈ the pitch radius).
    pub fn body_radius_cells(&self, idx: usize) -> f32 {
        let cs = heat::CELL_SIZE_M;
        let Some(b) = self.rotating_bodies.get(idx) else { return 1.0 };
        if b.surface_points.is_empty() {
            return b.bounding_radius_cells.max(0.5);
        }
        let sum: f32 = b.surface_points.iter().map(|&(lx, ly, _, _)| (lx * lx + ly * ly).sqrt()).sum();
        (sum / b.surface_points.len() as f32 / cs).max(0.5)
    }

    pub fn body_is_fixed(&self, idx: usize) -> bool {
        self.rotating_bodies.get(idx).is_some_and(|b| b.fixed)
    }

    pub fn body_mass_kg(&self, idx: usize) -> f32 {
        self.rotating_bodies.get(idx).map(|b| b.mass_kg).unwrap_or(0.0)
    }

    /// Removes a body together with its constraints and the rules about it; indices
    /// in the remaining constraints and rules are renumbered, and the body's imprint
    /// in the gas is released (gas from the neighbours fills the cells).
    pub fn remove_rotating_body(&mut self, idx: usize) {
        if idx >= self.rotating_bodies.len() {
            return;
        }
        let mut j = self.joints.len();
        while j > 0 {
            j -= 1;
            let jt = &self.joints[j];
            if jt.body_b == idx || jt.body_a == Some(idx) {
                self.remove_joint(j);
            }
        }
        for jt in &mut self.joints {
            if jt.body_b > idx {
                jt.body_b -= 1;
            }
            if let Some(a) = &mut jt.body_a {
                if *a > idx {
                    *a -= 1;
                }
            }
        }
        let refers = |s: &Sensor| match *s {
            Sensor::BodyAngle { body, .. } | Sensor::BodyRpm { body } | Sensor::BodyPositionX { body } | Sensor::BodyPositionY { body } => Some(body),
            _ => None,
        };
        let mut k = 0;
        while k < self.automation_rules.len() {
            let r = &self.automation_rules[k];
            let hit = refers(&r.sensor) == Some(idx) || r.gate.as_ref().and_then(|g| refers(&g.sensor)) == Some(idx);
            if hit {
                self.remove_automation_rule(k);
                continue;
            }
            let r = &mut self.automation_rules[k];
            for s in std::iter::once(&mut r.sensor).chain(r.gate.as_mut().map(|g| &mut g.sensor)) {
                match s {
                    Sensor::BodyAngle { body, .. } | Sensor::BodyRpm { body } | Sensor::BodyPositionX { body } | Sensor::BodyPositionY { body } => {
                        if *body > idx {
                            *body -= 1;
                        }
                    }
                    _ => {}
                }
            }
            k += 1;
        }
        self.rotating_bodies.remove(idx);
        self.rasterize_bodies();
    }

    /// Body occupying a world point [cells] (for selection in the UI).
    pub fn body_at_world(&self, wx: f32, wy: f32) -> Option<usize> {
        let cs = heat::CELL_SIZE_M;
        self.rotating_bodies.iter().position(|b| {
            let (lx, ly) = b.world_cells_to_local(wx, wy, cs);
            b.cell_at_local(lx, ly, cs).is_some()
        })
    }

    /// Body angle [rad] and angular velocity [rad/s] (sensors).
    pub fn body_kinematics(&self, idx: usize) -> Option<(f32, f32, f32, f32)> {
        self.rotating_bodies.get(idx).map(|b| (b.pos_x, b.pos_y, b.angle, b.angular_vel))
    }

    /// Whether a terrain cell is an obstacle for bodies (a solid; gas and liquid
    /// are not; liquid acts by buoyancy).
    fn terrain_solid(&self, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            return true;
        }
        let m = self.material[y as usize * self.width + x as usize];
        !properties(m).is_gas && !is_liquid(m) && !crate::materials::is_body_void(m)
    }

    /// Contact of a point in an obstacle cell: picks the exposed face with the
    /// shortest way out (exact normal and depth); when no face is exposed (the
    /// interior), the neighbourhood gradient and a stepwise search. `fx, fy`: the
    /// point's position in the cell (−0.5..0.5), `solid(dx, dy)`: whether the
    /// obstacle's neighbour is also an obstacle.
    fn cell_exit(fx: f32, fy: f32, solid: impl Fn(i32, i32) -> bool) -> Option<((f32, f32), f32)> {
        let mut best: Option<((f32, f32), f32)> = None;
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            if solid(dx, dy) {
                continue;
            }
            let dist = 0.5 - (fx * dx as f32 + fy * dy as f32);
            if best.is_none_or(|(_, d)| dist < d) {
                best = Some(((dx as f32, dy as f32), dist.max(0.0)));
            }
        }
        best
    }

    /// Contact of point `p` [cells] with the terrain: normal (out of the obstacle)
    /// and depth [m], if the point is inside a solid.
    fn terrain_contact(&self, px: f32, py: f32) -> Option<((f32, f32), f32)> {
        let (cx, cy) = (px.round() as isize, py.round() as isize);
        if !self.terrain_solid(cx, cy) {
            return None;
        }
        let (fx, fy) = (px - cx as f32, py - cy as f32);
        if let Some((n, d)) = Self::cell_exit(fx, fy, |dx, dy| self.terrain_solid(cx + dx as isize, cy + dy as isize)) {
            return Some((n, d * heat::CELL_SIZE_M));
        }
        let mut nx = 0.0f32;
        let mut ny = 0.0f32;
        for (ddx, ddy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
            if !self.terrain_solid(cx + ddx, cy + ddy) {
                nx += ddx as f32;
                ny += ddy as f32;
            }
        }
        let len = (nx * nx + ny * ny).sqrt();
        let (nx, ny) = if len > 1e-6 { (nx / len, ny / len) } else { (0.0, -1.0) };
        let mut d = 0.0f32;
        while d < 3.0 {
            d += 0.05;
            let (qx, qy) = (px + nx * d, py + ny * d);
            if !self.terrain_solid(qx.round() as isize, qy.round() as isize) {
                break;
            }
        }
        Some(((nx, ny), d * heat::CELL_SIZE_M))
    }

    /// Contact of a world point with body `b`: normal out of `b` and depth.
    fn body_contact(body: &RotatingBody, px: f32, py: f32) -> Option<((f32, f32), f32)> {
        let cs = heat::CELL_SIZE_M;
        let (lx, ly) = body.world_cells_to_local(px, py, cs);
        body.cell_at_local(lx, ly, cs)?;
        let gxf = body.com_local.0 + lx / cs;
        let gyf = body.com_local.1 + ly / cs;
        let (gx, gy) = (gxf.round() as i32, gyf.round() as i32);
        let occ = |x: i32, y: i32| -> bool {
            let (ix, iy) = (x - body.bmp_min.0, y - body.bmp_min.1);
            ix >= 0 && iy >= 0 && ix < body.bmp_w && iy < body.bmp_h && body.bmp[(iy * body.bmp_w + ix) as usize] >= 0
        };
        let (lnx, lny, depth_cells) =
            if let Some(((nx, ny), d)) = Self::cell_exit(gxf - gx as f32, gyf - gy as f32, |dx, dy| occ(gx + dx, gy + dy)) {
                (nx, ny, d)
            } else {
                let mut nx = 0.0f32;
                let mut ny = 0.0f32;
                for (ddx, ddy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    if !occ(gx + ddx, gy + ddy) {
                        nx += ddx as f32;
                        ny += ddy as f32;
                    }
                }
                let len = (nx * nx + ny * ny).sqrt();
                let (nx, ny) = if len > 1e-6 {
                    (nx / len, ny / len)
                } else {
                    let l = (lx * lx + ly * ly).sqrt().max(1e-6);
                    (lx / l, ly / l)
                };
                let mut d = 0.0f32;
                while d < 3.0 {
                    d += 0.05;
                    if body.cell_at_local(lx + nx * d * cs, ly + ny * d * cs, cs).is_none() {
                        break;
                    }
                }
                (nx, ny, d)
            };
        let (wnx, wny) = body.rotate(lnx, lny);
        Some(((wnx, wny), depth_cells * cs))
    }

    /// Groups raw contacts into manifolds: the same pair and a similar normal
    /// (cos > 0.9) → one group, and from it the 2 extreme points along the tangent.
    fn build_manifolds(raw: &[Contact], out: &mut Vec<Manifold>) {
        out.clear();
        let mut used = vec![false; raw.len()];
        for i in 0..raw.len() {
            if used[i] {
                continue;
            }
            let c0 = raw[i];
            let mut group = vec![i];
            used[i] = true;
            let (mut nx, mut ny) = c0.n;
            for k in i + 1..raw.len() {
                if used[k] || raw[k].a != c0.a || raw[k].b != c0.b {
                    continue;
                }
                if raw[k].n.0 * c0.n.0 + raw[k].n.1 * c0.n.1 > 0.9 {
                    used[k] = true;
                    group.push(k);
                    nx += raw[k].n.0;
                    ny += raw[k].n.1;
                }
            }
            let len = (nx * nx + ny * ny).sqrt().max(1e-9);
            let n = (nx / len, ny / len);
            let t = (-n.1, n.0);
            let proj = |c: &Contact| c.ra.0 * t.0 + c.ra.1 * t.1;
            let lo = *group.iter().min_by(|&&x, &&y| proj(&raw[x]).total_cmp(&proj(&raw[y]))).unwrap();
            let hi = *group.iter().max_by(|&&x, &&y| proj(&raw[x]).total_cmp(&proj(&raw[y]))).unwrap();
            let mut p0 = raw[lo];
            p0.n = n;
            let mut m = Manifold { a: c0.a, b: c0.b, n, pts: [p0, p0], count: 1 };
            if hi != lo && (proj(&raw[hi]) - proj(&raw[lo])).abs() > 1e-4 {
                let mut p1 = raw[hi];
                p1.n = n;
                m.pts[1] = p1;
                m.count = 2;
            }
            // Depth of the manifold points: the largest in the group (the worst
            // penetration decides the push-out).
            let max_depth = group.iter().map(|&k| raw[k].depth_m).fold(0.0f32, f32::max);
            for p in m.pts.iter_mut().take(m.count) {
                p.depth_m = p.depth_m.max(max_depth * 0.5);
            }
            out.push(m);
        }
    }

    fn generate_contacts(&self, bodies: &[RotatingBody], out: &mut Vec<Contact>, no_collide: &[(usize, usize)]) {
        out.clear();
        let cs = heat::CELL_SIZE_M;
        for (ia, a) in bodies.iter().enumerate() {
            if a.fixed || a.no_collide {
                continue;
            }
            for &(lx, ly, _, _) in &a.surface_points {
                let (px, py) = a.local_to_world_cells(lx, ly, cs);
                let ra = ((px - a.pos_x) * cs, (py - a.pos_y) * cs);
                if let Some((n, depth)) = self.terrain_contact(px, py) {
                    out.push(Contact {
                        a: ia, b: None, ra, rb: (0.0, 0.0), n, depth_m: depth,
                        normal_mass: 0.0, tangent_mass: 0.0, velocity_target: 0.0, lambda_n: 0.0, lambda_t: 0.0,
                    });
                }
                for (ib, b) in bodies.iter().enumerate() {
                    if ib == ia || b.no_collide || no_collide.contains(&(ia.min(ib), ia.max(ib))) {
                        continue;
                    }
                    let (dx, dy) = (b.pos_x - a.pos_x, b.pos_y - a.pos_y);
                    let r = a.bounding_radius_cells + b.bounding_radius_cells;
                    if dx * dx + dy * dy > r * r {
                        continue;
                    }
                    if let Some((n, depth)) = Self::body_contact(b, px, py) {
                        let rb = ((px - b.pos_x) * cs, (py - b.pos_y) * cs);
                        out.push(Contact {
                            a: ia, b: Some(ib), ra, rb, n, depth_m: depth,
                            normal_mass: 0.0, tangent_mass: 0.0, velocity_target: 0.0, lambda_n: 0.0, lambda_t: 0.0,
                        });
                    }
                }
            }
        }
    }

    /// Body physics step: BODY_SUBSTEPS substeps, each with external forces
    /// (gravity, gas/liquid), contacts and constraints (sequential impulses),
    /// position integration. Finally rasterisation into the grid.
    pub fn step_rotating_bodies(&mut self, dt: f32) {
        if self.rotating_bodies.is_empty() {
            return;
        }
        self.compute_body_fluid_forces();
        let mut bodies = std::mem::take(&mut self.rotating_bodies);
        let mut joints = std::mem::take(&mut self.joints);
        let cs = heat::CELL_SIZE_M;
        let h = dt / BODY_SUBSTEPS as f32;
        let g = self.gravity_m_s2;

        // Waking: a constraint with a waking body, a significant change of fluid force.
        for j in &joints {
            let awake = |i: Option<usize>| i.is_some_and(|i| !bodies[i].sleeping);
            if awake(j.body_a) || awake(Some(j.body_b)) {
                if let Some(a) = j.body_a {
                    bodies[a].sleeping = false;
                }
                bodies[j.body_b].sleeping = false;
            }
        }
        for b in bodies.iter_mut() {
            if b.sleeping {
                let w = b.mass_kg * g;
                let excess = ((b.force.0).powi(2) + (b.force.1 + 0.0).powi(2)).sqrt();
                if excess > 0.2 * w.max(1e-6) && excess > 1e-3 {
                    b.sleeping = false;
                    b.sleep_ticks = 0;
                }
            }
        }

        let mut contacts: Vec<Contact> = Vec::new();
        let mut manifolds: Vec<Manifold> = Vec::new();
        let no_collide = Self::no_collide_pairs(&joints);
        for _ in 0..BODY_SUBSTEPS {
            // External forces.
            for b in bodies.iter_mut() {
                if b.fixed || b.sleeping {
                    continue;
                }
                // Added mass from the liquid: fluid forces and weight accelerate the body
                // together with the liquid around it.
                let im = if b.inv_mass() > 0.0 { 1.0 / (b.mass_kg + b.added_mass) } else { 0.0 };
                b.vel_x += h * b.force.0 * im;
                b.vel_y += h * (g * b.mass_kg + b.force.1) * im;
                let ii = if b.inv_inertia() > 0.0 { 1.0 / (b.moment_of_inertia + b.added_inertia) } else { 0.0 };
                b.angular_vel += h * b.torque * ii;
                // Fluid drag, implicit (stable also for light bodies).
                let speed = (b.vel_x * b.vel_x + b.vel_y * b.vel_y).sqrt();
                let damp = 1.0 / (1.0 + b.drag_k * speed * h * im);
                b.vel_x *= damp;
                b.vel_y *= damp;
                b.angular_vel /= 1.0 + b.drag_k_ang * b.angular_vel.abs() * h * ii;
            }
            // Contacts → manifolds.
            self.generate_contacts(&bodies, &mut contacts, &no_collide);
            Self::build_manifolds(&contacts, &mut manifolds);
            for c in manifolds.iter_mut().flat_map(|m| m.pts[..m.count].iter_mut()) {
                let a = &bodies[c.a];
                let (ima, iia) = (a.inv_mass(), a.inv_inertia());
                let (imb, iib) = match c.b {
                    Some(b) => (bodies[b].inv_mass(), bodies[b].inv_inertia()),
                    None => (0.0, 0.0),
                };
                let rn_a = cross(c.ra.0, c.ra.1, c.n.0, c.n.1);
                let rn_b = cross(c.rb.0, c.rb.1, c.n.0, c.n.1);
                let kn = ima + imb + iia * rn_a * rn_a + iib * rn_b * rn_b;
                c.normal_mass = if kn > 0.0 { 1.0 / kn } else { 0.0 };
                let t = (-c.n.1, c.n.0);
                let rt_a = cross(c.ra.0, c.ra.1, t.0, t.1);
                let rt_b = cross(c.rb.0, c.rb.1, t.0, t.1);
                let kt = ima + imb + iia * rt_a * rt_a + iib * rt_b * rt_b;
                c.tangent_mass = if kt > 0.0 { 1.0 / kt } else { 0.0 };
                // Target separation velocity: bounce (restitution) or push-out from
                // penetration (Baumgarte), whichever is larger.
                let va = a.point_velocity(c.ra.0, c.ra.1);
                let vb = c.b.map(|b| bodies[b].point_velocity(c.rb.0, c.rb.1)).unwrap_or((0.0, 0.0));
                let vn = (va.0 - vb.0) * c.n.0 + (va.1 - vb.1) * c.n.1;
                let bounce = if vn < -RESTITUTION_THRESHOLD_M_S { -RESTITUTION * vn } else { 0.0 };
                let push = BAUMGARTE / h * (c.depth_m - PENETRATION_SLOP_M).max(0.0);
                c.velocity_target = bounce.max(push);
                // Contact with a waking body wakes a sleeping one.
                if let Some(b) = c.b {
                    if bodies[c.a].sleeping != bodies[b].sleeping && vn.abs() > 0.05 {
                        bodies[c.a].sleeping = false;
                        bodies[b].sleeping = false;
                    }
                }
            }
            Self::apply_springs(&joints, &mut bodies, h);
            Self::prepare_joints(&mut joints, &mut bodies);
            for _ in 0..SOLVER_ITERATIONS {
                Self::solve_joints_velocity(&mut joints, &mut bodies, h);
                Self::solve_manifolds(&mut manifolds, &mut bodies);
            }
            // Position integration.
            for b in bodies.iter_mut() {
                if b.fixed || b.sleeping {
                    continue;
                }
                b.pos_x += b.vel_x * h / cs;
                b.pos_y += b.vel_y * h / cs;
                b.angle += b.angular_vel * h;
            }
            // Constraint position correction (no effect on velocities).
            for _ in 0..4 {
                Self::solve_joints_position(&joints, &mut bodies);
            }
        }

        // Putting free bodies (without constraints) to sleep.
        for (idx, b) in bodies.iter_mut().enumerate() {
            if b.fixed {
                continue;
            }
            let jointed = joints.iter().any(|j| j.body_b == idx || j.body_a == Some(idx));
            let lin = (b.vel_x * b.vel_x + b.vel_y * b.vel_y).sqrt();
            if !jointed && lin < SLEEP_LINEAR_SPEED_M_S && b.angular_vel.abs() < SLEEP_ANGULAR_SPEED_RAD_S {
                b.sleep_ticks += 1;
            } else {
                b.sleep_ticks = 0;
                b.sleeping = false;
            }
            if b.sleep_ticks >= SLEEP_TICKS {
                b.sleeping = true;
                b.vel_x = 0.0;
                b.vel_y = 0.0;
                b.angular_vel = 0.0;
            }
        }

        self.rotating_bodies = bodies;
        self.joints = joints;
        self.rasterize_bodies();
    }

    fn normal_velocity(bodies: &[RotatingBody], c: &Contact) -> f32 {
        let va = bodies[c.a].point_velocity(c.ra.0, c.ra.1);
        let vb = c.b.map(|b| bodies[b].point_velocity(c.rb.0, c.rb.1)).unwrap_or((0.0, 0.0));
        (va.0 - vb.0) * c.n.0 + (va.1 - vb.1) * c.n.1
    }

    fn solve_manifolds(manifolds: &mut [Manifold], bodies: &mut [RotatingBody]) {
        for m in manifolds.iter_mut() {
            // Tarcie (per punkt, |λt| ≤ μ·λn).
            for k in 0..m.count {
                let c = m.pts[k];
                let va = bodies[c.a].point_velocity(c.ra.0, c.ra.1);
                let vb = c.b.map(|b| bodies[b].point_velocity(c.rb.0, c.rb.1)).unwrap_or((0.0, 0.0));
                let t = (-c.n.1, c.n.0);
                let vt = (va.0 - vb.0) * t.0 + (va.1 - vb.1) * t.1;
                let max_f = CONTACT_FRICTION * c.lambda_n;
                let old = c.lambda_t;
                let new = (old - c.tangent_mass * vt).clamp(-max_f, max_f);
                m.pts[k].lambda_t = new;
                let d = new - old;
                Self::apply_contact_impulse(bodies, &c, t.0 * d, t.1 * d);
            }
            // Normals.
            if m.count == 1 {
                let c = m.pts[0];
                let vn = Self::normal_velocity(bodies, &c);
                let old = c.lambda_n;
                let new = (old + c.normal_mass * (c.velocity_target - vn)).max(0.0);
                m.pts[0].lambda_n = new;
                let d = new - old;
                Self::apply_contact_impulse(bodies, &c, c.n.0 * d, c.n.1 * d);
                continue;
            }
            // 2×2 block (Box2D): K·x + b ≥ 0, x ≥ 0, complementarity.
            let (c1, c2) = (m.pts[0], m.pts[1]);
            let (ima, iia) = (bodies[m.a].inv_mass(), bodies[m.a].inv_inertia());
            let (imb, iib) = m.b.map(|b| (bodies[b].inv_mass(), bodies[b].inv_inertia())).unwrap_or((0.0, 0.0));
            let rn1a = cross(c1.ra.0, c1.ra.1, m.n.0, m.n.1);
            let rn2a = cross(c2.ra.0, c2.ra.1, m.n.0, m.n.1);
            let rn1b = cross(c1.rb.0, c1.rb.1, m.n.0, m.n.1);
            let rn2b = cross(c2.rb.0, c2.rb.1, m.n.0, m.n.1);
            let k11 = ima + imb + iia * rn1a * rn1a + iib * rn1b * rn1b;
            let k22 = ima + imb + iia * rn2a * rn2a + iib * rn2b * rn2b;
            let k12 = ima + imb + iia * rn1a * rn2a + iib * rn1b * rn2b;
            let det = k11 * k22 - k12 * k12;
            if k11 * k11 >= 1000.0 * det {
                // Ill-conditioned (the points almost coincide): one by one.
                for k in 0..2 {
                    let c = m.pts[k];
                    let vn = Self::normal_velocity(bodies, &c);
                    let old = c.lambda_n;
                    let new = (old + c.normal_mass * (c.velocity_target - vn)).max(0.0);
                    m.pts[k].lambda_n = new;
                    let d = new - old;
                    Self::apply_contact_impulse(bodies, &c, c.n.0 * d, c.n.1 * d);
                }
                continue;
            }
            let a1 = c1.lambda_n;
            let a2 = c2.lambda_n;
            let vn1 = Self::normal_velocity(bodies, &c1) - c1.velocity_target;
            let vn2 = Self::normal_velocity(bodies, &c2) - c2.velocity_target;
            let b1 = vn1 - (k11 * a1 + k12 * a2);
            let b2 = vn2 - (k12 * a1 + k22 * a2);
            let solve = |x1: f32, x2: f32| (x1, x2);
            let (x1, x2) = {
                let x1 = -(k22 * b1 - k12 * b2) / det;
                let x2 = -(-k12 * b1 + k11 * b2) / det;
                if x1 >= 0.0 && x2 >= 0.0 {
                    solve(x1, x2)
                } else {
                    let x1 = -b1 / k11;
                    if x1 >= 0.0 && k12 * x1 + b2 >= 0.0 {
                        solve(x1, 0.0)
                    } else {
                        let x2 = -b2 / k22;
                        if x2 >= 0.0 && k12 * x2 + b1 >= 0.0 {
                            solve(0.0, x2)
                        } else {
                            solve(0.0, 0.0)
                        }
                    }
                }
            };
            let (d1, d2) = (x1 - a1, x2 - a2);
            m.pts[0].lambda_n = x1;
            m.pts[1].lambda_n = x2;
            Self::apply_contact_impulse(bodies, &c1, m.n.0 * d1, m.n.1 * d1);
            Self::apply_contact_impulse(bodies, &c2, m.n.0 * d2, m.n.1 * d2);
        }
    }

    fn apply_contact_impulse(bodies: &mut [RotatingBody], c: &Contact, px: f32, py: f32) {
        {
            let a = &mut bodies[c.a];
            let (im, ii) = (a.inv_mass(), a.inv_inertia());
            a.vel_x += im * px;
            a.vel_y += im * py;
            a.angular_vel += ii * cross(c.ra.0, c.ra.1, px, py);
        }
        if let Some(b) = c.b {
            let b = &mut bodies[b];
            let (im, ii) = (b.inv_mass(), b.inv_inertia());
            b.vel_x -= im * px;
            b.vel_y -= im * py;
            b.angular_vel -= ii * cross(c.rb.0, c.rb.1, px, py);
        }
    }

    /// Rasterisation of bodies into the grid: the occupancy fraction of each cell
    /// (RASTER_SAMPLES² supersampling), owner and mask (≥ 50%), and then the gas
    /// reaction to the change of open volume (piston compression).
    pub(super) fn rasterize_bodies(&mut self) {
        self.rasterize_bodies_impl(false, true);
    }

    /// Rasterisation without the gas reaction (rebuilding the imprint after loading).
    pub(super) fn rasterize_bodies_silent(&mut self) {
        self.rasterize_bodies_impl(false, false);
    }

    /// `displace`: the body appeared abruptly (creation); the gas from the occupied
    /// volume is pushed to the neighbours, not compressed.
    fn rasterize_bodies_impl(&mut self, displace: bool, react: bool) {
        let cs = heat::CELL_SIZE_M;
        // Previous imprint (to compute the change of φ).
        let mut prev: Vec<(usize, f32)> = Vec::with_capacity(self.body_cells_touched.len());
        for &i in &self.body_cells_touched {
            prev.push((i, self.body_fraction[i]));
            self.body_fraction[i] = 0.0;
            self.body_owner[i] = -1;
            self.rotating_body_mask[i] = false;
        }
        let mut touched = std::mem::take(&mut self.body_cells_touched);
        touched.clear();
        let n = RASTER_SAMPLES as f32;
        // Imprint sampling in parallel over bodies (a body's rows also in parallel),
        // merged serially below in the same order as before; identical result.
        let (gw, gh) = (self.width as isize, self.height as isize);
        let footprints: Vec<Vec<(usize, u32)>> = self
            .rotating_bodies
            .par_iter()
            .map(|body| {
                let r = body.bounding_radius_cells.ceil() as isize + 1;
                let (cx, cy) = (body.pos_x.round() as isize, body.pos_y.round() as isize);
                let (rs, rc) = body.angle.sin_cos();
                ((cy - r).max(0)..=(cy + r).min(gh - 1))
                    .into_par_iter()
                    .map(|wy| {
                        let mut row = Vec::new();
                        for wx in (cx - r).max(0)..=(cx + r).min(gw - 1) {
                            let (clx, cly) = body.world_cells_to_local(wx as f32, wy as f32, cs);
                            let count = match body.coarse_class(clx, cly, cs) {
                                Some(true) => RASTER_SAMPLES as u32 * RASTER_SAMPLES as u32,
                                Some(false) => 0,
                                None => {
                                    let mut count = 0u32;
                                    for sy in 0..RASTER_SAMPLES {
                                        for sx in 0..RASTER_SAMPLES {
                                            let dx = (sx as f32 + 0.5) / n - 0.5;
                                            let dy = (sy as f32 + 0.5) / n - 0.5;
                                            let lx = clx + (dx * rc + dy * rs) * cs;
                                            let ly = cly + (-dx * rs + dy * rc) * cs;
                                            if body.inside_smooth(lx, ly, cs) {
                                                count += 1;
                                            }
                                        }
                                    }
                                    count
                                }
                            };
                            if count > 0 {
                                row.push((wy as usize * gw as usize + wx as usize, count));
                            }
                        }
                        row
                    })
                    .flatten_iter()
                    .collect()
            })
            .collect();
        for (bi, fp) in footprints.into_iter().enumerate() {
            for (i, count) in fp {
                let f = count as f32 / (n * n);
                if self.body_owner[i] < 0 {
                    touched.push(i);
                }
                if self.body_owner[i] < 0 || f > self.body_fraction[i] {
                    self.body_owner[i] = bi as i16;
                }
                self.body_fraction[i] = (self.body_fraction[i] + f).min(1.0);
            }
        }
        for &i in &touched {
            self.rotating_body_mask[i] = self.body_fraction[i] >= 0.5;
        }
        // Gas and liquid reaction to the occupancy change.
        let mut changed: Vec<(usize, f32, f32)> = Vec::new();
        for &(i, f_old) in &prev {
            let f_new = self.body_fraction[i];
            if (f_new - f_old).abs() > 1e-6 {
                changed.push((i, f_old, f_new));
            }
        }
        // Cells new in the imprint (not in the previous one): binary search instead
        // of linear (a flywheel is thousands of cells).
        let mut prev_sorted: Vec<usize> = prev.iter().map(|&(j, _)| j).collect();
        prev_sorted.sort_unstable();
        for &i in &touched {
            if prev_sorted.binary_search(&i).is_err() && self.body_fraction[i] > 0.0 {
                changed.push((i, 0.0, self.body_fraction[i]));
            }
        }
        self.body_cells_touched = touched;
        if !react {
            for &(i, _) in &prev {
                self.phi_prev[i] = 1.0 - self.body_fraction[i];
            }
            for k in 0..self.body_cells_touched.len() {
                let i = self.body_cells_touched[k];
                self.phi_prev[i] = 1.0 - self.body_fraction[i];
            }
            return;
        }
        // Liquid is incompressible: a body moving into liquid displaces it (cell → void
        // `BodyVoid`), moving out of a void leaves gas (when gas is nearby) or a hole
        // that liquid floods. Uncoverings first (holes from the same move), then
        // displacement: the liquid first fills the holes (flow around the body), only
        // then goes to the free surface.
        let mut covers: Vec<usize> = Vec::new();
        let mut holes: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for (i, f_old, f_new) in changed {
            let m = self.material[i];
            if is_liquid(m) && f_new >= 0.5 && f_old < 0.5 {
                covers.push(i);
            } else if m == Material::BodyVoid && f_old >= 0.5 && f_new < 0.5 {
                // Next to gas: gas from the neighbours; with no gas nearby: a hole that liquid
                // floods.
                if !self.void_to_gas(i, f_new) {
                    holes.insert(i);
                }
            } else {
                self.on_body_fraction_changed(i, f_old, f_new, displace);
            }
            self.wake_cell(i % self.width, i / self.width);
        }
        for i in covers {
            self.displace_liquid_from(i, &mut holes);
        }
        // Holes the displaced liquid did not fill (e.g. a body emerging through the
        // surface): filled straight from the surface.
        let mut left: Vec<usize> = holes.into_iter().collect();
        left.sort_unstable();
        for h in left {
            if self.is_hole(h) {
                self.fill_hole_from_surface(h);
            }
        }
    }

    /// A void uncovered by a body next to gas becomes gas from the neighbours
    /// (neighbour density × open volume). False: no gas nearby (a hole).
    fn void_to_gas(&mut self, i: usize, f_new: f32) -> bool {
        let refs: Vec<usize> = self.open_gas_neighbors(i).into_iter().filter(|&n| !self.rotating_body_mask[n]).collect();
        if refs.is_empty() {
            return false;
        }
        let phi = (1.0 - f_new).clamp(0.0, 1.0);
        self.material[i] = Material::Empty;
        self.gas[i] = species::NO_GAS;
        self.temperature[i] = self.temperature[refs[0]];
        self.phi_prev[i] = phi;
        let rho_ref = refs.iter().map(|&k| self.cell_gas_density(k)).sum::<f64>() / refs.len() as f64;
        let _ = self.exchange_with_open_neighbors(i, rho_ref * phi as f64);
        self.pressure[i] = self.cell_gas_pressure(i) as f32;
        self.pressure_solved[i] = self.pressure[i];
        true
    }

    /// Gas in a cell whose open volume changed from (1−f_old)·V to (1−f_new)·V.
    fn on_body_fraction_changed(&mut self, i: usize, f_old: f32, f_new: f32, displace: bool) {
        let m = self.material[i];
        // Liquid under a body stays in place (frozen until the body uncovers it):
        // buoyancy comes from the hydrostatic pressure around the body, so moving the
        // liquid is not needed, and the earlier "pushing out" teleported water above
        // the surface and left a vacuum under the body.
        if !properties(m).is_gas {
            return;
        }
        let phi_old = (1.0 - f_old).clamp(0.0, 1.0);
        let phi_new = (1.0 - f_new).clamp(0.0, 1.0);
        let open_old = phi_old >= fluid::PHI_MIN;
        let open_new = phi_new >= fluid::PHI_MIN;
        if displace {
            // Placing a body (like placing a wall): the gas from the occupied volume
            // vanishes, the pressure in the rest of the cell is unchanged.
            if phi_new < phi_old {
                let keep = if open_new { phi_new / phi_old } else { 0.0 };
                for v in self.gas[i].iter_mut() {
                    *v *= keep;
                }
            }
            if !open_new {
                self.gas[i] = species::NO_GAS;
            }
            self.phi_prev[i] = phi_new;
        } else if open_old && open_new {
            // Ordinary body motion: the mass stays, the volume change (φ − φ_prev) enters
            // the pressure equation in the next gas step as a divergence source (the
            // solver splits the compression into outflow and pressure rise, the work
            // −p·ΔV goes into the energy in transport).
        } else if open_old && !open_new {
            // The cell closes (< 5% of the volume left): the remaining gas flows to the
            // neighbours with the compression work.
            let t = self.temperature[i] as f64;
            let p = species::pressure(&self.gas[i], t) / self.phi_prev[i].max(fluid::PHI_MIN) as f64;
            let work = p * self.phi_prev[i] as f64 * combustion::CELL_VOLUME_M3 as f64;
            let have = species::total_density(&self.gas[i]);
            let used = self.exchange_with_open_neighbors(i, -have);
            let total: f64 = used.iter().map(|&c| species::total_density(&self.gas[c])).sum();
            if total > 0.0 {
                for c in used {
                    let share = species::total_density(&self.gas[c]) / total;
                    self.add_gas_energy(c, work * share);
                }
            }
            self.phi_prev[i] = phi_new;
        } else if !open_old && open_new {
            // The cell opens: gas from the neighbours fills it (density of the large
            // neighbours × new volume), with the expansion work taken from them.
            let refs = self.exchange_targets(i);
            if !refs.is_empty() {
                if species::total_density(&self.gas[i]) <= 0.0 {
                    self.temperature[i] = self.temperature[refs[0]];
                }
                let n = refs.len() as f64;
                let rho_ref = refs.iter().map(|&k| self.cell_gas_density(k)).sum::<f64>() / n;
                let p_ref = refs.iter().map(|&k| self.cell_gas_pressure(k)).sum::<f64>() / n;
                let have = species::total_density(&self.gas[i]);
                let mut used = self.exchange_with_open_neighbors(i, rho_ref * phi_new as f64 - have);
                used.push(i);
                let work = -p_ref * phi_new as f64 * combustion::CELL_VOLUME_M3 as f64;
                let total: f64 = used.iter().map(|&c| species::total_density(&self.gas[c])).sum();
                if total > 0.0 {
                    for c in used {
                        let share = species::total_density(&self.gas[c]) / total;
                        self.add_gas_energy(c, work * share);
                    }
                }
            }
            self.phi_prev[i] = phi_new;
        } else {
            self.phi_prev[i] = phi_new;
        }
        self.pressure[i] = if open_new { self.cell_gas_pressure(i) as f32 } else { 0.0 };
    }

    /// Gas cells a cell at the body's edge exchanges gas with: neighbours with a
    /// large open volume, and if there are none, the nearest large cells within
    /// radius 3 (a gap), as a last resort any open neighbours.
    fn exchange_targets(&self, i: usize) -> Vec<usize> {
        let all = self.open_gas_neighbors(i);
        let mut nbs: Vec<usize> = all.iter().copied().filter(|&n| self.cell_phi(n) >= 0.5).collect();
        if nbs.is_empty() {
            // A gap at the body's edge: the nearest large gas cells within radius 3 (gas
            // flows along the gap).
            let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
            'search: for r in 2..=3isize {
                for dy in -r..=r {
                    for dx in -r..=r {
                        if dx.abs().max(dy.abs()) != r {
                            continue;
                        }
                        let (nx, ny) = (x + dx, y + dy);
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                            continue;
                        }
                        let n = ny as usize * self.width + nx as usize;
                        if self.gas_open(n) && self.cell_phi(n) >= 0.5 {
                            nbs.push(n);
                        }
                    }
                }
                if !nbs.is_empty() {
                    break 'search;
                }
            }
        }
        if nbs.is_empty() {
            nbs = all;
        }
        nbs
    }

    /// Exchange of a cell's gas mass with neighbours with a large open volume:
    /// `delta` > 0: take this much [kg/m³ of a full cell], < 0: give.
    pub(super) fn exchange_with_open_neighbors(&mut self, i: usize, delta: f64) -> Vec<usize> {
        if delta.abs() < 1e-12 {
            return Vec::new();
        }
        let nbs = self.exchange_targets(i);
        if nbs.is_empty() {
            return Vec::new();
        }
        let used = nbs.clone();
        if delta < 0.0 {
            let have = species::total_density(&self.gas[i]);
            if have <= 0.0 {
                return Vec::new();
            }
            let frac = ((-delta) / have).min(1.0) as f32;
            let k = nbs.len();
            for (c, n) in nbs.into_iter().enumerate() {
                let rem = 1.0 - frac * c as f32 / k as f32;
                self.move_gas(i, n, (frac / k as f32 / rem.max(1e-6)).min(1.0));
            }
        } else {
            let stored: f64 = nbs.iter().map(|&n| species::total_density(&self.gas[n])).sum();
            if stored <= 0.0 {
                return Vec::new();
            }
            let frac = (delta / stored).min(0.5) as f32;
            for n in nbs {
                self.move_gas(n, i, frac);
            }
        }
        used
    }

    fn open_gas_neighbors(&self, i: usize) -> Vec<usize> {
        let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
        let mut out = Vec::with_capacity(4);
        for (nx, ny) in [(x, y - 1), (x - 1, y), (x + 1, y), (x, y + 1)] {
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                continue;
            }
            let n = ny as usize * self.width + nx as usize;
            if self.gas_open(n) {
                out.push(n);
            }
        }
        out
    }

    /// Forces and torques from gas and liquid on each body: F = Σ p·∇f·V (the
    /// discrete divergence theorem: at constant pressure the sum is exactly zero;
    /// buoyancy and the pressure difference across a piston come out by themselves).
    pub(super) fn compute_body_fluid_forces(&mut self) {
        self.refresh_bubble_pressures();
        let cs = heat::CELL_SIZE_M as f64;
        let v = cs * cs * cs;
        let g = self.gravity_m_s2 as f64;
        let (w, h) = (self.width as isize, self.height as isize);
        let mut forces = vec![((0.0f64, 0.0f64), 0.0f64); self.rotating_bodies.len()];
        for (bi, body) in self.rotating_bodies.iter().enumerate() {
            let r = body.bounding_radius_cells.ceil() as isize + 2;
            let (cx, cy) = (body.pos_x.round() as isize, body.pos_y.round() as isize);
            let frac = |x: isize, y: isize| -> f64 {
                if x < 0 || y < 0 || x >= w || y >= h {
                    return 0.0;
                }
                let i = (y * w + x) as usize;
                if self.body_owner[i] == bi as i16 { self.body_fraction[i] as f64 } else { 0.0 }
            };
            let (mut fx, mut fy, mut tq) = (0.0f64, 0.0f64, 0.0f64);
            for y in (cy - r).max(0)..=(cy + r).min(h - 1) {
                for x in (cx - r).max(0)..=(cx + r).min(w - 1) {
                    let gx = (frac(x + 1, y) - frac(x - 1, y)) / (2.0 * cs);
                    let gy = (frac(x, y + 1) - frac(x, y - 1)) / (2.0 * cs);
                    if gx == 0.0 && gy == 0.0 {
                        continue;
                    }
                    let p = self.effective_pressure(x, y, g);
                    // ∮p·n dA = −∫p·∇χ dV (∇χ points inwards), so the force from the fluid
                    // F = −∮p·n dA = +∫p·∇χ dV.
                    let (cfx, cfy) = (p * gx * v, p * gy * v);
                    fx += cfx;
                    fy += cfy;
                    let rx = (x as f64 - body.pos_x as f64) * cs;
                    let ry = (y as f64 - body.pos_y as f64) * cs;
                    tq += rx * cfy - ry * cfx;
                }
            }
            forces[bi] = ((fx, fy), tq);
        }
        // Added mass: liquid displaced by the body (the voids under it).
        let mut added = vec![(0.0f64, 0.0f64); self.rotating_bodies.len()];
        for k in 0..self.body_cells_touched.len() {
            let i = self.body_cells_touched[k];
            let b = self.body_owner[i];
            if b < 0 || self.material[i] != Material::BodyVoid || !self.rotating_body_mask[i] {
                continue;
            }
            let bi = b as usize;
            let Some(&(r, rho, _)) = self.body_liquid.get(bi) else { continue };
            if !r.is_finite() || bi >= added.len() {
                continue;
            }
            let body = &self.rotating_bodies[bi];
            let m = rho as f64 * self.body_fraction[i] as f64 * v;
            let rx = ((i % self.width) as f64 - body.pos_x as f64) * cs;
            let ry = ((i / self.width) as f64 - body.pos_y as f64) * cs;
            added[bi].0 += m;
            added[bi].1 += m * (rx * rx + ry * ry);
        }
        for (b, (m, j)) in self.rotating_bodies.iter_mut().zip(added) {
            b.added_mass = m as f32;
            b.added_inertia = j as f32;
        }
        // Pressure drag: surface points in the fluid (½·ρ·C_d·A each, A = face/3),
        // only leading faces (weighted by the cos of the angle between the normal and
        // the point's velocity). Behind a face the fluid does not brake: water carried
        // in a wheel's scoop lies on the back faces of the blades.
        let mut drags = vec![(0.0f32, 0.0f32); self.rotating_bodies.len()];
        let area = (cs * cs) as f32 / 3.0;
        for (bi, body) in self.rotating_bodies.iter().enumerate() {
            let (mut k, mut ka) = (0.0f32, 0.0f32);
            let speed = (body.vel_x * body.vel_x + body.vel_y * body.vel_y).sqrt();
            let lin_dir = (speed > 1e-3).then(|| (body.vel_x / speed, body.vel_y / speed));
            let spin = (body.angular_vel.abs() > 1e-3).then(|| body.angular_vel.signum());
            for &(lx, ly, nx, ny) in &body.surface_points {
                let (px, py) = body.local_to_world_cells(lx, ly, cs as f32);
                let (x, y) = (px.round() as isize, py.round() as isize);
                if x < 0 || y < 0 || x >= w || y >= h {
                    continue;
                }
                let i = (y * w + x) as usize;
                let rho = if is_liquid(self.material[i]) {
                    properties(self.material[i]).density
                } else if let Some(liq) = self.void_liquid(i) {
                    properties(liq).density
                } else if self.gas_open(i) {
                    self.cell_gas_density(i) as f32
                } else {
                    0.0
                };
                let c = 0.5 * rho * crate::simulation::rotating_body::DRAG_COEFFICIENT * area;
                let r = (lx * lx + ly * ly).sqrt();
                // Normal and radius in the world frame; the point's velocity from rotation has
                // the direction ω×r = sign(ω)·(−r_y, r_x).
                let (wnx, wny) = body.rotate(nx, ny);
                let (rx, ry) = body.rotate(lx, ly);
                let w_lin = lin_dir.map_or(0.5, |(dx, dy)| (wnx * dx + wny * dy).max(0.0));
                let w_ang = match spin {
                    Some(sg) if r > 1e-6 => (sg * (-ry * wnx + rx * wny) / r).max(0.0),
                    _ => 0.5,
                };
                k += c * w_lin;
                ka += c * w_ang * r * r * r;
            }
            drags[bi] = (k, ka);
        }
        for ((b, ((fx, fy), tq)), (k, ka)) in self.rotating_bodies.iter_mut().zip(forces).zip(drags) {
            b.force = (fx as f32, fy as f32);
            b.torque = tq as f32;
            b.drag_k = k;
            b.drag_k_ang = ka;
        }
    }

    /// Pressure acting on the body surface in cell (x, y): gas from the equation of
    /// state; liquid hydrostatically from the surface; a closed cell: the mean of
    /// its open neighbours.
    pub(super) fn effective_pressure(&self, x: isize, y: isize, g: f64) -> f64 {
        let w = self.width as isize;
        let i = (y * w + x) as usize;
        if self.rotating_body_mask[i] {
            // A cell under a body: the pressure of the nearest clean fluid. Regardless of
            // whether there is a void or leftover gas under the body; otherwise the force
            // jumps at every cell crossing. Only bodies touching liquid; in gas alone
            // (engine pistons) the pressure of the cut cells stays.
            let b = self.body_owner[i];
            let wet = b >= 0 && self.body_liquid.get(b as usize).is_some_and(|l| l.0.is_finite());
            if let Some(p) = wet.then(|| self.masked_fluid_pressure(x, y, g)).flatten() {
                return p;
            }
        }
        if self.gas_open(i) {
            return self.force_gas_pressure(i);
        }
        let m = self.material[i];
        if m == Material::BodyVoid && !self.rotating_body_mask[i] {
            // A hole behind a body: a void at vapour pressure (suction).
            return super::liquid_flow::CAVITATION_PRESSURE_PA;
        }
        if m == Material::BodyVoid {
            // A void under a body submerged in liquid: that liquid's hydrostatics, above
            // the surface no less than the gas above the liquid.
            let b = self.body_owner[i];
            if let Some(&(r, rho, pg)) = (b >= 0).then(|| self.body_liquid.get(b as usize)).flatten() {
                if r.is_finite() && rho > 0.0 {
                    return (r as f64 + rho as f64 * g * y as f64 * heat::CELL_SIZE_M as f64).max(pg as f64);
                }
            }
        }
        if is_liquid(m) && self.liquid_ref[i].is_finite() {
            // Reservoir hydrostatics (works under obstacles and bodies too).
            let rho = properties(m).density as f64;
            return self.liquid_ref[i] as f64 + rho * g * y as f64 * heat::CELL_SIZE_M as f64;
        }
        if is_liquid(m) {
            let rho = properties(m).density as f64;
            let mut depth = 0;
            let mut yy = y;
            while yy > 0 && is_liquid(self.material[((yy - 1) * w + x) as usize]) {
                yy -= 1;
                depth += 1;
            }
            let top = if yy > 0 {
                let j = ((yy - 1) * w + x) as usize;
                if self.gas_open(j) { self.force_gas_pressure(j) } else { self.ambient_pressure_row(yy - 1) }
            } else {
                self.ambient_pressure_row(-1)
            };
            return top + rho * g * (depth as f64 + 0.5) * heat::CELL_SIZE_M as f64;
        }
        let mut sum = 0.0;
        let mut n = 0;
        for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
            if nx < 0 || ny < 0 || nx >= w || ny >= self.height as isize {
                continue;
            }
            let j = (ny * w + nx) as usize;
            if self.gas_open(j) {
                sum += self.force_gas_pressure(j);
                n += 1;
            }
        }
        if n > 0 { sum / n as f64 } else { self.ambient_pressure_row(y) }
    }

    /// Gas pressure in cell `j` for the forces on bodies.
    fn force_gas_pressure(&self, j: usize) -> f64 {
        match self.bubble_p.get(j) {
            Some(&p) if p.is_finite() => p as f64,
            _ => self.pressure_solved[j] as f64,
        }
    }

    /// Small gas pockets next to bodies `bodies`: gas cells (also under a body) in
    /// an area connected to at most `MAX_BUBBLE_CELLS` gas cells, enclosed by
    /// liquid, a body or a wall. Result per cell: 0: outside the search, 1: a large
    /// gas area, 2: a pocket.
    pub(super) fn small_gas_pockets(&self, bodies: &[usize]) -> Vec<u8> {
        const MAX_BUBBLE_CELLS: usize = 48;
        let n = self.width * self.height;
        let mut state = vec![0u8; n];
        let (w, h) = (self.width as isize, self.height as isize);
        // Only open gas (φ ≥ PHI_MIN), as in the solver; gas does not flow through
        // cells fully covered by a body (the inside of a blade).
        let is_gas = |s: &Self, j: usize| s.gas_open(j) && !matches!(s.material[j], Material::ValveOpen | Material::CheckValve | Material::CheckValveOpen);
        for &bi in bodies {
            let body = &self.rotating_bodies[bi];
            let r = body.bounding_radius_cells.ceil() as isize + 3;
            let (cx, cy) = (body.pos_x.round() as isize, body.pos_y.round() as isize);
            for y in (cy - r).max(0)..=(cy + r).min(h - 1) {
                for x in (cx - r).max(0)..=(cx + r).min(w - 1) {
                    let start = (y * w + x) as usize;
                    if state[start] != 0 || !is_gas(self, start) {
                        continue;
                    }
                    let mut pocket = vec![start];
                    state[start] = 2;
                    let mut big = false;
                    let mut k = 0;
                    'bfs: while k < pocket.len() {
                        let c = pocket[k];
                        k += 1;
                        for (nb, _, _) in self.neighbors4(c) {
                            if !is_gas(self, nb) {
                                continue;
                            }
                            match state[nb] {
                                1 => {
                                    big = true;
                                    break 'bfs;
                                }
                                0 => {
                                    state[nb] = 2;
                                    pocket.push(nb);
                                    if pocket.len() > MAX_BUBBLE_CELLS {
                                        big = true;
                                        break 'bfs;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if big {
                        for &c in &pocket {
                            state[c] = 1;
                        }
                    }
                }
            }
        }
        state
    }

    /// Small gas pockets enclosed by liquid next to wet bodies. The cellular
    /// automaton's liquid does not flow quickly around a fast-moving body, so such
    /// a pocket behind a blade becomes a vacuum, and one in front of it a bubble
    /// compressed to tens of bar (kicks and braking of a water wheel). In reality a
    /// small bubble in liquid is in equilibrium with the liquid around it, so in the
    /// forces on a body it acts with the liquid's hydrostatic pressure (at its
    /// height). The gas state is unchanged; large chambers (an air cushion under a
    /// piston) use the normal pressure from the solver.
    pub(super) fn refresh_bubble_pressures(&mut self) {
        let n = self.width * self.height;
        if self.bubble_p.len() != n {
            self.bubble_p = vec![f32::NAN; n];
        } else {
            for v in self.bubble_p.iter_mut() {
                *v = f32::NAN;
            }
        }
        let wet: Vec<usize> = (0..self.rotating_bodies.len()).filter(|&b| self.body_liquid.get(b).is_some_and(|l| l.0.is_finite())).collect();
        if wet.is_empty() {
            return;
        }
        let state = self.small_gas_pockets(&wet);
        let g = self.gravity_m_s2 as f64;
        let cs = heat::CELL_SIZE_M as f64;
        let mut done = vec![false; n];
        for start in 0..n {
            if state[start] != 2 || done[start] {
                continue;
            }
            // The pocket (cells with state 2 connected to `start`).
            let mut pocket = vec![start];
            done[start] = true;
            let mut k = 0;
            while k < pocket.len() {
                let c = pocket[k];
                k += 1;
                for (nb, _, _) in self.neighbors4(c) {
                    if state[nb] == 2 && !done[nb] {
                        done[nb] = true;
                        pocket.push(nb);
                    }
                }
            }
            // Liquid level around the pocket: the mean p_ref of the neighbouring liquid
            // (outside bodies, with known hydrostatics).
            let (mut sum, mut rho, mut cnt) = (0.0f64, 0.0f64, 0usize);
            for &c in &pocket {
                for (nb, _, _) in self.neighbors4(c) {
                    let m = self.material[nb];
                    if is_liquid(m) && !self.rotating_body_mask[nb] && self.liquid_ref[nb].is_finite() {
                        sum += self.liquid_ref[nb] as f64;
                        rho += properties(m).density as f64;
                        cnt += 1;
                    }
                }
            }
            if cnt == 0 {
                continue;
            }
            let (p_ref, rho) = (sum / cnt as f64, rho / cnt as f64);
            for &c in &pocket {
                let yc = (c / self.width) as f64;
                self.bubble_p[c] = (p_ref + rho * g * yc * cs) as f32;
            }
        }
    }

    /// Fluid pressure for a cell under a body: the mean over the nearest ring (up to
    /// 3 cells) of clean fluid cells, outside bodies and not cut by a body (gas
    /// there has momentary spikes). Liquid: the hydrostatics of its reservoir at
    /// this cell's height (a water wheel touches many scoops at different levels at
    /// once), no less than the gas above it; gas: the pressure from the solver.
    /// None: only walls and bodies around.
    fn masked_fluid_pressure(&self, x: isize, y: isize, g: f64) -> Option<f64> {
        let (w, h) = (self.width as isize, self.height as isize);
        let cs = heat::CELL_SIZE_M as f64;
        // Outward normal of the body (−∇f): fluid taken only on that side of the face.
        // Through a thin blade the ring reached fluid on both sides, and the
        // overpressure in front of the blade also reached its back (at fast rotation
        // the wheel sped itself up).
        let owner = self.body_owner[(y * w + x) as usize];
        let f = |xx: isize, yy: isize| -> f64 {
            if xx < 0 || yy < 0 || xx >= w || yy >= h {
                return 0.0;
            }
            let j = (yy * w + xx) as usize;
            if self.body_owner[j] == owner { self.body_fraction[j] as f64 } else { 0.0 }
        };
        let (ox, oy) = (f(x - 1, y) - f(x + 1, y), f(x, y - 1) - f(x, y + 1));
        let on = (ox * ox + oy * oy).sqrt();
        for r in 1..=3isize {
            let (mut sum, mut wsum) = (0.0f64, 0.0f64);
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs().max(dy.abs()) != r {
                        continue;
                    }
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        continue;
                    }
                    let wgt = if on > 1e-6 {
                        ((dx as f64 * ox + dy as f64 * oy) / (on * ((dx * dx + dy * dy) as f64).sqrt())).max(0.0)
                    } else {
                        1.0
                    };
                    if wgt <= 0.0 {
                        continue;
                    }
                    let j = (ny * w + nx) as usize;
                    if self.cell_body_masked(j) || self.body_fraction[j] > 0.0 {
                        continue;
                    }
                    let m = self.material[j];
                    let p = if is_liquid(m) && self.liquid_ref[j].is_finite() {
                        let p = self.liquid_ref[j] as f64 + properties(m).density as f64 * g * y as f64 * cs;
                        let pg = self.liquid_gas_p[j];
                        if pg.is_finite() { p.max(pg as f64) } else { p }
                    } else if self.gas_open(j) {
                        self.force_gas_pressure(j)
                    } else {
                        continue;
                    };
                    sum += wgt * p;
                    wsum += wgt;
                }
            }
            if wsum > 0.0 {
                return Some(sum / wsum);
            }
        }
        None
    }

    /// A void (under a body or a hole) next to liquid: the kind of that liquid.
    fn void_liquid(&self, i: usize) -> Option<Material> {
        if self.material[i] != Material::BodyVoid {
            return None;
        }
        let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
        [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)].iter().find_map(|&(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                return None;
            }
            let m = self.material[ny as usize * self.width + nx as usize];
            is_liquid(m).then_some(m)
        })
    }

    /// Material of the body covering a cell (for heat conduction).
    pub(super) fn body_material_at_cell(&self, i: usize) -> Option<Material> {
        let o = self.body_owner[i];
        if o < 0 {
            return None;
        }
        let body = &self.rotating_bodies[o as usize];
        let cs = heat::CELL_SIZE_M;
        let (lx, ly) = body.world_cells_to_local((i % self.width) as f32, (i / self.width) as f32, cs);
        body.cell_at_local(lx, ly, cs).map(|k| body.cells[k].material)
    }

    /// Temperatures of body cells → the grid cells they cover (before
    /// conduction/radiation).
    pub(super) fn body_temps_to_grid(&mut self) {
        let cs = heat::CELL_SIZE_M;
        let mut acc: std::collections::HashMap<usize, (f32, u32)> = std::collections::HashMap::new();
        for body in &self.rotating_bodies {
            for c in &body.cells {
                let (wx, wy) = body.local_to_world_cells(c.local_x_m, c.local_y_m, cs);
                let (wx, wy) = (wx.round() as isize, wy.round() as isize);
                if wx < 0 || wy < 0 || wx as usize >= self.width || wy as usize >= self.height {
                    continue;
                }
                let i = wy as usize * self.width + wx as usize;
                if self.rotating_body_mask[i] {
                    let e = acc.entry(i).or_insert((0.0, 0));
                    e.0 += c.temperature;
                    e.1 += 1;
                }
            }
        }
        self.body_temp_cells.clear();
        for (i, (sum, n)) in acc {
            self.temperature[i] = sum / n as f32;
            self.body_temp_cells.push(i);
        }
    }

    /// Grid cells → temperatures of body cells (after conduction).
    pub(super) fn grid_temps_to_bodies(&mut self) {
        let cs = heat::CELL_SIZE_M;
        let (w, h) = (self.width, self.height);
        for body in self.rotating_bodies.iter_mut() {
            let (s, c) = body.angle.sin_cos();
            let (px, py) = (body.pos_x, body.pos_y);
            for cell in body.cells.iter_mut() {
                let wx = (px + (cell.local_x_m * c - cell.local_y_m * s) / cs).round() as isize;
                let wy = (py + (cell.local_x_m * s + cell.local_y_m * c) / cs).round() as isize;
                if wx < 0 || wy < 0 || wx as usize >= w || wy as usize >= h {
                    continue;
                }
                let i = wy as usize * w + wx as usize;
                if self.rotating_body_mask[i] {
                    cell.temperature = self.temperature[i];
                }
            }
        }
    }
}
