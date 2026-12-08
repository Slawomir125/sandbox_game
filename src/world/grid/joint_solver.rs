//! Constraints: creation and solving (sequential impulses, see
//! `simulation::joints`).

use super::*;
use crate::simulation::joints::{Joint, JointKind, Motor};

#[inline]
fn cross(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    ax * by - ay * bx
}

/// Body state as seen by a constraint (the world = infinite mass at rest).
#[derive(Clone, Copy)]
struct Side {
    im: f32,
    ii: f32,
    v: (f32, f32),
    w: f32,
    /// Arm from the centre of mass to the anchor [m, world].
    r: (f32, f32),
    /// Anchor point [m, world].
    p: (f32, f32),
    angle: f32,
}

impl Grid {
    fn side(bodies: &[RotatingBody], idx: Option<usize>, anchor: (f32, f32)) -> Side {
        let cs = heat::CELL_SIZE_M;
        match idx {
            Some(i) => {
                let b = &bodies[i];
                let r = b.rotate(anchor.0, anchor.1);
                Side {
                    im: b.inv_mass(),
                    ii: b.inv_inertia(),
                    v: (b.vel_x, b.vel_y),
                    w: b.angular_vel,
                    r,
                    p: (b.pos_x * cs + r.0, b.pos_y * cs + r.1),
                    angle: b.angle,
                }
            }
            None => Side { im: 0.0, ii: 0.0, v: (0.0, 0.0), w: 0.0, r: (0.0, 0.0), p: anchor, angle: 0.0 },
        }
    }

    fn apply_impulse(bodies: &mut [RotatingBody], idx: Option<usize>, r: (f32, f32), px: f32, py: f32, ang: f32) {
        if let Some(i) = idx {
            let b = &mut bodies[i];
            let (im, ii) = (b.inv_mass(), b.inv_inertia());
            b.vel_x += im * px;
            b.vel_y += im * py;
            b.angular_vel += ii * (cross(r.0, r.1, px, py) + ang);
        }
    }

    /// Anchors from a world point [cells]: local to the body or in the world [m].
    fn anchor_from_world(&self, body: Option<usize>, wx: f32, wy: f32) -> (f32, f32) {
        let cs = heat::CELL_SIZE_M;
        match body {
            Some(i) => self.rotating_bodies[i].world_cells_to_local(wx, wy, cs),
            None => (wx * cs, wy * cs),
        }
    }

    fn valid_body(&self, b: Option<usize>) -> bool {
        b.is_none_or(|i| i < self.rotating_bodies.len())
    }

    /// Revolute joint at a world point [cells] between `a` (None = world) and `b`.
    /// Returns the constraint index.
    pub fn add_revolute_joint(
        &mut self,
        a: Option<usize>,
        b: usize,
        world_point: (f32, f32),
        motor: Option<Motor>,
        friction_torque: f32,
    ) -> Option<usize> {
        if !self.valid_body(a) || b >= self.rotating_bodies.len() || a == Some(b) {
            return None;
        }
        let aa = self.anchor_from_world(a, world_point.0, world_point.1);
        let ab = self.anchor_from_world(Some(b), world_point.0, world_point.1);
        self.joints.push(Joint::new(a, b, aa, ab, JointKind::Revolute { motor, friction_torque }));
        self.wake_bodies(a, b);
        Some(self.joints.len() - 1)
    }

    /// Guide: `b` moves relative to `a` only along the axis (direction in the world
    /// at creation), without rotation. `limits`: displacement range [m] relative to
    /// the initial position.
    pub fn add_prismatic_joint(
        &mut self,
        a: Option<usize>,
        b: usize,
        world_point: (f32, f32),
        axis_world: (f32, f32),
        limits: Option<(f32, f32)>,
        friction_force: f32,
    ) -> Option<usize> {
        if !self.valid_body(a) || b >= self.rotating_bodies.len() || a == Some(b) {
            return None;
        }
        let len = (axis_world.0 * axis_world.0 + axis_world.1 * axis_world.1).sqrt();
        if len < 1e-6 {
            return None;
        }
        let axis_w = (axis_world.0 / len, axis_world.1 / len);
        // Axis stored in A's frame (rotates with A); unchanged for the world.
        let axis = match a {
            Some(i) => {
                let (s, c) = self.rotating_bodies[i].angle.sin_cos();
                (axis_w.0 * c + axis_w.1 * s, -axis_w.0 * s + axis_w.1 * c)
            }
            None => axis_w,
        };
        let aa = self.anchor_from_world(a, world_point.0, world_point.1);
        let ab = self.anchor_from_world(Some(b), world_point.0, world_point.1);
        let reference_angle =
            self.rotating_bodies[b].angle - a.map(|i| self.rotating_bodies[i].angle).unwrap_or(0.0);
        self.joints.push(Joint::new(
            a,
            b,
            aa,
            ab,
            JointKind::Prismatic { axis, limits, friction_force, reference_angle },
        ));
        self.wake_bodies(a, b);
        Some(self.joints.len() - 1)
    }

    /// Rigid rod between point `pa` of body `a` (or the world) and `pb` of body `b`.
    pub fn add_distance_joint(&mut self, a: Option<usize>, pa: (f32, f32), b: usize, pb: (f32, f32)) -> Option<usize> {
        if !self.valid_body(a) || b >= self.rotating_bodies.len() || a == Some(b) {
            return None;
        }
        let cs = heat::CELL_SIZE_M;
        let length_m = ((pb.0 - pa.0).powi(2) + (pb.1 - pa.1).powi(2)).sqrt() * cs;
        let aa = self.anchor_from_world(a, pa.0, pa.1);
        let ab = self.anchor_from_world(Some(b), pb.0, pb.1);
        self.joints.push(Joint::new(a, b, aa, ab, JointKind::Distance { length_m }));
        self.wake_bodies(a, b);
        Some(self.joints.len() - 1)
    }

    /// Rigid bond of two bodies (or a body with the world) in the current position.
    pub fn add_weld_joint(&mut self, a: Option<usize>, b: usize) -> Option<usize> {
        if !self.valid_body(a) || b >= self.rotating_bodies.len() || a == Some(b) {
            return None;
        }
        let pb = (self.rotating_bodies[b].pos_x, self.rotating_bodies[b].pos_y);
        let aa = self.anchor_from_world(a, pb.0, pb.1);
        let reference_angle =
            self.rotating_bodies[b].angle - a.map(|i| self.rotating_bodies[i].angle).unwrap_or(0.0);
        self.joints.push(Joint::new(a, b, aa, (0.0, 0.0), JointKind::Weld { reference_angle }));
        self.wake_bodies(a, b);
        Some(self.joints.len() - 1)
    }

    /// Transmission between bodies `a` and `b`: ω_b = ratio·ω_a (ratio < 0: meshed
    /// gears, > 0: belt/chain). The bodies usually have their own joints to the
    /// world (axles).
    pub fn add_gear_joint(&mut self, a: usize, b: usize, ratio: f32) -> Option<usize> {
        if a == b || a >= self.rotating_bodies.len() || b >= self.rotating_bodies.len() || !ratio.is_finite() || ratio == 0.0 {
            return None;
        }
        let reference = self.rotating_bodies[b].angle - ratio * self.rotating_bodies[a].angle;
        self.joints.push(Joint::new(Some(a), b, (0.0, 0.0), (0.0, 0.0), JointKind::Gear { ratio, reference, engaged: true }));
        self.wake_bodies(Some(a), b);
        Some(self.joints.len() - 1)
    }

    /// Pinion `pinion` drives rack `rack` along an axis (world). Radius and direction
    /// from the contact point `contact` [cells, world]: the way the wheel rim rolls
    /// at that spot.
    pub fn add_rack_joint(&mut self, pinion: usize, rack: usize, axis_world: (f32, f32), contact: (f32, f32)) -> Option<usize> {
        if pinion == rack || pinion >= self.rotating_bodies.len() || rack >= self.rotating_bodies.len() {
            return None;
        }
        let len = (axis_world.0 * axis_world.0 + axis_world.1 * axis_world.1).sqrt();
        if len < 1e-6 {
            return None;
        }
        let axis = (axis_world.0 / len, axis_world.1 / len);
        let cs = heat::CELL_SIZE_M;
        let p = &self.rotating_bodies[pinion];
        let d = (contact.0 - p.pos_x, contact.1 - p.pos_y);
        let dl = (d.0 * d.0 + d.1 * d.1).sqrt().max(1e-6);
        let r = self.body_radius_cells(pinion) * cs;
        // Rim velocity at the contact point for ω = 1: (−d_y, d_x)·r/|d|.
        let radius_m = (-d.1 * axis.0 + d.0 * axis.1) / dl * r;
        let reference = self.rack_coordinate(pinion, rack, axis) - radius_m * p.angle;
        self.joints.push(Joint::new(Some(pinion), rack, (0.0, 0.0), (0.0, 0.0), JointKind::RackPinion { axis, radius_m, reference, engaged: true }));
        self.wake_bodies(Some(pinion), rack);
        Some(self.joints.len() - 1)
    }

    fn rack_coordinate(&self, pinion: usize, rack: usize, axis: (f32, f32)) -> f32 {
        let cs = heat::CELL_SIZE_M;
        let (p, r) = (&self.rotating_bodies[pinion], &self.rotating_bodies[rack]);
        ((r.pos_x - p.pos_x) * axis.0 + (r.pos_y - p.pos_y) * axis.1) * cs
    }

    /// Damped spring; rest length = current anchor distance.
    pub fn add_spring_joint(&mut self, a: Option<usize>, pa: (f32, f32), b: usize, pb: (f32, f32), stiffness: f32, damping: f32) -> Option<usize> {
        if !self.valid_body(a) || b >= self.rotating_bodies.len() || a == Some(b) {
            return None;
        }
        let cs = heat::CELL_SIZE_M;
        let rest_m = ((pb.0 - pa.0).powi(2) + (pb.1 - pa.1).powi(2)).sqrt() * cs;
        let aa = self.anchor_from_world(a, pa.0, pa.1);
        let ab = self.anchor_from_world(Some(b), pb.0, pb.1);
        self.joints.push(Joint::new(a, b, aa, ab, JointKind::Spring { rest_m, stiffness: stiffness.max(0.0), damping: damping.max(0.0) }));
        self.wake_bodies(a, b);
        Some(self.joints.len() - 1)
    }

    /// Clutch: engages/disengages a transmission (gear, belt, rack). On engaging the
    /// reference point = current position (no jerk).
    pub fn set_joint_engaged(&mut self, joint: usize, on: bool) {
        let Some(j) = self.joints.get(joint).copied() else { return };
        let new_kind = match j.kind {
            JointKind::Gear { ratio, engaged, .. } if engaged != on => {
                let a = j.body_a.map(|i| self.rotating_bodies[i].angle).unwrap_or(0.0);
                Some(JointKind::Gear { ratio, reference: self.rotating_bodies[j.body_b].angle - ratio * a, engaged: on })
            }
            JointKind::RackPinion { axis, radius_m, engaged, .. } if engaged != on => {
                let p = j.body_a.unwrap_or(0);
                let reference = self.rack_coordinate(p, j.body_b, axis) - radius_m * self.rotating_bodies[p].angle;
                Some(JointKind::RackPinion { axis, radius_m, reference, engaged: on })
            }
            _ => None,
        };
        if let Some(k) = new_kind {
            let jm = &mut self.joints[joint];
            jm.kind = k;
            jm.impulse = [0.0; 5];
            let (a, b) = (jm.body_a, jm.body_b);
            self.wake_bodies(a, b);
        }
    }

    /// Changes a transmission ratio or a spring's stiffness/damping (UI).
    pub fn set_joint_params(&mut self, joint: usize, ratio_or_k: f32, damping: f32) {
        let Some(j) = self.joints.get(joint).copied() else { return };
        match j.kind {
            JointKind::Gear { engaged, .. } => {
                let a = j.body_a.map(|i| self.rotating_bodies[i].angle).unwrap_or(0.0);
                let ratio = if ratio_or_k.abs() < 1e-3 { 1e-3f32.copysign(ratio_or_k) } else { ratio_or_k };
                self.joints[joint].kind = JointKind::Gear { ratio, reference: self.rotating_bodies[j.body_b].angle - ratio * a, engaged };
            }
            JointKind::Spring { rest_m, .. } => {
                self.joints[joint].kind = JointKind::Spring { rest_m, stiffness: ratio_or_k.max(0.0), damping: damping.max(0.0) };
            }
            _ => {}
        }
        self.wake_bodies(j.body_a, j.body_b);
    }

    /// Pairs of bodies that do not collide with each other (meshed gears and racks:
    /// the teeth visually overlap).
    pub(super) fn no_collide_pairs(joints: &[Joint]) -> Vec<(usize, usize)> {
        joints
            .iter()
            .filter(|j| matches!(j.kind, JointKind::Gear { ratio, .. } if ratio < 0.0) || matches!(j.kind, JointKind::RackPinion { .. }))
            .filter_map(|j| j.body_a.map(|a| (a.min(j.body_b), a.max(j.body_b))))
            .collect()
    }

    /// Changes a revolute joint's motor (e.g. a starter: on/off).
    pub fn set_joint_motor(&mut self, joint: usize, motor: Option<Motor>) {
        if let Some(j) = self.joints.get_mut(joint) {
            if let JointKind::Revolute { motor: m, .. } = &mut j.kind {
                let changed = m.is_some() != motor.is_some();
                *m = motor;
                if changed {
                    j.impulse[3] = 0.0;
                    j.impulse[4] = 0.0;
                }
            }
            let (a, b) = (j.body_a, j.body_b);
            self.wake_bodies(a, b);
        }
    }

    /// Removes a constraint; automation rules driving its motor disappear, and
    /// indices in the remaining rules are renumbered.
    pub fn remove_joint(&mut self, joint: usize) {
        if joint >= self.joints.len() {
            return;
        }
        let (a, b) = (self.joints[joint].body_a, self.joints[joint].body_b);
        self.joints.remove(joint);
        let mut k = 0;
        while k < self.automation_rules.len() {
            let r = &self.automation_rules[k];
            let uses = |s: &Sensor| matches!(*s, Sensor::JointLength { joint: j } if j == joint);
            if uses(&r.sensor) || r.gate.as_ref().is_some_and(|g| uses(&g.sensor)) {
                self.remove_automation_rule(k);
                continue;
            }
            if let Actuator::JointMotor { joint: j, .. } | Actuator::Clutch { joint: j } = &mut self.automation_rules[k].actuator {
                if *j == joint {
                    self.remove_automation_rule(k);
                    continue;
                }
                if *j > joint {
                    *j -= 1;
                }
            }
            let r = &mut self.automation_rules[k];
            for s in std::iter::once(&mut r.sensor).chain(r.gate.as_mut().map(|g| &mut g.sensor)) {
                if let Sensor::JointLength { joint: j } = s {
                    if *j > joint {
                        *j -= 1;
                    }
                }
            }
            k += 1;
        }
        self.wake_bodies(a, b);
    }

    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    /// Change a constraint's friction (joint: torque [N·m], guide: force [N]).
    pub fn set_joint_friction(&mut self, joint: usize, friction: f32) {
        if let Some(j) = self.joints.get_mut(joint) {
            match &mut j.kind {
                JointKind::Revolute { friction_torque, .. } => *friction_torque = friction.max(0.0),
                JointKind::Prismatic { friction_force, .. } => *friction_force = friction.max(0.0),
                _ => {}
            }
            let (a, b) = (j.body_a, j.body_b);
            self.wake_bodies(a, b);
        }
    }

    /// Constraint attachment points in the world [cells]: (anchor A, anchor B).
    pub fn joint_world_points(&self, joint: usize) -> Option<((f32, f32), (f32, f32))> {
        let j = self.joints.get(joint)?;
        let cs = heat::CELL_SIZE_M;
        let pa = match j.body_a {
            Some(i) => self.rotating_bodies.get(i)?.local_to_world_cells(j.anchor_a.0, j.anchor_a.1, cs),
            None => (j.anchor_a.0 / cs, j.anchor_a.1 / cs),
        };
        let pb = self.rotating_bodies.get(j.body_b)?.local_to_world_cells(j.anchor_b.0, j.anchor_b.1, cs);
        Some((pa, pb))
    }

    /// Guide axis in the world (normalised), when the constraint is a guide.
    pub fn joint_axis_world(&self, joint: usize) -> Option<(f32, f32)> {
        let j = self.joints.get(joint)?;
        if let JointKind::Prismatic { axis, .. } = j.kind {
            Some(match j.body_a {
                Some(i) => self.rotating_bodies.get(i)?.rotate(axis.0, axis.1),
                None => axis,
            })
        } else {
            None
        }
    }

    /// Nearest constraint (either anchor) within a radius of `r` cells.
    pub fn joint_near(&self, wx: f32, wy: f32, r: f32) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for k in 0..self.joints.len() {
            if let Some((pa, pb)) = self.joint_world_points(k) {
                for p in [pa, pb] {
                    let d = ((p.0 - wx).powi(2) + (p.1 - wy).powi(2)).sqrt();
                    if d <= r && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((k, d));
                    }
                }
            }
        }
        best.map(|(k, _)| k)
    }

    #[allow(dead_code)]
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    fn wake_bodies(&mut self, a: Option<usize>, b: usize) {
        for i in [a, Some(b)].into_iter().flatten() {
            if let Some(body) = self.rotating_bodies.get_mut(i) {
                body.sleeping = false;
                body.sleep_ticks = 0;
            }
        }
    }

    /// Warm starting: impulses accumulated in the previous substep are applied at
    /// the start of the current one (with the current geometry); without it
    /// Gauss-Seidel does not converge for large mass/inertia differences (e.g. a
    /// motor driving a crank whose centre of mass is far from the axis).
    pub(super) fn prepare_joints(joints: &mut [Joint], bodies: &mut [RotatingBody]) {
        for j in joints.iter_mut() {
            let a = Self::side(bodies, j.body_a, j.anchor_a);
            let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
            let imp = j.impulse;
            match j.kind {
                JointKind::Revolute { .. } | JointKind::Weld { .. } => {
                    let ang = imp[2] + imp[3] + imp[4];
                    Self::apply_impulse(bodies, j.body_a, a.r, -imp[0], -imp[1], -ang);
                    Self::apply_impulse(bodies, Some(j.body_b), b.r, imp[0], imp[1], ang);
                }
                JointKind::Distance { .. } => {
                    let d = (b.p.0 - a.p.0, b.p.1 - a.p.1);
                    let len = (d.0 * d.0 + d.1 * d.1).sqrt();
                    if len > 1e-9 {
                        let u = (d.0 / len, d.1 / len);
                        Self::apply_impulse(bodies, j.body_a, a.r, -imp[0] * u.0, -imp[0] * u.1, 0.0);
                        Self::apply_impulse(bodies, Some(j.body_b), b.r, imp[0] * u.0, imp[0] * u.1, 0.0);
                    }
                }
                JointKind::Gear { ratio, engaged, .. } => {
                    if engaged {
                        Self::apply_impulse(bodies, j.body_a, a.r, 0.0, 0.0, -ratio * imp[2]);
                        Self::apply_impulse(bodies, Some(j.body_b), b.r, 0.0, 0.0, imp[2]);
                    }
                }
                JointKind::RackPinion { axis, radius_m, engaged, .. } => {
                    if engaged {
                        Self::apply_rack(bodies, j.body_a, j.body_b, axis, radius_m, imp[2]);
                    }
                }
                JointKind::Spring { .. } => {}
                JointKind::Prismatic { axis, .. } => {
                    let axis = match j.body_a {
                        Some(i) => bodies[i].rotate(axis.0, axis.1),
                        None => axis,
                    };
                    let perp = (-axis.1, axis.0);
                    let d = (b.p.0 - a.p.0, b.p.1 - a.p.1);
                    let along = imp[3] + imp[4];
                    let px = imp[0] * perp.0 + along * axis.0;
                    let py = imp[0] * perp.1 + along * axis.1;
                    let s1 = cross(d.0 + a.r.0, d.1 + a.r.1, px, py);
                    let s2 = cross(b.r.0, b.r.1, px, py);
                    if let Some(i) = j.body_a {
                        let bd = &mut bodies[i];
                        let (im, ii) = (bd.inv_mass(), bd.inv_inertia());
                        bd.vel_x -= im * px;
                        bd.vel_y -= im * py;
                        bd.angular_vel -= ii * (s1 + imp[2]);
                    }
                    let bd = &mut bodies[j.body_b];
                    let (im, ii) = (bd.inv_mass(), bd.inv_inertia());
                    bd.vel_x += im * px;
                    bd.vel_y += im * py;
                    bd.angular_vel += ii * (s2 + imp[2]);
                }
            }
        }
    }

    /// Springs: force once per substep (before the constraint iterations).
    pub(super) fn apply_springs(joints: &[Joint], bodies: &mut [RotatingBody], h: f32) {
        for j in joints {
            let JointKind::Spring { rest_m, stiffness, damping } = j.kind else { continue };
            let a = Self::side(bodies, j.body_a, j.anchor_a);
            let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
            let d = (b.p.0 - a.p.0, b.p.1 - a.p.1);
            let len = (d.0 * d.0 + d.1 * d.1).sqrt();
            if len < 1e-9 {
                continue;
            }
            let u = (d.0 / len, d.1 / len);
            let vb = (b.v.0 - b.w * b.r.1, b.v.1 + b.w * b.r.0);
            let va = (a.v.0 - a.w * a.r.1, a.v.1 + a.w * a.r.0);
            let vrel = (vb.0 - va.0) * u.0 + (vb.1 - va.1) * u.1;
            // Damping limited to critical for an explicit step.
            let ra_u = cross(a.r.0, a.r.1, u.0, u.1);
            let rb_u = cross(b.r.0, b.r.1, u.0, u.1);
            let k_eff = a.im + b.im + a.ii * ra_u * ra_u + b.ii * rb_u * rb_u;
            if k_eff <= 0.0 {
                continue;
            }
            let c = damping.min(0.9 / (k_eff * h));
            let f = -stiffness * (len - rest_m) - c * vrel;
            let imp = f * h;
            Self::apply_impulse(bodies, j.body_a, a.r, -imp * u.0, -imp * u.1, 0.0);
            Self::apply_impulse(bodies, Some(j.body_b), b.r, imp * u.0, imp * u.1, 0.0);
        }
    }

    /// Rack transmission impulse: λ along the axis on the rack, −λ on the wheel
    /// (linear) and −radius·λ (angular).
    fn apply_rack(bodies: &mut [RotatingBody], pinion: Option<usize>, rack: usize, axis: (f32, f32), radius: f32, lambda: f32) {
        if let Some(p) = pinion {
            let b = &mut bodies[p];
            let (im, ii) = (b.inv_mass(), b.inv_inertia());
            b.vel_x -= im * lambda * axis.0;
            b.vel_y -= im * lambda * axis.1;
            b.angular_vel -= ii * radius * lambda;
        }
        let b = &mut bodies[rack];
        let im = b.inv_mass();
        b.vel_x += im * lambda * axis.0;
        b.vel_y += im * lambda * axis.1;
    }

    pub(super) fn solve_joints_velocity(joints: &mut [Joint], bodies: &mut [RotatingBody], h: f32) {
        for j in joints.iter_mut() {
            match j.kind {
                JointKind::Gear { ratio, engaged, .. } => {
                    if !engaged {
                        j.impulse = [0.0; 5];
                        continue;
                    }
                    let a = Self::side(bodies, j.body_a, j.anchor_a);
                    let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
                    let k = b.ii + ratio * ratio * a.ii;
                    if k <= 0.0 {
                        continue;
                    }
                    let cdot = b.w - ratio * a.w;
                    let lambda = -cdot / k;
                    j.impulse[2] += lambda;
                    Self::apply_impulse(bodies, j.body_a, a.r, 0.0, 0.0, -ratio * lambda);
                    Self::apply_impulse(bodies, Some(j.body_b), b.r, 0.0, 0.0, lambda);
                }
                JointKind::RackPinion { axis, radius_m, engaged, .. } => {
                    if !engaged {
                        j.impulse = [0.0; 5];
                        continue;
                    }
                    let a = Self::side(bodies, j.body_a, (0.0, 0.0));
                    let b = Self::side(bodies, Some(j.body_b), (0.0, 0.0));
                    let k = a.im + b.im + a.ii * radius_m * radius_m;
                    if k <= 0.0 {
                        continue;
                    }
                    let cdot = (b.v.0 - a.v.0) * axis.0 + (b.v.1 - a.v.1) * axis.1 - radius_m * a.w;
                    let lambda = -cdot / k;
                    j.impulse[2] += lambda;
                    Self::apply_rack(bodies, j.body_a, j.body_b, axis, radius_m, lambda);
                }
                JointKind::Spring { .. } => {}
                JointKind::Revolute { motor, friction_torque } => {
                    Self::solve_angular_drive(j, bodies, h, motor, friction_torque);
                    Self::solve_point(j, bodies, h);
                }
                JointKind::Weld { reference_angle } => {
                    Self::solve_angle_lock(j, bodies, h, reference_angle);
                    Self::solve_point(j, bodies, h);
                }
                JointKind::Distance { length_m } => Self::solve_distance(j, bodies, h, length_m),
                JointKind::Prismatic { axis, limits, friction_force, reference_angle } => {
                    Self::solve_prismatic(j, bodies, h, axis, limits, friction_force, reference_angle)
                }
            }
        }
    }

    /// Position correction (non-linear Gauss-Seidel, as in Box2D): constraint
    /// errors are removed directly on positions and angles after integration,
    /// without pushing them into velocities (Baumgarte would pump energy into the
    /// stiff crank–rod–piston chain).
    pub(super) fn solve_joints_position(joints: &[Joint], bodies: &mut [RotatingBody]) {
        const MAX_CORRECTION_M: f32 = 0.05;
        let cs = heat::CELL_SIZE_M;
        let shift = |bodies: &mut [RotatingBody], idx: Option<usize>, r: (f32, f32), px: f32, py: f32, ang: f32| {
            if let Some(i) = idx {
                let b = &mut bodies[i];
                let (im, ii) = (b.inv_mass(), b.inv_inertia());
                b.pos_x += im * px / cs;
                b.pos_y += im * py / cs;
                b.angle += ii * (cross(r.0, r.1, px, py) + ang);
            }
        };
        for j in joints {
            let a = Self::side(bodies, j.body_a, j.anchor_a);
            let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
            let point = |bodies: &mut [RotatingBody], a: Side, b: Side| {
                let c = (b.p.0 - a.p.0, b.p.1 - a.p.1);
                let len = (c.0 * c.0 + c.1 * c.1).sqrt();
                let scale = if len > MAX_CORRECTION_M { MAX_CORRECTION_M / len } else { 1.0 };
                let c = (c.0 * scale, c.1 * scale);
                let k11 = a.im + b.im + a.ii * a.r.1 * a.r.1 + b.ii * b.r.1 * b.r.1;
                let k12 = -a.ii * a.r.0 * a.r.1 - b.ii * b.r.0 * b.r.1;
                let k22 = a.im + b.im + a.ii * a.r.0 * a.r.0 + b.ii * b.r.0 * b.r.0;
                let det = k11 * k22 - k12 * k12;
                if det.abs() < 1e-12 {
                    return;
                }
                let px = -(k22 * c.0 - k12 * c.1) / det;
                let py = -(-k12 * c.0 + k11 * c.1) / det;
                shift(bodies, j.body_a, a.r, -px, -py, 0.0);
                shift(bodies, Some(j.body_b), b.r, px, py, 0.0);
            };
            let angle = |bodies: &mut [RotatingBody], a: Side, b: Side, reference: f32| {
                let k = a.ii + b.ii;
                if k <= 0.0 {
                    return;
                }
                let c = (b.angle - a.angle - reference).clamp(-0.2, 0.2);
                let l = -c / k;
                shift(bodies, j.body_a, a.r, 0.0, 0.0, -l);
                shift(bodies, Some(j.body_b), b.r, 0.0, 0.0, l);
            };
            match j.kind {
                JointKind::Gear { ratio, reference, engaged } => {
                    if !engaged {
                        continue;
                    }
                    let k = b.ii + ratio * ratio * a.ii;
                    if k <= 0.0 {
                        continue;
                    }
                    let c = (b.angle - ratio * a.angle - reference).clamp(-0.2, 0.2);
                    let l = -c / k;
                    shift(bodies, j.body_a, a.r, 0.0, 0.0, -ratio * l);
                    shift(bodies, Some(j.body_b), b.r, 0.0, 0.0, l);
                }
                JointKind::RackPinion { axis, radius_m, reference, engaged } => {
                    let Some(p) = j.body_a else { continue };
                    if !engaged {
                        continue;
                    }
                    let (pb, rb) = (&bodies[p], &bodies[j.body_b]);
                    let k = pb.inv_mass() + rb.inv_mass() + pb.inv_inertia() * radius_m * radius_m;
                    if k <= 0.0 {
                        continue;
                    }
                    let coord = ((rb.pos_x - pb.pos_x) * axis.0 + (rb.pos_y - pb.pos_y) * axis.1) * cs;
                    let c = (coord - radius_m * pb.angle - reference).clamp(-MAX_CORRECTION_M, MAX_CORRECTION_M);
                    let l = -c / k;
                    let (pim, pii) = (pb.inv_mass(), pb.inv_inertia());
                    let rim = rb.inv_mass();
                    let pbm = &mut bodies[p];
                    pbm.pos_x -= pim * l * axis.0 / cs;
                    pbm.pos_y -= pim * l * axis.1 / cs;
                    pbm.angle -= pii * radius_m * l;
                    let rbm = &mut bodies[j.body_b];
                    rbm.pos_x += rim * l * axis.0 / cs;
                    rbm.pos_y += rim * l * axis.1 / cs;
                }
                JointKind::Spring { .. } => {}
                JointKind::Revolute { .. } => point(bodies, a, b),
                JointKind::Weld { reference_angle } => {
                    angle(bodies, a, b, reference_angle);
                    let a = Self::side(bodies, j.body_a, j.anchor_a);
                    let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
                    point(bodies, a, b);
                }
                JointKind::Distance { length_m } => {
                    let d = (b.p.0 - a.p.0, b.p.1 - a.p.1);
                    let len = (d.0 * d.0 + d.1 * d.1).sqrt();
                    if len < 1e-9 {
                        continue;
                    }
                    let u = (d.0 / len, d.1 / len);
                    let ra_u = cross(a.r.0, a.r.1, u.0, u.1);
                    let rb_u = cross(b.r.0, b.r.1, u.0, u.1);
                    let k = a.im + b.im + a.ii * ra_u * ra_u + b.ii * rb_u * rb_u;
                    if k <= 0.0 {
                        continue;
                    }
                    let c = (len - length_m).clamp(-MAX_CORRECTION_M, MAX_CORRECTION_M);
                    let l = -c / k;
                    shift(bodies, j.body_a, a.r, -l * u.0, -l * u.1, 0.0);
                    shift(bodies, Some(j.body_b), b.r, l * u.0, l * u.1, 0.0);
                }
                JointKind::Prismatic { axis, limits, reference_angle, .. } => {
                    angle(bodies, a, b, reference_angle);
                    let a = Self::side(bodies, j.body_a, j.anchor_a);
                    let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
                    let axis = match j.body_a {
                        Some(i) => bodies[i].rotate(axis.0, axis.1),
                        None => axis,
                    };
                    let perp = (-axis.1, axis.0);
                    let d = (b.p.0 - a.p.0, b.p.1 - a.p.1);
                    for (dir, c) in [
                        (perp, Some(d.0 * perp.0 + d.1 * perp.1)),
                        (axis, limits.and_then(|(lo, hi)| {
                            let t = d.0 * axis.0 + d.1 * axis.1;
                            if t < lo { Some(t - lo) } else if t > hi { Some(t - hi) } else { None }
                        })),
                    ] {
                        let Some(c) = c else { continue };
                        let s1 = cross(d.0 + a.r.0, d.1 + a.r.1, dir.0, dir.1);
                        let s2 = cross(b.r.0, b.r.1, dir.0, dir.1);
                        let k = a.im + b.im + a.ii * s1 * s1 + b.ii * s2 * s2;
                        if k <= 0.0 {
                            continue;
                        }
                        let l = -c.clamp(-MAX_CORRECTION_M, MAX_CORRECTION_M) / k;
                        if let Some(i) = j.body_a {
                            let bd = &mut bodies[i];
                            let (im, ii) = (bd.inv_mass(), bd.inv_inertia());
                            bd.pos_x -= im * l * dir.0 / cs;
                            bd.pos_y -= im * l * dir.1 / cs;
                            bd.angle -= ii * l * s1;
                        }
                        let bd = &mut bodies[j.body_b];
                        let (im, ii) = (bd.inv_mass(), bd.inv_inertia());
                        bd.pos_x += im * l * dir.0 / cs;
                        bd.pos_y += im * l * dir.1 / cs;
                        bd.angle += ii * l * s2;
                    }
                }
            }
        }
    }

    /// Point constraint: anchors A and B coincide (2 degrees of freedom).
    fn solve_point(j: &mut Joint, bodies: &mut [RotatingBody], h: f32) {
        let a = Self::side(bodies, j.body_a, j.anchor_a);
        let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
        let cdot = (
            b.v.0 - b.w * b.r.1 - (a.v.0 - a.w * a.r.1),
            b.v.1 + b.w * b.r.0 - (a.v.1 + a.w * a.r.0),
        );
        let c = (b.p.0 - a.p.0, b.p.1 - a.p.1);
        let k11 = a.im + b.im + a.ii * a.r.1 * a.r.1 + b.ii * b.r.1 * b.r.1;
        let k12 = -a.ii * a.r.0 * a.r.1 - b.ii * b.r.0 * b.r.1;
        let k22 = a.im + b.im + a.ii * a.r.0 * a.r.0 + b.ii * b.r.0 * b.r.0;
        let det = k11 * k22 - k12 * k12;
        if det.abs() < 1e-12 {
            return;
        }
        let _ = (c, h);
        let rhs = (-cdot.0, -cdot.1);
        let px = (k22 * rhs.0 - k12 * rhs.1) / det;
        let py = (-k12 * rhs.0 + k11 * rhs.1) / det;
        j.impulse[0] += px;
        j.impulse[1] += py;
        Self::apply_impulse(bodies, j.body_a, a.r, -px, -py, 0.0);
        Self::apply_impulse(bodies, Some(j.body_b), b.r, px, py, 0.0);
    }

    /// Motor + bearing friction of a revolute joint (angular axis).
    fn solve_angular_drive(j: &mut Joint, bodies: &mut [RotatingBody], h: f32, motor: Option<Motor>, friction: f32) {
        let a = Self::side(bodies, j.body_a, j.anchor_a);
        let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
        let k = a.ii + b.ii;
        if k <= 0.0 {
            return;
        }
        let mass = 1.0 / k;
        let (target, max_imp, slot) = match motor {
            Some(m) => (m.speed_rad_s, m.max_torque * h, 3),
            None => (0.0, friction * h, 4),
        };
        // A slot unused in this configuration must not carry an old impulse (warm
        // start would apply a "phantom" torque of a switched-off motor).
        j.impulse[if slot == 3 { 4 } else { 3 }] = 0.0;
        if max_imp <= 0.0 {
            j.impulse[slot] = 0.0;
            return;
        }
        let cdot = b.w - a.w - target;
        let old = j.impulse[slot];
        j.impulse[slot] = (old - mass * cdot).clamp(-max_imp, max_imp);
        let d = j.impulse[slot] - old;
        Self::apply_impulse(bodies, j.body_a, a.r, 0.0, 0.0, -d);
        Self::apply_impulse(bodies, Some(j.body_b), b.r, 0.0, 0.0, d);
    }

    /// Locks the angle of B relative to A.
    fn solve_angle_lock(j: &mut Joint, bodies: &mut [RotatingBody], h: f32, reference: f32) {
        let a = Self::side(bodies, j.body_a, j.anchor_a);
        let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
        let k = a.ii + b.ii;
        if k <= 0.0 {
            return;
        }
        let _ = (reference, h);
        let cdot = b.w - a.w;
        let lambda = -cdot / k;
        j.impulse[2] += lambda;
        Self::apply_impulse(bodies, j.body_a, a.r, 0.0, 0.0, -lambda);
        Self::apply_impulse(bodies, Some(j.body_b), b.r, 0.0, 0.0, lambda);
    }

    /// Rod: anchor distance = length.
    fn solve_distance(j: &mut Joint, bodies: &mut [RotatingBody], h: f32, length: f32) {
        let a = Self::side(bodies, j.body_a, j.anchor_a);
        let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
        let d = (b.p.0 - a.p.0, b.p.1 - a.p.1);
        let len = (d.0 * d.0 + d.1 * d.1).sqrt();
        if len < 1e-9 {
            return;
        }
        let u = (d.0 / len, d.1 / len);
        let ra_u = cross(a.r.0, a.r.1, u.0, u.1);
        let rb_u = cross(b.r.0, b.r.1, u.0, u.1);
        let k = a.im + b.im + a.ii * ra_u * ra_u + b.ii * rb_u * rb_u;
        if k <= 0.0 {
            return;
        }
        let vb = (b.v.0 - b.w * b.r.1, b.v.1 + b.w * b.r.0);
        let va = (a.v.0 - a.w * a.r.1, a.v.1 + a.w * a.r.0);
        let cdot = (vb.0 - va.0) * u.0 + (vb.1 - va.1) * u.1;
        let _ = (length, h);
        let lambda = -cdot / k;
        j.impulse[0] += lambda;
        Self::apply_impulse(bodies, j.body_a, a.r, -lambda * u.0, -lambda * u.1, 0.0);
        Self::apply_impulse(bodies, Some(j.body_b), b.r, lambda * u.0, lambda * u.1, 0.0);
    }

    /// Guide: zero motion across the axis, zero relative rotation, limits and
    /// friction along the axis.
    #[allow(clippy::too_many_arguments)]
    fn solve_prismatic(
        j: &mut Joint,
        bodies: &mut [RotatingBody],
        h: f32,
        axis_local: (f32, f32),
        limits: Option<(f32, f32)>,
        friction: f32,
        reference_angle: f32,
    ) {
        Self::solve_angle_lock(j, bodies, h, reference_angle);

        let a = Self::side(bodies, j.body_a, j.anchor_a);
        let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
        let axis = match j.body_a {
            Some(i) => bodies[i].rotate(axis_local.0, axis_local.1),
            None => axis_local,
        };
        let perp = (-axis.1, axis.0);
        let d = (b.p.0 - a.p.0, b.p.1 - a.p.1);
        // 1D Jacobian along direction `dir`: [−dir, −(d+rA)×dir, dir, rB×dir].
        let constraint_1d = |dir: (f32, f32)| -> (f32, f32, f32) {
            let s1 = cross(d.0 + a.r.0, d.1 + a.r.1, dir.0, dir.1);
            let s2 = cross(b.r.0, b.r.1, dir.0, dir.1);
            let k = a.im + b.im + a.ii * s1 * s1 + b.ii * s2 * s2;
            (s1, s2, k)
        };
        let rel_vel = |bodies: &[RotatingBody], dir: (f32, f32), s1: f32, s2: f32| -> f32 {
            let a = Self::side(bodies, j.body_a, j.anchor_a);
            let b = Self::side(bodies, Some(j.body_b), j.anchor_b);
            (b.v.0 - a.v.0) * dir.0 + (b.v.1 - a.v.1) * dir.1 + b.w * s2 - a.w * s1
        };
        let apply = |bodies: &mut [RotatingBody], dir: (f32, f32), s1: f32, s2: f32, lambda: f32, ja: Option<usize>, jb: usize| {
            if let Some(i) = ja {
                let bd = &mut bodies[i];
                let (im, ii) = (bd.inv_mass(), bd.inv_inertia());
                bd.vel_x -= im * lambda * dir.0;
                bd.vel_y -= im * lambda * dir.1;
                bd.angular_vel -= ii * lambda * s1;
            }
            let bd = &mut bodies[jb];
            let (im, ii) = (bd.inv_mass(), bd.inv_inertia());
            bd.vel_x += im * lambda * dir.0;
            bd.vel_y += im * lambda * dir.1;
            bd.angular_vel += ii * lambda * s2;
        };

        // Across the axis.
        let (s1, s2, k) = constraint_1d(perp);
        if k > 0.0 {
            let cdot = rel_vel(bodies, perp, s1, s2);
            let lambda = -cdot / k;
            j.impulse[0] += lambda;
            apply(bodies, perp, s1, s2, lambda, j.body_a, j.body_b);
        }

        // Along the axis: limits (inequalities) and friction.
        let (s1, s2, k) = constraint_1d(axis);
        if k <= 0.0 {
            return;
        }
        let t = d.0 * axis.0 + d.1 * axis.1;
        if let Some((lo, hi)) = limits {
            let cdot = rel_vel(bodies, axis, s1, s2);
            let old = j.impulse[3];
            if t <= lo {
                j.impulse[3] = (old - cdot / k).max(0.0);
            } else if t >= hi {
                j.impulse[3] = (old - cdot / k).min(0.0);
            } else {
                j.impulse[3] = 0.0;
            }
            let lambda = j.impulse[3] - old;
            apply(bodies, axis, s1, s2, lambda, j.body_a, j.body_b);
        }
        if friction > 0.0 {
            let cdot = rel_vel(bodies, axis, s1, s2);
            let max_imp = friction * h;
            let old = j.impulse[4];
            j.impulse[4] = (old - cdot / k).clamp(-max_imp, max_imp);
            let lambda = j.impulse[4] - old;
            apply(bodies, axis, s1, s2, lambda, j.body_a, j.body_b);
        }
    }
}
