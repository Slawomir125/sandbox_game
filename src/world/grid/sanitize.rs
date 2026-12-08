//! NaN guard: when the simulation produces a non-physical value (NaN, ±∞) in
//! some cell or body, we repair it right after the substep, before it spreads
//! through the pressure solver to the whole world (then every body gets NaN,
//! and loops computed from positions and velocities can hang the game). The
//! repair is local and coarse: the cell returns to ambient air, the body to its
//! position before the substep, with no velocity. In a correctly working scene
//! it does nothing.

use super::*;
use crate::simulation::species;

/// Body state before the substep (to roll back when the substep yields NaN).
#[derive(Clone, Copy)]
pub(super) struct BodySnapshot {
    pos: (f32, f32),
    angle: f32,
}

impl Grid {
    pub(super) fn body_snapshots(&self) -> Vec<BodySnapshot> {
        self.rotating_bodies.iter().map(|b| BodySnapshot { pos: (b.pos_x, b.pos_y), angle: b.angle }).collect()
    }

    /// Repairs non-physical values; returns the number of repaired cells and bodies.
    pub(super) fn sanitize_non_finite(&mut self, before: &[BodySnapshot]) -> usize {
        let mut fixed = 0;
        let w = self.width;
        // Parallel scan (finds nothing in a correct scene).
        let bad: Vec<usize> = (0..w * self.height)
            .into_par_iter()
            .filter(|&i| {
                // Quick test: the sum is finite when all terms are (NaN/∞ propagate);
                // an overflowing sum → exact test.
                let sum = self.gas[i].iter().sum::<f32>() + self.temperature[i] + self.pressure[i] + self.pressure_solved[i];
                if sum.is_finite() {
                    return false;
                }
                self.gas[i].iter().any(|v| !v.is_finite())
                    || !self.temperature[i].is_finite()
                    || !self.pressure[i].is_finite()
                    || !self.pressure_solved[i].is_finite()
            })
            .collect();
        for i in bad {
            fixed += 1;
            let t = 293.15f32;
            self.temperature[i] = t;
            if properties(self.material[i]).is_gas {
                let p_amb = self.ambient_pressure_row((i / w) as isize);
                let phi = self.phi_prev[i].clamp(0.0, 1.0);
                let mut air = species::air_state(p_amb, t as f64);
                for v in air.iter_mut() {
                    *v *= phi;
                }
                self.gas[i] = air;
                self.pressure[i] = p_amb as f32;
                self.pressure_solved[i] = p_amb as f32;
            } else {
                self.gas[i] = species::NO_GAS;
                self.pressure[i] = 0.0;
                self.pressure_solved[i] = 0.0;
            }
        }
        fixed += self
            .face_u
            .par_iter_mut()
            .chain(self.face_v.par_iter_mut())
            .map(|v| {
                if v.is_finite() {
                    0
                } else {
                    *v = 0.0;
                    1
                }
            })
            .sum::<usize>();
        if fixed > 0 {
            // The solver warm start may have caught NaN: start from zero.
            for q in self.pressure_scratch.q.iter_mut() {
                *q = 0.0;
            }
            for v in self.pressure_scratch.nu_t.iter_mut() {
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
        }
        for (b, s) in self.rotating_bodies.iter_mut().zip(before) {
            let ok = [b.pos_x, b.pos_y, b.angle, b.vel_x, b.vel_y, b.angular_vel, b.force.0, b.force.1, b.torque].iter().all(|v| v.is_finite());
            if ok {
                continue;
            }
            fixed += 1;
            b.pos_x = s.pos.0;
            b.pos_y = s.pos.1;
            b.angle = s.angle;
            b.vel_x = 0.0;
            b.vel_y = 0.0;
            b.angular_vel = 0.0;
            b.force = (0.0, 0.0);
            b.torque = 0.0;
        }
        if fixed > 0 {
            for j in self.joints.iter_mut() {
                j.impulse = [0.0; 5];
            }
            self.rasterize_bodies_silent();
        }
        fixed
    }
}
