//! Check valves: they open by themselves when the pressure before the valve
//! exceeds the pressure after it by the cracking threshold, and close when the
//! flow through the valve reverses (like a spring-loaded ball or flap valve).

use super::*;

/// Cracking threshold (pressure difference inlet − outlet) [Pa].
pub const CHECK_VALVE_CRACK_PA: f32 = 1000.0;

/// Offset (dx, dy) of the flow direction: 0=right 1=left 2=down 3=up.
pub fn direction_offset(dir: u8) -> (isize, isize) {
    match dir {
        0 => (1, 0),
        1 => (-1, 0),
        2 => (0, 1),
        _ => (0, -1),
    }
}

/// State of a check valve group (for the INSPECT window).
pub struct CheckValveState {
    pub open: bool,
    pub dir: u8,
    pub p_in: f32,
    pub p_out: f32,
    /// Mean velocity through the outlet faces in the flow direction [m/s].
    pub flow: f32,
    pub cells: Vec<usize>,
}

impl Grid {
    fn is_check_valve(&self, i: usize) -> bool {
        matches!(self.material[i], Material::CheckValve | Material::CheckValveOpen)
    }

    /// Connected group of check valve cells containing `start`.
    fn check_valve_group(&self, start: usize, seen: &mut [bool]) -> Vec<usize> {
        let mut group = vec![start];
        seen[start] = true;
        let mut k = 0;
        while k < group.len() {
            let i = group[k];
            k += 1;
            let (cx, cy) = ((i % self.width) as isize, (i / self.width) as isize);
            for (nx, ny) in [(cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)] {
                if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                    continue;
                }
                let n = ny as usize * self.width + nx as usize;
                if !seen[n] && self.is_check_valve(n) {
                    seen[n] = true;
                    group.push(n);
                }
            }
        }
        group
    }

    /// Pressures on both sides of the group and the flow through the outlet faces.
    fn check_valve_measure(&self, group: &[usize]) -> CheckValveState {
        let dir = self.fuel_fraction[group[0]].round().clamp(0.0, 3.0) as u8;
        let (dx, dy) = direction_offset(dir);
        let (w, h) = (self.width as isize, self.height as isize);
        let (mut p_in, mut n_in, mut p_out, mut n_out, mut flow) = (0.0f64, 0usize, 0.0f64, 0usize, 0.0f64);
        for &i in group {
            let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
            let (bx, by) = (x - dx, y - dy);
            if bx >= 0 && by >= 0 && bx < w && by < h {
                let b = self.idx(bx as usize, by as usize);
                if !self.is_check_valve(b) && self.gas_open(b) {
                    p_in += self.pressure[b] as f64;
                    n_in += 1;
                }
            }
            let (fx, fy) = (x + dx, y + dy);
            if fx >= 0 && fy >= 0 && fx < w && fy < h {
                let f = self.idx(fx as usize, fy as usize);
                if !self.is_check_valve(f) && self.gas_open(f) {
                    p_out += self.pressure[f] as f64;
                    n_out += 1;
                    let (ux, uy) = (x as usize, y as usize);
                    flow += match dir {
                        0 => self.face_u[self.u_idx(ux + 1, uy)],
                        1 => -self.face_u[self.u_idx(ux, uy)],
                        2 => self.face_v[self.v_idx(ux, uy + 1)],
                        _ => -self.face_v[self.v_idx(ux, uy)],
                    } as f64;
                }
            }
        }
        let open = self.material[group[0]] == Material::CheckValveOpen;
        CheckValveState {
            open,
            dir,
            p_in: if n_in > 0 { (p_in / n_in as f64) as f32 } else { 0.0 },
            p_out: if n_out > 0 { (p_out / n_out as f64) as f32 } else { 0.0 },
            flow: if n_out > 0 { (flow / n_out as f64) as f32 } else { 0.0 },
            cells: group.to_vec(),
        }
    }

    /// State of the check valve that (x, y) belongs to.
    pub fn check_valve_state(&self, x: usize, y: usize) -> Option<CheckValveState> {
        let i = self.idx(x, y);
        if !self.is_check_valve(i) {
            return None;
        }
        let mut seen = vec![false; self.width * self.height];
        let group = self.check_valve_group(i, &mut seen);
        Some(self.check_valve_measure(&group))
    }

    /// Called every substep: opens/closes check valves.
    pub fn step_check_valves(&mut self) {
        if !self.material.iter().any(|&m| matches!(m, Material::CheckValve | Material::CheckValveOpen)) {
            return;
        }
        let mut seen = vec![false; self.width * self.height];
        for start in 0..self.material.len() {
            if seen[start] || !self.is_check_valve(start) || !self.process_mask[start] {
                continue;
            }
            let group = self.check_valve_group(start, &mut seen);
            let st = self.check_valve_measure(&group);
            if st.p_in <= 0.0 || st.p_out <= 0.0 {
                // With no gas on either side the valve stays closed.
                if st.open {
                    for &i in &group {
                        self.close_valve_cell(i, Material::CheckValve);
                    }
                }
                continue;
            }
            let dp = st.p_in - st.p_out;
            let open_now = if st.open {
                // Open: stays open while gas flows forward or the inlet still exceeds the
                // outlet; closes on backflow.
                !(dp < 0.0 && st.flow <= 0.0) && dp > -CHECK_VALVE_CRACK_PA
            } else {
                dp > CHECK_VALVE_CRACK_PA
            };
            if open_now != st.open {
                for &i in &group {
                    if open_now {
                        self.open_valve_cell(i, Material::CheckValveOpen);
                    } else {
                        self.close_valve_cell(i, Material::CheckValve);
                    }
                }
            }
        }
    }
}
