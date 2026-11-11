//! Jointy: pivot napędzany, slider, sztywny korbowód.

use super::*;

impl Grid {
    pub fn add_pivot_joint(&mut self, joint: PivotJoint) -> bool {
        if joint.body >= self.rotating_bodies.len() {
            return false;
        }
        self.pivot_joints.push(joint);
        true
    }

    pub fn add_slider_joint(&mut self, joint: SliderJoint) -> bool {
        if joint.body >= self.rotating_bodies.len() {
            return false;
        }
        self.slider_joints.push(joint);
        true
    }

    /// Wymaga, żeby `body_a` miał już dodany `PivotJoint`, a `body_b`
    /// `SliderJoint` (patrz ograniczenia zakresu w `simulation::joints`) —
    /// inaczej odrzucone.
    pub fn add_rod_joint(&mut self, joint: RodJoint) -> bool {
        if joint.body_a >= self.rotating_bodies.len() || joint.body_b >= self.rotating_bodies.len() {
            return false;
        }
        if !self.pivot_joints.iter().any(|j| j.body == joint.body_a) {
            return false;
        }
        if !self.slider_joints.iter().any(|j| j.body == joint.body_b) {
            return false;
        }
        self.rod_joints.push(joint);
        true
    }

    pub(super) fn rotating_body_pin_world_cells(&self, body_idx: usize, local_point_m: (f32, f32)) -> (f32, f32) {
        let body = &self.rotating_bodies[body_idx];
        let cell_size = heat::CELL_SIZE_M;
        let (lx, ly) = local_point_m;
        let (s, c) = body.angle.sin_cos();
        let rx = lx * c - ly * s;
        let ry = lx * s + ly * c;
        (body.pos_x + rx / cell_size, body.pos_y + ry / cell_size)
    }

    /// Faza 3 (TODO): rozwiązuje wszystkie jointy geometrycznie (zamknięte
    /// wzory, nie iteracyjny solver — patrz `simulation::joints` co do
    /// zakresu i dlaczego). Wołać PRZED `step_rotating_bodies` (ciała z
    /// jointem są w niej całkowicie wyłączone ze swobodnej fizyki, ale i
    /// tak muszą mieć ustawioną pozycję na TEN tick, zanim maska zajętości
    /// zostanie przeliczona).
    pub fn step_joints(&mut self, dt: f32) {
        let cell_size = heat::CELL_SIZE_M;

        // 1) Piwoty napędzane — kąt narasta kinematycznie, pozycja wynika
        //    wprost z ograniczenia "punkt lokalny = kotwica".
        for j in &self.pivot_joints {
            let body = &mut self.rotating_bodies[j.body];
            body.angle += j.angular_velocity_rad_s * dt;
            let (lx, ly) = j.local_point_m;
            let (s, c) = body.angle.sin_cos();
            let rx = lx * c - ly * s;
            let ry = lx * s + ly * c;
            body.pos_x = j.anchor_cells.0 - rx / cell_size;
            body.pos_y = j.anchor_cells.1 - ry / cell_size;
            body.vel_x = 0.0;
            body.vel_y = 0.0;
            body.angular_vel = j.angular_velocity_rad_s;
            body.sleeping = false;
            body.sleep_ticks = 0;
        }

        // 2) Sztywne pręty: pin na body_a (już zaktualizowanym przez (1)
        //    powyżej) jest TERAZ znany -> pozycja body_b wynika z
        //    przecięcia okrąg (środek=pin_a, r=długość pręta) × prosta
        //    (oś slidera body_b). Dwa możliwe rozwiązania -- wybieramy to
        //    bliższe BIEŻĄCEJ pozycji body_b, żeby tłok nie "przeskakiwał"
        //    na drugą stronę korby z ticku na tick.
        for j in &self.rod_joints {
            let pin_a = self.rotating_body_pin_world_cells(j.body_a, j.local_point_a_m);
            let Some(slider) = self.slider_joints.iter().find(|s| s.body == j.body_b) else {
                continue; // add_rod_joint to gwarantuje, ale bądźmy defensywni
            };
            let (ax, ay) = slider.axis_point_cells;
            let (dx, dy) = slider.axis_dir;
            let r_cells = j.length_m / cell_size;

            let wx = ax - pin_a.0;
            let wy = ay - pin_a.1;
            let b = dx * wx + dy * wy; // W·D (D już znormalizowany)
            let c_coef = wx * wx + wy * wy - r_cells * r_cells;
            let discriminant = b * b - c_coef;

            let body_b = &self.rotating_bodies[j.body_b];
            let cur_t = (body_b.pos_x - ax) * dx + (body_b.pos_y - ay) * dy;

            let t = if discriminant < 0.0 {
                // Pręt geometrycznie nie sięga do osi slidera z tej pozycji
                // korby (błąd konfiguracji mechanizmu) — najlepsze
                // przybliżenie: punkt najbliższego podejścia, żeby nie
                // produkować NaN; mechanizm będzie "naciągnięty", nie
                // wybuchnie numerycznie.
                -b
            } else {
                let sq = discriminant.sqrt();
                let t1 = -b - sq;
                let t2 = -b + sq;
                if (t1 - cur_t).abs() <= (t2 - cur_t).abs() { t1 } else { t2 }
            };

            let new_pin_bx = ax + t * dx;
            let new_pin_by = ay + t * dy;
            let (lbx, lby) = j.local_point_b_m;
            // body_b (tłok) ma kąt zablokowany na 0 przez slider (patrz
            // niżej) -> rotate(local_point_b_m, 0) = local_point_b_m,
            // bez potrzeby liczenia sinusa/kosinusa tutaj.
            let body_b = &mut self.rotating_bodies[j.body_b];
            let old_x = body_b.pos_x;
            let old_y = body_b.pos_y;
            body_b.pos_x = new_pin_bx - lbx / cell_size;
            body_b.pos_y = new_pin_by - lby / cell_size;
            body_b.angle = 0.0;
            body_b.vel_x = (body_b.pos_x - old_x) / dt * cell_size;
            body_b.vel_y = (body_b.pos_y - old_y) / dt * cell_size;
            body_b.angular_vel = 0.0;
            body_b.sleeping = false;
            body_b.sleep_ticks = 0;
        }

        // 3) Slidery BEZ pręta (np. tłok w trybie testowym/manualnym) —
        //    rzutujemy bieżącą pozycję na oś i blokujemy obrót. Ciała z
        //    prętem już mają poprawną pozycję z (2) i tak wypadałyby na osi
        //    z definicji (przecięcie było liczone WZGLĘDEM tej osi), ale
        //    przechodzimy przez wszystkie slidery dla bezpieczeństwa
        //    (np. drobny błąd numeryczny, albo slider bez pręta wcale).
        for j in &self.slider_joints {
            let body = &mut self.rotating_bodies[j.body];
            let (ax, ay) = j.axis_point_cells;
            let (dx, dy) = j.axis_dir;
            let t = (body.pos_x - ax) * dx + (body.pos_y - ay) * dy;
            body.pos_x = ax + t * dx;
            body.pos_y = ay + t * dy;
            body.angle = 0.0;
            body.angular_vel = 0.0;
        }
    }
}
