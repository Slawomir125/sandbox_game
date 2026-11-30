//! FallingBody — bryły spadające (tylko translacja).

use super::*;

impl Grid {
    /// Tworzy nową, aktywną `FallingBody` z listy komórek dostarczonej przez
    /// UI (bufor rysowania z włączonym checkboxem "gravity" — samo zbieranie
    /// kliknięć w bufor to Faza UI, poza zakresem tego modułu, patrz
    /// komentarz w `simulation::falling_body`). `anchor_x`/`anchor_y` to
    /// początkowa pozycja kotwicy W KOMÓRKACH.
    ///
    /// Zwraca `false` (i nic nie robi) gdy `cells` jest puste, przekracza
    /// `MAX_FALLING_BODY_CELLS`, albo limit jednoczesnych brył
    /// (`MAX_FALLING_BODIES`) już jest osiągnięty — patrz TODO, "Limity".
    pub fn spawn_falling_body(
        &mut self,
        anchor_x: f32,
        anchor_y: f32,
        cells: Vec<FallingBodyCellSpec>,
    ) -> bool {
        if cells.is_empty() || cells.len() > MAX_FALLING_BODY_CELLS {
            return false;
        }
        if self.falling_bodies.len() >= MAX_FALLING_BODIES {
            return false;
        }
        let body = FallingBody::new(anchor_x, anchor_y, cells);
        // Zapisujemy komórki do siatki OD RAZU (patrz architektura w
        // simulation::falling_body) — bez tego pierwszy tick zastałby bryłę
        // "niewidoczną" aż do własnego wywołania step_falling_bodies.
        self.write_falling_body_cells(&body, &[]);
        self.falling_bodies.push(body);
        true
    }

    /// Ile aktywnych (jeszcze nie skamieniałych) brył — do testów/UI.
    #[allow(dead_code)]
    pub fn falling_body_count(&self) -> usize {
        self.falling_bodies.len()
    }

    /// Bryła (albo wyparta przez nią ciecz) zajmuje komórkę: gaz z niej
    /// wypychany do sąsiedniego gazu — nie znika.
    pub(super) fn falling_body_write_cell(&mut self, x: usize, y: usize, m: Material, temperature: f32, fuel_fraction: f32) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        let have = species::total_density(&self.gas[i]);
        if have > 0.0 && !self.push_gas_out(i) {
            self.exchange_with_open_neighbors(i, -have);
        }
        self.material[i] = m;
        self.temperature[i] = temperature;
        self.fuel_fraction[i] = fuel_fraction;
        self.gas[i] = species::NO_GAS;
    }

    /// Bryła zwalnia komórkę: na razie pusta, bez gazu — po zapisie bryły na
    /// nowym miejscu wypełnia ją gaz od sąsiadów (`write_falling_body_cells`).
    pub(super) fn falling_body_clear_cell(&mut self, x: usize, y: usize) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.material[i] = Material::Empty;
        self.temperature[i] = AMBIENT_TEMPERATURE;
        self.fuel_fraction[i] = 0.0;
        self.gas[i] = species::NO_GAS;
    }

    /// Indeksy komórek siatki zajmowanych przez bryłę na jej BIEŻĄCEJ
    /// (zaokrąglonej w dół) pozycji, z parametrami komórki bryły.
    fn falling_body_footprint<'a>(&self, body: &'a FallingBody) -> impl Iterator<Item = (usize, &'a FallingBodyCellSpec)> + 'a {
        let (w, h) = (self.width as isize, self.height as isize);
        let ax = body.pos_x.floor() as isize;
        let ay = body.pos_y.floor() as isize;
        body.cells.iter().filter_map(move |cell| {
            let (wx, wy) = (ax + cell.dx as isize, ay + cell.dy as isize);
            // Poza siatką — kolizja z Wall powinna to wykluczyć wcześniej.
            (wx >= 0 && wy >= 0 && wx < w && wy < h).then(|| ((wy * w + wx) as usize, cell))
        })
    }

    /// Zapisuje WSZYSTKIE komórki bryły do siatki na jej BIEŻĄCEJ pozycji +
    /// budzi odpowiednie chunki. `vacated` — komórki zwolnione w tym ruchu
    /// (`clear_falling_body_cells`): te poza nowym odciskiem najpierw
    /// wypełnia gaz od sąsiadów, potem bryła wypycha gaz z komórek, które
    /// zajmuje (masa gazu zachowana). Nie sprawdza kolizji — wołający
    /// (spawn/step) odpowiada za to, że docelowe komórki są wolne.
    pub(super) fn write_falling_body_cells(&mut self, body: &FallingBody, vacated: &[usize]) {
        let footprint: Vec<(usize, FallingBodyCellSpec)> = self.falling_body_footprint(body).map(|(i, c)| (i, *c)).collect();
        for &i in vacated {
            // (Wyparta ciecz mogła już zająć zwolnioną komórkę.)
            if self.material[i] == Material::Empty && !footprint.iter().any(|&(j, _)| j == i) {
                self.fill_to_neighbour_density(i);
            }
        }
        for (i, cell) in footprint {
            self.falling_body_write_cell(i % self.width, i / self.width, cell.material, cell.temperature, cell.fuel_fraction);
        }
    }

    /// Czyści WSZYSTKIE komórki bryły z siatki (ustawia na Empty) na jej
    /// BIEŻĄCEJ pozycji — wołane PRZED próbą ruchu, żeby test kolizji nie
    /// widział własnych, starych komórek bryły jako przeszkody (TODO:
    /// "pomijając komórki należące do tego samego obiektu").
    /// Zwraca zwolnione komórki (do wypełnienia gazem po zapisie bryły).
    pub(super) fn clear_falling_body_cells(&mut self, body: &FallingBody) -> Vec<usize> {
        let cells: Vec<usize> = self.falling_body_footprint(body).map(|(i, _)| i).collect();
        for &i in &cells {
            self.falling_body_clear_cell(i % self.width, i / self.width);
        }
        cells
    }

    /// Czy WSZYSTKIE komórki bryły zmieściłyby się w świecie na kotwicy
    /// (ax, ay)? Ciecz jest "przepuszczalna" (bryła ją wypiera, patrz TODO
    /// "Wejście w wodę"), wszystko inne poza Empty blokuje. Wołać TYLKO gdy
    /// własne komórki tej bryły są już wyczyszczone z siatki (patrz
    /// `clear_falling_body_cells`), inaczej bryła kolidowałaby sama ze sobą.
    pub(super) fn falling_body_fits_at(&self, body: &FallingBody, ax: isize, ay: isize) -> bool {
        for cell in &body.cells {
            let wx = ax + cell.dx as isize;
            let wy = ay + cell.dy as isize;
            let m = self.material_i(wx, wy); // Wall poza siatką — poprawnie blokuje
            let displaceable = m == Material::Empty
                || crate::materials::is_liquid(m);
            if !displaceable {
                return false;
            }
        }
        true
    }

    /// Przesuwa kotwicę bryły o JEDNĄ oś, komórka po komórce, aż do `target`
    /// albo do pierwszej kolizji (TODO: "test kolizji per-oś (X, Y osobno)").
    /// `fixed_other`: bieżąca CAŁKOWITA pozycja na drugiej osi, trzymana
    /// stała przez całe to wywołanie — realizacja "osobno X, potem Y", nie
    /// ruchu po przekątnej w jednym kroku. Zwraca (nowa_pozycja, zablokowano).
    pub(super) fn falling_body_step_axis(
        &self,
        body: &FallingBody,
        current: f32,
        target: f32,
        fixed_other: isize,
        is_x_axis: bool,
    ) -> (f32, bool) {
        let start_i = current.floor() as isize;
        let target_i = target.floor() as isize;
        if target_i == start_i {
            return (target, false); // ten sam komórkowy krok — sam ułamek, bez testu kolizji
        }
        let step = if target_i > start_i { 1 } else { -1 };
        let mut cur_i = start_i;
        loop {
            if cur_i == target_i {
                return (target, false);
            }
            let next_i = cur_i + step;
            let (ax, ay) = if is_x_axis { (next_i, fixed_other) } else { (fixed_other, next_i) };
            if !self.falling_body_fits_at(body, ax, ay) {
                return (cur_i as f32, true); // zablokowane — zostajemy na ostatniej wolnej całkowitej pozycji
            }
            cur_i = next_i;
        }
    }

    /// Patrz `step_falling_bodies` — wołane PO ruchu, PRZED zapisem nowych
    /// komórek bryły, więc widzi jeszcze prawdziwą zawartość docelowych
    /// komórek. TODO: "Wejście w wodę: usuń przykryte komórki Water, lekko
    /// zaburz sąsiednie (losowe przesunięcie w puste miejsca)".
    pub(super) fn falling_body_displace_liquid(&mut self, body: &FallingBody) {
        let ax = body.pos_x.floor() as isize;
        let ay = body.pos_y.floor() as isize;
        const NEIGHBORS: [(isize, isize); 8] =
            [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
        for cell in &body.cells {
            let wx = ax + cell.dx as isize;
            let wy = ay + cell.dy as isize;
            if wx < 0 || wy < 0 || wx as usize >= self.width || wy as usize >= self.height {
                continue;
            }
            let m = self.material_i(wx, wy);
            if !crate::materials::is_liquid(m) {
                continue;
            }
            let displaced_temp = self.temperature[self.idx(wx as usize, wy as usize)];
            // Najbliższy wolny (Empty) sąsiad w promieniu 1 — prosty,
            // deterministyczny obchód zamiast RNG (Grid nie trzyma dotąd
            // generatora liczb losowych jako pola). Jeśli gęsto upakowana
            // ciecz nie zostawia wolnego miejsca, ta jedna komórka masy po
            // prostu znika — akceptowalne uproszczenie (TODO mówi o
            // "lekkim zaburzeniu", nie o ścisłym zachowaniu masy).
            for (ddx, ddy) in NEIGHBORS {
                let nx = wx + ddx;
                let ny = wy + ddy;
                if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                    continue;
                }
                if self.material_i(nx, ny) == Material::Empty {
                    self.falling_body_write_cell(nx as usize, ny as usize, m, displaced_temp, 0.0);
                    break;
                }
            }
        }
    }

    /// Faza 1 (TODO): integruje grawitację + ruch wszystkich aktywnych
    /// `FallingBody`, obsługuje wejście w wodę i skamienienie w spoczynku.
    /// MIEJSCE W PĘTLI GRY: przed `step_gravity_liquid`/`step_gravity_solid`
    /// — żeby `falling_body_mask` był aktualny, gdy te kroki się wykonają, i
    /// żeby woda wyparta w tym ticku zdążyła zacząć się rozchodzić jeszcze w
    /// tym samym ticku.
    pub fn step_falling_bodies(&mut self, dt: f32) {
        self.falling_body_mask.iter_mut().for_each(|b| *b = false);
        if self.falling_bodies.is_empty() {
            return;
        }

        let mut bodies = std::mem::take(&mut self.falling_bodies);
        let mut still_falling = Vec::with_capacity(bodies.len());

        for mut body in bodies.drain(..) {
            let vacated = self.clear_falling_body_cells(&body);

            body.vel_y += self.gravity_m_s2 * dt;
            if body.vel_y > TERMINAL_VELOCITY_M_S {
                body.vel_y = TERMINAL_VELOCITY_M_S;
            } else if body.vel_y < -TERMINAL_VELOCITY_M_S {
                body.vel_y = -TERMINAL_VELOCITY_M_S;
            }

            // Siła normalna: jeśli bryła TU I TERAZ ma podparcie bezpośrednio
            // pod sobą, grawitacja jest znoszona natychmiast — bez tego
            // vel_y rosłaby bez końca, a jej wpływ na pozycję ujawniałby się
            // dopiero leniwie, gdy ułamkowa część pozycji w końcu przekroczy
            // granicę komórki (patrz `falling_body_step_axis`, gałąź "ten
            // sam komórkowy krok"). To dawało piłowany ("sawtooth") przebieg
            // prędkości: rosła aż do przekroczenia granicy, wtedy się zerowała
            // i cykl zaczynał od nowa — `rest_ticks` nigdy nie doliczał do
            // `REST_TICKS`, bo prędkość w danym ticku prawie zawsze była
            // powyżej `REST_SPEED_M_S`, mimo że wizualnie bryła stała w
            // miejscu. Sprawdzenie podparcia PRZED integracją pozycji usuwa
            // ten efekt u źródła, zamiast łatać objaw.
            let cur_ax = body.pos_x.floor() as isize;
            let cur_ay = body.pos_y.floor() as isize;
            if body.vel_y >= 0.0 && !self.falling_body_fits_at(&body, cur_ax, cur_ay + 1) {
                body.vel_y = 0.0;
            }

            let cell_size = heat::CELL_SIZE_M;
            let target_x = body.pos_x + body.vel_x * dt / cell_size;
            let (new_pos_x, blocked_x) =
                self.falling_body_step_axis(&body, body.pos_x, target_x, cur_ay, true);
            body.pos_x = new_pos_x;
            if blocked_x { body.vel_x = 0.0; }
            let new_ax = body.pos_x.floor() as isize;

            let target_y = body.pos_y + body.vel_y * dt / cell_size;
            let (new_pos_y, blocked_y) =
                self.falling_body_step_axis(&body, body.pos_y, target_y, new_ax, false);
            body.pos_y = new_pos_y;
            if blocked_y { body.vel_y = 0.0; }

            self.falling_body_displace_liquid(&body);
            self.write_falling_body_cells(&body, &vacated);

            let ax = body.pos_x.floor() as isize;
            let ay = body.pos_y.floor() as isize;
            for cell in &body.cells {
                let wx = ax + cell.dx as isize;
                let wy = ay + cell.dy as isize;
                if wx >= 0 && wy >= 0 && (wx as usize) < self.width && (wy as usize) < self.height {
                    let i = self.idx(wx as usize, wy as usize);
                    self.falling_body_mask[i] = true;
                }
            }

            let speed = (body.vel_x * body.vel_x + body.vel_y * body.vel_y).sqrt();
            if speed < REST_SPEED_M_S {
                body.rest_ticks += 1;
            } else {
                body.rest_ticks = 0;
            }

            if body.rest_ticks < REST_TICKS {
                still_falling.push(body);
            }
            // Skamienienie (rest_ticks >= REST_TICKS): komórki są JUŻ w
            // grid.material (zapisane wyżej) — nic więcej do zrobienia poza
            // przestaniem śledzić bryłę. Jej falling_body_mask wróci na
            // `false` od następnego ticku (przeliczane od zera na starcie
            // tej funkcji), więc step_cell_solid/step_cell_liquid od razu
            // przejmą te komórki, jeśli materiał się kwalifikuje.
        }

        self.falling_bodies = still_falling;
    }

    // ── Faza 2 (TODO): RotatingBody — swobodna rotacja ──────────────────
}
