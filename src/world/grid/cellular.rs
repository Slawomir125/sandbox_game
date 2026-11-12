//! Automat komórkowy: opadanie cieczy i sypkich ciał stałych, wyrównywanie poziomu cieczy.

use super::*;

impl Grid {
    // ---------------------------------------------------------------
    // Faza 2 pipeline: automat komórkowy (grawitacja)
    // ---------------------------------------------------------------

    /// Krok grawitacji dla cieczy (Water/Gasoline/LiquidNitrogen).
    /// Wywoływany 3× per tick z main.rs — daje cieczy 3× większą efektywną prędkość
    /// przepływu bez przyspieszania ciał stałych. To najprościejsza i najskuteczniejsza
    /// metoda na "galaretowatość" wody: woda może pokonać 3 komórki w jednym ticku.
    pub fn step_gravity_liquid(&mut self) {
        let prefer_left = self.tick % 2 == 0;
        for y in (0..self.height).rev() {
            for raw_x in 0..self.width {
                let x = if prefer_left { raw_x } else { self.width - 1 - raw_x };
                self.step_cell_liquid(x, y);
            }
        }
    }

    /// Naczynia połączone (dawna nazwa): przepływ cieczy napędzany różnicą
    /// ciśnień, patrz `step_liquid_pressure_flow`.
    #[cfg(test)]
    pub fn step_liquid_pressure_equalize(&mut self) {
        self.step_liquid_pressure_flow();
    }

    /// Krok grawitacji dla ciał stałych (Sand/Ash/Rubble/Gunpowder/Coal).
    /// Wywoływany 1× per tick.
    pub fn step_gravity_solid(&mut self) {
        self.tick += 1;
        let prefer_left = self.tick % 2 == 0;
        for y in (0..self.height).rev() {
            for raw_x in 0..self.width {
                let x = if prefer_left { raw_x } else { self.width - 1 - raw_x };
                self.step_cell_solid(x, y);
            }
        }
    }

    /// Backward-compatible wrapper wołany przez kod testów.
    #[cfg(test)]
    pub fn step_gravity(&mut self) {
        self.step_gravity_solid();
        for _ in 0..3 { self.step_gravity_liquid(); }
    }

    // ── Faza 1 (TODO): FallingBody — obiekty grawitacyjne, tylko translacja ──

    pub(super) fn step_cell_liquid(&mut self, x: usize, y: usize) {
        let base_i = self.idx(x, y);
        if !self.process_mask[base_i] { return; }
        if self.falling_body_mask[base_i] { return; } // patrz simulation::falling_body
        if self.rotating_body_mask[base_i] { return; } // patrz simulation::rotating_body
        let m = self.material_at(x, y);
        let is_liquid = crate::materials::is_liquid(m);
        if !is_liquid { return; }

        let props = properties(m);
        let (xi, yi) = (x as isize, y as isize);

        // Spada pionowo
        if self.target_open(m, xi, yi + 1) {
            self.swap_all(xi, yi, xi, yi + 1);
            return;
        }

        let prefer_left = (x as u64 + y as u64 + self.tick) % 2 == 0;
        let (dx1, dx2) = if prefer_left { (-1isize, 1isize) } else { (1isize, -1isize) };

        // Skok po skosie
        for dx in [dx1, dx2] {
            if self.target_open(m, xi + dx, yi + 1) {
                self.swap_all(xi, yi, xi + dx, yi + 1);
                return;
            }
        }

        // Rozlewanie boczne — skanujemy do 3 komórek w każdą stronę.
        // Ciecz spod presji (woda pod wodą) płynie przez wiele komórek per tick.
        // Bardziej naturalne zachowanie niż maksymalnie 1 komórka/tick.
        let water_above = self.count_liquid_above(xi, yi, 5);
        let max_spread = (1 + water_above / 2).min(3) as isize;

        for dx in [dx1, dx2] {
            let mut moved = false;
            for reach in 1..=max_spread {
                let tx = xi + dx * reach;
                if !self.target_open_gas(tx, yi) { break; } // zablokowane — nie przelatujemy przez ściany ani bryły
                if reach == max_spread || !self.target_open_gas(tx + dx, yi) {
                    // To jest najdalszy osiągalny pusty cel (albo granica skanu)
                    self.swap_all(xi, yi, tx, yi);
                    moved = true;
                    break;
                }
            }
            if moved { return; }
        }

        // Benzyna unosi się na wodzie (gęstość 700 < 1000) — handled przez can_displace
        // LiquidNitrogen jest też ruchoma, to samo zachowanie
        let _ = props; // suppress unused
    }

    pub(super) fn step_cell_solid(&mut self, x: usize, y: usize) {
        let i = self.idx(x, y);
        if !self.process_mask[i] { return; }
        if self.falling_body_mask[i] { return; } // patrz simulation::falling_body
        if self.rotating_body_mask[i] { return; } // patrz simulation::rotating_body
        let m = self.material_at(x, y);
        // Tylko granulaty: piasek, popiół, gruz, proch
        let is_solid_granule = matches!(m, Material::Sand | Material::Ash | Material::Rubble | Material::Gunpowder);
        if !is_solid_granule { return; }

        let (xi, yi) = (x as isize, y as isize);
        if self.target_open(m, xi, yi + 1) {
            self.swap_all(xi, yi, xi, yi + 1);
            return;
        }

        let prefer_left = (x as u64 + y as u64 + self.tick) % 2 == 0;
        let (dx1, dx2) = if prefer_left { (-1isize, 1isize) } else { (1isize, -1isize) };

        for dx in [dx1, dx2] {
            if self.target_open(m, xi + dx, yi + 1) {
                self.swap_all(xi, yi, xi + dx, yi + 1);
                return;
            }
        }
    }

    /// Liczy komórki cieczy bezpośrednio nad (x,y) — do obliczenia ciśnienia
    /// hydrostatycznego dla bocznego rozlewania.
    pub(super) fn count_liquid_above(&self, x: isize, y: isize, max_depth: usize) -> usize {
        let mut count = 0;
        for d in 1..=max_depth as isize {
            let cy = y - d;
            if cy < 0 { break; }
            let m = self.material_i(x, cy);
            if crate::materials::is_liquid(m) {
                count += 1;
            } else {
                break; // przerwa — nie liczymy dalej
            }
        }
        count
    }

    /// Gaz, w który może wejść ciecz/sypki materiał (otwarty zawór nie —
    /// zamiana miejsc przesunęłaby sam zawór).
    pub(super) fn open_for_movers(m: Material) -> bool {
        properties(m).is_gas && !crate::materials::is_open_valve(m)
    }

    /// Czy komórka (x, y) przyjmie poruszający się materiał: wolno ją wyprzeć
    /// i nie leży pod bryłą (bryła jest dla cieczy/sypkich ścianą — inaczej
    /// ciecz wpadałaby pod bryłę, a pusty gaz spod bryły trafiał w otwarte
    /// powietrze jako próżnia).
    fn target_open(&self, mover: Material, x: isize, y: isize) -> bool {
        Self::can_displace(mover, self.material_i(x, y)) && !self.body_masked(x, y)
    }

    fn target_open_gas(&self, x: isize, y: isize) -> bool {
        Self::open_for_movers(self.material_i(x, y)) && !self.body_masked(x, y)
    }

    fn body_masked(&self, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            return false;
        }
        let i = y as usize * self.width + x as usize;
        self.rotating_body_mask[i] || self.falling_body_mask[i]
    }

    pub(super) fn can_displace(mover: Material, other: Material) -> bool {
        if properties(other).is_gas {
            return Self::open_for_movers(other);
        }
        let other_props = properties(other);
        other_props.movable && properties(mover).density > other_props.density
    }

    pub(super) fn swap_all(&mut self, x1: isize, y1: isize, x2: isize, y2: isize) {
        // Zawsze w granicach: swap_all jest wołane tylko po can_displace, a
        // material_i poza siatką zwraca Wall, dla którego can_displace jest false.
        let i1 = self.idx(x1 as usize, y1 as usize);
        let i2 = self.idx(x2 as usize, y2 as usize);
        self.material.swap(i1, i2);
        self.temperature.swap(i1, i2);
        self.gas.swap(i1, i2);
        self.fuel_fraction.swap(i1, i2);
        self.pressure.swap(i1, i2);
        // Ciśnienie z rozwiązania wędruje z gazem — siły na bryły czytają je
        // także w uśpionych chunkach, gdzie krok gazu go nie odświeża.
        self.pressure_solved.swap(i1, i2);
        self.latent_energy_buffer.swap(i1, i2);
        self.composition.swap(i1, i2);
        self.ignition_progress.swap(i1, i2);
        self.heat_release.swap(i1, i2);
    }
}
