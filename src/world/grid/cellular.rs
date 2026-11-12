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

    /// Wyrównywanie poziomu cieczy w naczyniach połączonych (np. rura w
    /// kształcie U — dwie komory połączone kanałem u dołu).
    /// step_cell_liquid/step_gravity_liquid to czysty automat komórkowy:
    /// ciecz spada i rozlewa się TYLKO na boki, do sąsiada — nie ma
    /// mechanizmu, który wypychałby ją W GÓRĘ przez połączony kanał, żeby
    /// zrównać poziom w drugiej komorze (żadna lokalna, per-komórkowa
    /// reguła CA nie "wie", że gdzieś dalej jest niższy poziom). Dlatego ten
    /// krok działa GLOBALNIE na spójnym zbiorniku:
    /// 1. Flood-fill (4-spójność, TYLKO w obrębie aktualnie przetwarzanego
    ///    process_mask — inaczej modyfikowalibyśmy komórki w chunku, który
    ///    nie jest w tym ticku przetwarzany), DWUFAZOWY: najpierw sama ciecz
    ///    (Water), co daje poziom najwyższego lustra, a dopiero potem komórki
    ///    Empty i to wyłącznie te NA POZIOMIE LUSTRA LUB NIŻEJ — to jest
    ///    "zbiornik". Bez tego rozdziału pojemnik z otwartą górą łączył się
    ///    przez niebo z całą resztą mapy (patrz komentarz w kodzie niżej).
    /// 2. Sortujemy jego komórki od najniższej fizycznie (największe y).
    ///    Pierwsze `total_water` z nich to docelowo Water, reszta Empty —
    ///    to jest płaski poziom równowagi zachowujący całkowitą objętość.
    /// 3. Przesuwamy NIEWIELKĄ, ograniczoną liczbę komórek w stronę tego
    ///    stanu na tick (swap_all, zachowuje temperaturę/skład/etc.) —
    ///    stopniowo, żeby wyglądało to jak przepływ, nie teleportacja.
    ///    Rozbieżność zerowa (już płasko) = nic się nie rusza = chunk
    ///    poprawnie usypia (cell_is_active nie widzi żadnej rozbieżności).
    ///
    /// Na razie tylko Material::Water (najczęstszy przypadek). Inne ciecze
    /// (Gasoline, LiquidNitrogen) nie są jeszcze objęte — wymagałyby
    /// odrębnych, nie mieszanych ze sobą zbiorników.
    pub fn step_liquid_pressure_equalize(&mut self) {
        const MAX_TRANSFERS_PER_BODY_PER_TICK: usize = 12;
        // Poprzedni limit (200 000) był praktycznie "bez limitu" na typowej
        // mapie (~130-150 tys. komórek) — w otwartym świecie "puste niebo"
        // jest topologicznie połączone ze wszystkim przez byle szczelinę,
        // więc flood-fill obejmował całą mapę jako "jeden zbiornik" i ciągnął
        // wodę do najniższego osiągalnego punktu CAŁEJ MAPY, niezależnie od
        // wizualnej odległości (stąd wygląd "przenikania przez ściany" i
        // ciągła aktywność ~100% chunków). Teraz: DWA niezależne twarde limity
        // — liczba komórek ORAZ rozpiętość (bounding box) — żeby złapać
        // zarówno "wielką otwartą przestrzeń", jak i "długi wąski korytarz"
        // (mało komórek, ale absurdalny dystans). Przekroczenie któregokolwiek
        // = zero transferów dla tego zbiornika w tym ticku (spada z powrotem
        // na zwykłą grawitację/CA, bez hydrostatycznej korekty) — bezpieczny,
        // przewidywalny fallback zamiast błędnego częściowego wyniku.
        //
        // AKTUALIZACJA: próba podniesienia limitów (40 000 / 300) dla
        // wygody na większych konstrukcjach okazała się NIEBEZPIECZNA —
        // zweryfikowany testem regresyjnym (sadzawka spoczywająca na półce,
        // otoczona otwartą przestrzenią sięgającą do odległego dna mapy)
        // pokazał, że przy tych wyższych progach katastrofalny bug ("cała
        // mapa to jeden zbiornik") WRACA. Rozmiar "dużego, ale zamkniętego
        // zbiornika gracza" i "kawałka otwartego nieba sięgającego daleko w
        // dół" są topologicznie NIEODRÓŻNIALNE samą liczbą komórek/rozpiętością
        // — to nie kwestia dobrania "lepszej" liczby, tylko fundamentalne
        // ograniczenie tej metody wykrywania. Wracamy do zweryfikowanych,
        // bezpiecznych wartości. Więksi gracze (kontenery > 128×128) nie
        // dostaną hydrostatycznego wyrównania — świadomy kompromis,
        // bezpieczniejszy niż odwrócenie oryginalnego buga.
        //
        // AKTUALIZACJA 2: limity zostają, ale po wprowadzeniu dwufazowego
        // flood-filla (najpierw ciecz, potem powietrze tylko do poziomu
        // lustra) dotyczą już WNĘTRZA naczynia, a nie nieba nad nim.
        // Wcześniej każdy pojemnik z otwartą górą postawiony w otwartym
        // świecie 480x270 przebijał je natychmiast i nie dostawał ANI JEDNEGO
        // transferu — czyli limit "128" w praktyce znaczył "wyrównywanie nie
        // działa nigdzie poza szczelnie zamkniętym pudełkiem". Teraz 128 to
        // realnie 128 komórek konstrukcji.
        const MAX_BODY_CELLS: usize = 6_000;
        const MAX_BODY_SPAN_CELLS: i64 = 128;

        for v in self.liquid_equalize_scratch.iter_mut() { *v = false; }
        for v in self.liquid_pending_chunks.iter_mut() { *v = false; }

        let mut members: Vec<usize> = Vec::new();
        let mut stack: Vec<usize> = Vec::new();

        for seed in 0..self.material.len() {
            if self.liquid_equalize_scratch[seed] || !self.process_mask[seed] { continue; }
            if self.material[seed] != Material::Water { continue; }

            members.clear();
            stack.clear();
            stack.push(seed);
            self.liquid_equalize_scratch[seed] = true;

            let (seed_x, seed_y) = ((seed % self.width) as i64, (seed / self.width) as i64);
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (seed_x, seed_x, seed_y, seed_y);
            let mut too_big = false;

            // ── FAZA 1: sama CIECZ ────────────────────────────────────────────
            // Flood-fill wyłącznie po komórkach Water. Rozmiar tej fazy jest z
            // natury ograniczony ilością wody, jaka realnie istnieje w świecie —
            // nie da się tu "uciec" w otwartą przestrzeń. Wynikiem jest m.in.
            // `water_top_y`: najwyższe (najmniejsze y) lustro tego zbiornika.
            let mut water_top_y = seed_y;
            while let Some(idx) = stack.pop() {
                members.push(idx);
                if members.len() > MAX_BODY_CELLS { too_big = true; break; }
                let x = (idx % self.width) as isize;
                let y = (idx / self.width) as isize;
                min_x = min_x.min(x as i64); max_x = max_x.max(x as i64);
                min_y = min_y.min(y as i64); max_y = max_y.max(y as i64);
                water_top_y = water_top_y.min(y as i64);
                if max_x - min_x > MAX_BODY_SPAN_CELLS || max_y - min_y > MAX_BODY_SPAN_CELLS {
                    too_big = true;
                    break;
                }
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                        continue;
                    }
                    let n_i = self.idx(nx as usize, ny as usize);
                    if self.liquid_equalize_scratch[n_i] {
                        continue;
                    }
                    if self.material[n_i] != Material::Water { continue; }
                    if !self.process_mask[n_i] {
                        // Zbiornik sięga w uśpiony obszar — nie znamy jego
                        // pełnego kształtu, więc w tym ticku bez transferów
                        // (granica przetwarzania to NIE ściana naczynia).
                        too_big = true;
                        break;
                    }
                    self.liquid_equalize_scratch[n_i] = true;
                    stack.push(n_i);
                }
                if too_big { break; }
            }

            // ── FAZA 2: PUSTA przestrzeń, ale tylko DO POZIOMU LUSTRA ─────────
            // Dopiero teraz dobieramy komórki Empty, do których woda może się
            // przelać — i wyłącznie te na wysokości `water_top_y` lub NIŻEJ.
            // Uzasadnienie fizyczne (nie heurystyka): poziom równowagi naczyń
            // połączonych nigdy nie leży wyżej niż najwyższe istniejące lustro
            // tego zbiornika, więc komórki ponad nim NIGDY nie są celem
            // transferu — są wyłącznie balastem dla flood-filla.
            //
            // To jest sedno poprawki: poprzednia wersja traktowała Water i
            // Empty jednakowo, więc przy pojemniku z OTWARTĄ GÓRĄ (czyli w
            // praktyce każdym normalnym pojemniku gracza) flood-fill wychodził
            // szczytem w otwarte niebo i obejmował całą resztę mapy. Na świecie
            // 480x270 z main.rs przebijało to limity MAX_BODY_CELLS/SPAN
            // natychmiast → `too_big` → ZERO transferów → poziom nigdy się nie
            // wyrównywał. Odcięcie na wysokości lustra sprawia, że zbiornik to
            // znowu realnie wnętrze naczynia, a limity poniżej wracają do swojej
            // pierwotnej roli: łapania patologii "cała mapa to jeden zbiornik"
            // (np. sadzawka na półce w otwartym świecie), a nie blokowania
            // normalnych konstrukcji.
            if !too_big {
                stack.clear();
                stack.extend_from_slice(&members);
                while let Some(idx) = stack.pop() {
                    let x = (idx % self.width) as isize;
                    let y = (idx / self.width) as isize;
                    for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                            continue;
                        }
                        if (ny as i64) < water_top_y { continue; } // ponad lustrem — nie dotyczy
                        let n_i = self.idx(nx as usize, ny as usize);
                        if self.liquid_equalize_scratch[n_i] {
                            continue;
                        }
                        if self.material[n_i] != Material::Empty { continue; }
                        if !self.process_mask[n_i] {
                            too_big = true; // jw. — przestrzeń ciągnie się w uśpiony obszar
                            break;
                        }
                        self.liquid_equalize_scratch[n_i] = true;
                        members.push(n_i);
                        if members.len() > MAX_BODY_CELLS { too_big = true; break; }
                        min_x = min_x.min(nx as i64); max_x = max_x.max(nx as i64);
                        min_y = min_y.min(ny as i64); max_y = max_y.max(ny as i64);
                        if max_x - min_x > MAX_BODY_SPAN_CELLS || max_y - min_y > MAX_BODY_SPAN_CELLS {
                            too_big = true;
                            break;
                        }
                        stack.push(n_i);
                    }
                    if too_big { break; }
                }
            }

            // Zbiornik za duży (komórki LUB rozpiętość) — nie ryzykujemy
            // wyliczenia równowagi z niepełnego/naciętego obrazu zbiornika.
            // Komórki już odwiedzone zostają oznaczone (nie próbujemy ich
            // ponownie w tym ticku), ale bez ŻADNEGO transferu.
            if too_big || members.len() < 2 { continue; }

            let total_water = members.iter().filter(|&&i| self.material[i] == Material::Water).count();
            if total_water == 0 || total_water == members.len() { continue; } // pełny lub pusty — nic do wyrównania

            // Sort: fizycznie najniższe (największe y) najpierw; przy równym y,
            // po x dla determinizmu (żeby nie "migotało" między tickami).
            members.sort_unstable_by(|&a, &b| {
                let (ay, ax) = (a / self.width, a % self.width);
                let (by, bx) = (b / self.width, b % self.width);
                by.cmp(&ay).then(ax.cmp(&bx))
            });

            let mut transfers_done = 0usize;
            // "lose": obecnie Water, ale w docelowym (górnym) segmencie [0..total_water)
            // powinna być Empty — nadmiar. "gain": obecnie Empty w dolnym/mokrym
            // segmencie [total_water..] — niedobór. Materializujemy do Vec (nie
            // iterator z closure), żeby zwolnić borrow self.material przed swap_all.
            // Pełne listy (NIE ucięte limitem) — potrzebujemy prawdziwej długości,
            // żeby wiedzieć, czy zostaje coś do zrobienia w kolejnym ticku.
            let gain: Vec<usize> = members[..total_water].iter().copied()
                .filter(|&i| self.material[i] != Material::Water)
                .collect();
            let lose: Vec<usize> = members[total_water..].iter().copied()
                .filter(|&i| self.material[i] == Material::Water)
                .collect();
            // gain.len() == lose.len() zawsze (zachowanie objętości: total_water
            // stałe, więc niedobór w dolnym segmencie musi równać się nadmiarowi
            // w górnym) — ale bez asercji na to, defensywnie bierzemy min().
            let n_transfer = gain.len().min(lose.len()).min(MAX_TRANSFERS_PER_BODY_PER_TICK);

            for i in 0..n_transfer {
                let gain_i = gain[i];
                let lose_i = lose[i];
                let (gx, gy) = ((gain_i % self.width) as isize, (gain_i / self.width) as isize);
                let (lx, ly) = ((lose_i % self.width) as isize, (lose_i / self.width) as isize);
                self.swap_all(gx, gy, lx, ly);
                transfers_done += 1;
            }

            // Zostało więcej do zrobienia niż mogliśmy przenieść w tym ticku —
            // oznacz WSZYSTKIE chunki tego zbiornika jako "z zaległą pracą",
            // żeby end_tick nie usypiał ich na podstawie samej lokalnej
            // (CA) aktywności, która dla gęsto upakowanej wody bywa fałszywie
            // spokojna, mimo że globalne wyrównanie jeszcze trwa.
            if gain.len() > n_transfer || lose.len() > n_transfer {
                for &m in &members {
                    let (mx, my) = (m % self.width, m / self.width);
                    let c = self.chunk_of(mx, my);
                    self.liquid_pending_chunks[c] = true;
                }
            }
            let _ = transfers_done;
        }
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
