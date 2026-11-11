//! Przewodzenie ciepła, dyfuzja tlenu/dymu, spalanie i promieniowanie.

use super::*;

impl Grid {
    // ---------------------------------------------------------------
    // Faza 1 pipeline (specyfikacja, sekcja 9): dyfuzja + spalanie
    // ---------------------------------------------------------------

    pub fn step_heat_and_combustion(&mut self, dt: f32) {
        self.diffuse_temperature(dt);
        self.step_combustion(dt);
    }

    pub(super) fn diffuse_temperature(&mut self, dt: f32) {
        let dx2 = heat::CELL_SIZE_M * heat::CELL_SIZE_M;
        let ambient_k = properties(Material::Empty).thermal_conductivity;
        let width = self.width;
        let height = self.height;
        // Separate borrows: temperature+material = read-only, temp_scratch = write-only.
        // Rayon requires both to be Sync, which they are (&[f32] and &[Material]).
        let temperature = &self.temperature;
        let material = &self.material;
        let mask = &self.process_mask;
        let rotating_mask = &self.rotating_body_mask;
        self.temp_scratch
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| {
                if !mask[i] {
                    *out = temperature[i];
                    return;
                }
                let x = (i % width) as isize;
                let y = (i / width) as isize;
                // Komórka zajęta przez RotatingBody: traktowana jak ściana
                // dla dyfuzji ciepła (nie zna dokładnej przewodności
                // materiału bryły, ale i tak nie powinna przepuszczać
                // ciepła jak przez powietrze — patrz simulation::rotating_body
                // "known limitations" i zgłoszony brak przy tym overlay'u).
                let props = if rotating_mask[i] {
                    properties(Material::Wall)
                } else {
                    properties(material[i])
                };
                let t_self = temperature[i];
                let mut sum = 0.0f32;
                for &(nx, ny) in &[(x-1,y),(x+1,y),(x,y-1),(x,y+1)] {
                    let (n_k, t_n) = if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                        (ambient_k, AMBIENT_TEMPERATURE)
                    } else {
                        let n_i = ny as usize * width + nx as usize;
                        if rotating_mask[n_i] {
                            (properties(Material::Wall).thermal_conductivity, temperature[n_i])
                        } else {
                            (properties(material[n_i]).thermal_conductivity, temperature[n_i])
                        }
                    };
                    sum += heat::harmonic_mean(props.thermal_conductivity, n_k) * (t_n - t_self);
                }
                *out = t_self + dt * heat::HEAT_DIFFUSION_GAME_SCALE * sum / (props.density * props.specific_heat * dx2);
            });
        std::mem::swap(&mut self.temperature, &mut self.temp_scratch);
    }

    /// Reakcja-dyfuzja, per tick, dokładnie jak w sekcji 6 spec.: sprawdź tlen
    /// w sąsiedztwie -> za mało -> gaśnie -> inaczej zużyj paliwo proporcjonalnie
    /// do dostępnego tlenu (i kinetyki) -> wyprodukuj ciepło + dym -> fuel=0 -> popiół.
    ///
    /// Sprawdza `properties(materiału).flammable` generycznie (nie tylko
    /// twarde `== Material::Wood`) — na razie tylko drewno ma `flammable:
    /// true` w bazie, więc zachowanie się nie zmienia, ale każdy przyszły
    /// łatwopalny materiał zadziała tu bez dotykania tej funkcji.
    pub(super) fn step_combustion(&mut self, dt: f32) {
        // Gaśnięcie liczone z UDZIAŁU masowego O₂ (stężenia), nie gęstości:
        // gorący gaz przy płomieniu jest kilkakrotnie rzadszy, więc jego
        // gęstość O₂ jest niska mimo normalnego składu.
        let extinguish_o2_fraction =
            (species::AIR_MASS_FRACTION_O2 as f32) * combustion::OXYGEN_EXTINGUISH_FRACTION;
        let flame_t = self.flame_target_k;

        // ── Faza 1: woda gasi ogień i chłodzi palne komórki ─────────────────────
        // Iteracja osobna, żeby nie interferować z obliczeniami spalania poniżej.
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.material[i] != Material::Water { continue; }
                let (xi, yi) = (x as isize, y as isize);
                for (nx, ny) in [(xi-1,yi),(xi+1,yi),(xi,yi-1),(xi,yi+1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height { continue; }
                    let n_i = self.idx(nx as usize, ny as usize);
                    match self.material[n_i] {
                        Material::Fire => {
                            // Woda natychmiast gasi płomień, sama nagrzewa się/paruje.
                            self.temperature[i] += 50.0;
                            self.material[n_i] = Material::Steam;
                            self.temperature[n_i] = 373.15;
                            self.latent_energy_buffer[n_i] = 0.0;
                            self.composition[n_i] = crate::materials::composition::pure(SubstanceId::Water);
                            let p = self.cell_gas_pressure(n_i);
                            self.gas[n_i] = species::pure_state(Species::H2O, p, 373.15);
                        }
                        m if properties(m).flammable && self.fuel_fraction[n_i] > 0.0 => {
                            // Woda intensywnie chłodzi palące się ciało stałe/ciecz.
                            let water_hc = properties(Material::Water).specific_heat
                                * properties(Material::Water).density
                                * combustion::CELL_VOLUME_M3;
                            let fuel_hc = properties(m).specific_heat
                                * properties(m).density
                                * combustion::CELL_VOLUME_M3;
                            let quench_power = 3000.0; // W — skuteczne chłodzenie (wrzenie wody na powierzchni)
                            let energy = quench_power * dt;
                            let max_cool = fuel_hc * (self.temperature[n_i] - AMBIENT_TEMPERATURE);
                            let actual = energy.min(max_cool);
                            if fuel_hc > 0.0 { self.temperature[n_i] -= actual / fuel_hc; }
                            if water_hc > 0.0 { self.temperature[i] += actual / water_hc; }
                        }
                        _ => {}
                    }
                }
            }
        }

        // ── Faza 2: życie istniejących komórek ognia ─────────────────────────────
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.material[i] != Material::Fire { continue; }

                // fuel_fraction dla Fire oznacza postęp życia (0→1 = narodziny→śmierć)
                let ticks_per_life = heat::FIRE_LIFESPAN_TICKS as f32;
                self.fuel_fraction[i] += 1.0 / ticks_per_life;
                // Temperatura komórki ognia zmierza ku flame_target_k (grzej szybko)
                self.temperature[i] = (self.temperature[i] + 200.0 * dt * 60.0).min(flame_t);

                if self.fuel_fraction[i] >= 1.0 {
                    // Płomień wygasł — staje się gorącym powietrzem
                    self.material[i] = Material::Empty;
                    self.fuel_fraction[i] = 0.0;
                    // Temperatura spada do połowy — reszta rozprasza się promieniowaniem
                    self.temperature[i] = (self.temperature[i] * 0.5).max(AMBIENT_TEMPERATURE);
                }
            }
        }

        // ── Faza 3: spalanie paliw (drewno/węgiel/benzyna/proch) ─────────────────
        // Zbieramy nowe komórki ognia do spawnowania po pętli, żeby uniknąć
        // modyfikacji podczas iteracji (spawn może zmienić sąsiadów).
        let mut spawn_fire: Vec<usize> = Vec::new();
        let mut spawn_shockwave: Vec<(isize, isize, f32)> = Vec::new();

        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                let fuel_props = properties(self.material[i]);
                if !fuel_props.flammable || self.fuel_fraction[i] <= 0.0 { continue; }
                if self.temperature[i] < fuel_props.ignition_temperature { continue; }

                let is_gunpowder = self.material[i] == Material::Gunpowder;
                let is_gasoline  = self.material[i] == Material::Gasoline;

                let fuel_cell_mass = fuel_props.density * combustion::CELL_VOLUME_M3;

                // Proch: samoizolujący, detonuje w jednym ticku
                if is_gunpowder {
                    // Zużyj całe paliwo od razu
                    // Cała energia chemiczna idzie w gaz wokół (fala ciśnienia);
                    // pozostałość (popiół) jest gorąca, ale nie dostaje
                    // drugi raz tej samej energii.
                    let energy = self.fuel_fraction[i] * fuel_cell_mass * fuel_props.fuel_energy_density;
                    self.temperature[i] = self.temperature[i].max(1500.0);
                    self.fuel_fraction[i] = 0.0;
                    self.material[i] = Material::Ash;
                    spawn_shockwave.push((x as isize, y as isize, energy));
                    // Spawnimy ogień wokół
                    let (xi, yi) = (x as isize, y as isize);
                    for (nx, ny) in [(xi-1,yi),(xi+1,yi),(xi,yi-1),(xi,yi+1)] {
                        if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height {
                            let n_i = self.idx(nx as usize, ny as usize);
                            if properties(self.material[n_i]).is_gas { spawn_fire.push(n_i); }
                        }
                    }
                    continue;
                }

                // Ciecze/stałe palne — normalny model spalania O2
                let kinetic_max_kg = fuel_cell_mass / combustion::KINETIC_MAX_BURN_SECONDS * dt
                    * if is_gasoline { 5.0 } else { 1.0 }; // benzyna pali się 5× szybciej

                let (xi, yi) = (x as isize, y as isize);
                // Promień poboru tlenu zamiast tylko 1 bezpośredniego sąsiada w
                // każdą stronę — patrz komentarz przy O2_INTAKE_RADIUS_CELLS.
                // Idziemy wzdłuż KAŻDEJ z 4 osi (bez przekątnych — komórka
                // dzieli ścianę tylko z 4 sąsiadami ortogonalnymi, po przekątnej
                // tylko styka się rogiem) i zatrzymujemy się na pierwszej
                // nie-gazowej przeszkodzie (ściana blokuje dalszy zasięg w tym
                // kierunku — bez tego "widzielibyśmy" powietrze przez ścianę).
                const MAX_INTAKE: usize = 4 * 2; // 4 kierunki × O2_INTAKE_RADIUS_CELLS
                let mut air_neighbors = [usize::MAX; MAX_INTAKE];
                let mut n_air = 0usize;
                let mut available_o2_mass = 0.0f32;
                let mut best_o2 = 0.0f32;
                let r = combustion::O2_INTAKE_RADIUS_CELLS;
                // Zbieramy TAKŻE komórki Fire jako "sąsiednie powietrze" — ogień
                // oznacza kontakt z powietrzem (tlen pochodzi skądś z dalej).
                'intake: for &(ddx, ddy) in &[(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    for step in 1..=r {
                        let (nx, ny) = (xi + (ddx * step) as isize, yi + (ddy * step) as isize);
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                            break;
                        }
                        let n_i = self.idx(nx as usize, ny as usize);
                        let nm = self.material[n_i];
                        if nm != Material::Empty && nm != Material::Fire { break; } // ściana blokuje dalej w tym kierunku
                        let o2 = self.gas[n_i][Species::O2 as usize];
                        available_o2_mass += o2 * combustion::CELL_VOLUME_M3;
                        best_o2 = best_o2.max(species::mass_fraction(&self.gas[n_i], Species::O2) as f32);
                        if n_air >= MAX_INTAKE { break 'intake; }
                        air_neighbors[n_air] = n_i;
                        n_air += 1;
                    }
                }

                if n_air == 0 { continue; }
                // Gaśnięcie sprawdzamy względem NAJLEPSZEJ dostępnej strony, nie
                // średniej po wszystkich stronach — ogień oddycha stroną z
                // największą dostępnością tlenu (np. świeże powietrze od dołu),
                // nie jest "duszony do średniej" przez sąsiednią zadymioną stronę.
                // Średnia (available_o2_mass) wciąż ogranicza TEMPO spalania (o2_lim
                // poniżej) — to inne pytanie niż "czy płomień gaśnie".
                if best_o2 < extinguish_o2_fraction && !is_gasoline { continue; } // benzyna pali się przy niskim O2

                let o2_lim = if fuel_props.oxygen_required_per_kg_fuel > 0.0 {
                    available_o2_mass / fuel_props.oxygen_required_per_kg_fuel
                } else {
                    fuel_cell_mass // brak wymogu O2
                };
                let fuel_available_kg = self.fuel_fraction[i] * fuel_cell_mass;
                let fuel_burned = kinetic_max_kg.min(o2_lim).min(fuel_available_kg).max(0.0);
                if fuel_burned <= 0.0 { continue; }

                // Bilans masy
                // Produkty (masa paliwa + zużyty O₂) rozdzielone na CO₂ i H₂O
                // wg stechiometrii paliwa — trafiają do gazu jako realna masa.
                let o2_consumed = fuel_burned * fuel_props.oxygen_required_per_kg_fuel;
                let products_kg = fuel_burned + o2_consumed;
                let co2_fraction = combustion::co2_mass_fraction_of_products(self.material[i]);
                let share = 1.0 / n_air as f32;
                let v = combustion::CELL_VOLUME_M3;
                for &n_i in &air_neighbors[..n_air] {
                    let g = &mut self.gas[n_i];
                    let take = (o2_consumed * share / v).min(g[Species::O2 as usize]);
                    g[Species::O2 as usize] -= take;
                    g[Species::CO2 as usize] += products_kg * share * co2_fraction / v;
                    g[Species::H2O as usize] += products_kg * share * (1.0 - co2_fraction) / v;
                }

                // Bilans energii: większość ciepła reakcji wydziela się w
                // płomieniu, czyli w gazie (gorące produkty unoszą się i
                // zasysają świeże powietrze); reszta grzeje powierzchnię
                // paliwa i podtrzymuje pirolizę.
                let heat_j = fuel_burned * fuel_props.fuel_energy_density;
                let to_gas = heat_j * combustion::FLAME_HEAT_FRACTION_TO_GAS;
                for &n_i in &air_neighbors[..n_air] {
                    self.add_gas_energy(n_i, (to_gas * share) as f64);
                }
                let hc = fuel_cell_mass * fuel_props.specific_heat;
                let delta_t = (heat_j - to_gas) / hc.max(1.0);
                self.temperature[i] = heat::apply_combustion_heating(self.temperature[i], delta_t, flame_t);
                self.fuel_fraction[i] -= fuel_burned / fuel_cell_mass;

                // Spawn ognia w sąsiednich pustych komórkach
                let spawn_rate = if is_gasoline { heat::FIRE_SPAWN_CHANCE_PER_NEIGHBOR * 1.8 }
                                 else { heat::FIRE_SPAWN_CHANCE_PER_NEIGHBOR };
                for (nx, ny) in [(xi-1,yi),(xi+1,yi),(xi,yi-1),(xi,yi+1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height { continue; }
                    let n_i = self.idx(nx as usize, ny as usize);
                    // Pseudo-losowość z pozycji+tick — deterministyczna, bez RNG state
                    let rnd = ((x as u64).wrapping_mul(2654435761).wrapping_add((y as u64).wrapping_mul(1234567)).wrapping_add(self.tick.wrapping_mul(6364136223846793005))) % 1000;
                    if (rnd as f32 / 1000.0) < spawn_rate && self.material[n_i] == Material::Empty {
                        spawn_fire.push(n_i);
                    }
                }

                if self.fuel_fraction[i] <= 0.0 {
                    self.fuel_fraction[i] = 0.0;
                    self.material[i] = match self.material[i] {
                        Material::Gasoline => Material::Empty, // benzyna całkowicie wypala się bez pozostałości
                        _ => Material::Ash,
                    };
                    self.temperature[i] = self.temperature[i].max(400.0);
                }
            }
        }

        // ── Faza 4: spawning ognia i detonacje (po głównej pętli) ─────────────────
        for &fire_i in &spawn_fire {
            if self.material[fire_i] == Material::Empty {
                self.material[fire_i] = Material::Fire;
                self.temperature[fire_i] = flame_t * 0.7; // start przy 70% docelowej temp
                self.fuel_fraction[fire_i] = 0.0;
                // Skład gazu bez zmian: bilans O₂/produktów robi spalanie
                // paliwa (wyżej); komórka płomienia to znacznik gorącego gazu.
            }
        }
        for (sx, sy, energy) in spawn_shockwave {
            self.inject_blast(sx, sy, 3, energy);
        }
    }

    // ---------------------------------------------------------------
    // Promieniowanie Stefana-Boltzmanna (poprawka: ogień się nie rozchodzi)
    // Bez tego: kondukcja drewno→powietrze→drewno jest za wolna (czas rzędu
    // minut w 5cm komórkach). Radiacja od płomienia (1200K) podgrzewa sąsiednie
    // powietrze o ~230K/tick (z game_scale=8), co pozwala zapalić drewno w ciągu
    // kilku sekund symulacji.
    // ---------------------------------------------------------------

    pub fn step_radiation(&mut self, dt: f32) {
        let scale = heat::RADIATION_GAME_SCALE;
        let sigma = heat::SIGMA;
        let eps = heat::RADIATION_EMISSIVITY;
        let thresh = heat::RADIATION_THRESHOLD_K;
        let dx = heat::CELL_SIZE_M;
        let range = heat::RADIATION_MAX_RANGE_CELLS;

        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.temperature[i] < thresh { continue; }

                let props_hot = properties(self.material[i]);
                let hc_hot = props_hot.density * props_hot.specific_heat * combustion::CELL_VOLUME_M3;

                let (xi, yi) = (x as isize, y as isize);
                for dy in -range..=range {
                    for dx_off in -range..=range {
                        if dx_off == 0 && dy == 0 { continue; }
                        let dist_sq = (dx_off * dx_off + dy * dy) as f32;
                        if dist_sq > (range * range) as f32 { continue; } // krąg, nie kwadrat

                        let (nx, ny) = (xi + dx_off as isize, yi + dy as isize);
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                            continue;
                        }
                        let n_i = self.idx(nx as usize, ny as usize);

                        // Odświeżamy t_hot z bieżącego stanu (nie z wartości sprzed
                        // pętli) — inaczej przy wielu sąsiadach w zasięgu nie
                        // uwzględnialibyśmy energii już wypromieniowanej w tym samym
                        // ticku do wcześniej odwiedzonych sąsiadów, co przy zasięgu
                        // >4 sąsiadów mogłoby oddać więcej energii, niż źródło
                        // faktycznie ma (naruszenie zachowania energii).
                        let t_hot = self.temperature[i];
                        let t_cold = self.temperature[n_i];
                        if t_cold >= t_hot { continue; }

                        // Strumień radiacji: q = ε·σ·(T_hot⁴ - T_cold⁴) [W/m²]
                        let q = eps * sigma * (t_hot.powi(4) - t_cold.powi(4));
                        // Energia na tick: E = q·A_ściany·dt·scale; A = dx*dx (ściana komórki).
                        // Dla sąsiadów w odległości r>1 (poza bezpośrednim kontaktem)
                        // skalujemy przez 1/r² — uproszczone prawo odwrotnych
                        // kwadratów (bez wyliczania pełnego kąta widzenia).
                        let falloff = if dist_sq > 1.0 { 1.0 / dist_sq } else { 1.0 };
                        let energy = q * dx * dx * dt * scale * falloff;

                        let props_cold = properties(self.material[n_i]);
                        let hc_cold = props_cold.density * props_cold.specific_heat * combustion::CELL_VOLUME_M3;

                        if hc_cold > 0.0 {
                            // Ograniczamy tak, żeby nie przekroczyć równowagi (T_hot)
                            let max_e = hc_cold * (t_hot - t_cold);
                            let e = energy.min(max_e);
                            self.temperature[n_i] += e / hc_cold;
                            if hc_hot > 0.0 { self.temperature[i] -= e / hc_hot; }
                        }
                    }
                }
            }
        }
    }
}
