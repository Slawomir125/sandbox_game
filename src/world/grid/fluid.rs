//! Gaz: transport moli, wypór, projekcja ciśnienia (Stable Fluids) i adwekcja.

use super::*;

impl Grid {
    // ---------------------------------------------------------------
    // Faza 1.5 pipeline (specyfikacja, sekcja 5): solver ciśnienia
    // (Stable Fluids) — TYLKO gaz (komórki Empty); ciała stałe i woda są
    // dla przepływu nieprzepuszczalne. To źródło prawdziwej konwekcji:
    // gorące powietrze faktycznie się unosi (unoszenie wyporowe z różnicy
    // gęstości), zamiast tylko dyfundować jak w kroku 3.
    // ---------------------------------------------------------------

    /// Ciśnienie "nagłowia" nad/obok cieczy — używane przez wrzenie (krok 6/7),
    /// które musi wiedzieć, jakie ciśnienie panuje NAD konkretną wodą, nie
    /// jakieś jedno globalne. Ciecz sama nie niesie gas_moles (nie jest
    /// gazem), więc bierzemy średnią z sąsiadujących komórek gazowych; jeśli
    /// woda jest szczelnie zamknięta bez żadnego sąsiada-gazu (otoczona samym
    /// ciałem stałym/wodą), nie ma z czym uśredniać — spadamy z powrotem na
    /// ambient_pressure_pa jako rozsądną wartość domyślną dla tego brzegowego
    /// przypadku, zamiast dzielić przez zero.
    pub(super) fn local_headspace_pressure_pa(&self, i: usize) -> f32 {
        let x = (i % self.width) as isize;
        let y = (i / self.width) as isize;
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for (dx, dy) in [(0, -1), (-1, 0), (1, 0), (0, 1)] {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                continue;
            }
            let n_i = self.idx(nx as usize, ny as usize);
            if properties(self.material[n_i]).is_gas {
                sum += gas::pressure_from_moles(self.gas_moles[n_i], self.temperature[n_i]);
                count += 1;
            }
        }
        if count > 0 {
            sum / count as f32
        } else {
            self.ambient_pressure_pa
        }
    }

    /// Transport masy gazu (sprężanie/rozprężanie) — patrz simulation/gas.rs po
    /// pełne uzasadnienie. Relaksacja jawna napędzana różnicą CIŚNIEŃ (nie
    /// stężeń moli wprost — inaczej dwie komórki o różnej temperaturze, ale tym
    /// samym ciśnieniu, sztucznie by się "wymieniały"): dla każdego sąsiada
    /// liczymy, ile moli MUSIAŁABY mieć komórka `i` przy SWOJEJ temperaturze,
    /// żeby dorównać ciśnieniu tego sąsiada, i relaksujemy w tamtą stronę.
    /// Granice dokładnie jak w diffuse_gas_in_air/pressure_ghost: ciało
    /// stałe/woda = nieprzepuszczalne (brak członu), poza siatką = otwarta
    /// atmosfera przy ambient_pressure_pa (rezerwuar Dirichleta).
    /// Relaksacja ciśnienia gazu między sąsiadami (patrz simulation/gas.rs).
    /// Liczona tylko w wierszach [y0, y1) (aktywne chunki + halo, patrz
    /// `active_row_range`) i równolegle per wiersz: każda komórka czyta
    /// wyłącznie `gas_moles` z poprzedniej iteracji, więc kolejność nie ma
    /// znaczenia, a wynik jest bit-identyczny z wersją sekwencyjną. Poza
    /// zakresem `gas_moles` nie jest dotykane (jak w `project`), dlatego
    /// zamiast swapu całych buforów kopiujemy z powrotem tylko ten zakres.
    pub(super) fn step_gas_transport(&mut self, y0: usize, y1: usize) {
        let width = self.width;
        let height = self.height;
        let ambient = self.ambient_pressure_pa;
        let (row0, row1) = (y0 * width, y1 * width);
        for _ in 0..gas::TRANSPORT_ITERATIONS {
            let gas_moles = &self.gas_moles;
            let material = &self.material;
            let temperature = &self.temperature;
            let process_mask = &self.process_mask;
            self.gas_moles_scratch[row0..row1]
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(local_y, out_row)| {
                    let y = (y0 + local_y) as isize;
                    for (x, out) in out_row.iter_mut().enumerate() {
                        let i = y as usize * width + x;
                        if !process_mask[i] || !properties(material[i]).is_gas {
                            *out = gas_moles[i];
                            continue;
                        }
                        let x = x as isize;
                        let t_self = temperature[i];
                        let mut delta = 0.0f32;
                        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                            let (nx, ny) = (x + dx, y + dy);
                            let neighbor_pressure = if nx < 0 || ny < 0
                                || nx as usize >= width
                                || ny as usize >= height
                            {
                                ambient
                            } else {
                                let n_i = ny as usize * width + nx as usize;
                                if !properties(material[n_i]).is_gas {
                                    continue; // ciało stałe/woda: nieprzepuszczalne, brak wymiany
                                }
                                gas::pressure_from_moles(gas_moles[n_i], temperature[n_i])
                            };
                            let target_moles = gas::moles_at(neighbor_pressure, t_self);
                            delta += gas::PRESSURE_RELAXATION_PER_NEIGHBOR * (target_moles - gas_moles[i]);
                        }
                        *out = (gas_moles[i] + delta).max(0.0);
                    }
                });
            self.gas_moles[row0..row1].copy_from_slice(&self.gas_moles_scratch[row0..row1]);
        }
    }

    /// Zakres indeksów [y0*width, y1*width) obejmujący WSZYSTKIE przetwarzane
    /// w tym ticku wiersze (aktywne chunki + 1-chunkowe halo z `begin_tick`),
    /// albo `None`, gdy żaden chunk nie jest aktywny.
    ///
    /// Powód istnienia: `project()` woła swoje pętle par_iter aż 2× (raz na
    /// wywołanie `project`, `step_pressure` woła `project` 2×, do tego 20
    /// iteracji Jacobiego w środku) = 40 pełnych przejść po CAŁEJ tablicy na
    /// tick, każde z osobnym sprawdzeniem `process_mask[i]` per komórka.
    /// Inne kroki (np. `diffuse_temperature`) robią ten sam wzorzec (pełna
    /// tablica + maska) tylko 1×/tick — stąd solver ciśnienia kosztował ~10×
    /// więcej niż cokolwiek innego, NAWET gdy świat jest całkowicie
    /// bezczynny (zmierzone: pusty świat = 0/135 aktywnych chunków, a
    /// pressure i tak kosztowało ~14.7ms z ~17.5ms całego ticku — sam koszt
    /// przejścia przez tablicę, nie żadnej realnej pracy).
    ///
    /// Ograniczenie iteracji do faktycznie przetwarzanego zakresu wierszy
    /// (dokładnie tego samego, którego już używa `process_mask`, więc wynik
    /// identyczny — po prostu nie odwiedzamy komórek, o których
    /// `process_mask` i tak by nam powiedziało "nic tu nie rób") usuwa ten
    /// koszt tam, gdzie aktywna jest tylko część świata w pionie — w tym
    /// skrajny przypadek "nic aktywne" → solver ciśnienia pomija całą pracę
    /// zamiast robić 40 pustych przejść.
    pub(super) fn active_row_range(&self) -> Option<(usize, usize)> {
        let cx_n = self.chunks_x;
        let mut y0_chunk = None;
        let mut y1_chunk = 0usize;
        for cy in 0..self.chunks_y {
            let row_active = (0..cx_n).any(|cx| self.process_chunks[cy * cx_n + cx]);
            if row_active {
                if y0_chunk.is_none() {
                    y0_chunk = Some(cy);
                }
                y1_chunk = cy + 1;
            }
        }
        let y0_chunk = y0_chunk?;
        let y0 = y0_chunk * CHUNK_SIZE;
        let y1 = (y1_chunk * CHUNK_SIZE).min(self.height);
        Some((y0, y1))
    }

    pub fn step_pressure(&mut self, dt: f32) {
        // Nic aktywne → cały poniższy pipeline byłby no-opem (wszystkie jego
        // pętle i tak wcześnie wracają przy process_mask==false wszędzie) —
        // pomijamy go w całości zamiast płacić za przejście przez tablicę.
        let Some((y0, y1)) = self.active_row_range() else {
            return;
        };

        self.step_gas_transport(y0, y1);
        self.apply_buoyancy(dt, y0, y1);
        self.enforce_solid_velocity_boundary(y0, y1);
        self.project(dt, y0, y1);
        self.advect_velocity(dt);
        self.enforce_solid_velocity_boundary(y0, y1);
        self.project(dt, y0, y1);
        self.advect_scalars_by_velocity(dt);

        // ── Tłumienie prędkości — KLUCZOWY FIX ────────────────────────────────
        // Bez tego: siła wyporu (Boussinesq) dodaje prędkość co tick bez żadnego
        // mechanizmu hamującego → hot air accelerates forever → "shockwave z niczego".
        // Fizyczny odpowiednik: straty lepkościowe + turbulentna dysypacja na skali
        // siatki (podgrid). DAMPING=0.97/tick → prędkość terminalna dla gorącego
        // powietrza ≈ a_buoyancy / (60·(1−0.97)) ≈ 4 m/s dla 1200K. MAX_SPEED
        // ogranicza oscylacje, ale nie zabija fal uderzeniowych (pressure jest
        // liczone PRZED clampem wewnątrz project(), więc detonacje nadal działają).
        const DAMPING: f32 = 0.97;
        const MAX_SPEED_M_S: f32 = 50.0;
        let max_sq = MAX_SPEED_M_S * MAX_SPEED_M_S;
        for i in y0 * self.width..y1 * self.width {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas {
                continue;
            }
            self.velocity_x[i] *= DAMPING;
            self.velocity_y[i] *= DAMPING;
            let sq = self.velocity_x[i].powi(2) + self.velocity_y[i].powi(2);
            if sq > max_sq {
                let s = MAX_SPEED_M_S / sq.sqrt();
                self.velocity_x[i] *= s;
                self.velocity_y[i] *= s;
            }
        }
    }

    /// Siła wyporu (Boussinesq): przyspieszenie proporcjonalne do względnej
    /// różnicy gęstości lokalnej i otoczenia, gęstość z prawa gazu doskonałego
    /// (ρ=P/RT, przybliżenie: bez sprzężenia zwrotnego od lokalnych wahań
    /// ciśnienia — patrz komentarz w simulation/pressure.rs).
    pub(super) fn apply_buoyancy(&mut self, dt: f32, y0: usize, y1: usize) {
        let rho_ambient =
            self.ambient_pressure_pa / (pressure::R_SPECIFIC_AIR * AMBIENT_TEMPERATURE);
        for i in y0 * self.width..y1 * self.width {
            if !self.process_mask[i] { continue; }
            let props = properties(self.material[i]);
            if !props.is_gas || self.rotating_body_mask[i] {
                continue;
            }
            // R_specific per gaz (nie tylko powietrze) — para wodna jest lżejsza
            // od powietrza także dlatego, że ma mniejszą masę molową (18 vs
            // ~29 g/mol), niezależnie od różnicy temperatur.
            let r_specific = pressure::R_UNIVERSAL / (props.molar_mass_g_per_mol / 1000.0).max(1e-6);
            // Gęstość lokalna z LOKALNEGO ciśnienia bezwzględnego (gas_moles),
            // nie z globalnego skalaru otoczenia: sprężony gaz jest realnie
            // gęstszy i przez to cięższy, więc opada względem otoczenia — czego
            // poprzednia wersja (ambient_pressure_pa wszędzie) nie potrafiła
            // oddać. Patrz simulation/gas.rs.
            let p_local = gas::pressure_from_moles(self.gas_moles[i], self.temperature[i]);
            let rho_local = p_local / (r_specific * self.temperature[i].max(1.0));
            // dodatnie a_y = w dół (nasza konwencja y+ = dół): zimne/gęste opada,
            // gorące/lekkie przyspiesza w stronę -y (w górę).
            let a_y = (self.gravity_m_s2 * (rho_local - rho_ambient) / rho_ambient)
                      .clamp(-15.0, 15.0); // cap: przy g=9.81 i bardzo gorącym gazie
            self.velocity_y[i] += a_y * dt;
        }
    }

    /// Ciała stałe i woda są nieprzepuszczalne dla przepływu gazu — ich
    /// prędkość jest zawsze zerowana. Uproszczenie: siatka kolokowana (jedna
    /// prędkość na środek komórki, nie osobne prędkości na ściankach jak w
    /// pełnym MAC grid) — standardowe uproszczenie w prostych solverach gry,
    /// kosztem odrobiny "przeciekania" przy samej granicy z ciałem stałym.
    pub(super) fn enforce_solid_velocity_boundary(&mut self, y0: usize, y1: usize) {
        for i in y0 * self.width..y1 * self.width {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas || self.rotating_body_mask[i] {
                self.velocity_x[i] = 0.0;
                self.velocity_y[i] = 0.0;
            }
        }
    }

    /// Warunek brzegowy ciśnienia na sąsiedzie: komórka Empty -> jej aktualna
    /// wartość; ciało stałe/woda -> wartość własna komórki (Neumann, zerowy
    /// gradient na granicy z przeszkodą); poza siatką -> 0 (Dirichlet, otwarta
    /// atmosfera na krawędzi świata — spójne z warunkiem brzegowym dyfuzji
    /// gazów z kroku 3).
    #[allow(dead_code)] // używane przez testy; wersja inline żyje w project() dla rayon
    pub(super) fn pressure_ghost(&self, x: isize, y: isize, self_pressure: f32) -> f32 {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            0.0
        } else {
            let i = self.idx(x as usize, y as usize);
            if properties(self.material[i]).is_gas && !self.rotating_body_mask[i] {
                self.pressure[i]
            } else {
                self_pressure
            }
        }
    }

    /// Prędkość sąsiada spoza siatki = 0 (spokojne, niezaburzone powietrze
    /// daleko poza symulowanym obszarem). Ciała stałe mają już wyzerowaną
    /// prędkość przez enforce_solid_velocity_boundary, więc czytamy je wprost.
    #[allow(dead_code)] // jw. — zachowane dla testów i przyszłej refaktoryzacji
    pub(super) fn velocity_ghost(&self, x: isize, y: isize) -> (f32, f32) {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            (0.0, 0.0)
        } else {
            let i = self.idx(x as usize, y as usize);
            (self.velocity_x[i], self.velocity_y[i])
        }
    }

    /// Projekcja na pole bezdywergencyjne: ∇²p=(ρ/dt)∇·u, potem u -= (dt/ρ)∇p.
    /// ρ = stała gęstość odniesienia (otoczenia) dla samej projekcji — sama
    /// projekcja zakłada w przybliżeniu stałą gęstość (tylko unoszenie wyporowe
    /// widzi różnice gęstości, standardowe przybliżenie Boussinesqa).
    /// `y0`/`y1`: patrz `active_row_range` — solver operuje TYLKO na tym
    /// zakresie wierszy (aktywne chunki + halo), nie na całej siatce.
    ///
    /// Uwaga dot. bufora `pressure_scratch` w pętli Jacobiego: celowo NIE
    /// używamy już `std::mem::swap(&mut self.pressure, &mut
    /// self.pressure_scratch)` na całych buforach. Wcześniej (pełna
    /// tablica) było to bezpieczne, bo KAŻDA komórka poza maską i tak
    /// dostawała `*out = pressure[i]` (kopię samej siebie) w każdej
    /// iteracji — więc obie strony swapu zawsze miały identyczną treść dla
    /// nieaktywnego obszaru. Teraz piszemy tylko do `pressure_scratch[y0..y1]`
    /// — reszta `pressure_scratch` nigdy nie jest odświeżana, więc swap
    /// całych buforów wpuściłby tam nieaktualne śmieci. Zamiast tego
    /// kopiujemy z powrotem WYŁĄCZNIE przetworzony zakres —
    /// `self.pressure` poza [y0,y1) w ogóle nie jest dotykane, więc
    /// zamrożone ciśnienie uśpionych obszarów (odczytywane m.in. przez
    /// sensory automatyki) zostaje poprawnie zachowane.
    pub(super) fn project(&mut self, dt: f32, y0: usize, y1: usize) {
        let dx = heat::CELL_SIZE_M;
        let rho = self.ambient_pressure_pa / (pressure::R_SPECIFIC_AIR * AMBIENT_TEMPERATURE);
        let width = self.width;
        let height = self.height;
        let row0 = y0 * width;
        let row1 = y1 * width;

        // Divergence — parallelizable (reads velocity fields, writes divergence).
        {
            let velocity_x = &self.velocity_x;
            let velocity_y = &self.velocity_y;
            let material = &self.material;
            let mask = &self.process_mask;
            let rotating_mask = &self.rotating_body_mask;
            self.divergence[row0..row1].par_iter_mut().enumerate().for_each(|(local_i, div)| {
                let i = row0 + local_i;
                if !mask[i] {
                    // divergence spoczętego obszaru już jest ~0 z poprzednich
                    // ticków (Jacobi zbiega do bezdywergencyjnego pola) —
                    // zostawiamy bez zmian, taniej niż przeliczać na nowo.
                    return;
                }
                if !properties(material[i]).is_gas || rotating_mask[i] {
                    *div = 0.0;
                    // pressure reset done below in same pass
                    return;
                }
                let x = (i % width) as isize;
                let y = (i / width) as isize;
                let vx_l = if x > 0 { velocity_x[i - 1] } else { 0.0 };
                let vx_r = if x + 1 < width as isize { velocity_x[i + 1] } else { 0.0 };
                let vy_u = if y > 0 { velocity_y[i - width] } else { 0.0 };
                let vy_d = if y + 1 < height as isize { velocity_y[i + width] } else { 0.0 };
                *div = (vx_r - vx_l) / (2.0 * dx) + (vy_d - vy_u) / (2.0 * dx);
            });
            // Reset pressure on solid cells (must be separate since we borrow material above).
        }
        // Maska "otwarty gaz" (gaz i nie zajęty przez obracającą się bryłę)
        // liczona RAZ na wywołanie, zamiast `properties()` + `rotating_body_mask`
        // dla komórki i 4 sąsiadów w każdej z JACOBI_ITERATIONS iteracji.
        // Obejmuje [y0-1, y1+1), bo pętle niżej czytają sąsiadów o 1 wiersz
        // poza przetwarzanym zakresem.
        {
            let m0 = y0.saturating_sub(1) * width;
            let m1 = (y1 + 1).min(height) * width;
            let material = &self.material;
            let rotating_mask = &self.rotating_body_mask;
            self.open_gas_scratch[m0..m1]
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(r, out_row)| {
                    let base = m0 + r * width;
                    for (x, out) in out_row.iter_mut().enumerate() {
                        let i = base + x;
                        *out = properties(material[i]).is_gas && !rotating_mask[i];
                    }
                });
        }
        let open = &self.open_gas_scratch;

        for ((p, &active), &is_open) in self.pressure[row0..row1]
            .iter_mut()
            .zip(&self.process_mask[row0..row1])
            .zip(&open[row0..row1])
        {
            if active && !is_open {
                *p = 0.0;
            }
        }

        // Inline pressure_ghost: gaz → jego ciśnienie; ciało stałe → Neumann
        // (self_p); poza siatką → Dirichlet (0).
        #[inline(always)]
        fn p_neighbor(
            pressure: &[f32], open: &[bool], width: usize, height: usize,
            nx: isize, ny: isize, self_p: f32,
        ) -> f32 {
            if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                0.0
            } else {
                let n_i = ny as usize * width + nx as usize;
                if open[n_i] { pressure[n_i] } else { self_p }
            }
        }

        // Jacobi iterations — each iteration is fully parallelizable.
        for _ in 0..pressure::JACOBI_ITERATIONS {
            let pressure = &self.pressure;
            let divergence = &self.divergence;
            let mask = &self.process_mask;
            self.pressure_scratch[row0..row1]
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(local_y, out_row)| {
                    let y = (y0 + local_y) as isize;
                    for (x, out) in out_row.iter_mut().enumerate() {
                        let i = y as usize * width + x;
                        if !mask[i] {
                            // Spoczęty obszar: ciśnienie już zbiegło w poprzednich
                            // tickach, nie ma sensu przeliczać Jacobiego 20×/tick.
                            *out = pressure[i];
                            continue;
                        }
                        if !open[i] {
                            *out = 0.0;
                            continue;
                        }
                        let x = x as isize;
                        let self_p = pressure[i];
                        let p_l = p_neighbor(pressure, open, width, height, x - 1, y, self_p);
                        let p_r = p_neighbor(pressure, open, width, height, x + 1, y, self_p);
                        let p_u = p_neighbor(pressure, open, width, height, x, y - 1, self_p);
                        let p_d = p_neighbor(pressure, open, width, height, x, y + 1, self_p);
                        *out = (p_l + p_r + p_u + p_d - dx * dx * (rho / dt) * divergence[i]) / 4.0;
                    }
                });
            self.pressure[row0..row1].copy_from_slice(&self.pressure_scratch[row0..row1]);
        }

        // Velocity correction — każda komórka pisze tylko własną prędkość,
        // czyta tylko ciśnienie, więc równolegle po wierszach.
        let pressure = &self.pressure;
        let mask = &self.process_mask;
        self.velocity_x[row0..row1]
            .par_chunks_mut(width)
            .zip(self.velocity_y[row0..row1].par_chunks_mut(width))
            .enumerate()
            .for_each(|(local_y, (vx_row, vy_row))| {
                let y = (y0 + local_y) as isize;
                for x in 0..width {
                    let i = y as usize * width + x;
                    if !mask[i] || !open[i] { continue; }
                    let xi = x as isize;
                    let self_p = pressure[i];
                    let pn = |nx, ny| p_neighbor(pressure, open, width, height, nx, ny, self_p);
                    vx_row[x] -= (dt / rho) * (pn(xi + 1, y) - pn(xi - 1, y)) / (2.0 * dx);
                    vy_row[x] -= (dt / rho) * (pn(xi, y + 1) - pn(xi, y - 1)) / (2.0 * dx);
                }
            });
    }

    /// Adwekcja semi-Lagrange'a własnej prędkości: dla każdej komórki cofamy
    /// się wzdłuż jej bieżącej prędkości i próbkujemy tam pole biliniowo —
    /// to (nie jawne "przesuwanie" wartości) daje Stable Fluids bezwarunkową
    /// stabilność przy dużym dt, kosztem pewnej dyfuzji numerycznej.
    /// Wariant `project()` z podmienialnym solverem Jacobiego (Faza 4 TODO:
    /// GPU dla solvera ciśnienia). NIE dotyka oryginalnego `project()` —
    /// osobna, dodatkowa ścieżka: `project()` jest sprawdzoną, przetestowaną
    /// drogą CPU, to jest nowa ścieżka pod GPU (patrz ostrzeżenie w
    /// main.rs / GPU_PRESSURE.md o braku możliwości przetestowania samego
    /// dispatchu w tym środowisku). Cała reszta logiki poniżej (dywergencja,
    /// reset ciśnienia na ciałach stałych, korekcja prędkości) jest
    /// DOSŁOWNĄ kopią `project()` — jedyna różnica to podmieniona pętla
    /// Jacobiego. Test
    /// `project_with_external_jacobi_matches_project_given_equivalent_cpu_solver`
    /// dowodzi, że przy domknięciu robiącym dokładnie to samo co oryginalna
    /// pętla CPU, wynik jest BIT-IDENTYCZNY z `project()` — to sprawdza CAŁĄ
    /// resztę tego szwu (budowę cell_kind, przekazanie danych, zapis
    /// wyniku), zostawiając nieprzetestowanym TYLKO sam dispatch na GPU.
    ///
    /// Wołać ZAWSZE z y0=0, y1=self.height (pełna siatka) — halo wymagane
    /// przez sąsiedztwo na granicy [y0,y1) jest poprawne tylko wtedy, gdy
    /// nie ma żadnego "na zewnątrz" w obrębie samej siatki. Ograniczenie do
    /// aktywnego zakresu wierszy (jak w zwykłym `project()`) jest tu
    /// świadomie pominięte — GPU dostaje całą siatkę za każdym razem,
    /// zgodnie z własną sugestią TODO Fazy 4 ("nie zakładać z góry" czy
    /// dispatch na cały grid czy tylko bounding box jest szybszy).
    ///
    /// `jacobi_solve(divergence, cell_kind, initial_pressure, width, height, coeff)`
    /// musi zwrócić tablicę o tej samej długości z ciśnieniem po DOKŁADNIE
    /// `pressure::JACOBI_ITERATIONS` iteracjach wzoru
    /// `out[i] = (p_l+p_r+p_u+p_d - coeff*divergence[i]) / 4`, gdzie sąsiad
    /// nie-gazowy/zablokowany odbija się jak Neumann (self_p), sąsiad poza
    /// siatką to Dirichlet (0). `cell_kind[i]`: 0 = nieaktywna (kopiuj bez
    /// zmian), 1 = gaz aktywny, 2 = ciało stałe aktywne (wymuś 0).
    pub(super) fn project_with_external_jacobi(
        &mut self,
        dt: f32,
        y0: usize,
        y1: usize,
        jacobi_solve: &mut dyn FnMut(&[f32], &[u8], &[f32], usize, usize, f32) -> Vec<f32>,
    ) {
        let dx = heat::CELL_SIZE_M;
        let rho = self.ambient_pressure_pa / (pressure::R_SPECIFIC_AIR * AMBIENT_TEMPERATURE);
        let width = self.width;
        let height = self.height;
        let row0 = y0 * width;
        let row1 = y1 * width;

        {
            let velocity_x = &self.velocity_x;
            let velocity_y = &self.velocity_y;
            let material = &self.material;
            let mask = &self.process_mask;
            let rotating_mask = &self.rotating_body_mask;
            self.divergence[row0..row1].par_iter_mut().enumerate().for_each(|(local_i, div)| {
                let i = row0 + local_i;
                if !mask[i] { return; }
                if !properties(material[i]).is_gas || rotating_mask[i] {
                    *div = 0.0;
                    return;
                }
                let x = (i % width) as isize;
                let y = (i / width) as isize;
                let vx_l = if x > 0 { velocity_x[i - 1] } else { 0.0 };
                let vx_r = if x + 1 < width as isize { velocity_x[i + 1] } else { 0.0 };
                let vy_u = if y > 0 { velocity_y[i - width] } else { 0.0 };
                let vy_d = if y + 1 < height as isize { velocity_y[i + width] } else { 0.0 };
                *div = (vx_r - vx_l) / (2.0 * dx) + (vy_d - vy_u) / (2.0 * dx);
            });
        }
        for i in row0..row1 {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas || self.rotating_body_mask[i] {
                self.pressure[i] = 0.0;
            }
        }

        let mut cell_kind = vec![0u8; row1 - row0];
        for i in row0..row1 {
            cell_kind[i - row0] = if !self.process_mask[i] {
                0
            } else if properties(self.material[i]).is_gas && !self.rotating_body_mask[i] {
                1
            } else {
                2
            };
        }

        let coeff = dx * dx * (rho / dt);
        let initial_pressure = self.pressure[row0..row1].to_vec();
        let divergence_slice = self.divergence[row0..row1].to_vec();
        let result = jacobi_solve(&divergence_slice, &cell_kind, &initial_pressure, width, y1 - y0, coeff);
        assert_eq!(result.len(), row1 - row0, "jacobi_solve zwrócił złą długość wyniku");
        self.pressure[row0..row1].copy_from_slice(&result);

        for i in row0..row1 {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas || self.rotating_body_mask[i] { continue; }
            let x = (i % width) as isize;
            let y = (i / width) as isize;
            let self_p = self.pressure[i];
            let p_neighbor = |nx: isize, ny: isize| -> f32 {
                if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                    0.0
                } else {
                    let n_i = ny as usize * width + nx as usize;
                    if properties(self.material[n_i]).is_gas && !self.rotating_body_mask[n_i] { self.pressure[n_i] } else { self_p }
                }
            };
            self.velocity_x[i] -= (dt / rho) * (p_neighbor(x+1,y) - p_neighbor(x-1,y)) / (2.0 * dx);
            self.velocity_y[i] -= (dt / rho) * (p_neighbor(x,y+1) - p_neighbor(x,y-1)) / (2.0 * dx);
        }
    }

    /// Faza 4 (TODO): odpowiednik `step_pressure`, ale z solverem Jacobiego
    /// podmienialnym na zewnętrzny (docelowo GPU) — patrz
    /// `project_with_external_jacobi`. Zawsze operuje na CAŁEJ siatce (nie
    /// ogranicza się do aktywnego zakresu wierszy), stąd inna kolejność
    /// kroków niż `step_pressure` nie jest potrzebna — po prostu pełny
    /// odpowiednik z y0=0,y1=height wszędzie.
    pub fn step_pressure_gpu(
        &mut self,
        dt: f32,
        mut jacobi_solve: impl FnMut(&[f32], &[u8], &[f32], usize, usize, f32) -> Vec<f32>,
    ) {
        let y0 = 0;
        let y1 = self.height;
        self.step_gas_transport(y0, y1);
        self.apply_buoyancy(dt, y0, y1);
        self.enforce_solid_velocity_boundary(y0, y1);
        self.project_with_external_jacobi(dt, y0, y1, &mut jacobi_solve);
        self.advect_velocity(dt);
        self.enforce_solid_velocity_boundary(y0, y1);
        self.project_with_external_jacobi(dt, y0, y1, &mut jacobi_solve);
        self.advect_scalars_by_velocity(dt);

        const DAMPING: f32 = 0.97;
        const MAX_SPEED_M_S: f32 = 50.0;
        let max_sq = MAX_SPEED_M_S * MAX_SPEED_M_S;
        for i in y0 * self.width..y1 * self.width {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas {
                continue;
            }
            self.velocity_x[i] *= DAMPING;
            self.velocity_y[i] *= DAMPING;
            let sq = self.velocity_x[i].powi(2) + self.velocity_y[i].powi(2);
            if sq > max_sq {
                let s = MAX_SPEED_M_S / sq.sqrt();
                self.velocity_x[i] *= s;
                self.velocity_y[i] *= s;
            }
        }
    }

    /// Referencyjny solver Jacobiego w Rust, o DOKŁADNIE tym samym
    /// kontrakcie co oczekiwany od GPU (patrz `project_with_external_jacobi`)
    /// — używany (a) jako argument w teście dowodzącym poprawności szwu,
    /// (b) jako gotowy do użycia fallback, gdyby GPU okazało się
    /// niedostępne/zepsute na czyjejś maszynie.
    pub fn cpu_reference_jacobi_solve(
        divergence: &[f32],
        cell_kind: &[u8],
        initial_pressure: &[f32],
        width: usize,
        rows: usize,
        coeff: f32,
    ) -> Vec<f32> {
        let mut pressure = initial_pressure.to_vec();
        let mut scratch = vec![0.0f32; pressure.len()];
        let height = rows;
        for _ in 0..pressure::JACOBI_ITERATIONS {
            for i in 0..pressure.len() {
                match cell_kind[i] {
                    0 => scratch[i] = pressure[i],
                    2 => scratch[i] = 0.0,
                    _ => {
                        let x = (i % width) as isize;
                        let y = (i / width) as isize;
                        let self_p = pressure[i];
                        let p_neighbor = |nx: isize, ny: isize| -> f32 {
                            if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                                0.0
                            } else {
                                let n_i = ny as usize * width + nx as usize;
                                if cell_kind[n_i] == 1 { pressure[n_i] } else { self_p }
                            }
                        };
                        let p_l = p_neighbor(x - 1, y);
                        let p_r = p_neighbor(x + 1, y);
                        let p_u = p_neighbor(x, y - 1);
                        let p_d = p_neighbor(x, y + 1);
                        scratch[i] = (p_l + p_r + p_u + p_d - coeff * divergence[i]) / 4.0;
                    }
                }
            }
            std::mem::swap(&mut pressure, &mut scratch);
        }
        pressure
    }

    pub(super) fn advect_velocity(&mut self, dt: f32) {
        let dx = heat::CELL_SIZE_M;
        let (width, height) = (self.width, self.height);
        let velocity_x = &self.velocity_x;
        let velocity_y = &self.velocity_y;
        let material = &self.material;
        let process_mask = &self.process_mask;
        self.vx_scratch
            .par_chunks_mut(width)
            .zip(self.vy_scratch.par_chunks_mut(width))
            .enumerate()
            .for_each(|(y, (vx_row, vy_row))| {
                for x in 0..width {
                    let i = y * width + x;
                    if !process_mask[i] {
                        vx_row[x] = velocity_x[i];
                        vy_row[x] = velocity_y[i];
                        continue;
                    }
                    if !properties(material[i]).is_gas {
                        vx_row[x] = 0.0;
                        vy_row[x] = 0.0;
                        continue;
                    }
                    let back_x = x as f32 - dt * velocity_x[i] / dx;
                    let back_y = y as f32 - dt * velocity_y[i] / dx;
                    let (svx, svy) =
                        sample_vector_bilinear(velocity_x, velocity_y, back_x, back_y, width, height);
                    vx_row[x] = svx;
                    vy_row[x] = svy;
                }
            });
        std::mem::swap(&mut self.velocity_x, &mut self.vx_scratch);
        std::mem::swap(&mut self.velocity_y, &mut self.vy_scratch);
    }

    /// Ta sama adwekcja semi-Lagrange'a co powyżej, tym razem dla temperatury/
    /// tlenu/dymu — to jest dokładnie ta "prawdziwa konwekcja" obiecana (i
    /// świadomie odłożona) w kroku 3: gaz w polu velocity faktycznie się
    /// przemieszcza, nie tylko dyfunduje.
    pub(super) fn advect_scalars_by_velocity(&mut self, dt: f32) {
        advect_scalar_in_air(
            &self.material,
            &self.velocity_x,
            &self.velocity_y,
            &self.temperature,
            &mut self.temp_scratch,
            &self.process_mask,
            self.width,
            self.height,
            dt,
            is_gas_phase,
        );
        std::mem::swap(&mut self.temperature, &mut self.temp_scratch);

        advect_scalar_in_air(
            &self.material,
            &self.velocity_x,
            &self.velocity_y,
            &self.oxygen,
            &mut self.oxy_scratch,
            &self.process_mask,
            self.width,
            self.height,
            dt,
            is_air,
        );
        std::mem::swap(&mut self.oxygen, &mut self.oxy_scratch);

        advect_scalar_in_air(
            &self.material,
            &self.velocity_x,
            &self.velocity_y,
            &self.smoke,
            &mut self.smoke_scratch,
            &self.process_mask,
            self.width,
            self.height,
            dt,
            is_air,
        );
        std::mem::swap(&mut self.smoke, &mut self.smoke_scratch);
    }
}
