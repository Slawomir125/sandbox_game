//! Przemiany fazowe (wrzenie/skraplanie, topnienie) i destrukcja falą ciśnienia.

use super::*;

impl Grid {
    /// Ciepło utajone (krok 6) + zależność wrzenia od SKŁADU i CIŚNIENIA
    /// (krok 7, spec. sekcja 7): przejście fazowe Water<->Steam liczone teraz
    /// przez prawo Raoulta + Clausius-Clapeyron zamiast sztywnego progu 373.15K.
    /// Wywoływane PO dyfuzji ciepła i adwekcji (żeby złapać przegrzanie z obu
    /// źródeł) — nadmiarowa energia NIE podnosi dalej temperatury, tylko idzie
    /// w `latent_energy_buffer`, aż zbierze się dość na dokonanie przemiany.
    /// To płaskie "plateau" temperatury podczas wrzenia — realny efekt.
    ///
    /// "Lokalne ciśnienie" to tu globalny `ambient_pressure_pa` (parametr
    /// zmienialny w locie od kroku 4, klawisze PageUp/PageDown) — obniżenie
    /// go daje więc naprawdę grywalną destylację próżniową, dokładnie jak w
    /// sekcji 7 spec.; nie ma jeszcze osobnej, przestrzennie lokalnej pompy
    /// próżniowej (to bardziej pasuje do automatyki z kroku 8).
    pub fn step_phase_transitions(&mut self) {
        for i in 0..self.material.len() {
            if !self.process_mask[i] { continue; }
            match self.material[i] {
                Material::Water => {
                    // Lokalne ciśnienie nagłowia (patrz local_headspace_pressure_pa),
                    // nie globalny ambient_pressure_pa: zamknięta, sprężona komora
                    // realnie podnosi punkt wrzenia wody pod nią; podciśnienie go
                    // obniża — bez ręcznego PageUp/PageDown.
                    let local_pressure = self.local_headspace_pressure_pa(i);
                    let boiling_temp = composition::mixture_boiling_temperature(
                        &self.composition[i],
                        local_pressure,
                    );
                    let overshoot = self.temperature[i] - boiling_temp;
                    if overshoot <= 0.0 {
                        continue;
                    }
                    let c_liquid = composition::weighted_liquid_specific_heat(&self.composition[i]);
                    let latent = composition::weighted_latent_heat(&self.composition[i]);
                    self.temperature[i] = boiling_temp;
                    self.latent_energy_buffer[i] += c_liquid * overshoot;
                    if self.latent_energy_buffer[i] >= latent {
                        let overflow = self.latent_energy_buffer[i] - latent;
                        // Sedno destylacji frakcyjnej: skład pary w RÓWNOWADZE
                        // z tą cieczą jest wzbogacony w bardziej lotny składnik
                        // (niższy punkt wrzenia -> wyższe ciśnienie cząstkowe
                        // przy tej samej T) — nie jest identyczny ze składem cieczy.
                        let vapor_comp =
                            composition::vapor_equilibrium_composition(&self.composition[i], boiling_temp);
                        let c_vapor = composition::weighted_vapor_specific_heat(&vapor_comp);
                        // Przeliczone dla NOWEGO składu pary, nie starego składu
                        // cieczy — inaczej gałąź skraplania czytałaby niespójny próg.
                        let vapor_latent = composition::weighted_latent_heat(&vapor_comp);
                        self.material[i] = Material::Steam;
                        self.composition[i] = vapor_comp;
                        self.latent_energy_buffer[i] = vapor_latent;
                        self.temperature[i] = boiling_temp + overflow / c_vapor.max(1.0);
                        // Wrzenie DODAJE masę gazu do układu (pary o składzie
                        // równowagowym) — w zamkniętej kieszeni podnosi ciśnienie
                        // aż do równowagi, co jest fizycznie poprawne.
                        self.gas[i] = fluid::vapor_state_from_composition(
                            &vapor_comp,
                            local_pressure as f64,
                            self.temperature[i] as f64,
                        );
                        self.pressure[i] = local_pressure;
                    }
                }
                Material::Steam => {
                    // Steam JEST gazem, więc ma już własne, lokalne gas_moles —
                    // bierzemy jej rzeczywiste ciśnienie wprost, bez uśredniania
                    // po sąsiadach (to dobre tylko dla Water, które gazem nie jest).
                    let local_pressure = self.cell_gas_pressure(i) as f32;
                    let condensation_temp = composition::mixture_boiling_temperature(
                        &self.composition[i],
                        local_pressure,
                    );
                    let undershoot = condensation_temp - self.temperature[i];
                    if undershoot <= 0.0 {
                        continue;
                    }
                    let c_vapor = composition::weighted_vapor_specific_heat(&self.composition[i]);
                    self.temperature[i] = condensation_temp;
                    self.latent_energy_buffer[i] -= c_vapor * undershoot;
                    if self.latent_energy_buffer[i] <= 0.0 {
                        let overflow = -self.latent_energy_buffer[i];
                        // Skraplanie zachowuje skład pary bez zmian (uproszczenie —
                        // brak modelowania frakcyjnej kondensacji w jednej komórce).
                        let c_liquid = composition::weighted_liquid_specific_heat(&self.composition[i]);
                        self.material[i] = Material::Water;
                        self.latent_energy_buffer[i] = 0.0;
                        self.temperature[i] = condensation_temp - overflow / c_liquid.max(1.0);
                        // Woda nie jest gazem — masa pary przechodzi w ciecz.
                        self.gas[i] = species::NO_GAS;
                    }
                }
                _ => {}
            }

            // ── Ice: topi się przy 273.15K pobierając ciepło utajone ──────────
            match self.material[i] {
                Material::Ice => {
                    let overshoot = self.temperature[i] - 273.15;
                    if overshoot <= 0.0 { continue; }
                    let ice_props = properties(Material::Ice);
                    self.temperature[i] = 273.15;
                    let energy = ice_props.specific_heat * ice_props.density * combustion::CELL_VOLUME_M3 * overshoot;
                    self.latent_energy_buffer[i] += energy;
                    let latent_needed = ice_props.density * combustion::CELL_VOLUME_M3 * 334_000.0;
                    if self.latent_energy_buffer[i] >= latent_needed {
                        let overflow_e = self.latent_energy_buffer[i] - latent_needed;
                        let water_props = properties(Material::Water);
                        self.material[i] = Material::Water;
                        self.composition[i] = composition::pure(SubstanceId::Water);
                        self.latent_energy_buffer[i] = 0.0;
                        let water_hc = water_props.specific_heat * water_props.density * combustion::CELL_VOLUME_M3;
                        self.temperature[i] = 273.15 + overflow_e / water_hc.max(1.0);
                    }
                }
                // ── LiquidNitrogen: wrze turbulentnie, aktywnie chłodzi sąsiadów ──
                Material::LiquidNitrogen => {
                    const BOIL_T: f32 = 77.0;
                    // Nadmiar temperatury → ciepło utajone (plateau 77K)
                    let overshoot = self.temperature[i] - BOIL_T;
                    if overshoot > 0.0 {
                        let ln2_props = properties(Material::LiquidNitrogen);
                        let ln2_hc = ln2_props.specific_heat * ln2_props.density * combustion::CELL_VOLUME_M3;
                        self.temperature[i] = BOIL_T;
                        self.latent_energy_buffer[i] += ln2_hc * overshoot;
                    }

                    // Turbulentne wrzenie: absorbuj ciepło z ciepłych sąsiadów BEZPOŚREDNIO.
                    // k_molekularne LN2 (~0.14) jest za małe żeby dobrze działać w 5cm
                    // komórkach — turbulencja przy wrzeniu (nucleate boiling) zwiększa
                    // efektywne HTC o rzędy wielkości, modelowane tu jako stały
                    // "rate per Kelvin różnicy" żeby LN2 czuło się zimno i natychmiast.
                    let (xi, yi) = (i % self.width, i / self.width);
                    for (nx, ny) in [(xi as isize-1, yi as isize), (xi as isize+1, yi as isize),
                                     (xi as isize, yi as isize-1), (xi as isize, yi as isize+1)] {
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height { continue; }
                        let n_i = ny as usize * self.width + nx as usize;
                        let t_n = self.temperature[n_i];
                        if t_n <= BOIL_T { continue; }
                        let n_props = properties(self.material[n_i]);
                        let n_hc = n_props.density * n_props.specific_heat * combustion::CELL_VOLUME_M3;
                        // 0.4 J/tick per Kelvin różnicy → przy 293K sąsiedzie: 86 J/tick
                        // Czas wrzenia ~1.5s dla typowej komórki (v2 "gameplay" kalibracja)
                        let absorbed = (0.4 * (t_n - BOIL_T)).min(n_hc * (t_n - BOIL_T).max(0.0));
                        self.temperature[n_i] -= absorbed / n_hc.max(1.0);
                        self.latent_energy_buffer[i] += absorbed;
                    }

                    // Sprawdź czy cały bufor latent jest wypełniony → zamień w zimny gaz
                    let ln2_props = properties(Material::LiquidNitrogen);
                    let latent_needed = ln2_props.density * combustion::CELL_VOLUME_M3 * 198_800.0;
                    if self.latent_energy_buffer[i] >= latent_needed {
                        self.material[i] = Material::Empty;
                        self.temperature[i] = BOIL_T; // bardzo zimny gaz
                        self.latent_energy_buffer[i] = 0.0;
                        // Odparowany azot — czysty N₂ o ciśnieniu otoczenia.
                        let row = (i / self.width) as isize;
                        let p = self.ambient_pressure_row(row);
                        self.gas[i] = species::pure_state(Species::N2, p, BOIL_T as f64);
                    }
                }
                _ => {}
            }
        }
    }

    /// Próg zniszczeń (krok 5, spec. sekcja 5): dla każdego "łamliwego" ciała
    /// stałego (skończony destruction_threshold_pa) bierzemy NAJWYŻSZE ciśnienie
    /// wśród sąsiednich komórek Empty — jeśli przekracza próg materiału, komórka
    /// pęka i zamienia się w Rubble. Materiały sypkie/płynne (Sand/Water) i już
    /// zniszczone (Rubble) mają destruction_threshold_pa=INFINITY, więc nigdy
    /// tu nie "pękają" — fizycznie są tylko przemieszczane, nie łamane.
    pub fn step_destruction(&mut self) {
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                let threshold = properties(self.material[i]).destruction_threshold_pa;
                if !threshold.is_finite() {
                    continue;
                }
                let (xi, yi) = (x as isize, y as isize);
                // Największe nad-/podciśnienie gazu przy komórce względem
                // otoczenia — to ono obciąża ściankę.
                let mut max_neighbor_pressure = 0.0f32;
                for (nx, ny) in [(xi - 1, yi), (xi + 1, yi), (xi, yi - 1), (xi, yi + 1)] {
                    if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height
                    {
                        let n_i = self.idx(nx as usize, ny as usize);
                        if properties(self.material[n_i]).is_gas {
                            let p_amb = self.ambient_pressure_row(ny) as f32;
                            let peak = self.pressure_peak[n_i];
                            let over = (peak - p_amb).abs();
                            max_neighbor_pressure = max_neighbor_pressure.max(over);
                        }
                    }
                }
                if max_neighbor_pressure > threshold {
                    self.set_material(x, y, Material::Rubble);
                }
            }
        }
        // Szczyty odczytane — od następnego kroku zbieramy od nowa.
        for i in 0..self.material.len() {
            if self.process_mask[i] {
                self.pressure_peak[i] = self.ambient_pressure_row((i / self.width) as isize) as f32;
            }
        }
    }
}
