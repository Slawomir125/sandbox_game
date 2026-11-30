//! Przemiany fazowe (krok 6, M2) i destrukcja falą ciśnienia.
//!
//! Ciecz ↔ para ↔ mgła dla substancji lotnych (`species::Volatile`):
//! - **parowanie/skraplanie na granicy ciecz–gaz**: gaz przy powierzchni
//!   cieczy dąży do ciśnienia cząstkowego równowagowego xᵢ·p_sat,ᵢ(T_cieczy)
//!   (prawo Raoulta, p_sat z równania Antoine'a), ciepło utajone pobierane z
//!   cieczy / oddawane do niej,
//! - **wrzenie**: ciecz cieplejsza niż jej temperatura wrzenia pod lokalnym
//!   ciśnieniem zamienia nadwyżkę ciepła jawnego w parę (temperatura stoi na
//!   punkcie wrzenia — "plateau"),
//! - **para ↔ mgła w gazie**: przesycona para skrapla się w krople (mgła),
//!   mgła w nienasyconym gazie paruje,
//! - **opadanie mgły**: krople opadają względem gazu, zbierają się na
//!   powierzchniach i w końcu tworzą komórkę cieczy (skraplacz destylacji).
//!
//! Komórka cieczy niesie ułamek wypełnienia w `fuel_fraction` (1 = pełna);
//! skład mieszaniny woda/etanol w `composition` (udziały masowe).

use super::*;
use crate::simulation::species::{volatile_props, Volatile, ALL_VOLATILES};

/// Ułamek odchyłki od równowagi parowania niwelowany na tick (współczynnik
/// wymiany masy przy powierzchni — gaz przy granicy szybko się nasyca, dalszy
/// transport robi dyfuzja/konwekcja).
const INTERFACE_RELAXATION: f64 = 0.2;
/// Jw. dla pary ↔ mgły wewnątrz komórki gazu (zarodkowanie kropel).
const MIST_RELAXATION: f64 = 0.5;
/// Prędkość opadania kropel względem gazu [m/s] (mżawka, ~100 µm).
const MIST_SETTLING_SPEED: f32 = 0.25;
/// Udział objętościowy cieczy w komórce, przy którym mgła zlewa się w ciecz.
const MIST_COALESCE_VOLUME_FRACTION: f64 = 0.5;
/// Komórka cieczy z mniejszym wypełnieniem znika (staje się gazem).
const MIN_LIQUID_FILL: f32 = 1e-4;

/// Składniki lotne cieczy w komórce: (substancja, udział masowy).
fn liquid_components(m: Material, comp: &Composition) -> ([(Volatile, f64); 2], usize) {
    let mut out = [(Volatile::Water, 0.0); 2];
    match m {
        Material::Water => {
            let mut n = 0;
            let mut total = 0.0;
            for (s, f) in comp.iter().flatten() {
                if n < 2 && *f > 0.0 {
                    out[n] = (
                        match s {
                            SubstanceId::Water => Volatile::Water,
                            SubstanceId::Ethanol => Volatile::Ethanol,
                        },
                        *f as f64,
                    );
                    total += *f as f64;
                    n += 1;
                }
            }
            if n == 0 {
                out[0] = (Volatile::Water, 1.0);
                return (out, 1);
            }
            for c in out.iter_mut().take(n) {
                c.1 /= total;
            }
            (out, n)
        }
        Material::Gasoline => {
            out[0] = (Volatile::Gasoline, 1.0);
            (out, 1)
        }
        Material::Diesel => {
            out[0] = (Volatile::Diesel, 1.0);
            (out, 1)
        }
        Material::LiquidNitrogen => {
            out[0] = (Volatile::Nitrogen, 1.0);
            (out, 1)
        }
        _ => (out, 0),
    }
}

/// Gęstość mieszaniny cieczy (objętości addytywne).
fn mixture_liquid_density(c: &[(Volatile, f64)]) -> f64 {
    let inv: f64 = c.iter().map(|(v, w)| w / volatile_props(*v).liquid_density).sum();
    if inv <= 0.0 { 1000.0 } else { 1.0 / inv }
}

fn mixture_liquid_cp(c: &[(Volatile, f64)]) -> f64 {
    c.iter().map(|(v, w)| w * volatile_props(*v).liquid_cp).sum::<f64>().max(1.0)
}

/// Udziały molowe składników cieczy.
fn mole_fractions(c: &[(Volatile, f64)]) -> [f64; 2] {
    let mut x = [0.0; 2];
    let total: f64 = c
        .iter()
        .map(|(v, w)| w / species::props(volatile_props(*v).vapor).molar_mass)
        .sum();
    if total <= 0.0 {
        return x;
    }
    for (k, (v, w)) in c.iter().enumerate() {
        x[k] = w / species::props(volatile_props(*v).vapor).molar_mass / total;
    }
    x
}

/// Temperatura wrzenia mieszaniny pod ciśnieniem p: Σ xᵢ·p_sat,ᵢ(T) = p.
fn mixture_boiling_point(c: &[(Volatile, f64)], pressure: f64) -> f64 {
    if c.len() == 1 {
        return species::boiling_temperature(c[0].0, pressure);
    }
    let x = mole_fractions(c);
    let (mut lo, mut hi) = (40.0f64, 900.0f64);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let p: f64 = c.iter().enumerate().map(|(k, (v, _))| x[k] * species::saturation_pressure(*v, mid)).sum();
        if p < pressure {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn composition_from_components(c: &[(Volatile, f64)]) -> Composition {
    let mut wf = 0.0;
    let mut ef = 0.0;
    for (v, w) in c {
        match v {
            Volatile::Water => wf += w,
            Volatile::Ethanol => ef += w,
            _ => {}
        }
    }
    let t = wf + ef;
    if t <= 0.0 || ef <= 1e-9 {
        composition::pure(SubstanceId::Water)
    } else if wf <= 1e-9 {
        composition::pure(SubstanceId::Ethanol)
    } else {
        composition::binary_mix(SubstanceId::Water, (wf / t) as f32, SubstanceId::Ethanol)
    }
}

impl Grid {
    /// Temperatura wrzenia cieczy w komórce pod ciśnieniem `pressure` [K]
    /// (None dla nie-cieczy).
    pub(super) fn liquid_boiling_point_at(&self, i: usize, pressure: f64) -> Option<f64> {
        let (c, n) = liquid_components(self.material[i], &self.composition[i]);
        if n == 0 {
            return None;
        }
        Some(mixture_boiling_point(&c[..n], pressure.max(1.0)))
    }

    /// Masa cieczy w komórce [kg] i jej składniki.
    fn liquid_state(&self, i: usize) -> (f64, [(Volatile, f64); 2], usize) {
        let (c, n) = liquid_components(self.material[i], &self.composition[i]);
        let rho = mixture_liquid_density(&c[..n]);
        let mass = self.fuel_fraction[i].max(0.0) as f64 * rho * combustion::CELL_VOLUME_M3 as f64;
        (mass, c, n)
    }

    /// Zapisuje masy składników z powrotem jako wypełnienie + skład.
    fn store_liquid(&mut self, i: usize, masses: &[(Volatile, f64)]) {
        let total: f64 = masses.iter().map(|(_, m)| m.max(0.0)).sum();
        if total <= 0.0 {
            self.fuel_fraction[i] = 0.0;
            return;
        }
        let comps: Vec<(Volatile, f64)> = masses.iter().map(|(v, m)| (*v, m.max(0.0) / total)).collect();
        let rho = mixture_liquid_density(&comps);
        self.fuel_fraction[i] = (total / (rho * combustion::CELL_VOLUME_M3 as f64)) as f32;
        if self.material[i] == Material::Water {
            self.composition[i] = composition_from_components(&comps);
        }
    }

    /// Komórka zwolniona (ciecz wyparowała, paliwo się wypaliło) staje się
    /// gazem; jej objętość wypełnia gaz od sąsiadów (masa zachowana —
    /// każdy gazowy sąsiad oddaje część swojego gazu).
    pub(super) fn convert_to_gas_from_neighbors(&mut self, i: usize) {
        self.convert_to_gas_from_neighbors_as(i, Material::Empty);
    }

    /// Jak wyżej, z wybranym materiałem gazowym (np. otwarty zawór).
    pub(super) fn convert_to_gas_from_neighbors_as(&mut self, i: usize, gas_material: Material) {
        let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
        self.material[i] = gas_material;
        self.fuel_fraction[i] = 0.0;
        self.composition[i] = EMPTY_COMPOSITION;
        self.latent_energy_buffer[i] = 0.0;
        self.gas[i] = species::NO_GAS;
        let mut nbs = Vec::with_capacity(4);
        for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                continue;
            }
            let n = ny as usize * self.width + nx as usize;
            if self.gas_open(n) && species::total_density(&self.gas[n]) > 0.0 {
                nbs.push(n);
            }
        }
        if nbs.is_empty() {
            // Brak gazu obok (np. zamknięta komórka) — próżnia o temperaturze
            // poprzedniej zawartości; wypełni się, gdy coś się otworzy.
            return;
        }
        let share = 1.0 / (nbs.len() as f32 + 1.0);
        let t_before = self.temperature[i];
        for n in nbs {
            self.move_gas(n, i, share);
        }
        if species::total_density(&self.gas[i]) <= 0.0 {
            self.temperature[i] = t_before;
        }
        self.pressure[i] = self.cell_gas_pressure(i) as f32;
        self.wake_cell(x as usize, y as usize);
    }

    /// Komórka gazowa `i` (zwolniona przez bryłę, otwarty pusty zawór)
    /// dostaje gaz od sąsiadów do ich gęstości. Masa zabrana z sąsiedztwa;
    /// pustej komórki nie zostawiamy — solver linearyzuje ją przy p* ≈ 0 i
    /// wciąga do niej dziesiątki bar. `phi_prev[i]` musi być już aktualne.
    pub(super) fn fill_to_neighbour_density(&mut self, i: usize) {
        let refs: Vec<usize> = self
            .neighbors4(i)
            .map(|(n, _, _)| n)
            .filter(|&n| self.gas_open(n) && species::total_density(&self.gas[n]) > 0.0)
            .collect();
        if refs.is_empty() {
            return; // brak gazu obok — wypełni się, gdy coś się otworzy
        }
        let have = species::total_density(&self.gas[i]);
        if have <= 0.0 {
            self.temperature[i] = self.temperature[refs[0]];
        }
        let rho_ref = refs.iter().map(|&n| self.cell_gas_density(n)).sum::<f64>() / refs.len() as f64;
        let phi = self.cell_phi(i) as f64;
        self.exchange_with_open_neighbors(i, rho_ref * phi - have);
        self.pressure[i] = self.cell_gas_pressure(i) as f32;
        self.pressure_solved[i] = self.pressure[i];
        self.wake_cell(i % self.width, i / self.width);
    }

    /// Dodaje masę `dm` [kg] gatunku `s` do komórki gazu, wnoszoną w
    /// temperaturze `t_src` (energia jawna dodawanej masy), plus `extra_j`
    /// dżuli ciepła.
    pub(super) fn add_species_mass(&mut self, i: usize, s: Species, dm: f64, t_src: f64, extra_j: f64) {
        let v = combustion::CELL_VOLUME_M3 as f64;
        let mut added = species::NO_GAS;
        added[s as usize] = (dm / v) as f32;
        let e = species::internal_energy(&self.gas[i], self.temperature[i] as f64)
            + species::internal_energy(&added, t_src)
            + extra_j / v;
        self.gas[i][s as usize] = (self.gas[i][s as usize] as f64 + dm / v).max(0.0) as f32;
        let t = species::temperature_from_energy(&self.gas[i], e);
        if t > 0.0 {
            self.temperature[i] = t as f32;
        }
    }

    pub fn step_phase_transitions(&mut self, dt: f32) {
        self.step_liquid_surfaces(dt);
        self.step_vapor_mist(dt);
        self.step_mist_settling(dt);
        self.step_ice_melting();
    }

    /// Wrzenie i parowanie/skraplanie na granicy ciecz–gaz.
    pub(super) fn step_liquid_surfaces(&mut self, _dt: f32) {
        let v_cell = combustion::CELL_VOLUME_M3 as f64;
        for i in 0..self.material.len() {
            if !self.process_mask[i] || !is_liquid(self.material[i]) {
                continue;
            }
            let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
            let mut gas_nbs = [0usize; 4];
            let mut n_gas = 0;
            for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                    continue;
                }
                let n = ny as usize * self.width + nx as usize;
                // Kieszeń pod bryłą (objętość bryły) nie jest powierzchnią
                // swobodną — bez parowania do niej.
                // Pustka kawitacyjna (gaz prawie bez masy, zaraz zaleje ją
                // ciecz) też nie: wrzenie liczone do ~0 Pa zamieniałoby w parę
                // dużą część komórki cieczy naraz.
                if self.gas_open(n) && !self.rotating_body_mask[n] && self.cell_gas_pressure(n) >= 1.5 * super::liquid_flow::CAVITATION_PRESSURE_PA {
                    gas_nbs[n_gas] = n;
                    n_gas += 1;
                }
            }
            if n_gas == 0 {
                continue; // ciecz bez kontaktu z gazem — nic nie paruje
            }
            let (mass, comps, nc) = self.liquid_state(i);
            if mass <= 0.0 {
                self.convert_to_gas_from_neighbors(i);
                continue;
            }
            let comps = &comps[..nc];
            let mut masses: Vec<(Volatile, f64)> = comps.iter().map(|(v, w)| (*v, w * mass)).collect();
            let cp_l = mixture_liquid_cp(comps);
            let mut t_l = self.temperature[i] as f64;

            // Wrzenie liczone względem ciśnienia gazu PRZED wymianą w tym
            // kroku (solver gazu rozładuje parę w następnym), potem wymiana
            // masy na granicy, a na końcu ponowne przycięcie do tego samego
            // punktu wrzenia — ciepło utajone ze skraplania na cieczy nie może
            // jej przegrzać ponad punkt wrzenia (nadwyżka wraca jako para).
            let p_loc: f64 =
                gas_nbs[..n_gas].iter().map(|&n| self.cell_gas_pressure(n)).sum::<f64>() / n_gas as f64;
            for pass in 0..2 {
                if pass == 1 {
                // ── Parowanie / skraplanie do równowagi przy powierzchni ─────
                let liquid_total: f64 = masses.iter().map(|(_, m)| m).sum();
                if liquid_total > 0.0 {
                    let comps_now: Vec<(Volatile, f64)> =
                        masses.iter().map(|(v, m)| (*v, m / liquid_total)).collect();
                    let x_mol = mole_fractions(&comps_now);
                    let fill_full = self.fuel_fraction[i] >= 1.0;
                    for (k, (v, _)) in comps_now.iter().enumerate() {
                        let vp = volatile_props(*v);
                        let m_mol = species::props(vp.vapor).molar_mass;
                        let p_eq = x_mol[k] * species::saturation_pressure(*v, t_l);
                        for &n in &gas_nbs[..n_gas] {
                            let t_g = self.temperature[n] as f64;
                            let rho_eq = p_eq * m_mol / (species::R_UNIVERSAL * t_g.max(1.0));
                            let rho_now = self.gas[n][vp.vapor as usize] as f64;
                            let mut dm = INTERFACE_RELAXATION * (rho_eq - rho_now) * v_cell;
                            if dm > 0.0 {
                                dm = dm.min(masses[k].1 / n_gas as f64);
                                if dm <= 0.0 {
                                    continue;
                                }
                                masses[k].1 -= dm;
                                // Ciepło utajone z cieczy; para wnosi swoją
                                // energię jawną w temperaturze cieczy.
                                t_l -= dm * vp.latent_heat / (liquid_total * cp_l).max(1e-9);
                                self.add_species_mass(n, vp.vapor, dm, t_l, 0.0);
                            } else if dm < 0.0 && !fill_full {
                                let take = (-dm).min(rho_now * v_cell);
                                if take <= 0.0 {
                                    continue;
                                }
                                // Para opuszcza gaz (w jego temperaturze), ciecz
                                // zyskuje masę + ciepło utajone.
                                let mut removed = species::NO_GAS;
                                removed[vp.vapor as usize] = (take / v_cell) as f32;
                                let e_g = species::internal_energy(&self.gas[n], t_g)
                                    - species::internal_energy(&removed, t_g);
                                self.gas[n][vp.vapor as usize] = (rho_now - take / v_cell).max(0.0) as f32;
                                let tg_new = species::temperature_from_energy(&self.gas[n], e_g);
                                if tg_new > 0.0 {
                                    self.temperature[n] = tg_new as f32;
                                }
                                let lm = liquid_total * cp_l;
                                t_l = (lm * t_l + take * vp.liquid_cp * t_g + take * vp.latent_heat)
                                    / (lm + take * vp.liquid_cp).max(1e-9);
                                masses[k].1 += take;
                            }
                        }
                    }
                }
                }
                // ── Wrzenie ──────────────────────────────────────────────────
                // Na końcu (po wymianie na granicy, która może ciecz dogrzać
                // skraplaniem): nadwyżka ponad punkt wrzenia → para.
                let mass: f64 = masses.iter().map(|(_, m)| m).sum();
                let comps_b: Vec<(Volatile, f64)> = if mass > 0.0 {
                    masses.iter().map(|(v, m)| (*v, m / mass)).collect()
                } else {
                    comps.to_vec()
                };
                let comps = &comps_b[..];
                let cp_l = mixture_liquid_cp(comps);
                let t_boil = mixture_boiling_point(comps, p_loc.max(1.0));
                if t_l > t_boil && mass > 0.0 {
                    let x_mol = mole_fractions(comps);
                    // Skład pary w równowadze (udziały molowe ∝ xᵢ·p_sat,ᵢ).
                    let mut y_mass = [0.0f64; 2];
                    let mut tot = 0.0;
                    for (k, (v, _)) in comps.iter().enumerate() {
                        let ym = x_mol[k] * species::saturation_pressure(*v, t_boil);
                        y_mass[k] = ym * species::props(volatile_props(*v).vapor).molar_mass;
                        tot += y_mass[k];
                    }
                    if tot > 0.0 {
                        for y_ in y_mass.iter_mut() {
                            *y_ /= tot;
                        }
                    }
                    let latent: f64 = comps
                        .iter()
                        .enumerate()
                        .map(|(k, (v, _))| y_mass[k] * volatile_props(*v).latent_heat)
                        .sum::<f64>()
                        .max(1.0);
                    let excess_j = mass * cp_l * (t_l - t_boil);
                    let m_vap = (excess_j / latent).min(mass);
                    t_l = t_boil;
                    for (k, (v, _)) in comps.iter().enumerate() {
                        let dm = (m_vap * y_mass[k]).min(masses[k].1);
                        masses[k].1 -= dm;
                        let per = dm / n_gas as f64;
                        for &n in &gas_nbs[..n_gas] {
                            self.add_species_mass(n, volatile_props(*v).vapor, per, t_boil, 0.0);
                        }
                    }
                }
            }

            self.temperature[i] = t_l as f32;
            self.store_liquid(i, &masses);
            if self.fuel_fraction[i] > 1.0 {
                self.fuel_fraction[i] = 1.0;
            }
            if self.fuel_fraction[i] < MIN_LIQUID_FILL {
                self.convert_to_gas_from_neighbors(i);
            }
        }
    }

    /// Para ↔ mgła wewnątrz komórek gazu (przesycenie → krople, krople w
    /// nienasyconym gazie → para), z ciepłem utajonym.
    pub(super) fn step_vapor_mist(&mut self, _dt: f32) {
        let gas = &mut self.gas;
        let temperature = &mut self.temperature;
        let pm = &self.process_mask;
        let material = &self.material;
        let rotating = &self.rotating_body_mask;
        gas.par_iter_mut()
            .zip(temperature.par_iter_mut())
            .enumerate()
            .for_each(|(i, (g, t))| {
                if !pm[i] || !properties(material[i]).is_gas || rotating[i] {
                    return;
                }
                let tk = *t as f64;
                // Energia liczona dopiero przy pierwszej przemianie (zwykle
                // żadnej — w większości komórek nie ma par ani mgieł).
                let mut e: Option<f64> = None;
                for v in ALL_VOLATILES {
                    let vp = volatile_props(v);
                    let Some(mist) = vp.mist else { continue };
                    let rho_v = g[vp.vapor as usize] as f64;
                    let rho_m = g[mist as usize] as f64;
                    if rho_v <= 0.0 && rho_m <= 0.0 {
                        continue;
                    }
                    let m_mol = species::props(vp.vapor).molar_mass;
                    let rho_sat = species::saturation_pressure(v, tk) * m_mol / (species::R_UNIVERSAL * tk.max(1.0));
                    let d = if rho_v > rho_sat {
                        MIST_RELAXATION * (rho_v - rho_sat) // skraplanie (+)
                    } else {
                        -(MIST_RELAXATION * (rho_sat - rho_v)).min(rho_m) // parowanie mgły (−)
                    };
                    if d == 0.0 {
                        continue;
                    }
                    let e0 = *e.get_or_insert_with(|| species::internal_energy(g, tk));
                    g[vp.vapor as usize] = (rho_v - d).max(0.0) as f32;
                    g[mist as usize] = (rho_m + d).max(0.0) as f32;
                    e = Some(e0 + d * vp.latent_heat);
                }
                if let Some(e) = e {
                    let tn = species::temperature_from_energy(g, e);
                    if tn > 0.0 {
                        *t = tn as f32;
                    }
                }
            });
    }

    /// Opadanie kropel, osiadanie na cieczy, zlewanie się w nową ciecz.
    pub(super) fn step_mist_settling(&mut self, dt: f32) {
        let w = self.width;
        let h = self.height;
        let frac = (MIST_SETTLING_SPEED * dt / heat::CELL_SIZE_M).min(1.0);
        let mists = [
            (Species::WaterMist, Volatile::Water),
            (Species::EthanolMist, Volatile::Ethanol),
            (Species::GasolineMist, Volatile::Gasoline),
            (Species::DieselMist, Volatile::Diesel),
        ];
        // Od dołu do góry: komórka oddaje krople w dół, zanim sama dostanie
        // krople z góry (każda kropla przesuwa się najwyżej o 1 komórkę/tick).
        // Komórka dostaje krople dopiero od komórki nad nią — przetwarzanej
        // później — więc wystarczy przejść po komórkach, które mają mgłę już
        // na początku (zbieranych równolegle, w tej samej kolejności).
        let with_mist: Vec<usize> = (0..h)
            .into_par_iter()
            .rev()
            .flat_map_iter(|y| {
                let me = &*self;
                (0..w).map(move |x| y * w + x).filter(move |&i| {
                    me.process_mask[i] && mists.iter().any(|&(ms, _)| me.gas[i][ms as usize] > 0.0) && me.gas_open(i)
                })
            })
            .collect();
        for i in with_mist {
            let y = i / w;
            {
                for (ms, vol) in mists {
                    let m = self.gas[i][ms as usize];
                    if m <= 0.0 || y + 1 >= h {
                        continue;
                    }
                    let moving = m * frac;
                    let below = i + w;
                    if self.gas_open(below) {
                        self.gas[i][ms as usize] -= moving;
                        self.gas[below][ms as usize] += moving;
                    } else if is_liquid(self.material[below]) && self.fuel_fraction[below] < 1.0 {
                        let (lc, n) = liquid_components(self.material[below], &self.composition[below]);
                        let accepts = lc[..n].iter().any(|(v, _)| *v == vol)
                            || (self.material[below] == Material::Water && vol == Volatile::Ethanol);
                        if !accepts {
                            continue;
                        }
                        let (mass, comps, nc) = self.liquid_state(below);
                        let mut masses: Vec<(Volatile, f64)> =
                            comps[..nc].iter().map(|(v, wf)| (*v, wf * mass)).collect();
                        // Tylko do wolnej pojemności komórki cieczy (reszta
                        // kropel zostaje w gazie — masa zachowana).
                        let v_cell = combustion::CELL_VOLUME_M3 as f64;
                        let free_vol = (1.0 - self.fuel_fraction[below] as f64).max(0.0) * v_cell;
                        let dm = (moving as f64 * v_cell).min(free_vol * volatile_props(vol).liquid_density);
                        if dm <= 0.0 {
                            continue;
                        }
                        let moving = (dm / v_cell) as f32;
                        if let Some(e) = masses.iter_mut().find(|(v, _)| *v == vol) {
                            e.1 += dm;
                        } else {
                            masses.push((vol, dm));
                        }
                        self.gas[i][ms as usize] -= moving;
                        self.store_liquid(below, &masses);
                        self.fuel_fraction[below] = self.fuel_fraction[below].min(1.0);
                    }
                }
                // Zlewanie: dużo kropel w jednej komórce → ciecz.
                let mut liquid_vol = 0.0f64;
                for (ms, vol) in mists {
                    liquid_vol += self.gas[i][ms as usize] as f64 / volatile_props(vol).liquid_density;
                }
                if liquid_vol >= MIST_COALESCE_VOLUME_FRACTION {
                    self.coalesce_mist_into_liquid(i);
                }
            }
        }
    }

    fn coalesce_mist_into_liquid(&mut self, i: usize) {
        let v = combustion::CELL_VOLUME_M3 as f64;
        let g = self.gas[i];
        let water = (g[Species::WaterMist as usize] as f64 + g[Species::EthanolMist as usize] as f64) * v;
        let gasoline = g[Species::GasolineMist as usize] as f64 * v;
        let diesel = g[Species::DieselMist as usize] as f64 * v;
        let (material, masses): (Material, Vec<(Volatile, f64)>) = if water >= gasoline && water >= diesel {
            (
                Material::Water,
                vec![
                    (Volatile::Water, g[Species::WaterMist as usize] as f64 * v),
                    (Volatile::Ethanol, g[Species::EthanolMist as usize] as f64 * v),
                ],
            )
        } else if gasoline >= diesel {
            (Material::Gasoline, vec![(Volatile::Gasoline, gasoline)])
        } else {
            (Material::Diesel, vec![(Volatile::Diesel, diesel)])
        };
        // Zlewana mgła znika z gazu; pozostały gaz wypychamy do sąsiada
        // (najpierw w górę).
        let mut rest = g;
        match material {
            Material::Water => {
                rest[Species::WaterMist as usize] = 0.0;
                rest[Species::EthanolMist as usize] = 0.0;
            }
            Material::Gasoline => rest[Species::GasolineMist as usize] = 0.0,
            _ => rest[Species::DieselMist as usize] = 0.0,
        }
        self.gas[i] = rest;
        let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
        let target = [(x, y - 1), (x - 1, y), (x + 1, y), (x, y + 1)].into_iter().find_map(|(nx, ny)| {
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                return None;
            }
            let n = ny as usize * self.width + nx as usize;
            self.gas_open(n).then_some(n)
        });
        if let Some(n) = target {
            self.move_gas(i, n, 1.0);
        }
        self.material[i] = material;
        self.gas[i] = species::NO_GAS;
        self.composition[i] = if material == Material::Water {
            composition::pure(SubstanceId::Water)
        } else {
            EMPTY_COMPOSITION
        };
        self.store_liquid(i, &masses);
        self.fuel_fraction[i] = self.fuel_fraction[i].min(1.0);
        let (ux, uy) = (x as usize, y as usize);
        self.set_cell_face_velocity(ux, uy, 0.0, 0.0);
        self.wake_cell(ux, uy);
    }

    /// Lód topi się przy 273.15 K pobierając ciepło utajone (334 kJ/kg).
    pub(super) fn step_ice_melting(&mut self) {
        for i in 0..self.material.len() {
            if !self.process_mask[i] || self.material[i] != Material::Ice {
                continue;
            }
            let overshoot = self.temperature[i] - 273.15;
            if overshoot <= 0.0 {
                continue;
            }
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
                // Lód (917 kg/m³) → woda (1000 kg/m³): mniejsza objętość.
                self.fuel_fraction[i] = ice_props.density / water_props.density;
                let water_hc = water_props.specific_heat * water_props.density * combustion::CELL_VOLUME_M3;
                self.temperature[i] = 273.15 + overflow_e / water_hc.max(1.0);
            }
        }
    }

    /// Próg zniszczeń: ciało stałe ze skończonym `destruction_threshold_pa`
    /// pęka w gruz, gdy nadciśnienie gazu przy nim (szczyt z ostatniego
    /// kroku, patrz `pressure_peak`) przekroczy próg materiału.
    /// Liczba stałych (niesypkich, nie-płynnych) komórek w otoczeniu 5×5.
    fn solid_backing(&self, x: isize, y: isize) -> usize {
        let mut n = 0;
        for dy in -2..=2isize {
            for dx in -2..=2isize {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                    continue;
                }
                let m = self.material[ny as usize * self.width + nx as usize];
                let p = properties(m);
                if !p.is_gas && !is_liquid(m) && !p.movable && !crate::materials::is_body_void(m) {
                    n += 1;
                }
            }
        }
        n
    }

    pub fn step_destruction(&mut self) {
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] {
                    continue;
                }
                let threshold = properties(self.material[i]).destruction_threshold_pa;
                if !threshold.is_finite() {
                    continue;
                }
                let (xi, yi) = (x as isize, y as isize);
                let mut max_neighbor_pressure = 0.0f32;
                for (nx, ny) in [(xi - 1, yi), (xi + 1, yi), (xi, yi - 1), (xi, yi + 1)] {
                    if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height {
                        let n_i = self.idx(nx as usize, ny as usize);
                        if properties(self.material[n_i]).is_gas {
                            let p_amb = self.ambient_pressure_row(ny) as f32;
                            let over = (self.pressure_peak[n_i] - p_amb).abs();
                            max_neighbor_pressure = max_neighbor_pressure.max(over);
                        }
                    }
                }
                // Podparcie: komórka otoczona innymi ciałami stałymi (gruba
                // zatyczka, mur) przenosi obciążenie na sąsiadów — próg rośnie
                // z liczbą stałych komórek w otoczeniu 5×5. Pojedyncza cegła w
                // fali uderzeniowej zostaje tak samo krucha jak dotąd, ale
                // 15-centymetrowa zatyczka kanału nie pęka od ~1 bar.
                if max_neighbor_pressure > threshold && max_neighbor_pressure > threshold * (1.0 + self.solid_backing(xi, yi) as f32) {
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
