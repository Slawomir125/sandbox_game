//! Przepływ cieczy napędzany ciśnieniem i wypieranie cieczy przez bryły.
//!
//! Ciecz jest nieściśliwa i porusza się automatem komórkowym (grawitacja),
//! ale przez to sama z siebie nie czuje ciśnienia gazu. Tu dla każdego
//! połączonego zbiornika cieczy (ciecz + otwarte zawory jako łączniki)
//! liczymy na każdej granicy ciecz–gaz ciśnienie sprowadzone do wspólnego
//! poziomu: p_ref = p_gazu − ρ·g·y. W równowadze p_ref jest wszędzie równe
//! (naczynia połączone, także pod różnym ciśnieniem gazu); różnica przenosi
//! ciecz z granicy o najwyższym p_ref (gaz pcha — np. zbiornik pod
//! ciśnieniem, powierzchnia wysoko) na granicę o najniższym (podciśnienie,
//! nisko położone puste miejsce). Komórka gazu z celu wędruje na miejsce
//! źródła (bąbel wraca na powierzchnię) — masa obu płynów zachowana.
//!
//! Zawory: zamknięty blokuje, otwarty łączy w obie strony, zwrotny tylko w
//! swoim kierunku (dla cieczy działa jak zaworek płytkowy: otwiera go sam
//! przepływ, więc liczy się kierunek, nie stan otwarcia).

use super::*;
use std::collections::VecDeque;

/// Maks. przeniesień komórek cieczy na zbiornik na tick (≈ opór przepływu).
const MAX_TRANSFERS_PER_TICK: usize = 12;
/// Zbiorniki większe od tego (komórki) są pomijane (koszt przeszukiwania).
const MAX_REGION_CELLS: usize = 12_000;
/// Ciśnienie pary nad zimną wodą [Pa] — gaz rzadszy od tego (pustka, którą
/// zaraz zaleje ciecz) nie jest celem parowania.
pub const CAVITATION_PRESSURE_PA: f64 = 2_300.0;
/// Liczba komórek gazu, po których rozkładany jest gaz wypierany przez
/// ciecz (albo dobierany na miejsce cieczy).
const SPREAD_CELLS: usize = 16;

fn is_valve_cell(m: Material) -> bool {
    matches!(m, Material::ValveOpen | Material::CheckValve | Material::CheckValveOpen)
}

impl Grid {
    pub(super) fn cell_body_masked(&self, i: usize) -> bool {
        self.rotating_body_mask[i] || self.falling_body_mask[i]
    }

    /// Czy ciecz może przejść z komórki `a` do sąsiedniej `b` (krok (dx, dy)).
    /// Komórki zaworu zwrotnego przepuszczają tylko w swoim kierunku.
    fn liquid_step_allowed(&self, a: usize, b: usize, dx: isize, dy: isize) -> bool {
        for c in [a, b] {
            if matches!(self.material[c], Material::CheckValve | Material::CheckValveOpen) {
                let dir = self.fuel_fraction[c].round().clamp(0.0, 3.0) as u8;
                if super::check_valves::direction_offset(dir) != (dx, dy) {
                    return false;
                }
            }
        }
        true
    }

    /// Węzeł, przez który ciecz danego rodzaju płynie: ta ciecz albo otwarty
    /// zawór / zawór zwrotny (łącznik). Bryła blokuje.
    fn liquid_passable(&self, i: usize, liquid: Material) -> bool {
        if self.cell_body_masked(i) {
            return false;
        }
        let m = self.material[i];
        m == liquid || is_valve_cell(m)
    }

    pub(super) fn neighbors4(&self, i: usize) -> impl Iterator<Item = (usize, isize, isize)> + '_ {
        let (x, y) = ((i % self.width) as isize, (i / self.width) as isize);
        let (w, h) = (self.width as isize, self.height as isize);
        [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)].into_iter().filter_map(move |(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            (nx >= 0 && ny >= 0 && nx < w && ny < h).then(|| ((ny * w + nx) as usize, dx, dy))
        })
    }

    /// Komórka gazu, do której może wpłynąć ciecz (nie zawór, nie pod bryłą).
    fn liquid_target_gas(&self, i: usize) -> bool {
        let m = self.material[i];
        properties(m).is_gas && !is_valve_cell(m) && !self.cell_body_masked(i) && self.gas_open(i)
    }

    /// Ciśnienie sprowadzone do poziomu y = 0 dla granicy w komórce gazu `g`.
    fn liquid_p_ref(&self, g: usize, rho: f64) -> f64 {
        let y = (g / self.width) as f64;
        self.pressure[g] as f64 - rho * self.gravity_m_s2 as f64 * y * heat::CELL_SIZE_M as f64
    }

    /// Dziura: pustka po cieczy, z której bryła już wyjechała — cel cieczy.
    pub(super) fn is_hole(&self, i: usize) -> bool {
        self.material[i] == Material::BodyVoid && !self.cell_body_masked(i)
    }

    /// Cel, do którego może wpłynąć ciecz: gaz (patrz `liquid_target_gas`)
    /// albo dziura.
    fn liquid_target(&self, i: usize) -> bool {
        self.liquid_target_gas(i) || self.is_hole(i)
    }

    /// p_ref celu: dziura ma ciśnienie pary (kawitacja — ssie ciecz).
    fn target_p_ref(&self, t: usize, rho: f64) -> f64 {
        if self.is_hole(t) {
            let y = (t / self.width) as f64;
            CAVITATION_PRESSURE_PA - rho * self.gravity_m_s2 as f64 * y * heat::CELL_SIZE_M as f64
        } else {
            self.liquid_p_ref(t, rho)
        }
    }

    /// Zbiorniki cieczy (komórki cieczy + łączniki-zawory) w obszarze
    /// przetwarzanym; zbyt duże pominięte.
    fn liquid_regions(&self) -> Vec<(Material, Vec<usize>)> {
        let n = self.width * self.height;
        let mut seen = vec![false; n];
        let mut out = Vec::new();
        for seed in 0..n {
            if seen[seed] || !self.process_mask[seed] {
                continue;
            }
            let liquid = self.material[seed];
            if !is_liquid(liquid) || self.cell_body_masked(seed) {
                continue;
            }
            let mut region = vec![seed];
            seen[seed] = true;
            let mut k = 0;
            let mut too_big = false;
            while k < region.len() {
                let i = region[k];
                k += 1;
                for (nb, _, _) in self.neighbors4(i) {
                    if !seen[nb] && self.liquid_passable(nb, liquid) {
                        seen[nb] = true;
                        region.push(nb);
                    }
                }
                if region.len() > MAX_REGION_CELLS {
                    too_big = true;
                    break;
                }
            }
            if !too_big {
                out.push((liquid, region));
            }
        }
        out
    }

    /// Wołane raz na tick, po automacie cieczy.
    pub fn step_liquid_pressure_flow(&mut self) {
        for v in self.liquid_pending_chunks.iter_mut() {
            *v = false;
        }
        let regions = self.refresh_liquid_refs();
        for (liquid, region) in regions {
            let mut moved = 0;
            while moved < MAX_TRANSFERS_PER_TICK && self.liquid_transfer_once(&region, liquid) {
                moved += 1;
            }
            if moved == MAX_TRANSFERS_PER_TICK {
                // Zostało więcej do przeniesienia: chunki zbiornika nie
                // zasypiają (sama ciecz w spoczynku wygląda na nieaktywną).
                for &i in &region {
                    let c = self.chunk_of(i % self.width, i / self.width);
                    self.liquid_pending_chunks[c] = true;
                }
            }
        }
        // Świeża hydrostatyka dla sił na bryły w następnym ticku.
        self.refresh_liquid_refs();
    }

    /// Jedno przeniesienie komórki cieczy w zbiorniku `region` (jeśli jest
    /// różnica ciśnień). Zwraca, czy coś przeniesiono.
    fn liquid_transfer_once(&mut self, region: &[usize], liquid: Material) -> bool {
        let rho = properties(liquid).density as f64;
        let cs = heat::CELL_SIZE_M as f64;
        let g = self.gravity_m_s2 as f64;
        // Granice: (ciecz, gaz, p_ref).
        let mut sources: Vec<(usize, usize, f64)> = Vec::new();
        let mut min_ref = f64::MAX;
        let mut targets = 0usize;
        for &i in region {
            if self.material[i] != liquid {
                continue;
            }
            for (nb, _, _) in self.neighbors4(i) {
                if self.liquid_target_gas(nb) {
                    let r = self.liquid_p_ref(nb, rho);
                    sources.push((i, nb, r));
                    min_ref = min_ref.min(r);
                    targets += 1;
                } else if self.is_hole(nb) {
                    min_ref = min_ref.min(self.target_p_ref(nb, rho));
                    targets += 1;
                }
            }
        }
        if sources.is_empty() || targets < 2 {
            return false;
        }
        let threshold = 1.5 * rho * g * cs;
        sources.sort_by(|a, b| b.2.total_cmp(&a.2));
        if sources[0].2 - min_ref <= threshold {
            return false;
        }
        // Źródła od najmocniej pchającego: skierowane przeszukiwanie od
        // komórki cieczy przy źródle do najsłabszego osiągalnego celu. Źródło
        // leżące w części już przeszukanej (ta sama część układu za zaworami)
        // jest pomijane — kolejne próby sprawdzają inne odcinki.
        let mut covered: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut tried = 0;
        for &(src_liq, _src_gas, src_ref) in &sources {
            if src_ref - min_ref <= threshold || tried >= 8 {
                break;
            }
            if covered.contains(&src_liq) {
                continue;
            }
            tried += 1;
            let (best, visited) = self.liquid_best_target(src_liq, liquid, rho);
            if let Some((dst_gas, extra)) = best {
                let d_ref = self.target_p_ref(dst_gas, rho);
                if src_ref - d_ref > threshold + extra {
                    self.move_liquid_cell(src_liq, dst_gas);
                    return true;
                }
            }
            covered.extend(visited);
        }
        false
    }

    /// Skierowane BFS od komórki cieczy `from`: najsłabszy (najniższe p_ref)
    /// osiągalny cel gazowy. Zwraca (cel, dodatkowy próg — otwarcie zaworów
    /// zwrotnych na drodze).
    fn liquid_best_target(&self, from: usize, liquid: Material, rho: f64) -> (Option<(usize, f64)>, Vec<usize>) {
        let mut seen = std::collections::HashMap::new();
        let mut q = VecDeque::new();
        seen.insert(from, false);
        q.push_back(from);
        let mut best: Option<(usize, f64, bool)> = None;
        while let Some(i) = q.pop_front() {
            let via_check = seen[&i];
            for (nb, dx, dy) in self.neighbors4(i) {
                if !self.liquid_step_allowed(i, nb, dx, dy) {
                    continue;
                }
                // Cel: gaz przy cieczy (nie przy samym zaworze — ciecz wpływa
                // do gazu z komórki cieczy albo z wylotu zaworu).
                if nb != from && self.liquid_target(nb) {
                    let r = self.target_p_ref(nb, rho);
                    if best.is_none_or(|(_, br, _)| r < br) {
                        best = Some((nb, r, via_check));
                    }
                    continue;
                }
                if seen.contains_key(&nb) || !self.liquid_passable(nb, liquid) {
                    continue;
                }
                let check = via_check || matches!(self.material[nb], Material::CheckValve | Material::CheckValveOpen);
                seen.insert(nb, check);
                q.push_back(nb);
                if seen.len() > MAX_REGION_CELLS {
                    break;
                }
            }
        }
        let best = best.map(|(t, _, via)| (t, if via { super::check_valves::CHECK_VALVE_CRACK_PA as f64 } else { 0.0 }));
        (best, seen.into_keys().collect())
    }

    /// Ciecz z komórki `liq` do komórki gazu `gas`; gaz celu trafia na
    /// miejsce cieczy (bąbel). Obie komórki budzone, ścianki celu zerowane.
    fn move_liquid_cell(&mut self, liq: usize, gas: usize) {
        let (lx, ly) = ((liq % self.width) as isize, (liq / self.width) as isize);
        let (gx, gy) = ((gas % self.width) as isize, (gas / self.width) as isize);
        if self.is_hole(gas) {
            // Dziura zalana cieczą; na miejscu źródła (przy gazie) — gaz.
            self.material[gas] = self.material[liq];
            self.temperature[gas] = self.temperature[liq];
            self.fuel_fraction[gas] = self.fuel_fraction[liq];
            self.composition[gas] = self.composition[liq];
            self.material[liq] = Material::Empty;
            self.fuel_fraction[liq] = 0.0;
            self.composition[liq] = crate::materials::composition::EMPTY_COMPOSITION;
            self.gas[liq] = species::NO_GAS;
        } else {
            self.swap_all(lx, ly, gx, gy);
        }
        self.set_cell_face_velocity(gx as usize, gy as usize, 0.0, 0.0);
        self.phi_prev[liq] = 1.0 - self.body_fraction[liq];
        // Miejsce zwolnione przez ciecz wypełnia gaz z sąsiedztwa (rozpręża
        // się), a nie przeniesiona pustka — próżnia obok gazu pod ciśnieniem
        // dawała w solverze gwałtowny napływ z przestrzeleniem.
        // Gaz dobierany z kilkunastu najbliższych komórek (nie tylko z
        // sąsiadów — ci dostawali chwilowe podciśnienie przy bryłach).
        let near = self.gas_neighbourhood(liq, SPREAD_CELLS);
        if !near.is_empty() {
            let rho_ref = near.iter().map(|&n| self.cell_gas_density(n)).sum::<f64>() / near.len() as f64;
            let have = species::total_density(&self.gas[liq]);
            if rho_ref > have {
                if have <= 0.0 {
                    self.temperature[liq] = self.temperature[near[0]];
                }
                let stored: f64 = near.iter().map(|&n| species::total_density(&self.gas[n])).sum();
                if stored > 0.0 {
                    let frac = ((rho_ref - have) / stored).min(0.5) as f32;
                    for &n in &near {
                        self.move_gas(n, liq, frac);
                        self.pressure[n] = self.cell_gas_pressure(n) as f32;
                    }
                }
            }
            self.pressure[liq] = self.cell_gas_pressure(liq) as f32;
            self.pressure_solved[liq] = self.pressure[liq];
        }
        self.wake_cell(lx as usize, ly as usize);
        self.wake_cell(gx as usize, gy as usize);
    }

    /// Próżnia obok gazu: komórka gazu (prawie) bez masy, której otwarci
    /// sąsiedzi mają zwykłą gęstość — zostaje po cieczy i bryłach
    /// (odsłonięcia, zamiany komórek). Dla solvera to skok ciśnienia do zera,
    /// a gwałtowny napływ przestrzeliwał (pojedyncze komórki ~40 kg/m³,
    /// dziesiątki MPa). Naprawdę gaz wypełnia ją od razu, więc dostaje gaz z
    /// kilkunastu najbliższych komórek (gęstość otoczenia × objętość otwarta).
    pub(super) fn fill_vacuum_cells(&mut self) {
        let n = self.width * self.height;
        // Kandydaci (prawie pusta komórka gazu) szukani równolegle — w
        // typowej scenie nie ma żadnego, a pełny przegląd kosztował ~1 ms
        // na podkrok. Warunek sprawdzany ponownie niżej, na bieżącym stanie.
        let me = &*self;
        // Gęstość (NaN — komórka zamknięta dla gazu) raz na komórkę.
        let dens: Vec<f64> = (0..n).into_par_iter().map(|i| if me.gas_open(i) { species::total_density(&me.gas[i]) } else { f64::NAN }).collect();
        let is_vacuum = |i: usize| -> bool {
            if dens[i].is_nan() || !me.process_mask[i] {
                return false;
            }
            let have = dens[i];
            let phi = me.cell_phi(i) as f64;
            let (mut sum, mut cnt) = (0.0f64, 0usize);
            for (nb, _, _) in me.neighbors4(i) {
                if !dens[nb].is_nan() {
                    sum += dens[nb] / me.cell_phi(nb) as f64;
                    cnt += 1;
                }
            }
            cnt > 0 && have < 0.05 * phi * sum / cnt as f64
        };
        let candidates: Vec<usize> = (0..n).into_par_iter().filter(|&i| is_vacuum(i)).collect();
        for i in candidates {
            if !self.gas_open(i) {
                continue;
            }
            let have = species::total_density(&self.gas[i]);
            let phi = self.cell_phi(i) as f64;
            let (mut sum, mut cnt) = (0.0f64, 0usize);
            for (nb, _, _) in self.neighbors4(i) {
                if self.gas_open(nb) {
                    sum += species::total_density(&self.gas[nb]) / self.cell_phi(nb) as f64;
                    cnt += 1;
                }
            }
            if cnt == 0 || have >= 0.05 * phi * sum / cnt as f64 {
                continue;
            }
            // Przy bryle podciśnienie jest fizyczne (ssanie tłoka — solver
            // liczy je ze zmiany objętości φ − φ_prev); napełnianie gazem
            // przeciekającym przez komórki przecięte osłabiało pompy.
            if self.body_fraction[i] > 0.0 || self.neighbors4(i).any(|(nb, _, _)| self.body_fraction[nb] > 0.0) {
                continue;
            }
            let near = self.gas_neighbourhood(i, SPREAD_CELLS);
            if near.is_empty() {
                continue;
            }
            let rho_ref = near.iter().map(|&k| species::total_density(&self.gas[k]) / self.cell_phi(k) as f64).sum::<f64>() / near.len() as f64;
            let stored: f64 = near.iter().map(|&k| species::total_density(&self.gas[k])).sum();
            if stored <= 0.0 {
                continue;
            }
            if have <= 0.0 {
                self.temperature[i] = self.temperature[near[0]];
            }
            let frac = ((rho_ref * phi - have) / stored).clamp(0.0, 0.5) as f32;
            for &k in &near {
                self.move_gas(k, i, frac);
                self.pressure[k] = self.cell_gas_pressure(k) as f32;
            }
            self.phi_prev[i] = self.cell_phi(i);
            self.pressure[i] = self.cell_gas_pressure(i) as f32;
            self.pressure_solved[i] = self.pressure[i];
        }
    }

    /// Gaz z komórki zalewanej cieczą do jednego sąsiada najlepiej
    /// połączonego z resztą gazu (najwięcej otwartych sąsiadów; remis — w
    /// górę). Zwraca false, gdy gaz nie ma ujścia (komórka nie może być celem).
    pub(super) fn push_gas_out(&mut self, t: usize) -> bool {
        if self.gas_outlet(t).is_none() {
            return false;
        }
        // Rozłożony po najbliższym otoczeniu gazu: wepchnięty do jednego
        // sąsiada dawał przy bryle chwilowe ~2 bar (kopnięcia siły).
        let near = self.gas_neighbourhood(t, SPREAD_CELLS);
        let k = near.len();
        for (c, &n) in near.iter().enumerate() {
            let rem = 1.0 - c as f32 / k as f32;
            self.move_gas(t, n, (1.0 / k as f32 / rem.max(1e-6)).min(1.0));
        }
        self.gas[t] = species::NO_GAS;
        // Ciśnienie od razu (nie dopiero po kroku gazu): kolejne wypierania w
        // tym samym podkroku widzą sprężoną kieszeń i wybierają inny cel —
        // inaczej mała kieszeń zapadała się do jednej komórki (dziesiątki bar).
        for &n in &near {
            self.pressure[n] = self.cell_gas_pressure(n) as f32;
        }
        true
    }

    /// Do `max` najbliższych komórek gazu połączonych z komórką `t` (BFS po
    /// otwartym gazie, bez komórek pod bryłą i zaworów; bez samej `t`).
    fn gas_neighbourhood(&self, t: usize, max: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut q = VecDeque::new();
        seen.insert(t);
        q.push_back(t);
        while let Some(c) = q.pop_front() {
            for (nb, _, _) in self.neighbors4(c) {
                if seen.contains(&nb) || !self.gas_open(nb) || self.cell_body_masked(nb) || is_valve_cell(self.material[nb]) {
                    continue;
                }
                seen.insert(nb);
                out.push(nb);
                if out.len() >= max {
                    return out;
                }
                q.push_back(nb);
            }
        }
        out
    }

    fn gas_outlet(&self, t: usize) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (nb, _dx, dy) in self.neighbors4(t) {
            if !self.gas_open(nb) || self.cell_body_masked(nb) || is_valve_cell(self.material[nb]) {
                continue;
            }
            let conn = self.neighbors4(nb).filter(|&(m, _, _)| m != t && self.gas_open(m)).count() * 2 + usize::from(dy < 0);
            if best.is_none_or(|(_, c)| conn > c) {
                best = Some((nb, conn));
            }
        }
        best.map(|(n, _)| n)
    }

    /// Bryła zajęła komórkę cieczy `i`: ciecz przesuwa się (przez ciecz i
    /// zawory, zgodnie z ich kierunkiem) do dziury — najpierw z tego samego
    /// ruchu (`holes`, opływ) — a gdy żadnej nie ma w zasięgu, do najbliższego
    /// gazu z ujściem. Komórka staje się pustką (`BodyVoid`). Zwraca false przy
    /// blokadzie hydraulicznej (ciecz zostaje pod bryłą).
    pub(super) fn displace_liquid_from(&mut self, i: usize, holes: &mut std::collections::HashSet<usize>) -> bool {
        let liquid = self.material[i];
        let rho = properties(liquid).density as f64;
        let mut seen = std::collections::HashSet::new();
        let mut q = VecDeque::new();
        seen.insert(i);
        q.push_back(i);
        let (mut hole_any, mut gas_t) = (None, None);
        let mut target = None;
        'bfs: while let Some(c) = q.pop_front() {
            for (nb, dx, dy) in self.neighbors4(c) {
                if !self.liquid_step_allowed(c, nb, dx, dy) || seen.contains(&nb) {
                    continue;
                }
                if self.is_hole(nb) {
                    if holes.contains(&nb) {
                        target = Some(nb);
                        break 'bfs;
                    }
                    hole_any.get_or_insert(nb);
                    continue;
                }
                if self.liquid_target_gas(nb) {
                    // Ciecz idzie tam, gdzie najłatwiej: najniższe p_ref
                    // (swobodne lustro), a nie do najbliższego gazu — mała
                    // kieszeń uwięziona przy bryle byłaby sprężana bez końca.
                    let r = self.liquid_p_ref(nb, rho);
                    if gas_t.is_none_or(|(_, br)| r < br) && self.gas_outlet(nb).is_some() {
                        gas_t = Some((nb, r));
                    }
                    continue;
                }
                if !(self.liquid_passable(nb, liquid) || self.material[nb] == liquid) {
                    continue;
                }
                seen.insert(nb);
                q.push_back(nb);
                if seen.len() > MAX_REGION_CELLS {
                    break 'bfs;
                }
            }
        }
        let Some(t) = target.or(hole_any).or(gas_t.map(|(n, _)| n)) else { return false };
        holes.remove(&t);
        let (tx, ty) = (t % self.width, t / self.width);
        if !self.is_hole(t) && !self.push_gas_out(t) {
            return false;
        }
        self.material[t] = liquid;
        self.temperature[t] = self.temperature[i];
        self.fuel_fraction[t] = self.fuel_fraction[i];
        self.composition[t] = self.composition[i];
        self.gas[t] = species::NO_GAS;
        self.pressure[t] = 0.0;
        self.pressure_solved[t] = 0.0;
        self.set_cell_face_velocity(tx, ty, 0.0, 0.0);
        self.wake_cell(tx, ty);
        self.material[i] = Material::BodyVoid;
        self.fuel_fraction[i] = 0.0;
        self.composition[i] = crate::materials::composition::EMPTY_COMPOSITION;
        self.gas[i] = species::NO_GAS;
        self.pressure[i] = 0.0;
        self.pressure_solved[i] = 0.0;
        self.wake_cell(i % self.width, i / self.width);
        true
    }

    /// Dziura `h` za bryłą od razu zalewana cieczą z najbliższej swobodnej
    /// powierzchni połączonej cieczą (woda wpływa za wynurzającym się ciałem,
    /// lustro opada). Zwraca false, gdy ciecz nie ma dojścia — wtedy to
    /// prawdziwa pustka (kawitacja, ssanie tłoka).
    pub(super) fn fill_hole_from_surface(&mut self, h: usize) -> bool {
        let Some(liquid) = self.neighbors4(h).map(|(n, _, _)| self.material[n]).find(|&m| is_liquid(m)) else { return false };
        let rho = properties(liquid).density as f64;
        let mut seen = std::collections::HashSet::new();
        let mut q = VecDeque::new();
        seen.insert(h);
        q.push_back(h);
        let mut source = None;
        'bfs: while let Some(c) = q.pop_front() {
            for (nb, dx, dy) in self.neighbors4(c) {
                // Ciecz płynie nb → c (wstecz po kierunku przeszukiwania).
                if seen.contains(&nb) || !self.liquid_step_allowed(nb, c, -dx, -dy) || !self.liquid_passable(nb, liquid) {
                    continue;
                }
                seen.insert(nb);
                if self.material[nb] == liquid {
                    // Źródło: ciecz przy gazie (jej miejsce zajmie gaz), która
                    // pcha mocniej niż pustka ssie.
                    let gas = self.neighbors4(nb).map(|(g, _, _)| g).find(|&g| self.liquid_target_gas(g));
                    if let Some(g) = gas {
                        if self.liquid_p_ref(g, rho) > self.target_p_ref(h, rho) {
                            source = Some(nb);
                            break 'bfs;
                        }
                    }
                }
                q.push_back(nb);
                if seen.len() > MAX_REGION_CELLS {
                    break 'bfs;
                }
            }
        }
        let Some(src) = source else { return false };
        self.move_liquid_cell(src, h);
        true
    }

    /// Hydrostatyka: p_ref każdego zbiornika i ciśnienie gazu nad nim
    /// (mediany granic z gazem, granice przy bryłach pomijane, jeśli są
    /// inne — przy poruszającej się bryle gaz ma chwilowe skoki), a dla
    /// każdej bryły dotykającej cieczy: (p_ref, gęstość, p gazu) tej cieczy —
    /// pustki pod bryłą dostają ciśnienie otaczającej cieczy.
    pub(super) fn refresh_liquid_refs(&mut self) -> Vec<(Material, Vec<usize>)> {
        let n = self.width * self.height;
        if self.liquid_ref.len() != n {
            self.liquid_ref = vec![f32::NAN; n];
            self.liquid_gas_p = vec![f32::NAN; n];
        }
        for v in self.liquid_ref.iter_mut() {
            *v = f32::NAN;
        }
        let regions = self.liquid_regions();
        // Poziom cieczy tylko z granic z dużymi obszarami gazu: mała kieszeń
        // przy bryle (sprężana albo rozprężana przez ruch bryły) dawała
        // grupie wody ciśnienie rzędu 10–40 bar.
        // Bryły mokre w poprzednim odświeżeniu (suche — np. tłoki silników w
        // samym gazie — bez kosztu przeszukiwania).
        let wet: Vec<usize> = (0..self.rotating_bodies.len()).filter(|&b| self.body_liquid.get(b).is_some_and(|l| l.0.is_finite())).collect();
        let pockets = if wet.is_empty() { vec![0u8; n] } else { self.small_gas_pockets(&wet) };
        // Hydrostatyka tylko dla cieczy podpartej: komórka cieczy z gazem
        // pod spodem spada (strumień z rynny), więc nie należy do lustra
        // zbiornika, a jej boki zawyżały medianę p_ref wody w czerpaku, na
        // który spada. Zbiornik dzielony na grupy połączone bez takich komórek.
        let mut in_region = vec![false; n];
        let mut done = vec![false; n];
        for (liquid, region) in &regions {
            let rho = properties(*liquid).density as f64;
            let falling = |g: &Self, i: usize| g.material[i] == *liquid && i + g.width < n && g.liquid_target_gas(i + g.width);
            for &i in region {
                in_region[i] = true;
            }
            for &start in region {
                if done[start] || falling(self, start) {
                    continue;
                }
                let mut group = vec![start];
                done[start] = true;
                let mut k = 0;
                while k < group.len() {
                    let c = group[k];
                    k += 1;
                    for (nb, _, _) in self.neighbors4(c) {
                        if in_region[nb] && !done[nb] && !falling(self, nb) {
                            done[nb] = true;
                            group.push(nb);
                        }
                    }
                }
                // Granice w trzech klasach: z dala od brył, przy bryle w
                // komórce czystej, w komórce przeciętej przez bryłę (tam gaz
                // bywa chwilowo ściśnięty) — brana pierwsza niepusta.
                let mut tiers: [(Vec<f64>, Vec<f64>); 3] = Default::default();
                for &i in &group {
                    if self.material[i] != *liquid {
                        continue;
                    }
                    for (nb, _, _) in self.neighbors4(i) {
                        if self.liquid_target_gas(nb) && pockets[nb] != 2 {
                            let tier = if self.body_fraction[nb] > 0.0 {
                                2
                            } else if self.neighbors4(nb).any(|(m, _, _)| self.body_fraction[m] > 0.0) {
                                1
                            } else {
                                0
                            };
                            tiers[tier].0.push(self.liquid_p_ref(nb, rho));
                            tiers[tier].1.push(self.pressure[nb] as f64);
                        }
                    }
                }
                let k = (0..3).find(|&k| !tiers[k].0.is_empty()).unwrap_or(0);
                let (mut refs, mut gas_p) = std::mem::take(&mut tiers[k]);
                let median = |v: &mut Vec<f64>| -> f32 {
                    if v.is_empty() {
                        return f32::NAN;
                    }
                    let mid = v.len() / 2;
                    v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                    v[mid] as f32
                };
                let (r, pg) = (median(&mut refs), median(&mut gas_p));
                for &i in &group {
                    self.liquid_ref[i] = r;
                    self.liquid_gas_p[i] = pg;
                }
            }
            for &i in region {
                in_region[i] = false;
            }
        }
        let nb_bodies = self.rotating_bodies.len();
        let mut acc = vec![(0.0f64, 0.0f64, 0.0f64, 0usize); nb_bodies];
        for k in 0..self.body_cells_touched.len() {
            let i = self.body_cells_touched[k];
            let b = self.body_owner[i];
            if !self.rotating_body_mask[i] || b < 0 || b as usize >= nb_bodies {
                continue;
            }
            for (nb, _, _) in self.neighbors4(i) {
                let m = self.material[nb];
                if is_liquid(m) && !self.cell_body_masked(nb) && self.liquid_ref[nb].is_finite() {
                    let a = &mut acc[b as usize];
                    a.0 += self.liquid_ref[nb] as f64;
                    a.1 += properties(m).density as f64;
                    a.2 += self.liquid_gas_p[nb] as f64;
                    a.3 += 1;
                }
            }
        }
        self.body_liquid = acc
            .iter()
            .map(|&(r, rho, pg, c)| if c > 0 { ((r / c as f64) as f32, (rho / c as f64) as f32, (pg / c as f64) as f32) } else { (f32::NAN, 0.0, 0.0) })
            .collect();
        regions
    }
}
