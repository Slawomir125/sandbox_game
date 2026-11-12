//! Przepływ cieczy napędzany ciśnieniem.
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

fn is_valve_cell(m: Material) -> bool {
    matches!(m, Material::ValveOpen | Material::CheckValve | Material::CheckValveOpen)
}

impl Grid {
    fn cell_body_masked(&self, i: usize) -> bool {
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

    fn neighbors4(&self, i: usize) -> impl Iterator<Item = (usize, isize, isize)> + '_ {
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
        for (liquid, region) in self.liquid_regions() {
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
        for &i in region {
            if self.material[i] != liquid {
                continue;
            }
            for (nb, _, _) in self.neighbors4(i) {
                if self.liquid_target_gas(nb) {
                    let r = self.liquid_p_ref(nb, rho);
                    sources.push((i, nb, r));
                    min_ref = min_ref.min(r);
                }
            }
        }
        if sources.len() < 2 {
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
                let d_ref = self.liquid_p_ref(dst_gas, rho);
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
                if nb != from && self.liquid_target_gas(nb) {
                    let r = self.liquid_p_ref(nb, rho);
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
        self.swap_all(lx, ly, gx, gy);
        self.set_cell_face_velocity(gx as usize, gy as usize, 0.0, 0.0);
        self.phi_prev[liq] = 1.0 - self.body_fraction[liq];
        // Miejsce zwolnione przez ciecz wypełnia gaz z sąsiedztwa (rozpręża
        // się), a nie przeniesiona pustka — próżnia obok gazu pod ciśnieniem
        // dawała w solverze gwałtowny napływ z przestrzeleniem.
        let nbs: Vec<usize> = self.neighbors4(liq).map(|(n, _, _)| n).filter(|&n| self.gas_open(n) && !self.cell_body_masked(n) && !is_valve_cell(self.material[n])).collect();
        if !nbs.is_empty() {
            let rho_ref = nbs.iter().map(|&n| self.cell_gas_density(n)).sum::<f64>() / nbs.len() as f64;
            let have = species::total_density(&self.gas[liq]);
            if rho_ref > have {
                if have <= 0.0 {
                    self.temperature[liq] = self.temperature[nbs[0]];
                }
                let _ = self.exchange_with_open_neighbors(liq, rho_ref - have);
            }
            self.pressure[liq] = self.cell_gas_pressure(liq) as f32;
            self.pressure_solved[liq] = self.pressure[liq];
        }
        self.wake_cell(lx as usize, ly as usize);
        self.wake_cell(gx as usize, gy as usize);
    }
}
