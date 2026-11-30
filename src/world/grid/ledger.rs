//! Bilans materii gazu: masa, mole cząsteczek i mole atomów (C, H, O, N).
//!
//! W piaskownicy ilość materii zmienia tylko gracz; reakcje zachowują
//! pierwiastki (liczba moli cząsteczek zmienia się wg stechiometrii), a
//! ciecze i ciała stałe stają się gazem wyłącznie kosztem własnej masy.
//! `StageAudit` (diagnostyka, domyślnie wyłączony) przypisuje każdą zmianę
//! bilansu gazu do etapu ticku — etap bez reakcji i przemian faz o
//! niezerowym dryfie to przeciek.

use super::*;

/// Atomy (C, H, O, N) w cząsteczce gatunku (opary i mgły paliw jak ich
/// surogaty: C₈H₁₈, C₁₂H₂₆, C₂H₅OH; sadza jako C).
pub(crate) fn species_atoms(s: Species) -> [f64; 4] {
    match s {
        Species::N2 => [0.0, 0.0, 0.0, 2.0],
        Species::O2 => [0.0, 0.0, 2.0, 0.0],
        Species::H2O | Species::WaterMist => [0.0, 2.0, 1.0, 0.0],
        Species::CO2 => [1.0, 0.0, 2.0, 0.0],
        Species::Gasoline | Species::GasolineMist => [8.0, 18.0, 0.0, 0.0],
        Species::Diesel | Species::DieselMist => [12.0, 26.0, 0.0, 0.0],
        Species::Ethanol | Species::EthanolMist => [2.0, 6.0, 1.0, 0.0],
        Species::Soot => [1.0, 0.0, 0.0, 0.0],
    }
}

/// Mole atomów C, H, O, N na m³ w stanie gazu.
pub(crate) fn element_moles(g: &GasState) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for s in species::ALL_SPECIES {
        let n = g[s as usize] as f64 / species::props(s).molar_mass;
        for (o, a) in out.iter_mut().zip(species_atoms(s)) {
            *o += n * a;
        }
    }
    out
}

/// Zawartość gazu w całym świecie (`gas` to masa na pełną objętość
/// komórki, więc suma nie zależy od zajęcia przez bryły).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MatterLedger {
    /// Masa gazu [kg].
    pub gas_kg: f64,
    /// Mole cząsteczek gazu (bez cząstek: mgieł i sadzy).
    pub gas_mol: f64,
    /// Mole atomów C, H, O, N.
    pub elements: [f64; 4],
}

impl MatterLedger {
    fn of_cell(g: &GasState) -> Self {
        let v = combustion::CELL_VOLUME_M3 as f64;
        Self {
            gas_kg: species::total_density(g) * v,
            gas_mol: species::molar_concentration(g) * v,
            elements: element_moles(g).map(|e| e * v),
        }
    }

    fn plus(self, o: Self) -> Self {
        Self {
            gas_kg: self.gas_kg + o.gas_kg,
            gas_mol: self.gas_mol + o.gas_mol,
            elements: std::array::from_fn(|k| self.elements[k] + o.elements[k]),
        }
    }

    fn minus(self, o: Self) -> Self {
        self.plus(Self { gas_kg: -o.gas_kg, gas_mol: -o.gas_mol, elements: o.elements.map(|e| -e) })
    }
}

/// Etapy ticku rozróżniane przez audyt (kolejność jak w `Grid::step`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Vacuum,
    Combustion,
    Transport,
    Diffusion,
    Bodies,
    Automation,
    Sanitize,
    Phase,
    Falling,
    Liquid,
    Solids,
}

/// Skumulowana zmiana bilansu gazu per etap (diagnostyka; kosztuje pełny
/// przegląd świata po każdym etapie, więc tylko w testach i pomiarach).
#[derive(Clone, Debug, Default)]
pub(crate) struct StageAudit {
    last: MatterLedger,
    /// Na etap: suma zmian ze znakiem i suma wartości bezwzględnych masy [kg].
    drift: Vec<(Stage, MatterLedger, f64)>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl StageAudit {
    /// Tabela do wydruku w testach diagnostycznych.
    pub fn report(&self) -> String {
        let mut s = String::from("stage        Δkg          |Δkg|        Δmol         ΔC           ΔH           ΔO           ΔN\n");
        for (stage, d, abs) in &self.drift {
            s += &format!(
                "{:<12} {:+.5e} {:.5e} {:+.5e} {:+.5e} {:+.5e} {:+.5e} {:+.5e}\n",
                format!("{stage:?}"), d.gas_kg, abs, d.gas_mol, d.elements[0], d.elements[1], d.elements[2], d.elements[3]
            );
        }
        s
    }
}

impl Grid {
    /// Bilans gazu w całym świecie.
    pub(crate) fn matter_ledger(&self) -> MatterLedger {
        self.gas.par_iter().map(MatterLedger::of_cell).reduce(MatterLedger::default, MatterLedger::plus)
    }

    /// Włącza audyt etapów (od bieżącego stanu).
    #[allow(dead_code)]
    pub(crate) fn enable_stage_audit(&mut self) {
        self.audit = Some(Box::new(StageAudit { last: self.matter_ledger(), drift: Vec::new() }));
    }

    /// Przypisuje zmianę bilansu od poprzedniego wywołania etapowi `stage`.
    /// Bez audytu — nic (jeden test `Option`).
    #[inline]
    pub(super) fn audit_stage(&mut self, stage: Stage) {
        if self.audit.is_none() {
            return;
        }
        let now = self.matter_ledger();
        let audit = self.audit.as_mut().unwrap();
        let d = now.minus(audit.last);
        audit.last = now;
        match audit.drift.iter_mut().find(|(s, ..)| *s == stage) {
            Some(entry) => {
                entry.1 = entry.1.plus(d);
                entry.2 += d.gas_kg.abs();
            }
            None => audit.drift.push((stage, d, d.gas_kg.abs())),
        }
    }
}
