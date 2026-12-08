//! Gas matter ledger: mass, moles of molecules and moles of atoms (C, H, O, N).
//!
//! In the sandbox only the player changes the amount of matter; reactions
//! conserve elements (moles of molecules change by stoichiometry), and liquids
//! and solids become gas only at the cost of their own mass.
//! `StageAudit` (diagnostics, off by default) attributes every change of the gas
//! ledger to a tick stage; a stage with no reactions or phase changes and a
//! non-zero drift is a leak.

use super::*;

/// Atoms (C, H, O, N) in a molecule of the species (fuel vapours and mists as
/// their surrogates: C₈H₁₈, C₁₂H₂₆, C₂H₅OH; soot as C).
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

/// Moles of C, H, O, N atoms per m³ in the gas state.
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

/// Gas content of the whole world (`gas` is mass per full cell volume, so the
/// sum does not depend on occupancy by bodies).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MatterLedger {
    /// Masa gazu [kg].
    pub gas_kg: f64,
    /// Moles of gas molecules (excluding particles: mists and soot).
    pub gas_mol: f64,
    /// Moles of C, H, O, N atoms.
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

/// Tick stages told apart by the audit (in the order of `Grid::step`).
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

/// Accumulated gas ledger change per stage (diagnostics; costs a full world
/// scan after every stage, so only in tests and measurements).
#[derive(Clone, Debug, Default)]
pub(crate) struct StageAudit {
    last: MatterLedger,
    /// Per stage: signed sum of changes and sum of absolute values of mass [kg].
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
    /// Gas ledger of the whole world.
    pub(crate) fn matter_ledger(&self) -> MatterLedger {
        self.gas.par_iter().map(MatterLedger::of_cell).reduce(MatterLedger::default, MatterLedger::plus)
    }

    /// Turns on the stage audit (from the current state).
    #[allow(dead_code)]
    pub(crate) fn enable_stage_audit(&mut self) {
        self.audit = Some(Box::new(StageAudit { last: self.matter_ledger(), drift: Vec::new() }));
    }

    /// Attributes the ledger change since the previous call to stage `stage`.
    /// Without the audit, nothing (a single `Option` test).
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
