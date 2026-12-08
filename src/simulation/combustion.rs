//! Combustion model of solid/liquid fuels with oxygen from the gas
//! (specification, section 6). Oxygen is taken from the O₂ species of
//! neighbouring gas cells, products (CO₂ + H₂O) are returned as gas mass, so
//! the mass balance is closed.

/// Volume of one cell, taken as a cube of side CELL_SIZE_M. This is the only way
/// to give fuel/oxygen mass an absolute meaning in a 2D simulation (with pure
/// temperature diffusion the depth cancelled out of the equation and was not
/// needed; here, with a mass balance, it is).
pub const CELL_VOLUME_M3: f32 = {
    let s = super::heat::CELL_SIZE_M;
    s * s * s
};

use crate::materials::Material;

/// Mass fraction of CO₂ in the combustion products (the rest is H₂O), from
/// stoichiometry: cellulose C₆H₁₀O₅ + 6O₂ → 6CO₂ + 5H₂O (264:90), isooctane
/// C₈H₁₈ → 8CO₂ + 9H₂O (352:162), carbon C → CO₂, polyethylene (CH₂)ₙ → CO₂ + H₂O (44:18).
pub fn co2_mass_fraction_of_products(fuel: Material) -> f32 {
    match fuel {
        Material::Wood => 264.0 / 354.0,
        Material::Gasoline => 352.0 / 514.0,
        Material::Coal => 1.0,
        Material::PlasticPipe => 44.0 / 62.0,
        _ => 0.75,
    }
}

/// Soot yield [kg/kg of fuel] when solid fuels burn in a diffusion flame
/// (orders of magnitude from SFPE tables: wood ~0.015, polyethylene ~0.06;
/// charcoal/coal burns almost smokeless). Soot makes the flame luminous (it is
/// what radiates: gas emissivity) and it burns out in hot gas with oxygen.
pub fn soot_yield_of_solid(fuel: Material) -> f32 {
    match fuel {
        Material::Wood => 0.015,
        Material::PlasticPipe => 0.06,
        Material::Coal => 0.005,
        _ => 0.01,
    }
}

/// Radius (in cells) from which a burning cell "draws" oxygen; previously only 1
/// (the direct neighbour). A real flame takes air from the area around it
/// (entrainment), not from a single contact point; with radius 1 a dense,
/// vertical column of hot, oxygen-depleted gas above the fuel could surround ALL
/// 4 direct neighbours at once, choking the flame despite fresh air right next
/// to it (2 cells away).
pub const O2_INTAKE_RADIUS_CELLS: i32 = 2;

/// The flame goes out below about 70% of the ambient concentration: real flames
/// usually die around 15% O2 by volume, which at 21% ambient is ~71%.
pub const OXYGEN_EXTINGUISH_FRACTION: f32 = 0.7;

/// Fraction of the heat of solid/liquid fuel combustion given to the gas (the
/// flame above the surface). The rest heats the fuel itself. Order of magnitude
/// from fire energy balances: ~2/3 of the energy is carried away by convection,
/// ~1/3 is radiation and conduction back into the fuel.
pub const FLAME_HEAT_FRACTION_TO_GAS: f32 = 0.7;

/// The fastest time in which one cell of wood can burn WITH UNLIMITED oxygen:
/// the kinetic limit of the reaction, independent of oxidiser availability.
pub const KINETIC_MAX_BURN_SECONDS: f32 = 5.0;

// ── Gas-phase combustion (fuel vapours) ─────────────────────────────────

use super::species::Species;

/// Fuel burnt as vapour in the gas.
#[derive(Clone, Copy, Debug)]
pub struct GasFuel {
    pub vapor: Species,
    /// Westbrook & Dryer (1981) global kinetics:
    /// ω [mol/(cm³·s)] = A·exp(−Eₐ/RT)·[F]ᵃ·[O₂]ᵇ, concentrations in mol/cm³.
    pub wd_a: f64,
    pub wd_ea_j_mol: f64,
    pub wd_fuel_exp: f64,
    pub wd_o2_exp: f64,
    /// Mass stoichiometry per 1 kg of fuel.
    pub o2_per_kg: f64,
    pub co2_per_kg: f64,
    pub h2o_per_kg: f64,
    /// Lower heating value [J/kg] (H₂O as vapour).
    pub lhv: f64,
    /// Fraction of fuel mass turning into soot (instead of CO₂).
    pub soot_yield: f64,
    pub ignition_delay: IgnitionDelay,
}

/// Auto-ignition delay correlation τ(p, T) for the Livengood–Wu integral.
#[derive(Clone, Copy, Debug)]
pub enum IgnitionDelay {
    /// Douaud & Eyzat (1978), gasolines: τ[s] = 0.01768·(ON/100)^3.402·p[atm]^−1.7·exp(3800/T).
    DouaudEyzat { octane: f64 },
    /// Wolfer (1938), diesel fuel: τ[s] = 4.4e-4·p[bar]^−1.19·exp(4650/T).
    Wolfer,
}

impl IgnitionDelay {
    /// Ignition delay [s] at pressure [Pa] and temperature [K].
    pub fn tau(&self, pressure_pa: f64, temperature_k: f64) -> f64 {
        match *self {
            IgnitionDelay::DouaudEyzat { octane } => {
                let p_atm = (pressure_pa / 101_325.0).max(1e-3);
                0.01768 * (octane / 100.0).powf(3.402) * p_atm.powf(-1.7) * (3800.0 / temperature_k).exp()
            }
            IgnitionDelay::Wolfer => {
                let p_bar = (pressure_pa / 1.0e5).max(1e-3);
                4.4e-4 * p_bar.powf(-1.19) * (4650.0 / temperature_k).exp()
            }
        }
    }
}

/// Gaseous fuels: isooctane (gasoline), n-dodecane (diesel fuel), ethanol.
pub const GAS_FUELS: [GasFuel; 3] = [
    // C8H18 + 12.5 O2 → 8 CO2 + 9 H2O
    GasFuel {
        vapor: Species::Gasoline,
        wd_a: 4.6e11, wd_ea_j_mol: 125_520.0, wd_fuel_exp: 0.25, wd_o2_exp: 1.5,
        o2_per_kg: 3.501, co2_per_kg: 3.082, h2o_per_kg: 1.419,
        lhv: 44.3e6, soot_yield: 0.003,
        ignition_delay: IgnitionDelay::DouaudEyzat { octane: 95.0 },
    },
    // C12H26 + 18.5 O2 → 12 CO2 + 13 H2O
    GasFuel {
        vapor: Species::Diesel,
        wd_a: 3.8e11, wd_ea_j_mol: 125_520.0, wd_fuel_exp: 0.25, wd_o2_exp: 1.5,
        o2_per_kg: 3.475, co2_per_kg: 3.100, h2o_per_kg: 1.375,
        lhv: 44.1e6, soot_yield: 0.01,
        ignition_delay: IgnitionDelay::Wolfer,
    },
    // C2H5OH + 3 O2 → 2 CO2 + 3 H2O
    GasFuel {
        vapor: Species::Ethanol,
        wd_a: 1.5e12, wd_ea_j_mol: 125_520.0, wd_fuel_exp: 0.15, wd_o2_exp: 1.6,
        o2_per_kg: 2.084, co2_per_kg: 1.911, h2o_per_kg: 1.173,
        lhv: 26.8e6, soot_yield: 0.0,
        ignition_delay: IgnitionDelay::DouaudEyzat { octane: 108.0 },
    },
];

/// Below this temperature pre-ignition chemistry is negligible and the
/// Livengood–Wu integral does not grow (without this a mixture at room
/// temperature would "ignite" after hours).
pub const AUTOIGNITION_MIN_T_K: f64 = 500.0;
/// Above this temperature the reaction runs regardless of the ignition integral
/// (flame front / spark).
pub const FLAME_REACTION_T_K: f64 = 1000.0;
/// Heat of combustion of soot (carbon → CO₂) [J/kg].
pub const SOOT_LHV: f64 = 32.8e6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diesel_autoignites_much_sooner_than_gasoline_under_compression() {
        // Typical end-of-compression conditions: ~40 bar, 850 K.
        let (p, t) = (40.0e5, 850.0);
        let tau_g = GAS_FUELS[0].ignition_delay.tau(p, t);
        let tau_d = GAS_FUELS[1].ignition_delay.tau(p, t);
        assert!(tau_d < 0.005, "olej napędowy: τ = {tau_d} s");
        assert!(tau_g > 1.5 * tau_d, "benzyna powinna mieć wyraźnie dłuższe opóźnienie: {tau_g} vs {tau_d}");
    }

    #[test]
    fn stoichiometry_conserves_mass() {
        for f in GAS_FUELS {
            let products = f.co2_per_kg + f.h2o_per_kg;
            assert!((1.0 + f.o2_per_kg - products).abs() < 0.01, "{:?}", f.vapor);
        }
    }

    #[test]
    fn cell_volume_matches_cell_size_cubed() {
        let expected = super::super::heat::CELL_SIZE_M.powi(3);
        assert!((CELL_VOLUME_M3 - expected).abs() < 1e-9);
    }
}
