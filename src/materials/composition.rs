//! Skład mieszaniny cieczy woda/etanol (udziały MASOWE) w komórce cieczy.
//! Fizyka parowania, wrzenia i destylacji (Raoult + Antoine) jest w
//! `simulation::species` i `world::grid::phase`; ten moduł trzyma tylko
//! format składu i dane do wyświetlania.

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum SubstanceId {
    Water,
    Ethanol,
}

#[derive(Clone, Copy, Debug)]
pub struct SubstanceProps {
    pub base_color_liquid: [u8; 4],
}

/// Kolory cieczy do wyświetlania mieszanin.
pub fn substance_properties(s: SubstanceId) -> SubstanceProps {
    match s {
        SubstanceId::Water => SubstanceProps {
            base_color_liquid: [66, 135, 245, 210],
        },
        SubstanceId::Ethanol => SubstanceProps {
            base_color_liquid: [205, 175, 250, 200], // odcień w stronę fioletu — odróżnialne od czystej wody
        },
    }
}

/// Spec. sekcja 2: "sparse list (max ~6 wpisów)". Tu 4 — z zapasem ponad
/// obecne 2 realne substancje (Water/Ethanol), bez sztucznego dobijania do 6.
pub const MAX_COMPONENTS: usize = 4;
pub type Composition = [Option<(SubstanceId, f32)>; MAX_COMPONENTS];
pub const EMPTY_COMPOSITION: Composition = [None; MAX_COMPONENTS];

pub fn pure(s: SubstanceId) -> Composition {
    let mut c = EMPTY_COMPOSITION;
    c[0] = Some((s, 1.0));
    c
}

pub fn binary_mix(a: SubstanceId, fraction_a: f32, b: SubstanceId) -> Composition {
    let mut c = EMPTY_COMPOSITION;
    c[0] = Some((a, fraction_a));
    c[1] = Some((b, 1.0 - fraction_a));
    c
}

/// Proste liniowe mieszanie kolorów ważone ułamkiem masowym — czysto
/// wizualne, żeby gracz WIDZIAŁ, że pula cieczy zmienia skład w miarę
/// odparowywania bardziej lotnego składnika.
pub fn weighted_liquid_color(composition: &Composition) -> [u8; 4] {
    let mut r = 0.0f32;
    let mut g = 0.0f32;
    let mut b = 0.0f32;
    let mut a = 0.0f32;
    for (s, frac) in composition.iter().filter_map(|e| *e) {
        let c = substance_properties(s).base_color_liquid;
        r += frac * c[0] as f32;
        g += frac * c[1] as f32;
        b += frac * c[2] as f32;
        a += frac * c[3] as f32;
    }
    [r as u8, g as u8, b as u8, a as u8]
}
