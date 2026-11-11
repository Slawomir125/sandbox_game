//! Model spalania paliw stałych/ciekłych z tlenem z gazu (specyfikacja,
//! sekcja 6). Tlen pobierany z gatunku O₂ sąsiednich komórek gazu, produkty
//! (CO₂ + H₂O) oddawane z powrotem jako masa gazu — bilans masy zamknięty.

/// Objętość jednej komórki, przyjęta jako sześcian o boku CELL_SIZE_M — to
/// jedyny sposób, żeby nadać bezwzględny sens masie paliwa/tlenu w symulacji
/// 2D (przy czystej dyfuzji temperatury głębia się skracała z równania i nie
/// była potrzebna; tutaj, przy bilansie masy, już jest).
pub const CELL_VOLUME_M3: f32 = {
    let s = super::heat::CELL_SIZE_M;
    s * s * s
};

use crate::materials::Material;

/// Udział masowy CO₂ w produktach spalania (reszta to H₂O), ze stechiometrii:
/// celuloza C₆H₁₀O₅ + 6O₂ → 6CO₂ + 5H₂O (264:90), izooktan C₈H₁₈ → 8CO₂ +
/// 9H₂O (352:162), węgiel C → CO₂, polietylen (CH₂)ₙ → CO₂ + H₂O (44:18).
pub fn co2_mass_fraction_of_products(fuel: Material) -> f32 {
    match fuel {
        Material::Wood => 264.0 / 354.0,
        Material::Gasoline => 352.0 / 514.0,
        Material::Coal => 1.0,
        Material::PlasticPipe => 44.0 / 62.0,
        _ => 0.75,
    }
}

/// Promień (w komórkach), z jakiego płonąca komórka "zasysa" tlen —
/// poprzednio tylko 1 (bezpośredni sąsiad). Realny płomień pobiera powietrze
/// z obszaru wokół siebie (entrainment), nie z pojedynczego punktu kontaktu;
/// przy promieniu 1 gęsty, pionowy słup gorącego/zubożonego w tlen gazu nad
/// paliwem potrafił otoczyć WSZYSTKICH 4 bezpośrednich sąsiadów jednocześnie,
/// dusząc płomień mimo świeżego powietrza tuż obok (2 komórki dalej).
pub const O2_INTAKE_RADIUS_CELLS: i32 = 2;

/// Płomień gaśnie poniżej ok. 70% stężenia otoczenia — realne płomienie gasną
/// zwykle w okolicach 15% O2 objętościowo, przy 21% otoczenia to ~71%.
pub const OXYGEN_EXTINGUISH_FRACTION: f32 = 0.7;

/// Udział ciepła spalania paliwa stałego/ciekłego oddawany do gazu (płomień
/// nad powierzchnią). Reszta grzeje samo paliwo. Rząd wielkości z bilansów
/// pożarów: ~2/3 energii unosi konwekcja, ~1/3 to promieniowanie i
/// przewodzenie z powrotem do paliwa.
pub const FLAME_HEAT_FRACTION_TO_GAS: f32 = 0.7;

/// Najszybszy czas, w jakim może spłonąć jedna komórka drewna PRZY NIEOGRANICZONYM
/// tlenie — ograniczenie kinetyczne reakcji, niezależne od dostępności utleniacza.
pub const KINETIC_MAX_BURN_SECONDS: f32 = 5.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_volume_matches_cell_size_cubed() {
        let expected = super::super::heat::CELL_SIZE_M.powi(3);
        assert!((CELL_VOLUME_M3 - expected).abs() < 1e-9);
    }
}
