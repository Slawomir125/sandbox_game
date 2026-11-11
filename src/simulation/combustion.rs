//! Model spalania paliwo+tlen (krok 3 roadmapy, specyfikacja sekcja 6):
//! reakcja-dyfuzja, per tick. Tlen dyfunduje jak każdy gaz (tylko przez komórki
//! Empty — ciało stałe/ciecz nie magazynuje gazowego O2 w tym modelu), zbyt
//! niskie stężenie gasi płomień, zużycie paliwa jest proporcjonalne do
//! dostępnego tlenu (ograniczone też kinetyką reakcji — drewno nie spala się
//! natychmiast nawet przy nieograniczonym dopływie powietrza).

/// Objętość jednej komórki, przyjęta jako sześcian o boku CELL_SIZE_M — to
/// jedyny sposób, żeby nadać bezwzględny sens masie paliwa/tlenu w symulacji
/// 2D (przy czystej dyfuzji temperatury głębia się skracała z równania i nie
/// była potrzebna; tutaj, przy bilansie masy, już jest).
pub const CELL_VOLUME_M3: f32 = {
    let s = super::heat::CELL_SIZE_M;
    s * s * s
};

/// Udział masowy tlenu w powietrzu (~21% objętościowo ≈ 23% masowo).
pub const O2_MASS_FRACTION_OF_AIR: f32 = 0.23;

/// Realny współczynnik dyfuzji MOLEKULARNEJ O2 w nieruchomym powietrzu to
/// ok. 2×10⁻⁵ m²/s — i przy takiej wartości symulacja jest technicznie
/// "poprawna", ale bezużyteczna do testowania: bez konwekcji (pole velocity,
/// kroki 4-5) sama dyfuzja molekularna dostarcza świeże powietrze do płomienia
/// tak wolno, że spalenie jednej komórki drewna trwałoby symulacyjnie GODZINY.
/// To fizycznie zgodne z rzeczywistością (dlatego prawdziwy ogień "oddycha"
/// głównie dzięki konwekcji, nie dyfuzji), ale w prawdziwym powietrzu ZAWSZE
/// jest jakiś ruch (mikrokonwekcja, przeciągi) — efektywna dyfuzyjność
/// "wirowa" (eddy diffusivity) w zwykłym pomieszczeniu to rząd 10⁻³-10⁻¹ m²/s,
/// o 2-4 rzędy wielkości więcej niż czysta dyfuzja molekularna. Używamy dolnej
/// granicy tego zakresu jako uczciwego zastępstwa za niezamodelowaną jeszcze
/// konwekcję — TYMCZASOWO, do czasu aż w krokach 4-5 pojawi się prawdziwe pole
/// velocity i będzie to można policzyć właściwie zamiast przybliżać.
///
/// AKTUALIZACJA (naprawa "ogień się dusi własnym dymem"): pole velocity z
/// kroków 4-5 JUŻ ISTNIEJE (step_pressure/advect_scalars_by_velocity), ale
/// ten policzony wcześniej "tymczasowy" numer nigdy nie został podniesiony —
/// a policzone wprost bilanse masy pokazują, że nawet przy 5e-3 dyfuzja
/// dostarcza tlen ~222× za wolno względem tempa spalania, jakie sugeruje
/// KINETIC_MAX_BURN_SECONDS. Podniesione do bezpiecznej granicy stabilności
/// jawnego schematu (patrz test poniżej: <50% max_stable_d) — wciąż tylko
/// częściowa łata; drugą częścią jest szerszy promień poboru tlenu w
/// step_combustion (płomień "oddycha" z obszaru, nie z 1 komórki).
pub const O2_DIFFUSIVITY_M2_S: f32 = 1.5e-2;

/// Dym/sadza to cząstki, nie gaz — realnie transportowane głównie konwekcyjnie,
/// z dyfuzją odgrywającą mniejszą rolę niż dla O2. Zachowujemy tę samą relację
/// (o połowę wolniej niż O2), tylko przeskalowaną razem z wartością powyżej.
pub const SMOKE_DIFFUSIVITY_M2_S: f32 = 7.5e-3;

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

    /// Jawny (explicit) schemat dyfuzji jest stabilny tylko gdy dt ≤ dx²/(4D)
    /// (2D, 4-sąsiedztwo von Neumanna). Pilnuje, żeby ręczne podkręcanie
    /// efektywnej dyfuzyjności "pod tempo gry" nie wpadło kiedyś w niestabilność
    /// numeryczną (NaN/oscylacje) bez żadnego ostrzeżenia.
    #[test]
    fn gas_diffusivities_stay_within_explicit_scheme_stability_bound() {
        let dt = 1.0 / 60.0f32;
        let dx2 = super::super::heat::CELL_SIZE_M * super::super::heat::CELL_SIZE_M;
        let max_stable_d = dx2 / (4.0 * dt);
        assert!(
            O2_DIFFUSIVITY_M2_S < max_stable_d * 0.5,
            "O2_DIFFUSIVITY_M2_S zbyt blisko granicy stabilności (max ~{max_stable_d})"
        );
        assert!(
            SMOKE_DIFFUSIVITY_M2_S < max_stable_d * 0.5,
            "SMOKE_DIFFUSIVITY_M2_S zbyt blisko granicy stabilności (max ~{max_stable_d})"
        );
    }
}
