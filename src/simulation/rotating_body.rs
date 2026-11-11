//! `RotatingBody` (Faza 2 z TODO planu obiektów grawitacyjnych): swobodna
//! rotacja dla kół, trybów, elementów mechanizmów — w przeciwieństwie do
//! `FallingBody` (Faza 1) NIGDY nie wraca do `grid.material`. To trwała,
//! osobna encja: rendering i kolizje z gazem/cieczą muszą pytać osobno "czy
//! ta komórka świata jest zajęta przez którąś `RotatingBody`" (TODO, Faza 2).
//! Krok fizyki (`Grid::step_rotating_bodies`) żyje w `world::grid` z tego
//! samego powodu co `FallingBody`/`AutomationRule` — potrzebuje pól SoA
//! siatki.
//!
//! ## Świadome uproszczenia (udokumentowane, nie przeoczone)
//!
//! - **Moment bezwładności jako suma mas punktowych**: `I = Σ mᵢ·rᵢ²`
//!   (każda komórka jako punkt masy w swoim środku, nie pełna bryła sztywna
//!   `(1/6)·mᵢ·s²` na komórkę). Dominujący wyraz przy więcej niż garstce
//!   komórek — różnica jest pomijalna, a to standardowe uproszczenie w
//!   silnikach opartych na siatce/wokselach.
//! - **Brak jawnego tarcia Coulomba** — zamiast tego stałe tłumienie liniowe
//!   i kątowe co tick (ten sam rodzaj przybliżenia co `DAMPING` przy gazie w
//!   `step_pressure`). Bez tarcia bryła po ślizgowym uderzeniu kręciłaby się
//!   w nieskończoność (energia tracona tylko przy zderzeniach z
//!   restytucją<1) — tłumienie gwarantuje realny zbieg do spoczynku,
//!   kosztem precyzyjnego toczenia się/ślizgania. Łatwe do podmiany na
//!   prawdziwe tarcie stożkowe później, jeśli zabraknie realizmu.
//! - **Kolizja TYLKO z terenem (`grid.material`)** — bryła-bryła (dwie
//!   `RotatingBody` naraz) NIE jest w tym przejściu zaimplementowana; patrz
//!   komentarz przy `Grid::step_rotating_bodies`.
//! - **Brak budzenia przez zewnętrzne zaburzenie** (np. wybuch obok śpiącej
//!   bryły) — uśpienie jest czysto czasowe (brak ruchu przez N ticków), nie
//!   nasłuchuje na zmiany otoczenia. Task na później, jeśli okaże się
//!   potrzebne w praktyce.

use crate::materials::Material;

/// Wejście publiczne do `Grid::spawn_rotating_body` — jedna komórka bryły,
/// we współrzędnych CAŁKOWITYCH względem dowolnej kotwicy (np. lewy-górny
/// róg narysowanego kształtu, tak jak dostarcza UI). Środek masy jest
/// liczony automatycznie przy tworzeniu — nie trzeba go znać z góry.
#[derive(Clone, Copy, Debug)]
pub struct RotatingBodyCellSpec {
    pub dx: i32,
    pub dy: i32,
    pub material: Material,
    pub temperature: f32,
    pub fuel_fraction: f32,
}

/// Wewnętrzna reprezentacja jednej komórki: przesunięcie względem środka
/// masy w METRACH (ciągłe, bo środek masy generalnie NIE wypada dokładnie
/// na komórce), plus jej stały (nie obracany) materiał/temperatura.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RotatingBodyCell {
    pub local_x_m: f32,
    pub local_y_m: f32,
    pub material: Material,
    /// Przechowywane od utworzenia bryły, ale NIEUŻYWANE w tym przejściu —
    /// integracja z ciepłem/spalaniem dla RotatingBody (bryła płonąca w
    /// locie, tak jak już działa dla FallingBody) to świadomie odłożone
    /// rozszerzenie, patrz known-limitations w komentarzu modułu.
    #[allow(dead_code)]
    pub temperature: f32,
    #[allow(dead_code)]
    pub fuel_fraction: f32,
}

/// Liczba zdyskretyzowanych orientacji — TODO sugeruje "co 2-4°"; 180 = 2°.
pub const ORIENTATION_BUCKETS: usize = 180;

pub struct RotatingBody {
    pub(crate) cells: Vec<RotatingBodyCell>,
    /// Indeksy do `cells` będące komórkami BRZEGOWYMI (mają co najmniej
    /// jednego sąsiada spoza bryły w ORYGINALNEJ, nieobróconej siatce
    /// lokalnej) — tylko one biorą udział w teście kolizji.
    pub(crate) boundary: Vec<usize>,
    /// `orientations[k][i]` = zaokrąglone przesunięcie (w komórkach) komórki
    /// `cells[i]` po obrocie o kąt `k · (2π / ORIENTATION_BUCKETS)`.
    /// Policzone RAZ przy tworzeniu (patrz moduł-level doc).
    pub(crate) orientations: Vec<Vec<(i32, i32)>>,
    /// Promień okręgu opisanego na bryle, w komórkach — do broad-phase.
    pub(crate) bounding_radius_cells: f32,

    /// Środek masy, w KOMÓRKACH świata (ciągły).
    pub(crate) pos_x: f32,
    pub(crate) pos_y: f32,
    /// Radiany, ciągły (NIE snapowany — tylko kształt użyty do kolizji/
    /// renderu snapuje do najbliższej zdyskretyzowanej orientacji).
    pub(crate) angle: f32,
    pub(crate) vel_x: f32,
    pub(crate) vel_y: f32,
    pub(crate) angular_vel: f32,

    pub(crate) mass_kg: f32,
    pub(crate) moment_of_inertia: f32,

    pub(crate) sleep_ticks: u32,
    pub(crate) sleeping: bool,
}

/// Maks. jednoczesnych aktywnych brył — ten sam rząd co `MAX_FALLING_BODIES`.
pub const MAX_ROTATING_BODIES: usize = 32;
/// Maks. komórek na bryłę.
pub const MAX_ROTATING_BODY_CELLS: usize = 2_000;

pub const TERMINAL_VELOCITY_M_S: f32 = 15.0;
pub const MAX_ANGULAR_VELOCITY_RAD_S: f32 = 20.0;
/// Tłumienie liniowe/kątowe na tick — patrz "Świadome uproszczenia" wyżej.
pub const LINEAR_DAMPING: f32 = 0.995;
pub const ANGULAR_DAMPING: f32 = 0.98;
/// Restytucja (0 = niesprężyste, 1 = w pełni sprężyste) przy zderzeniu z
/// terenem — niska wartość: gruz/koło nie powinno odbijać się jak piłka.
pub const RESTITUTION: f32 = 0.15;

pub const SLEEP_LINEAR_SPEED_M_S: f32 = 0.05;
pub const SLEEP_ANGULAR_SPEED_RAD_S: f32 = 0.05;
pub const SLEEP_TICKS: u32 = 30;
