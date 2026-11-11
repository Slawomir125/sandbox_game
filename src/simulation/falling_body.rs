//! `FallingBody` (Faza 1 z TODO planu obiektów grawitacyjnych): luźne,
//! WYŁĄCZNIE translacyjne bryły (gruz, kłody) — bez rotacji, to dopiero
//! `RotatingBody` z Fazy 2. Ten moduł trzyma definicje danych; krok fizyki
//! (`Grid::step_falling_bodies`) żyje w `world::grid`, bo potrzebuje
//! bezpośredniego dostępu do pól SoA siatki (material/temperature/...) —
//! ten sam podział odpowiedzialności co `simulation::automation` (wzory/dane
//! tutaj, zastosowanie na siatce tam).
//!
//! Architektura (decyzja podjęta przy implementacji, TODO jej wprost nie
//! rozstrzygał): komórki bryły są zapisane w `grid.material` PRZEZ CAŁY
//! CZAS (także w locie, nie dopiero po skamienieniu). Dzięki temu
//! renderowanie, dyfuzja gazu/ciepła i płomienie "po prostu działają" na
//! spadającym obiekcie bez żadnego specjalnego przypadku — płonąca kłoda
//! faktycznie płonie i grzeje otoczenie W TRAKCIE spadania, co jest bonusem
//! realizmu, nie tylko uproszczeniem. Konsekwencja: `step_cell_solid`/
//! `step_cell_liquid` (niezależne, pojedynczo-komórkowe CA) muszą pomijać
//! komórki należące do aktywnej bryły (`Grid::falling_body_mask`), inaczej
//! biłyby się o kontrolę nad tymi samymi komórkami co sztywny ruch bryły —
//! stąd to pole na `Grid`, przeliczane na nowo co tick w
//! `step_falling_bodies`, ZANIM którykolwiek z tamtych kroków się wykona.
//!
//! Skamienienie (todo: "zapisz komórki z powrotem do grid.material") jest
//! przy tej architekturze tanie: komórki już tam są (zapisywane co tick),
//! więc skamienienie to po prostu usunięcie z listy aktywnych brył — nic
//! więcej nie trzeba przepisywać.

use crate::materials::Material;

/// Jedna komórka bryły, we współrzędnych WZGLĘDNYCH wobec kotwicy bryły
/// (`FallingBody::pos_x/pos_y`, zaokrąglonej w dół do liczby całkowitej).
/// Ten sam typ służy jako publiczne wejście do `Grid::spawn_falling_body`
/// (UI dostarcza listę zamalowanych komórek z sesji rysowania) i jako
/// wewnętrzny format przechowywania — nie ma powodu do dwóch osobnych typów.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct FallingBodyCellSpec {
    pub dx: i32,
    pub dy: i32,
    pub material: Material,
    /// K — zamrożona w chwili zatwierdzenia rysunku (np. gorące, świeżo
    /// stopione szkło może zacząć spadać jeszcze gorące).
    pub temperature: f32,
    /// 0..1 — dla materiałów niepalnych bez znaczenia (patrz
    /// `properties(m).flammable`), ale przechowywane jednolicie.
    pub fuel_fraction: f32,
}

/// Aktywna, spadająca bryła. Pola prywatne dla modułu — jedyny sposób
/// tworzenia/mutacji to `Grid::spawn_falling_body`/`Grid::step_falling_bodies`,
/// żeby niezmiennik "komórki bryły == to, co jest w grid.material w tej
/// pozycji" nigdy nie mógł zostać złamany z zewnątrz.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct FallingBody {
    pub(crate) cells: Vec<FallingBodyCellSpec>,
    /// Kotwica bryły w KOMÓRKACH (nie metrach), ciągła — komórka `cell` o
    /// przesunięciu (dx,dy) znajduje się w świecie na
    /// (floor(pos_x)+dx, floor(pos_y)+dy). Ruch integrowany ciągle,
    /// kolizja/zapis do siatki snapowane do najbliższej całkowitej pozycji
    /// (patrz komentarz w `Faza 2` TODO o tej samej zasadzie dla kąta).
    pub(crate) pos_x: f32,
    pub(crate) pos_y: f32,
    /// m/s — prędkość FIZYCZNA (nie w komórkach/tick); konwersja na komórki
    /// dzieli przez `heat::CELL_SIZE_M` przy integracji pozycji.
    pub(crate) vel_x: f32,
    pub(crate) vel_y: f32,
    /// Ile kolejnych ticków z rzędu prędkość była poniżej `REST_SPEED_M_S`.
    /// Zresetowane do 0 przy KAŻDYM ticku, gdzie prędkość przekracza próg —
    /// "spoczynek" wymaga CIĄGŁEGO spełnienia warunku, nie tylko chwilowego.
    pub(crate) rest_ticks: u32,
}

impl FallingBody {
    pub(crate) fn new(anchor_x: f32, anchor_y: f32, cells: Vec<FallingBodyCellSpec>) -> Self {
        Self {
            cells,
            pos_x: anchor_x,
            pos_y: anchor_y,
            vel_x: 0.0,
            vel_y: 0.0,
            rest_ticks: 0,
        }
    }
}

/// Maks. jednoczesnych aktywnych brył — analogicznie do `MAX_BODY_CELLS`
/// przy wodzie (patrz `step_gravity_liquid`), żeby jedna niesforna sesja
/// rysowania (albo skryptowe spawnowanie) nie potrafiła w nieskończoność
/// degradować wydajności.
pub const MAX_FALLING_BODIES: usize = 64;
/// Maks. komórek na JEDNĄ bryłę — ten sam rząd wielkości co `MAX_BODY_CELLS`
/// dla spójnych obszarów wody.
pub const MAX_FALLING_BODY_CELLS: usize = 6_000;

/// Prędkość graniczna spadania — przybliżenie oporu powietrza (ten sam rodzaj
/// uproszczenia co `MAX_SPEED_M_S` przy tłumieniu gazu w `step_pressure`).
/// Bez tego ciało spadające z dużej wysokości przyspieszałoby bez końca,
/// wymuszając coraz więcej kroków w pętli "1 komórka na krok" testu kolizji
/// (patrz `Grid::step_falling_body_axis`) — a przy skali tej gry (kilka-
/// kilkanaście metrów mapy) prawdziwa prędkość graniczna spadającego gruzu i
/// tak nie zostałaby osiągnięta, więc to nie jest kompromis realizmu.
pub const TERMINAL_VELOCITY_M_S: f32 = 15.0;
/// Próg |v| poniżej którego tick liczy się do `rest_ticks`.
pub const REST_SPEED_M_S: f32 = 0.05;
/// Ile ticków z rzędu poniżej `REST_SPEED_M_S` zanim bryła skamienieje.
/// 30 ticków = 0.5s przy 60Hz — wystarczająco długo, żeby odróżnić realny
/// spoczynek od chwilowego zatrzymania w martwym punkcie odbicia (Faza 1 nie
/// ma odbić, ale przyszłe Fazy 2/3 mogą reużyć tę samą stałą).
pub const REST_TICKS: u32 = 30;
