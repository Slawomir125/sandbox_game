//! Siatka świata: stan wszystkich komórek (SoA) + śledzenie aktywnych chunków.
//! Fizyka żyje w podmodułach (`thermal`, `fluid`, `phase`, `cellular`, …),
//! każdy jako osobny blok `impl Grid`.

use crate::materials::composition::{self, Composition, SubstanceId, EMPTY_COMPOSITION};
use crate::materials::{is_liquid, properties, Material, AMBIENT_TEMPERATURE};
use crate::simulation::automation::{Actuator, AutomationRule, Sensor};
use crate::simulation::falling_body::{
    FallingBody, FallingBodyCellSpec, MAX_FALLING_BODIES, MAX_FALLING_BODY_CELLS,
    REST_SPEED_M_S, REST_TICKS, TERMINAL_VELOCITY_M_S,
};
use crate::simulation::joints::Joint;
use crate::simulation::rotating_body::{
    RotatingBody, RotatingBodyCell, RotatingBodyCellSpec, MAX_ROTATING_BODIES, MAX_ROTATING_BODY_CELLS,
    RESTITUTION, SLEEP_ANGULAR_SPEED_RAD_S, SLEEP_LINEAR_SPEED_M_S, SLEEP_TICKS,
};
use crate::simulation::species::{self, GasState, Species};
use crate::simulation::{combustion, heat, pressure};
use rayon::prelude::*;
use ledger::Stage;

mod thermal;
mod fluid;
mod phase;
mod cellular;
mod falling;
mod rotating;
mod joint_solver;
mod pumps;
pub mod check_valves;
mod liquid_flow;
mod automation_step;
mod render;
mod sanitize;
mod ledger;
pub use render::ViewMode;
mod scene_io;
#[cfg(test)]
mod tests;

/// Krok 9 roadmapy: "dirty chunks". Świat dzielimy na kwadraty tej wielkości;
/// tick fizyczny przetwarza TYLKO te chunki, w których faktycznie coś się
/// dzieje (plus 1-chunkowy pierścień halo wokół nich, żeby dyfuzja/adwekcja
/// mogła poprawnie "wejść" w sąsiedni, spokojny obszar). 32 komórki to
/// świadomy margines bezpieczeństwa: maksymalna adwekcja polem velocity przy
/// MAX_SPEED_M_S=50 i SIM_DT=1/60 daje ~17 komórek/tick w skrajnym przypadku
/// (tuż po fali uderzeniowej) — 32 > 17 z zapasem, więc próbkowanie
/// biliniowe nigdy nie sięga poza przetwarzany w tym ticku obszar.
const CHUNK_SIZE: usize = 32;

pub struct Grid {
    pub width: usize,
    pub height: usize,
    material: Vec<Material>,
    temperature: Vec<f32>,
    temp_scratch: Vec<f32>,
    /// Właściwości cieplne komórek liczone raz na krok dyfuzji.
    heat_props_scratch: Vec<(f64, f64, f64)>,
    /// Ułamek pozostałego paliwa (0..1) — tylko dla Material::Wood.
    fuel_fraction: Vec<f32>,
    /// J — ciepło utajone zgromadzone przy topnieniu lodu.
    latent_energy_buffer: Vec<f32>,
    /// Skład cieczy woda/etanol (udziały masowe) — sens tylko dla
    /// Material::Water. Dla innych materiałów: EMPTY_COMPOSITION.
    composition: Vec<Composition>,
    /// Całka Livengooda–Wu opóźnienia samozapłonu oparów paliwa (≥1 → zapłon).
    ignition_progress: Vec<f32>,
    /// Moc wydzielana przez spalanie w komórce gazu w ostatnim ticku [W/m³]
    /// (render płomienia, diagnostyka).
    heat_release: Vec<f32>,
    /// Reguły automatyki (krok 8): czujnik -> próg -> siłownik.
    automation_rules: Vec<AutomationRule>,
    /// Stan aktywności każdej reguły w poprzednim ticku (zbocza sygnału).
    automation_prev: Vec<bool>,
    /// Skład gazu: gęstości cząstkowe gatunków [kg/m³] (patrz
    /// `simulation::species`). Niezerowe tylko w komórkach gazowych.
    gas: Vec<GasState>,
    /// Prędkość gazu na ściankach pionowych (oś x), (width+1)×height [m/s].
    face_u: Vec<f32>,
    /// Prędkość gazu na ściankach poziomych (oś y, +y w dół), width×(height+1).
    face_v: Vec<f32>,
    face_u_scratch: Vec<f32>,
    face_v_scratch: Vec<f32>,
    /// Ciśnienie bezwzględne komórek gazowych [Pa] (z równania stanu, po
    /// ostatnim kroku gazu) — diagnostyka/sensory/destrukcja.
    pressure: Vec<f32>,
    /// Najwyższe ciśnienie bezwzględne komórki w trakcie ostatniego kroku gazu
    /// [Pa]. Implicit krok 1/60 s wyrównuje falę wybuchu w jednym ticku
    /// (realny front przechodzi ~5 m w tym czasie), więc obciążenie ścianek
    /// liczymy ze szczytu w kroku, nie z jego stanu końcowego.
    pressure_peak: Vec<f32>,
    /// Ciśnienie z rozwiązania implicit ostatniego kroku gazu [Pa] (bez
    /// przejściowych przestrzeleń transportu) — do sił na bryły.
    pressure_solved: Vec<f32>,
    /// Hydrostatyczne ciśnienie otoczenia per wiersz -1..=height (indeks y+1).
    p_amb_row: Vec<f64>,
    /// Bufory robocze solvera gazu.
    pressure_scratch: fluid::PressureScratch,
    /// Solver ciśnienia na GPU (None = CPU). Nie należy do stanu sceny.
    gpu: Option<Box<crate::simulation::gpu_fluid::GpuFluid>>,
    /// Scratch: komórka przepuszcza gaz (gaz i nie zajęta przez bryłę).
    open_gas_scratch: Vec<bool>,
    /// Parametry globalne solvera, zmienialne w locie (specyfikacja, sekcja 5:
    /// "Ciśnienie otoczenia, grawitacja... zmienialne z poziomu configu/UI").
    pub ambient_pressure_pa: f32,
    pub gravity_m_s2: f32,
    /// Temperatura docelowa płomieni [K] — sterowana suwakiem w UI.
    /// Default 1200K (drewno/węgiel), może być zwiększona do 3000K dla intensywniejszego ognia.
    pub flame_target_k: f32,
    tick: u64,
    /// Czas symulacji od startu sceny [s] (czujnik TIME).
    pub(crate) sim_time_s: f64,

    // ── Krok 9: dirty-chunk tracking ────────────────────────────────────────
    chunks_x: usize,
    chunks_y: usize,
    /// Stan "aktywny" per chunk, przechowywany między tickami. Domyślnie
    /// SAME true (patrz `Grid::new`) — dopóki nikt nie wywoła `begin_tick`/
    /// `end_tick`, silnik zachowuje się DOKŁADNIE jak przed krokiem 9 (pełny
    /// grid co tick). To celowe: testy jednostkowe wołają pojedyncze
    /// `step_*` bezpośrednio, bez pętli gry — muszą dostać niezmienione,
    /// zawsze-aktywne zachowanie.
    chunk_active: Vec<bool>,
    /// Zbiór chunków przetwarzanych W TYM ticku = chunk_active rozszerzone o
    /// 1-chunkowe halo (przeliczane przez `begin_tick`, konsumowane przez
    /// `end_tick`).
    process_chunks: Vec<bool>,
    /// Per-komórkowa wersja `process_chunks` — to właśnie tę tablicę
    /// odpytują pętle fizyki (tańsze niż liczenie chunk_index() dla każdej
    /// komórki osobno).
    process_mask: Vec<bool>,
    /// Per-chunk: czy step_liquid_pressure_equalize ma w tym chunku
    /// NIEDOKOŃCZONĄ pracę (zbiornik z wodą wciąż niewypoziomowaną, więcej
    /// niż limit transferów/tick). end_tick MUSI to uwzględnić — inaczej
    /// cell_is_active (który nic nie wie o globalnym wyrównywaniu, tylko o
    /// lokalnym CA) usypia chunk, gdy tylko lokalnie "nic nie spada" (co dla
    /// gęsto upakowanej wody bywa już po 1-2 tickach), permanentnie zatrzymując
    /// wyrównywanie w połowie drogi.
    liquid_pending_chunks: Vec<bool>,

    // ── Faza 1: FallingBody (obiekty grawitacyjne, tylko translacja) ───────
    falling_bodies: Vec<FallingBody>,
    /// Przeliczane na nowo na początku `step_falling_bodies`, KAŻDY tick —
    /// nie utrzymywane przyrostowo. `true` = komórka aktualnie należy do
    /// jakiejś aktywnej bryły; `step_cell_solid`/`step_cell_liquid` muszą to
    /// sprawdzić i pominąć taką komórkę (patrz komentarz w
    /// `simulation::falling_body`).
    falling_body_mask: Vec<bool>,

    // ── Faza 2: RotatingBody (swobodna rotacja, NIGDY nie wraca do grid.material) ──
    rotating_bodies: Vec<RotatingBody>,
    /// Jak `falling_body_mask`, ale dla `RotatingBody`. UWAGA (ograniczenie
    /// zakresu tego przejścia — patrz `simulation::rotating_body`): gaszone
    /// tylko przez `step_cell_solid`/`step_cell_liquid`, NIE przez solver
    /// ciśnienia/dyfuzję ciepła/gazu — te wciąż traktują komórki zajęte
    /// przez obracającą się bryłę jak zwykłe puste powietrze. Świadomie
    /// zostawione jako known-limitation, nie przeoczenie.
    rotating_body_mask: Vec<bool>,

    // ── Więzy między bryłami ───────────────────────────────────────────
    joints: Vec<Joint>,
    /// Ułamek zajęcia komórki przez bryły (0..1, rasteryzacja z nadpróbkowaniem).
    body_fraction: Vec<f32>,
    /// Objętość otwarta, którą gaz komórki zajmuje po ostatnim kroku gazu
    /// (φ sprzed ruchu brył w tym ticku). Ruch bryły zmienia geometrię (φ),
    /// a różnica φ − φ_prev wchodzi do równania ciśnienia jako źródło
    /// dywergencji — sprężanie rozkłada solver, a nie lokalne skoki.
    phi_prev: Vec<f32>,
    /// Nadpisanie limitów podkroków brył (maks. podkroków, maks. przesunięcie
    /// powierzchni na podkrok [komórki]) — do pomiarów wierności.
    pub(crate) substep_override: Option<(usize, f32)>,
    /// Przewodzenie następnego podkroku policzone już zaraz po transporcie
    /// (w `step_pressure`, na karcie albo na CPU).
    pub(crate) heat_done_ahead: bool,
    /// `step_pressure` może policzyć przewodzenie następnego podkroku.
    pub(crate) heat_ahead_allowed: bool,
    /// Komórki, którym ostatnie `body_temps_to_grid` wpisało T bryły.
    pub(crate) body_temp_cells: Vec<usize>,
    /// Ciśnienie cieczy sprowadzone do y = 0 dla zbiornika komórki (p =
    /// liquid_ref + ρ·g·y) i ciśnienie gazu nad nim; NaN — nieznane.
    /// Przejściowe (co tick w `step_liquid_pressure_flow`).
    liquid_ref: Vec<f32>,
    liquid_gas_p: Vec<f32>,
    /// Dla każdej bryły: (p_ref, gęstość, p gazu) cieczy, w której jest
    /// zanurzona (NaN/0 — nie dotyka cieczy). Przejściowe.
    body_liquid: Vec<(f32, f32, f32)>,
    /// Ciśnienie małych kieszeni gazu zamkniętych cieczą przy mokrych
    /// bryłach, używane w siłach na bryły (NaN — zwykły gaz). Przejściowe.
    bubble_p: Vec<f32>,
    /// Ile razy strażnik naprawił wartości niefizyczne (NaN/∞) — diagnostyka.
    pub(crate) nan_repairs: u64,
    /// Audyt bilansu gazu per etap ticku (diagnostyka; `None` — wyłączony).
    pub(crate) audit: Option<Box<ledger::StageAudit>>,
    /// Co jest za brzegiem świata (ustawienie sceny).
    pub(crate) world_boundary: WorldBoundary,
    /// Bryła o największym udziale w komórce (−1 = brak).
    body_owner: Vec<i16>,
    /// Komórki zajęte w ostatniej rasteryzacji (do szybkiego czyszczenia).
    body_cells_touched: Vec<usize>,
}

/// Brzeg świata: otwarta atmosfera (gaz i ciepło wymieniane z nieskończonym
/// otoczeniem o ciśnieniu i temperaturze otoczenia) albo szczelna ściana —
/// wtedy ilość gazu w świecie zmieniają tylko gracz, reakcje i przemiany faz.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WorldBoundary {
    #[default]
    OpenAtmosphere,
    Sealed,
}

/// Czas [ns] etapów `Grid::step` (profilowanie): przed podkrokami,
/// snapshot/próżnia, ciepło, gaz, bryły, automatyka+zawory, sanitize,
/// promieniowanie/fazy/zniszczenia, ciecz, reszta.
pub(crate) static TICK_NS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

impl Grid {
    pub fn new(width: usize, height: usize) -> Self {
        let chunks_x = width.div_ceil(CHUNK_SIZE);
        let chunks_y = height.div_ceil(CHUNK_SIZE);
        let mut grid = Self {
            width,
            height,
            chunks_x,
            chunks_y,
            // Wszystko aktywne na starcie — patrz komentarz przy polu chunk_active.
            chunk_active: vec![true; chunks_x * chunks_y],
            process_chunks: vec![true; chunks_x * chunks_y],
            process_mask: vec![true; width * height],
            liquid_pending_chunks: vec![false; chunks_x * chunks_y],
            material: vec![Material::Empty; width * height],
            temperature: vec![AMBIENT_TEMPERATURE; width * height],
            temp_scratch: vec![AMBIENT_TEMPERATURE; width * height],
            heat_props_scratch: Vec::new(),
            fuel_fraction: vec![0.0; width * height],
            latent_energy_buffer: vec![0.0; width * height],
            composition: vec![EMPTY_COMPOSITION; width * height],
            ignition_progress: vec![0.0; width * height],
            heat_release: vec![0.0; width * height],
            automation_rules: Vec::new(),
            automation_prev: Vec::new(),
            gas: vec![species::NO_GAS; width * height],
            face_u: vec![0.0; (width + 1) * height],
            face_v: vec![0.0; width * (height + 1)],
            face_u_scratch: vec![0.0; (width + 1) * height],
            face_v_scratch: vec![0.0; width * (height + 1)],
            pressure: vec![0.0; width * height],
            pressure_peak: vec![0.0; width * height],
            pressure_solved: vec![0.0; width * height],
            p_amb_row: Vec::new(),
            pressure_scratch: fluid::PressureScratch::new(width * height),
            gpu: None,
            open_gas_scratch: vec![true; width * height],
            ambient_pressure_pa: pressure::DEFAULT_AMBIENT_PRESSURE_PA,
            gravity_m_s2: pressure::DEFAULT_GRAVITY_M_S2,
            flame_target_k: heat::DEFAULT_FLAME_TARGET_TEMP_K,
            tick: 0,
            sim_time_s: 0.0,
            falling_bodies: Vec::new(),
            falling_body_mask: vec![false; width * height],
            rotating_bodies: Vec::new(),
            rotating_body_mask: vec![false; width * height],
            joints: Vec::new(),
            body_fraction: vec![0.0; width * height],
            body_owner: vec![-1; width * height],
            phi_prev: vec![1.0; width * height],
            substep_override: None,
            heat_done_ahead: false,
            heat_ahead_allowed: false,
            body_temp_cells: Vec::new(),
            liquid_ref: vec![f32::NAN; width * height],
            liquid_gas_p: vec![f32::NAN; width * height],
            body_liquid: Vec::new(),
            bubble_p: Vec::new(),
            nan_repairs: 0,
            audit: None,
            world_boundary: WorldBoundary::default(),
            body_cells_touched: Vec::new(),
        };
        grid.rebuild_ambient_profile();
        for y in 0..height {
            let air = grid.ambient_gas_row(y as isize);
            let p = grid.ambient_pressure_row(y as isize) as f32;
            for x in 0..width {
                let i = y * width + x;
                grid.gas[i] = air;
                grid.pressure[i] = p;
                grid.pressure_peak[i] = p;
                grid.pressure_solved[i] = p;
            }
        }
        grid
    }

    #[inline]
    fn idx(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    // ---------------------------------------------------------------
    // Krok 9: dirty-chunk tracking — publiczne API dla main.rs (pętla gry)
    // + wewnętrzne "wake" wołane przez każdą metodę, która modyfikuje stan
    // gridu spoza gated pipeline'u (malowanie gracza, siłowniki automatyki).
    // ---------------------------------------------------------------

    #[inline]
    fn chunk_of(&self, x: usize, y: usize) -> usize {
        (y / CHUNK_SIZE) * self.chunks_x + (x / CHUNK_SIZE)
    }

    /// Budzi chunk zawierający (x,y). Bezpieczne dla współrzędnych poza
    /// siatką (no-op).
    pub fn wake_cell(&mut self, x: usize, y: usize) {
        if x < self.width && y < self.height {
            let c = self.chunk_of(x, y);
            self.chunk_active[c] = true;
        }
    }

    /// Budzi wszystkie chunki nachodzące na prostokąt [x0..=x1]×[y0..=y1]
    /// (współrzędne mogą być poza siatką/ujemne — przycinane). Używane przy
    /// interakcjach gracza obejmujących obszar (fala uderzeniowa), żeby nie
    /// wołać wake_cell per-komórka.
    pub fn wake_rect(&mut self, x0: isize, y0: isize, x1: isize, y1: isize) {
        let (x0, x1) = (x0.min(x1), x0.max(x1));
        let (y0, y1) = (y0.min(y1), y0.max(y1));
        if x1 < 0 || y1 < 0 || x0 as isize >= self.width as isize || y0 as isize >= self.height as isize {
            return;
        }
        let x0 = x0.max(0) as usize;
        let y0 = y0.max(0) as usize;
        let x1 = (x1.max(0) as usize).min(self.width - 1);
        let y1 = (y1.max(0) as usize).min(self.height - 1);
        let (cx0, cx1) = (x0 / CHUNK_SIZE, x1 / CHUNK_SIZE);
        let (cy0, cy1) = (y0 / CHUNK_SIZE, y1 / CHUNK_SIZE);
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                self.chunk_active[cy * self.chunks_x + cx] = true;
            }
        }
    }

    /// Czy komórka `i` ma jeszcze "energię do rozładowania" i powinna
    /// utrzymywać swój chunk aktywnym. Sprawdza dokładnie te same warunki
    /// ruchu co step_cell_liquid/step_cell_solid (spadek pionowy, skos, u
    /// cieczy też rozlewanie boczne) — więc w pełni osiadły stos piasku czy
    /// płaska powierzchnia wody poprawnie usypia.
    fn cell_has_fall_potential(&self, x: usize, y: usize, m: Material) -> bool {
        let (xi, yi) = (x as isize, y as isize);
        let is_liquid = crate::materials::is_liquid(m);
        let dirs: &[(isize, isize)] = if is_liquid {
            &[(0, 1), (-1, 1), (1, 1), (-1, 0), (1, 0)]
        } else {
            &[(0, 1), (-1, 1), (1, 1)]
        };
        dirs.iter()
            .any(|&(dx, dy)| Self::can_displace(m, self.material_i(xi + dx, yi + dy)))
    }

    /// Czy komórka `i` jest "aktywna" (ma coś, co jeszcze się zmienia) — użyte
    /// przez `end_tick` do zdecydowania, czy jej chunk zostaje przy życiu na
    /// następny tick. Celowo konserwatywne (łatwo popełnić błąd usypiając za
    /// wcześnie, trudno zauważyć błąd usypiając za późno).
    fn cell_is_active(&self, i: usize) -> bool {
        // VEL_EPS podniesiony z 0.01 → 0.1 m/s (Faza 0, profiling): przy
        // 0.01 nawet znikomy, wizualnie niedostrzegalny prąd powrotny
        // konwekcji trzymał ~86% mapy "aktywnej" bez końca przy zwykłym,
        // pojedynczym ognisku (zmierzone: 98494/98550 aktywnych komórek
        // było aktywnych WYŁĄCZNIE z powodu prędkości, nie temperatury/
        // ciśnienia/tlenu/dymu) — solver ciśnienia nigdy realnie nie usypiał.
        // 0.1 m/s to nadal bardzo wolny ruch (rząd delikatnego oddechu, dużo
        // poniżej najlżejszego powiewu ~1 m/s) i w tym samym pomiarze NIE
        // zaczyna jeszcze maskować realnych zjawisk ciśnieniowych (histogram
        // przyczyn aktywności: pressure=58 przy tym progu, vs. pressure=1910
        // przy 0.2 — 0.2 zaczynało już zamrażać coś, co wygląda na
        // prawdziwe fale ciśnienia, więc świadomie NIE wybrano najbardziej
        // agresywnej wartości z pomiaru). Efekt na scenie zbliżonej do
        // rozgrywki (dwa małe ogniska): 86%→39% aktywnych chunków,
        // 82.6ms→53.1ms/tick. Jeśli w praktyce okaże się zbyt agresywne
        // (widoczne "zamarzanie" dalekiego zasięgu smug dymu/ciepła),
        // pierwsza rzecz do przykręcenia z powrotem w dół.
        const VEL_EPS: f32 = 0.3;
        const TEMP_EPS: f32 = 0.25;
        const PRESSURE_EPS: f32 = 1.0;
        /// Gęstość gatunku spoza powietrza, powyżej której gaz uznajemy za
        /// "jeszcze mieszający się" [kg/m³].
        const FOREIGN_SPECIES_EPS: f32 = 1e-4;
        /// Odchylenie udziału masowego O₂ od składu powietrza.
        const O2_FRACTION_EPS: f64 = 1e-4;
        let (x, y) = (i % self.width, i / self.width);
        let face_max = self.face_u[self.u_idx(x, y)]
            .abs()
            .max(self.face_u[self.u_idx(x + 1, y)].abs())
            .max(self.face_v[self.v_idx(x, y)].abs())
            .max(self.face_v[self.v_idx(x, y + 1)].abs());
        if face_max > VEL_EPS {
            return true;
        }
        if (self.temperature[i] - AMBIENT_TEMPERATURE).abs() > TEMP_EPS {
            return true;
        }
        if self.latent_energy_buffer[i] != 0.0 {
            return true;
        }
        let m = self.material[i];
        if properties(m).is_gas {
            // Ruch wymusza tylko RÓŻNICA ciśnień między sąsiadami (ponad
            // hydrostatyczną), nie stałe przesunięcie poziomu — spoczywający
            // gaz w szczelnym zbiorniku albo płaska "górka" ciśnienia daleko
            // od silnika nie wymaga liczenia. PRESSURE_EPS ≈ różnica, która
            // przez jeden tick rozpędziłaby powietrze o ~VEL_EPS:
            // Δp = VEL_EPS·ρ·Δx/Δt ≈ 0,3·1,2·0,05·60 ≈ 1 Pa.
            let dev = self.pressure[i] - self.ambient_pressure_row(y as isize) as f32;
            let (w, h) = (self.width, self.height);
            let neighbours = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for n in neighbours.into_iter().flatten() {
                if !properties(self.material[n]).is_gas {
                    continue;
                }
                let dev_n = self.pressure[n] - self.ambient_pressure_row((n / w) as isize) as f32;
                if (dev - dev_n).abs() > PRESSURE_EPS {
                    return true;
                }
            }
            let g = &self.gas[i];
            // Wszystko poza N₂/O₂ (produkty, opary, sadza, mgła) jeszcze
            // się miesza/opada.
            if g[Species::H2O as usize..].iter().any(|&r| r > FOREIGN_SPECIES_EPS) {
                return true;
            }
            if (species::mass_fraction(g, Species::O2) - species::AIR_MASS_FRACTION_O2).abs() > O2_FRACTION_EPS {
                return true;
            }
        }
        if self.heat_release[i] > 0.0 || self.ignition_progress[i] > 0.0 {
            return true;
        }
        // Pompa sama w sobie nigdy nie ma odchylonej temperatury/prędkości
        // (to jej SĄSIEDZI dostają wstrzykiwaną prędkość) — bez tego
        // wyjątku jej chunk usnąłby, step_pumps przestałby się wykonywać
        // dla niej, i pompa "wyłączyłaby się" na stałe mimo ustawionego
        // kierunku pracy.
        if m == Material::Pump {
            return true;
        }
        if properties(m).movable && self.cell_has_fall_potential(x, y, m) {
            return true;
        }
        false
    }

    /// Wołane RAZ na początku ticku (przed pipeline'em step_*), tylko przez
    /// pętlę gry w main.rs. Rozszerza `chunk_active` (stan sprzed ticku) o
    /// 1-chunkowe halo i zapisuje wynik jako `process_mask`, którego
    /// odpytują wszystkie zoptymalizowane pętle fizyki poniżej.
    pub fn begin_tick(&mut self) {
        let (cx_n, cy_n) = (self.chunks_x, self.chunks_y);
        let mut process = vec![false; cx_n * cy_n];
        for cy in 0..cy_n {
            for cx in 0..cx_n {
                if !self.chunk_active[cy * cx_n + cx] {
                    continue;
                }
                let (dy0, dy1) = (cy.saturating_sub(1), (cy + 1).min(cy_n - 1));
                let (dx0, dx1) = (cx.saturating_sub(1), (cx + 1).min(cx_n - 1));
                for ny in dy0..=dy1 {
                    for nx in dx0..=dx1 {
                        process[ny * cx_n + nx] = true;
                    }
                }
            }
        }
        for y in 0..self.height {
            let cy = y / CHUNK_SIZE;
            let row = y * self.width;
            for x in 0..self.width {
                self.process_mask[row + x] = process[cy * cx_n + x / CHUNK_SIZE];
            }
        }
        self.process_chunks = process;
    }

    /// Wołane RAZ na końcu ticku (po całym pipeline'ie step_*), tylko przez
    /// pętlę gry. Dla każdego przetworzonego w tym ticku chunka sprawdza, czy
    /// wciąż ma "aktywną" komórkę (patrz `cell_is_active`) i na tej
    /// podstawie ustawia `chunk_active` na następny tick. Chunki spoza
    /// tegorocznego zbioru zostają bez zmian (nic nie mogło ich dotknąć,
    /// skoro nie były przetwarzane).
    pub fn end_tick(&mut self) {
        let cx_n = self.chunks_x;
        for cy in 0..self.chunks_y {
            for cx in 0..cx_n {
                let c = cy * cx_n + cx;
                if !self.process_chunks[c] {
                    continue;
                }
                let x0 = cx * CHUNK_SIZE;
                let y0 = cy * CHUNK_SIZE;
                let x1 = (x0 + CHUNK_SIZE).min(self.width);
                let y1 = (y0 + CHUNK_SIZE).min(self.height);
                let mut active = false;
                'scan: for y in y0..y1 {
                    let row = y * self.width;
                    for x in x0..x1 {
                        if self.cell_is_active(row + x) {
                            active = true;
                            break 'scan;
                        }
                    }
                }
                self.chunk_active[c] = active || self.liquid_pending_chunks[c];
            }
        }
    }

    /// Pełny tick symulacji (kolejność kroków jak w grze).
    ///
    /// Gdy bryły poruszają się szybko, tick jest dzielony na podkroki tak,
    /// żeby żadna powierzchnia bryły nie przesunęła się o więcej niż pół
    /// komórki na jeden krok gazu (tłok silnika przy 150 obr/min to ~3
    /// komórki na tick) — w każdym podkroku ciepło/spalanie, gaz, bryły i
    /// automatyka (rozdzielczość czasowa zaworów i iskry też rośnie).
    pub fn step(&mut self, dt: f32) {
        let mut t = std::time::Instant::now();
        let mut lap = |k: usize| {
            let now = std::time::Instant::now();
            TICK_NS[k].fetch_add((now - t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            t = now;
        };
        let n = self.body_substeps_needed(dt);
        let h = dt / n as f32;
        self.begin_tick();
        if !self.rotating_bodies.is_empty() && self.material.iter().any(|&m| is_liquid(m)) {
            // Hydrostatyka cieczy dla sił na bryły od pierwszego podkroku.
            self.refresh_liquid_refs();
        }
        self.sim_time_s += dt as f64;
        let wet_bodies = !self.rotating_bodies.is_empty() && self.material.iter().any(|&m| is_liquid(m));
        lap(0);

        for sub in 0..n {
            if wet_bodies {
                self.fill_vacuum_cells();
            }
            self.audit_stage(Stage::Vacuum);
            let before = self.body_snapshots();
            lap(1);
            // Przewodzenie w każdym podkroku: raz na tick (z pełnym Δt)
            // psuło zapłon rzędowej czwórki (accept_inline4_runs). Zwykle
            // policzone już zaraz po transporcie poprzedniego podkroku
            // (`heat_done_ahead`; bez kroku gazu — tutaj).
            if !std::mem::take(&mut self.heat_done_ahead) {
                self.step_heat_conduction(h);
            }
            self.step_all_combustion(h);
            self.audit_stage(Stage::Combustion);
            lap(2);
            // Przewodzenie następnego podkroku zaraz po transporcie — nie w
            // ostatnim (stan nie przechodzi przez granicę ticku: zapis sceny).
            self.heat_ahead_allowed = sub + 1 < n;
            self.step_pressure(h);
            self.heat_ahead_allowed = false;
            self.audit_stage(Stage::Diffusion);
            lap(3);
            self.step_rotating_bodies(h);
            self.audit_stage(Stage::Bodies);
            lap(4);
            self.step_automation(h);
            self.step_check_valves();
            self.audit_stage(Stage::Automation);
            lap(5);
            self.nan_repairs += self.sanitize_non_finite(&before) as u64;
            self.audit_stage(Stage::Sanitize);
            lap(6);
        }
        self.step_radiation(dt);
        self.step_phase_transitions(dt);
        self.step_destruction();
        self.audit_stage(Stage::Phase);
        self.step_falling_bodies(dt);
        self.audit_stage(Stage::Falling);
        lap(7);
        for _ in 0..3 {
            self.step_gravity_liquid();
        }
        // Naczynia połączone i przepływ od różnicy ciśnień gazu (dawne
        // wyrównywanie samą grawitacją walczyło z ciśnieniem gazu).
        self.step_liquid_pressure_flow();
        self.audit_stage(Stage::Liquid);
        lap(8);
        self.step_gravity_solid();
        self.step_pumps();
        self.audit_stage(Stage::Solids);
        self.end_tick();
        lap(9);
    }

    /// Liczba podkroków ticku wynikająca z najszybszej powierzchni bryły.
    /// (Rasteryzacja brył jest gładka — `RotatingBody::inside_smooth` — więc
    /// ruch styczny brzegu prawie nie zmienia zajęcia komórek.)
    /// Liczba podkroków ticku: powierzchnia bryły ma przesunąć się wzdłuż
    /// normalnej o ≤ 0,5 komórki na podkrok. Liczy się tylko składowa
    /// normalna (ona wypycha gaz) — obracająca się tarcza prawie nie zmienia
    /// zajęcia komórek. Normalne wygładzone po sąsiednich punktach brzegu
    /// (promień ~2 komórek), żeby schodki rastra nie udawały ruchomych ścianek.
    pub(crate) fn body_substeps_needed(&self, dt: f32) -> usize {
        // Limit podkroków (SBX_MAX_SUBSTEPS — do eksperymentów).
        static MAX_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let mut max_substeps = MAX_OVERRIDE.get_or_init(|| std::env::var("SBX_MAX_SUBSTEPS").ok().and_then(|v| v.parse().ok())).unwrap_or(8);
        /// Limit dla brył bez kolizji: przy zbyt dużym kroku zamiatanie
        /// komórek przy ścianie rozsadza gaz (NaN w całym świecie).
        const MAX_SUBSTEPS_SLIDING: usize = 32;
        /// Maks. przesunięcie powierzchni (wzdłuż normalnej) na podkrok [komórki].
        const BODY_MAX_SHIFT_CELLS: f32 = 0.5;
        let mut max_shift = BODY_MAX_SHIFT_CELLS;
        if let Some((n, sh)) = self.substep_override {
            max_substeps = n;
            max_shift = sh;
        }
        let cs = heat::CELL_SIZE_M;
        // Przewidywana prędkość kątowa i liniowa: silnik może w tym ticku
        // rozpędzić bryłę od zera do swojej prędkości, a przekładnie i listwy
        // przenoszą ją dalej — podkroki muszą to uwzględnić z góry.
        let nb = self.rotating_bodies.len();
        let mut w_pred: Vec<f32> = self.rotating_bodies.iter().map(|b| b.angular_vel.abs()).collect();
        let mut v_pred: Vec<f32> = vec![0.0; nb];
        for j in &self.joints {
            if let crate::simulation::joints::JointKind::Revolute { motor: Some(m), .. } = j.kind {
                let rel = m.speed_rad_s.abs() + j.body_a.map(|a| w_pred[a]).unwrap_or(0.0);
                w_pred[j.body_b] = w_pred[j.body_b].max(rel);
            }
        }
        for _ in 0..3 {
            for j in &self.joints {
                match j.kind {
                    crate::simulation::joints::JointKind::Gear { ratio, engaged: true, .. } => {
                        if let Some(a) = j.body_a {
                            let r = ratio.abs().max(1e-3);
                            w_pred[j.body_b] = w_pred[j.body_b].max(r * w_pred[a]);
                            w_pred[a] = w_pred[a].max(w_pred[j.body_b] / r);
                        }
                    }
                    crate::simulation::joints::JointKind::RackPinion { radius_m, engaged: true, .. } => {
                        if let Some(a) = j.body_a {
                            v_pred[j.body_b] = v_pred[j.body_b].max(radius_m.abs() * w_pred[a]);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut v_max = 0.0f32;
        let mut v_slide = 0.0f32;
        for (bi, b) in self.rotating_bodies.iter().enumerate() {
            if b.sleeping || b.fixed {
                continue;
            }
            let w_eff = if b.angular_vel >= 0.0 { w_pred[bi] } else { -w_pred[bi] };
            v_max = v_max.max(v_pred[bi]);
            for &(lx, ly, _, _) in &b.surface_points {
                let Some((nx, ny)) = b.shape_normal(lx, ly, cs) else { continue };
                let (wnx, wny) = b.rotate(nx, ny);
                let (rx, ry) = b.rotate(lx, ly);
                let (vx, vy) = (b.vel_x - w_eff * ry, b.vel_y + w_eff * rx);
                v_max = v_max.max((vx * wnx + vy * wny).abs());
                if b.no_collide {
                    // Bryła bez kolizji ślizga się ciasno po ścianie (wirnik
                    // Wankla): jej ostre krawędzie zamiatają komórki przy
                    // ścianie także ruchem stycznym — liczy się pełna prędkość.
                    v_slide = v_slide.max((vx * vx + vy * vy).sqrt());
                }
            }
        }
        let n = |v: f32| (v * dt / (max_shift * cs)).ceil() as usize;
        n(v_max).clamp(1, max_substeps).max(n(v_slide).min(MAX_SUBSTEPS_SLIDING))
    }

    /// Diagnostyka dla pętli gry: (liczba aktywnych chunków, liczba
    /// wszystkich chunków). Przydatne do wyświetlenia w UI/konsoli, żeby
    /// widzieć, jak bardzo dirty-chunk tracking realnie odciąża silnik przy
    /// konkretnej scenie gracza.
    pub fn world_boundary(&self) -> WorldBoundary {
        self.world_boundary
    }

    /// Zmienia brzeg świata (ustawienie sceny); budzi cały świat, żeby gaz
    /// przy brzegu od razu poczuł nowy warunek.
    pub fn set_world_boundary(&mut self, boundary: WorldBoundary) {
        if self.world_boundary != boundary {
            self.world_boundary = boundary;
            self.wake_rect(0, 0, self.width as isize - 1, self.height as isize - 1);
        }
    }

    /// Podłącza (albo odłącza) solver ciśnienia na GPU.
    pub fn set_gpu_solver(&mut self, gpu: Option<Box<crate::simulation::gpu_fluid::GpuFluid>>) {
        self.gpu = gpu;
    }

    pub fn take_gpu_solver(&mut self) -> Option<Box<crate::simulation::gpu_fluid::GpuFluid>> {
        self.gpu.take()
    }

    pub fn gpu_solver_name(&self) -> Option<&str> {
        self.gpu.as_ref().map(|g| g.adapter_name.as_str())
    }

    pub fn active_chunk_stats(&self) -> (usize, usize) {
        (self.chunk_active.iter().filter(|&&a| a).count(), self.chunk_active.len())
    }

    pub fn material_at(&self, x: usize, y: usize) -> Material {
        self.material[self.idx(x, y)]
    }

    #[allow(dead_code)] // API danych — użyte w testach, docelowo też pod czujniki (krok 8)
    pub fn temperature_at(&self, x: usize, y: usize) -> f32 {
        self.temperature[self.idx(x, y)]
    }

    #[allow(dead_code)]
    pub fn oxygen_at(&self, x: usize, y: usize) -> f32 {
        self.gas[self.idx(x, y)][Species::O2 as usize]
    }

    #[allow(dead_code)]
    pub fn smoke_at(&self, x: usize, y: usize) -> f32 {
        let g = &self.gas[self.idx(x, y)];
        g[Species::CO2 as usize] + g[Species::Soot as usize]
    }

    /// Gęstość cząstkowa gatunku w komórce [kg/m³].
    #[allow(dead_code)]
    pub fn species_at(&self, x: usize, y: usize, s: Species) -> f32 {
        self.gas[self.idx(x, y)][s as usize]
    }

    #[allow(dead_code)]
    pub fn fuel_fraction_at(&self, x: usize, y: usize) -> f32 {
        self.fuel_fraction[self.idx(x, y)]
    }

    #[allow(dead_code)]
    pub fn composition_at(&self, x: usize, y: usize) -> Composition {
        self.composition[self.idx(x, y)]
    }

    #[allow(dead_code)]
    pub fn velocity_at(&self, x: usize, y: usize) -> (f32, f32) {
        self.cell_velocity(x, y)
    }

    #[allow(dead_code)]
    pub fn pressure_at(&self, x: usize, y: usize) -> f32 {
        // Nadciśnienie względem hydrostatycznego otoczenia w tym wierszu
        // (różnica liczona w f64 — wartości bezwzględne ~1e5 Pa).
        let i = self.idx(x, y);
        let p = if properties(self.material[i]).is_gas {
            self.cell_gas_pressure(i)
        } else {
            self.local_headspace_pressure_pa(i) as f64
        };
        (p - self.ambient_pressure_row(y as isize)) as f32
    }

    /// Ciśnienie bezwzględne [Pa]: dla gazu z równania stanu, dla cieczy/
    /// ciał stałych — ciśnienie gazu nad nimi (nagłowie).
    pub fn absolute_pressure_at(&self, x: usize, y: usize) -> f32 {
        let i = self.idx(x, y);
        if properties(self.material[i]).is_gas {
            self.cell_gas_pressure(i) as f32
        } else {
            self.local_headspace_pressure_pa(i)
        }
    }

    /// Zmiana globalnych parametrów solvera w locie (spec. sekcja 5: "zmienialne
    /// z poziomu configu/UI"). Dolne klamry chronią przed fizycznie bez sensu
    /// wartościami (zerowe/ujemne ciśnienie bezwzględne, ujemna grawitacja).
    pub fn set_ambient_pressure(&mut self, pa: f32) {
        self.ambient_pressure_pa = pa.max(100.0);
        self.rebuild_ambient_profile();
        // Krawędzie świata (atmosfera) się zmieniły — budzimy brzeg.
        let (w, h) = (self.width as isize, self.height as isize);
        self.wake_rect(0, 0, w - 1, 0);
        self.wake_rect(0, h - 1, w - 1, h - 1);
        self.wake_rect(0, 0, 0, h - 1);
        self.wake_rect(w - 1, 0, w - 1, h - 1);
    }

    pub fn set_gravity(&mut self, g: f32) {
        self.gravity_m_s2 = g.max(0.0);
        self.rebuild_ambient_profile();
        self.wake_rect(0, 0, self.width as isize - 1, self.height as isize - 1);
    }

    #[cfg(test)]
    fn set_velocity_for_test(&mut self, x: usize, y: usize, vx: f32, vy: f32) {
        self.set_cell_face_velocity(x, y, vx, vy);
    }

    /// Czy chunk zawierający (x, y) jest aktywny NA NASTĘPNY tick (stan
    /// `chunk_active` ustawiony przez ostatnie `end_tick`) — do testowania
    /// usypiania/wybudzania konkretnego obszaru bez zgadywania progów.
    #[cfg(test)]
    fn chunk_active_at_for_test(&self, x: usize, y: usize) -> bool {
        let cx = x / CHUNK_SIZE;
        let cy = y / CHUNK_SIZE;
        self.chunk_active[cy * self.chunks_x + cx]
    }

    /// Dywergencja prędkości ścianek komórki [1/s].
    #[cfg(test)]
    fn measure_divergence_for_test(&self, x: usize, y: usize) -> f32 {
        let dx = heat::CELL_SIZE_M;
        (self.face_u[self.u_idx(x + 1, y)] - self.face_u[self.u_idx(x, y)]
            + self.face_v[self.v_idx(x, y + 1)]
            - self.face_v[self.v_idx(x, y)])
            / dx
    }

    /// Ustawia materiał komórki i resetuje wszystkie pola do stanu spójnego z
    /// nowym materiałem — stawianie nowego materiału to inna "cząstka", nie
    /// powinna dziedziczyć żaru/paliwa/tlenu tego, co tu wcześniej było.
    pub fn set_material(&mut self, x: usize, y: usize, m: Material) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.material[i] = m;
        self.temperature[i] = match m {
            Material::Ice => 273.0,              // lód zawsze zaczyna zimny
            Material::LiquidNitrogen => 77.0,    // LN2 zawsze zaczyna ultra-zimny
            _ => AMBIENT_TEMPERATURE,
        };
        // fuel_fraction: paliwo stałe — pozostały ułamek paliwa; ciecz —
        // wypełnienie komórki (1 = pełna).
        self.fuel_fraction[i] = if properties(m).flammable || is_liquid(m) { 1.0 } else { 0.0 };
        self.latent_energy_buffer[i] = 0.0;
        self.ignition_progress[i] = 0.0;
        self.heat_release[i] = 0.0;
        self.composition[i] = match m {
            Material::Water => composition::pure(SubstanceId::Water),
            _ => EMPTY_COMPOSITION,
        };
        // Gaz: nowa komórka gazowa dostaje gaz o ciśnieniu otoczenia w tym
        // wierszu (powietrze, a dla pary — czystą parę wodną), zamknięty zawór
        // — kieszeń powietrza (otwarcie ją odsłania); inny nie-gaz nie niesie
        // gazu.
        let p_amb = self.ambient_pressure_row(y as isize);
        let t = self.temperature[i] as f64;
        let holds_air = properties(m).is_gas || matches!(m, Material::Valve | Material::CheckValve);
        self.gas[i] = if holds_air { species::air_state(p_amb, t) } else { species::NO_GAS };
        self.pressure[i] = if properties(m).is_gas { p_amb as f32 } else { 0.0 };
        self.pressure_peak[i] = self.pressure[i];
        self.pressure_solved[i] = self.pressure[i];
        if !properties(m).is_gas {
            // Nowa przeszkoda: zerujemy prędkości ścianek komórki.
            self.set_cell_face_velocity(x, y, 0.0, 0.0);
        }
    }

    /// Stawia ciecz o zadanym, dowolnym składzie (krok 7) — np. zacier do
    /// bimbrownicy (mieszanina wody i etanolu). `paint_circle` zawsze stawia
    /// CZYSTĄ wodę; to osobna metoda, żeby nie przeciążać najczęstszego,
    /// prostego przypadku opcjonalnym parametrem składu.
    pub fn paint_liquid_mixture(&mut self, cx: isize, cy: isize, radius: isize, mix: Composition) {
        self.wake_rect(cx - radius, cy - radius, cx + radius, cy + radius);
        self.paint_circle(cx, cy, radius, Material::Water);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
                    let i = self.idx(x as usize, y as usize);
                    self.composition[i] = mix;
                }
            }
        }
    }

    /// Ustawia skład i temperaturę gazu w komórce gazowej (sceny startowe,
    /// np. kocioł z parą pod ciśnieniem). `gas` — gęstości gatunków [kg/m³].
    pub fn set_gas_state(&mut self, x: usize, y: usize, gas: GasState, t: f32) {
        let i = self.idx(x, y);
        if !properties(self.material[i]).is_gas {
            return;
        }
        self.gas[i] = gas;
        self.temperature[i] = t;
        let p = self.cell_gas_pressure(i) as f32;
        self.pressure[i] = p;
        self.pressure_solved[i] = p;
        self.wake_cell(x, y);
    }

    pub fn set_temperature(&mut self, x: usize, y: usize, t: f32) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.temperature[i] = t;
    }

    /// Wprost ustawia stężenie tlenu — głównie do testów (np. symulacja
    /// "zadymionej piwnicy" bez czekania na dyfuzję).
    #[allow(dead_code)]
    pub fn set_oxygen(&mut self, x: usize, y: usize, o2_density: f32) {
        // Zmienia tlen, zachowując ciśnienie: brakująca/nadmiarowa masa
        // molowo uzupełniana azotem.
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        let mo2 = species::props(Species::O2).molar_mass;
        let mn2 = species::props(Species::N2).molar_mass;
        let d_o2 = o2_density - self.gas[i][Species::O2 as usize];
        self.gas[i][Species::O2 as usize] = o2_density.max(0.0);
        let dn2 = -(d_o2 as f64) / mo2 * mn2;
        let n2 = &mut self.gas[i][Species::N2 as usize];
        *n2 = (*n2 as f64 + dn2).max(0.0) as f32;
    }

    /// Materiał sąsiada dla logiki ruchu grawitacyjnego: poza siatką = Wall
    /// (świat jest zamkniętym pudełkiem). Inny warunek brzegowy niż w dyfuzji
    /// gazów/ciepła (tam poza siatką jest otwarta atmosfera, nie kamień).
    fn material_i(&self, x: isize, y: isize) -> Material {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            Material::Wall
        } else {
            self.material_at(x as usize, y as usize)
        }
    }

    pub fn paint_circle(&mut self, cx: isize, cy: isize, radius: isize, m: Material) {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
                    self.set_material(x as usize, y as usize, m);
                }
            }
        }
    }

    /// "Iskra" — podnosi temperaturę w promieniu bez zmiany materiału. Jedyne
    /// źródło zapłonu: ogień to stan energetyczny drewna w kontakcie z
    /// powietrzem, nie osobna, stawialna substancja.
    pub fn heat_circle(&mut self, cx: isize, cy: isize, radius: isize, temperature: f32) {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
                    self.set_temperature(x as usize, y as usize, temperature);
                }
            }
        }
    }
}

/// Gęstość O₂ w powietrzu otoczenia przy standardowych warunkach [kg/m³].
fn ambient_o2_density() -> f32 {
    (species::air_density(pressure::DEFAULT_AMBIENT_PRESSURE_PA as f64, AMBIENT_TEMPERATURE as f64)
        * species::AIR_MASS_FRACTION_O2) as f32
}

fn bilerp(a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32) -> f32 {
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
}
