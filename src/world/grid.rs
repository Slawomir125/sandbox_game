//! Krok 3 roadmapy: pełny (na tym etapie) model spalania paliwo+tlen z bazy
//! materiałów (specyfikacja, sekcja 6). Zastępuje placeholder z kroku 2
//! (`BURN_DURATION_TICKS`) prawdziwym bilansem: drewno płonie tylko w
//! kontakcie z powietrzem, zużywa realny tlen wg stechiometrii, produkuje dym
//! (zachowanie masy: produkty = paliwo + zużyty utleniacz), a przy zbyt niskim
//! stężeniu O2 w sąsiedztwie po prostu gaśnie — bez żadnego zewnętrznego stanu
//! "płonie/nie płonie", warunek liczony na nowo co tick (reakcja-dyfuzja,
//! zgodnie z opisem w spec.).
//!
//! Wciąż BEZ chunków/dirty-tracking (krok 9), BEZ ciśnienia/velocity (krok 4+)
//! i BEZ entalpii/ciepła utajonego (krok 6) — dym i tlen na razie tylko
//! dyfundują, prawdziwa konwekcja (unoszenie się) czeka na pole velocity.

use crate::materials::composition::{self, Composition, SubstanceId, EMPTY_COMPOSITION};
use crate::materials::{properties, Material, AMBIENT_TEMPERATURE};
use crate::simulation::automation::{Actuator, AutomationRule, Sensor};
use crate::simulation::falling_body::{
    FallingBody, FallingBodyCellSpec, MAX_FALLING_BODIES, MAX_FALLING_BODY_CELLS,
    REST_SPEED_M_S, REST_TICKS, TERMINAL_VELOCITY_M_S,
};
use crate::simulation::joints::{PivotJoint, RodJoint, SliderJoint};
use crate::simulation::rotating_body::{
    RotatingBody, RotatingBodyCell, RotatingBodyCellSpec, ANGULAR_DAMPING,
    LINEAR_DAMPING, MAX_ANGULAR_VELOCITY_RAD_S, MAX_ROTATING_BODIES, MAX_ROTATING_BODY_CELLS,
    ORIENTATION_BUCKETS, RESTITUTION, SLEEP_ANGULAR_SPEED_RAD_S, SLEEP_LINEAR_SPEED_M_S,
    SLEEP_TICKS, TERMINAL_VELOCITY_M_S as ROTATING_TERMINAL_VELOCITY_M_S,
};
use crate::simulation::{combustion, gas, heat, pressure};
use rayon::prelude::*;

mod thermal;
mod fluid;
mod phase;
mod cellular;
mod falling;
mod rotating;
mod joint_solver;
mod pumps;
mod automation_step;
mod render;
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
    /// kg O2 / m³ w danej komórce — tylko komórki Empty faktycznie magazynują
    /// gazowy tlen w tym modelu (ciecze/ciała stałe zawsze mają 0).
    oxygen: Vec<f32>,
    oxy_scratch: Vec<f32>,
    /// kg dymu(+CO2) / m³ — produkt spalania, też tylko w komórkach Empty.
    smoke: Vec<f32>,
    smoke_scratch: Vec<f32>,
    /// Ułamek pozostałego paliwa (0..1) — tylko dla Material::Wood.
    fuel_fraction: Vec<f32>,
    /// J/kg — postęp bieżącej przemiany fazowej (krok 6). 0 = całkowicie
    /// ciecz, materiał.latent_heat_vaporization = całkowicie gaz. Sens tylko
    /// dla Material::Water/Steam — ta sama wielkość interpretowana w obie
    /// strony (rośnie przy wrzeniu, maleje przy skraplaniu).
    latent_energy_buffer: Vec<f32>,
    /// Skład mieszaniny (krok 7) — sens tylko dla Material::Water/Steam.
    /// Dla wszystkich innych materiałów: EMPTY_COMPOSITION (nieużywane).
    composition: Vec<Composition>,
    /// Reguły automatyki (krok 8): czujnik -> próg -> siłownik.
    automation_rules: Vec<AutomationRule>,
    /// m/s, tylko komórki Empty faktycznie "płyną" w tym modelu — ciała stałe
    /// i woda są dla przepływu nieprzepuszczalne (prędkość zawsze zerowana).
    velocity_x: Vec<f32>,
    velocity_y: Vec<f32>,
    vx_scratch: Vec<f32>,
    vy_scratch: Vec<f32>,
    /// Pa — korekta ciśnienia z projekcji Stable Fluids (rozwiązanie ∇²p=(ρ/dt)∇·u).
    /// To jest mnożnik Lagrange'a bezdywergencyjności, NIE ciśnienie bezwzględne
    /// gazu — tego dostarcza dopiero `gas_moles` niżej (patrz simulation/gas.rs).
    pressure: Vec<f32>,
    pressure_scratch: Vec<f32>,
    /// Scratch dla `project`: komórka jest gazem i nie należy do RotatingBody.
    open_gas_scratch: Vec<bool>,
    divergence: Vec<f32>,
    /// mol gazu w komórce — dopiero to daje ściśliwość: sprężenie/rozprężenie,
    /// realne nadciśnienie w zamkniętym zbiorniku, lokalny (nie globalny) punkt
    /// wrzenia. Sens tylko dla komórek gazowych; gdzie indziej nieużywane.
    /// Patrz simulation/gas.rs.
    gas_moles: Vec<f32>,
    gas_moles_scratch: Vec<f32>,
    /// Parametry globalne solvera, zmienialne w locie (specyfikacja, sekcja 5:
    /// "Ciśnienie otoczenia, grawitacja... zmienialne z poziomu configu/UI").
    pub ambient_pressure_pa: f32,
    pub gravity_m_s2: f32,
    /// Temperatura docelowa płomieni [K] — sterowana suwakiem w UI.
    /// Default 1200K (drewno/węgiel), może być zwiększona do 3000K dla intensywniejszego ognia.
    pub flame_target_k: f32,
    tick: u64,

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
    /// Scratch bufor "odwiedzone" dla step_liquid_pressure_equalize —
    /// trzymany jako pole, żeby nie alokować co tick.
    liquid_equalize_scratch: Vec<bool>,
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

    // ── Faza 3: jointy (pivot napędzany, slider, sztywny korbowód) ─────
    pivot_joints: Vec<PivotJoint>,
    slider_joints: Vec<SliderJoint>,
    rod_joints: Vec<RodJoint>,
}

impl Grid {
    pub fn new(width: usize, height: usize) -> Self {
        let o2_ambient = ambient_o2_density();
        let chunks_x = width.div_ceil(CHUNK_SIZE);
        let chunks_y = height.div_ceil(CHUNK_SIZE);
        Self {
            width,
            height,
            chunks_x,
            chunks_y,
            // Wszystko aktywne na starcie — patrz komentarz przy polu chunk_active.
            chunk_active: vec![true; chunks_x * chunks_y],
            process_chunks: vec![true; chunks_x * chunks_y],
            process_mask: vec![true; width * height],
            liquid_equalize_scratch: vec![false; width * height],
            liquid_pending_chunks: vec![false; chunks_x * chunks_y],
            material: vec![Material::Empty; width * height],
            temperature: vec![AMBIENT_TEMPERATURE; width * height],
            temp_scratch: vec![AMBIENT_TEMPERATURE; width * height],
            oxygen: vec![o2_ambient; width * height],
            oxy_scratch: vec![o2_ambient; width * height],
            smoke: vec![0.0; width * height],
            smoke_scratch: vec![0.0; width * height],
            fuel_fraction: vec![0.0; width * height],
            latent_energy_buffer: vec![0.0; width * height],
            composition: vec![EMPTY_COMPOSITION; width * height],
            automation_rules: Vec::new(),
            velocity_x: vec![0.0; width * height],
            velocity_y: vec![0.0; width * height],
            vx_scratch: vec![0.0; width * height],
            vy_scratch: vec![0.0; width * height],
            pressure: vec![0.0; width * height],
            pressure_scratch: vec![0.0; width * height],
            open_gas_scratch: vec![true; width * height],
            divergence: vec![0.0; width * height],
            gas_moles: vec![
                gas::moles_at(pressure::DEFAULT_AMBIENT_PRESSURE_PA, AMBIENT_TEMPERATURE);
                width * height
            ],
            gas_moles_scratch: vec![
                gas::moles_at(pressure::DEFAULT_AMBIENT_PRESSURE_PA, AMBIENT_TEMPERATURE);
                width * height
            ],
            ambient_pressure_pa: pressure::DEFAULT_AMBIENT_PRESSURE_PA,
            gravity_m_s2: pressure::DEFAULT_GRAVITY_M_S2,
            flame_target_k: heat::DEFAULT_FLAME_TARGET_TEMP_K,
            tick: 0,
            falling_bodies: Vec::new(),
            falling_body_mask: vec![false; width * height],
            rotating_bodies: Vec::new(),
            rotating_body_mask: vec![false; width * height],
            pivot_joints: Vec::new(),
            slider_joints: Vec::new(),
            rod_joints: Vec::new(),
        }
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
        let is_liquid = matches!(m, Material::Water | Material::Gasoline | Material::LiquidNitrogen);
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
        const VEL_EPS: f32 = 0.1;
        const TEMP_EPS: f32 = 0.25;
        const PRESSURE_EPS: f32 = 1.0;
        const SMOKE_EPS: f32 = 1e-6;
        const O2_EPS: f32 = 1e-6;
        if self.velocity_x[i].abs() > VEL_EPS || self.velocity_y[i].abs() > VEL_EPS {
            return true;
        }
        if (self.temperature[i] - AMBIENT_TEMPERATURE).abs() > TEMP_EPS {
            return true;
        }
        if self.latent_energy_buffer[i] != 0.0 {
            return true;
        }
        if self.pressure[i].abs() > PRESSURE_EPS {
            return true;
        }
        let m = self.material[i];
        if m == Material::Fire {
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
        if m == Material::Empty && (self.oxygen[i] - ambient_o2_density()).abs() > O2_EPS {
            return true;
        }
        if self.smoke[i] > SMOKE_EPS {
            return true;
        }
        if properties(m).movable {
            let x = i % self.width;
            let y = i / self.width;
            if self.cell_has_fall_potential(x, y, m) {
                return true;
            }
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

    /// Diagnostyka dla pętli gry: (liczba aktywnych chunków, liczba
    /// wszystkich chunków). Przydatne do wyświetlenia w UI/konsoli, żeby
    /// widzieć, jak bardzo dirty-chunk tracking realnie odciąża silnik przy
    /// konkretnej scenie gracza.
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
        self.oxygen[self.idx(x, y)]
    }

    #[allow(dead_code)]
    pub fn smoke_at(&self, x: usize, y: usize) -> f32 {
        self.smoke[self.idx(x, y)]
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
        let i = self.idx(x, y);
        (self.velocity_x[i], self.velocity_y[i])
    }

    #[allow(dead_code)]
    pub fn pressure_at(&self, x: usize, y: usize) -> f32 {
        self.pressure[self.idx(x, y)]
    }

    /// Rzeczywiste ciśnienie bezwzględne (Pa) w tej komórce — to samo, które
    /// napędza step_phase_transitions/apply_buoyancy, liczone z gas_moles.
    /// W odróżnieniu od `pressure_at`, które zwraca pole korekcji z projekcji
    /// Stable Fluids (poprawny mnożnik Lagrange'a do wymuszenia zerowej
    /// dywergencji prędkości, ale bez związku z rzeczywistym sprężeniem w
    /// statycznym, szczelnym zbiorniku — tam prędkość i tak jest bliska zeru,
    /// więc `pressure_at` będzie bliskie zeru niezależnie od realnego ciśnienia).
    pub fn absolute_pressure_at(&self, x: usize, y: usize) -> f32 {
        let i = self.idx(x, y);
        if properties(self.material[i]).is_gas {
            gas::pressure_from_moles(self.gas_moles[i], self.temperature[i])
        } else {
            self.local_headspace_pressure_pa(i)
        }
    }

    /// Zmiana globalnych parametrów solvera w locie (spec. sekcja 5: "zmienialne
    /// z poziomu configu/UI"). Dolne klamry chronią przed fizycznie bez sensu
    /// wartościami (zerowe/ujemne ciśnienie bezwzględne, ujemna grawitacja).
    pub fn set_ambient_pressure(&mut self, pa: f32) {
        self.ambient_pressure_pa = pa.max(100.0);
    }

    pub fn set_gravity(&mut self, g: f32) {
        self.gravity_m_s2 = g.max(0.0);
    }

    #[cfg(test)]
    fn set_velocity_for_test(&mut self, x: usize, y: usize, vx: f32, vy: f32) {
        let i = self.idx(x, y);
        self.velocity_x[i] = vx;
        self.velocity_y[i] = vy;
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

    /// Dywergencja centralnymi różnicami w danym punkcie — do testowania
    /// projekcji w izolacji, bez przechodzenia przez pełny step_pressure.
    #[cfg(test)]
    fn measure_divergence_for_test(&self, x: usize, y: usize) -> f32 {
        let dx = heat::CELL_SIZE_M;
        let (xi, yi) = (x as isize, y as isize);
        let (vx_l, _) = self.velocity_ghost(xi - 1, yi);
        let (vx_r, _) = self.velocity_ghost(xi + 1, yi);
        let (_, vy_u) = self.velocity_ghost(xi, yi - 1);
        let (_, vy_d) = self.velocity_ghost(xi, yi + 1);
        (vx_r - vx_l) / (2.0 * dx) + (vy_d - vy_u) / (2.0 * dx)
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
        self.fuel_fraction[i] = if properties(m).flammable { 1.0 } else { 0.0 };
        self.oxygen[i] = if m == Material::Empty {
            ambient_o2_density()
        } else {
            0.0
        };
        self.smoke[i] = 0.0;
        self.velocity_x[i] = 0.0;
        self.velocity_y[i] = 0.0;
        self.pressure[i] = 0.0;
        self.gas_moles[i] = if properties(m).is_gas {
            gas::moles_at(self.ambient_pressure_pa, self.temperature[i])
        } else {
            0.0
        };
        self.latent_energy_buffer[i] = 0.0;
        self.composition[i] = match m {
            Material::Water | Material::Steam => composition::pure(SubstanceId::Water),
            _ => EMPTY_COMPOSITION,
        };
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

    pub fn set_temperature(&mut self, x: usize, y: usize, t: f32) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.temperature[i] = t;
    }

    /// Wprost ustawia stężenie tlenu — głównie do testów (np. symulacja
    /// "zadymionej piwnicy" bez czekania na dyfuzję).
    #[allow(dead_code)]
    pub fn set_oxygen(&mut self, x: usize, y: usize, o2_density: f32) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.oxygen[i] = o2_density;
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

    /// Impuls fali uderzeniowej (krok 5, spec. sekcja 5): wstrzykuje radialnie
    /// skierowaną prędkość w epicentrum, TYLKO w komórki Empty (gaz jest
    /// jedynym nośnikiem pola velocity w tym modelu — patrz krok 4). To NIE
    /// jest bezpośredni zapis do pola pressure (taki zapis zostałby i tak
    /// nadpisany przy najbliższej projekcji — pressure jest w tej architekturze
    /// zawsze PRZELICZANE z dywergencji velocity, nie trzymane jako niezależny
    /// stan). Fizycznie to zresztą i tak poprawniejszy model: wybuch to nagłe
    /// wstrzyknięcie PĘDU, a solver "tego samego" (spec.) przelicza z niego
    /// ciśnienie — dokładnie tak, jak w rzeczywistości ciśnienie fali
    /// uderzeniowej powstaje jako odpowiedź ośrodka na gwałtowną ekspansję.
    ///
    /// WAŻNE zastrzeżenie: Stable Fluids to solver eliptyczny (rzutowanie na
    /// pole bezdywergencyjne), nie równanie falowe — więc to, co tu powstaje,
    /// rozchodzi się dyfuzyjnie/relaksacyjnie przez kolejne ticki (patrz
    /// JACOBI_ITERATIONS i notatka w kroku 4 o zbieżności), NIE jako ostry,
    /// fizycznie poprawny front akustyczny. Spec. świadomie wybrał ten solver
    /// dla stabilności numerycznej kosztem tej dokładności (patrz uzasadnienie
    /// w simulation/pressure.rs).
    pub fn inject_shockwave(&mut self, cx: isize, cy: isize, radius: isize, peak_velocity_m_s: f32) {
        self.wake_rect(cx - radius, cy - radius, cx + radius, cy + radius);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let dist_sq = dx * dx + dy * dy;
                if dist_sq > radius * radius {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if x < 0 || y < 0 || (x as usize) >= self.width || (y as usize) >= self.height {
                    continue;
                }
                let i = self.idx(x as usize, y as usize);
                if !properties(self.material[i]).is_gas {
                    continue; // tylko gaz niesie prędkość w tym modelu
                }
                let dist = (dist_sq as f32).sqrt().max(0.001);
                let falloff = 1.0 - dist / radius.max(1) as f32; // liniowy spadek do zera na brzegu
                let (ndx, ndy) = (dx as f32 / dist, dy as f32 / dist);
                self.velocity_x[i] += ndx * peak_velocity_m_s * falloff;
                self.velocity_y[i] += ndy * peak_velocity_m_s * falloff;
            }
        }
    }
}

fn ambient_o2_density() -> f32 {
    properties(Material::Empty).density * combustion::O2_MASS_FRACTION_OF_AIR
}

/// Dyfuzja gazu (tlen/dym) TYLKO przez komórki Empty: ciała stałe i ciecze są
/// dla gazu nieprzepuszczalne (warunek Neumanna — sąsiad nie-Empty po prostu
/// nie bierze udziału w wymianie, nie "blokuje zerem"). Poza siatką: otwarta
/// atmosfera w stałej wartości brzegowej (rezerwuar).
#[allow(clippy::too_many_arguments)]
fn diffuse_gas_in_air(
    material: &[Material],
    field: &[f32],
    scratch: &mut [f32],
    mask: &[bool],
    rotating_mask: &[bool],
    width: usize,
    height: usize,
    diffusivity: f32,
    dt: f32,
    boundary_value: f32,
) {
    let dx2 = heat::CELL_SIZE_M * heat::CELL_SIZE_M;
    scratch.par_iter_mut().enumerate().for_each(|(i, out)| {
        if !mask[i] {
            *out = field[i];
            return;
        }
        let x = (i % width) as isize;
        let y = (i / width) as isize;
        // Zajęta przez RotatingBody: traktowana jak przeszkoda, tak samo
        // jak dowolny inny materiał niebędący powietrzem (patrz komentarz
        // przy diffuse_temperature).
        if material[i] != Material::Empty || rotating_mask[i] {
            *out = 0.0;
            return;
        }
        let v_self = field[i];
        let mut sum = 0.0f32;
        for &(nx, ny) in &[(x-1,y),(x+1,y),(x,y-1),(x,y+1)] {
            if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                sum += boundary_value - v_self;
            } else {
                let n_i = ny as usize * width + nx as usize;
                if material[n_i] == Material::Empty && !rotating_mask[n_i] {
                    sum += field[n_i] - v_self;
                }
            }
        }
        *out = v_self + dt * diffusivity * sum / dx2;
    });
}

fn bilerp(a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32) -> f32 {
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
}

/// Próbkowanie biliniowe pola skalarnego w punkcie o współrzędnych ułamkowych
/// (w jednostkach indeksu komórki, nie metrach) — rdzeń adwekcji semi-Lagrange'a.
/// Przycina do granic siatki (clamp-to-edge): prosty, stabilny wybór warunku
/// brzegowego dla samplowania, standardowy w tego typu solverach.
fn sample_scalar_bilinear(field: &[f32], fx: f32, fy: f32, width: usize, height: usize) -> f32 {
    let fx = fx.clamp(0.0, (width - 1) as f32);
    let fy = fy.clamp(0.0, (height - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let i00 = y0 * width + x0;
    let i10 = y0 * width + x1;
    let i01 = y1 * width + x0;
    let i11 = y1 * width + x1;
    bilerp(field[i00], field[i10], field[i01], field[i11], tx, ty)
}

fn sample_vector_bilinear(
    vx: &[f32],
    vy: &[f32],
    fx: f32,
    fy: f32,
    width: usize,
    height: usize,
) -> (f32, f32) {
    (
        sample_scalar_bilinear(vx, fx, fy, width, height),
        sample_scalar_bilinear(vy, fx, fy, width, height),
    )
}

/// Adwekcja pola skalarnego w gazie polem velocity. `phase_check` decyduje,
/// które komórki "biorą udział": dla temperatury to `is_gas` (dowolny gaz,
/// para włącznie — krok 6), dla tlenu/dymu to nadal wyłącznie
/// `material == Material::Empty` (para nie miesza się z powietrzem w tym
/// modelu — tak samo "nieprzepuszczalna" dla O2/dymu jak każde ciało stałe,
/// świadome uproszczenie do czasu pełnego `composition` z kroku 7).
#[allow(clippy::too_many_arguments)]
fn advect_scalar_in_air(
    material: &[Material],
    vx: &[f32],
    vy: &[f32],
    field: &[f32],
    scratch: &mut [f32],
    mask: &[bool],
    width: usize,
    height: usize,
    dt: f32,
    phase_check: fn(Material) -> bool,
) {
    let dx = heat::CELL_SIZE_M;
    scratch.par_chunks_mut(width).enumerate().for_each(|(y, out_row)| {
        for (x, out) in out_row.iter_mut().enumerate() {
            let i = y * width + x;
            if !mask[i] || !phase_check(material[i]) {
                *out = field[i];
                continue;
            }
            let back_x = x as f32 - dt * vx[i] / dx;
            let back_y = y as f32 - dt * vy[i] / dx;
            *out = sample_scalar_bilinear(field, back_x, back_y, width, height);
        }
    });
}

fn is_gas_phase(m: Material) -> bool {
    properties(m).is_gas
}

fn is_air(m: Material) -> bool {
    m == Material::Empty
}
