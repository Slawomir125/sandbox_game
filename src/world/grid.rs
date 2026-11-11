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

    // ---------------------------------------------------------------
    // Faza 1 pipeline (specyfikacja, sekcja 9): dyfuzja + spalanie
    // ---------------------------------------------------------------

    pub fn step_heat_and_combustion(&mut self, dt: f32) {
        self.diffuse_temperature(dt);
        self.diffuse_oxygen(dt);
        self.diffuse_smoke(dt);
        self.step_combustion(dt);
    }

    fn diffuse_temperature(&mut self, dt: f32) {
        let dx2 = heat::CELL_SIZE_M * heat::CELL_SIZE_M;
        let ambient_k = properties(Material::Empty).thermal_conductivity;
        let width = self.width;
        let height = self.height;
        // Separate borrows: temperature+material = read-only, temp_scratch = write-only.
        // Rayon requires both to be Sync, which they are (&[f32] and &[Material]).
        let temperature = &self.temperature;
        let material = &self.material;
        let mask = &self.process_mask;
        let rotating_mask = &self.rotating_body_mask;
        self.temp_scratch
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| {
                if !mask[i] {
                    *out = temperature[i];
                    return;
                }
                let x = (i % width) as isize;
                let y = (i / width) as isize;
                // Komórka zajęta przez RotatingBody: traktowana jak ściana
                // dla dyfuzji ciepła (nie zna dokładnej przewodności
                // materiału bryły, ale i tak nie powinna przepuszczać
                // ciepła jak przez powietrze — patrz simulation::rotating_body
                // "known limitations" i zgłoszony brak przy tym overlay'u).
                let props = if rotating_mask[i] {
                    properties(Material::Wall)
                } else {
                    properties(material[i])
                };
                let t_self = temperature[i];
                let mut sum = 0.0f32;
                for &(nx, ny) in &[(x-1,y),(x+1,y),(x,y-1),(x,y+1)] {
                    let (n_k, t_n) = if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                        (ambient_k, AMBIENT_TEMPERATURE)
                    } else {
                        let n_i = ny as usize * width + nx as usize;
                        if rotating_mask[n_i] {
                            (properties(Material::Wall).thermal_conductivity, temperature[n_i])
                        } else {
                            (properties(material[n_i]).thermal_conductivity, temperature[n_i])
                        }
                    };
                    sum += heat::harmonic_mean(props.thermal_conductivity, n_k) * (t_n - t_self);
                }
                *out = t_self + dt * heat::HEAT_DIFFUSION_GAME_SCALE * sum / (props.density * props.specific_heat * dx2);
            });
        std::mem::swap(&mut self.temperature, &mut self.temp_scratch);
    }

    fn diffuse_oxygen(&mut self, dt: f32) {
        diffuse_gas_in_air(
            &self.material,
            &self.oxygen,
            &mut self.oxy_scratch,
            &self.process_mask,
            &self.rotating_body_mask,
            self.width,
            self.height,
            combustion::O2_DIFFUSIVITY_M2_S,
            dt,
            ambient_o2_density(),
        );
        std::mem::swap(&mut self.oxygen, &mut self.oxy_scratch);
    }

    fn diffuse_smoke(&mut self, dt: f32) {
        diffuse_gas_in_air(
            &self.material,
            &self.smoke,
            &mut self.smoke_scratch,
            &self.process_mask,
            &self.rotating_body_mask,
            self.width,
            self.height,
            combustion::SMOKE_DIFFUSIVITY_M2_S,
            dt,
            0.0, // otwarta atmosfera poza siatką jest "czysta" — dym w końcu z niej ucieka
        );
        std::mem::swap(&mut self.smoke, &mut self.smoke_scratch);
    }

    /// Reakcja-dyfuzja, per tick, dokładnie jak w sekcji 6 spec.: sprawdź tlen
    /// w sąsiedztwie -> za mało -> gaśnie -> inaczej zużyj paliwo proporcjonalnie
    /// do dostępnego tlenu (i kinetyki) -> wyprodukuj ciepło + dym -> fuel=0 -> popiół.
    ///
    /// Sprawdza `properties(materiału).flammable` generycznie (nie tylko
    /// twarde `== Material::Wood`) — na razie tylko drewno ma `flammable:
    /// true` w bazie, więc zachowanie się nie zmienia, ale każdy przyszły
    /// łatwopalny materiał zadziała tu bez dotykania tej funkcji.
    fn step_combustion(&mut self, dt: f32) {
        let extinguish_o2 = ambient_o2_density() * combustion::OXYGEN_EXTINGUISH_FRACTION;
        let flame_t = self.flame_target_k;

        // ── Faza 1: woda gasi ogień i chłodzi palne komórki ─────────────────────
        // Iteracja osobna, żeby nie interferować z obliczeniami spalania poniżej.
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.material[i] != Material::Water { continue; }
                let (xi, yi) = (x as isize, y as isize);
                for (nx, ny) in [(xi-1,yi),(xi+1,yi),(xi,yi-1),(xi,yi+1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height { continue; }
                    let n_i = self.idx(nx as usize, ny as usize);
                    match self.material[n_i] {
                        Material::Fire => {
                            // Woda natychmiast gasi płomień, sama nagrzewa się/paruje.
                            self.temperature[i] += 50.0;
                            self.material[n_i] = Material::Steam;
                            self.temperature[n_i] = 373.15;
                            self.latent_energy_buffer[n_i] = 0.0;
                            self.composition[n_i] = crate::materials::composition::pure(SubstanceId::Water);
                        }
                        m if properties(m).flammable && self.fuel_fraction[n_i] > 0.0 => {
                            // Woda intensywnie chłodzi palące się ciało stałe/ciecz.
                            let water_hc = properties(Material::Water).specific_heat
                                * properties(Material::Water).density
                                * combustion::CELL_VOLUME_M3;
                            let fuel_hc = properties(m).specific_heat
                                * properties(m).density
                                * combustion::CELL_VOLUME_M3;
                            let quench_power = 3000.0; // W — skuteczne chłodzenie (wrzenie wody na powierzchni)
                            let energy = quench_power * dt;
                            let max_cool = fuel_hc * (self.temperature[n_i] - AMBIENT_TEMPERATURE);
                            let actual = energy.min(max_cool);
                            if fuel_hc > 0.0 { self.temperature[n_i] -= actual / fuel_hc; }
                            if water_hc > 0.0 { self.temperature[i] += actual / water_hc; }
                        }
                        _ => {}
                    }
                }
            }
        }

        // ── Faza 2: życie istniejących komórek ognia ─────────────────────────────
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.material[i] != Material::Fire { continue; }

                // fuel_fraction dla Fire oznacza postęp życia (0→1 = narodziny→śmierć)
                let ticks_per_life = heat::FIRE_LIFESPAN_TICKS as f32;
                self.fuel_fraction[i] += 1.0 / ticks_per_life;
                // Temperatura komórki ognia zmierza ku flame_target_k (grzej szybko)
                self.temperature[i] = (self.temperature[i] + 200.0 * dt * 60.0).min(flame_t);

                if self.fuel_fraction[i] >= 1.0 {
                    // Płomień wygasł — staje się gorącym powietrzem
                    self.material[i] = Material::Empty;
                    self.fuel_fraction[i] = 0.0;
                    // Temperatura spada do połowy — reszta rozprasza się promieniowaniem
                    self.temperature[i] = (self.temperature[i] * 0.5).max(AMBIENT_TEMPERATURE);
                    self.oxygen[i] = ambient_o2_density() * 0.3; // dym/brak O2 po wypaleniu
                }
            }
        }

        // ── Faza 3: spalanie paliw (drewno/węgiel/benzyna/proch) ─────────────────
        // Zbieramy nowe komórki ognia do spawnowania po pętli, żeby uniknąć
        // modyfikacji podczas iteracji (spawn może zmienić sąsiadów).
        let mut spawn_fire: Vec<usize> = Vec::new();
        let mut spawn_shockwave: Vec<(isize, isize)> = Vec::new();

        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                let fuel_props = properties(self.material[i]);
                if !fuel_props.flammable || self.fuel_fraction[i] <= 0.0 { continue; }
                if self.temperature[i] < fuel_props.ignition_temperature { continue; }

                let is_gunpowder = self.material[i] == Material::Gunpowder;
                let is_gasoline  = self.material[i] == Material::Gasoline;

                let fuel_cell_mass = fuel_props.density * combustion::CELL_VOLUME_M3;

                // Proch: samoizolujący, detonuje w jednym ticku
                if is_gunpowder {
                    // Zużyj całe paliwo od razu
                    let energy = self.fuel_fraction[i] * fuel_cell_mass * fuel_props.fuel_energy_density;
                    let hc = fuel_cell_mass * fuel_props.specific_heat;
                    self.temperature[i] = (self.temperature[i] + energy / hc.max(1.0)).min(3000.0);
                    self.fuel_fraction[i] = 0.0;
                    self.material[i] = Material::Ash;
                    // Zaplanuj falę detonacyjną — wykona się po pętli
                    spawn_shockwave.push((x as isize, y as isize));
                    // Spawnimy ogień wokół
                    let (xi, yi) = (x as isize, y as isize);
                    for (nx, ny) in [(xi-1,yi),(xi+1,yi),(xi,yi-1),(xi,yi+1)] {
                        if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height {
                            let n_i = self.idx(nx as usize, ny as usize);
                            if properties(self.material[n_i]).is_gas { spawn_fire.push(n_i); }
                        }
                    }
                    continue;
                }

                // Ciecze/stałe palne — normalny model spalania O2
                let kinetic_max_kg = fuel_cell_mass / combustion::KINETIC_MAX_BURN_SECONDS * dt
                    * if is_gasoline { 5.0 } else { 1.0 }; // benzyna pali się 5× szybciej

                let (xi, yi) = (x as isize, y as isize);
                // Promień poboru tlenu zamiast tylko 1 bezpośredniego sąsiada w
                // każdą stronę — patrz komentarz przy O2_INTAKE_RADIUS_CELLS.
                // Idziemy wzdłuż KAŻDEJ z 4 osi (bez przekątnych — komórka
                // dzieli ścianę tylko z 4 sąsiadami ortogonalnymi, po przekątnej
                // tylko styka się rogiem) i zatrzymujemy się na pierwszej
                // nie-gazowej przeszkodzie (ściana blokuje dalszy zasięg w tym
                // kierunku — bez tego "widzielibyśmy" powietrze przez ścianę).
                const MAX_INTAKE: usize = 4 * 2; // 4 kierunki × O2_INTAKE_RADIUS_CELLS
                let mut air_neighbors = [usize::MAX; MAX_INTAKE];
                let mut n_air = 0usize;
                let mut available_o2_mass = 0.0f32;
                let mut best_o2 = 0.0f32;
                let r = combustion::O2_INTAKE_RADIUS_CELLS;
                // Zbieramy TAKŻE komórki Fire jako "sąsiednie powietrze" — ogień
                // oznacza kontakt z powietrzem (tlen pochodzi skądś z dalej).
                'intake: for &(ddx, ddy) in &[(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    for step in 1..=r {
                        let (nx, ny) = (xi + (ddx * step) as isize, yi + (ddy * step) as isize);
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                            break;
                        }
                        let n_i = self.idx(nx as usize, ny as usize);
                        let nm = self.material[n_i];
                        if nm != Material::Empty && nm != Material::Fire { break; } // ściana blokuje dalej w tym kierunku
                        available_o2_mass += self.oxygen[n_i] * combustion::CELL_VOLUME_M3;
                        best_o2 = best_o2.max(self.oxygen[n_i]);
                        if n_air >= MAX_INTAKE { break 'intake; }
                        air_neighbors[n_air] = n_i;
                        n_air += 1;
                    }
                }

                if n_air == 0 { continue; }
                // Gaśnięcie sprawdzamy względem NAJLEPSZEJ dostępnej strony, nie
                // średniej po wszystkich stronach — ogień oddycha stroną z
                // największą dostępnością tlenu (np. świeże powietrze od dołu),
                // nie jest "duszony do średniej" przez sąsiednią zadymioną stronę.
                // Średnia (available_o2_mass) wciąż ogranicza TEMPO spalania (o2_lim
                // poniżej) — to inne pytanie niż "czy płomień gaśnie".
                if best_o2 < extinguish_o2 && !is_gasoline { continue; } // benzyna pali się przy niskim O2

                let o2_lim = if fuel_props.oxygen_required_per_kg_fuel > 0.0 {
                    available_o2_mass / fuel_props.oxygen_required_per_kg_fuel
                } else {
                    fuel_cell_mass // brak wymogu O2
                };
                let fuel_available_kg = self.fuel_fraction[i] * fuel_cell_mass;
                let fuel_burned = kinetic_max_kg.min(o2_lim).min(fuel_available_kg).max(0.0);
                if fuel_burned <= 0.0 { continue; }

                // Bilans masy
                let o2_consumed = fuel_burned * fuel_props.oxygen_required_per_kg_fuel;
                let smoke_kg = fuel_burned + o2_consumed;
                let share = 1.0 / n_air as f32;
                for &n_i in &air_neighbors[..n_air] {
                    self.oxygen[n_i] = (self.oxygen[n_i] - o2_consumed * share / combustion::CELL_VOLUME_M3).max(0.0);
                    self.smoke[n_i] += smoke_kg * share / combustion::CELL_VOLUME_M3;
                }

                // Bilans energii
                let hc = fuel_cell_mass * fuel_props.specific_heat;
                let delta_t = fuel_burned * fuel_props.fuel_energy_density / hc.max(1.0);
                self.temperature[i] = heat::apply_combustion_heating(self.temperature[i], delta_t, flame_t);
                self.fuel_fraction[i] -= fuel_burned / fuel_cell_mass;

                // Spawn ognia w sąsiednich pustych komórkach
                let spawn_rate = if is_gasoline { heat::FIRE_SPAWN_CHANCE_PER_NEIGHBOR * 1.8 }
                                 else { heat::FIRE_SPAWN_CHANCE_PER_NEIGHBOR };
                for (nx, ny) in [(xi-1,yi),(xi+1,yi),(xi,yi-1),(xi,yi+1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height { continue; }
                    let n_i = self.idx(nx as usize, ny as usize);
                    // Pseudo-losowość z pozycji+tick — deterministyczna, bez RNG state
                    let rnd = ((x as u64).wrapping_mul(2654435761).wrapping_add((y as u64).wrapping_mul(1234567)).wrapping_add(self.tick.wrapping_mul(6364136223846793005))) % 1000;
                    if (rnd as f32 / 1000.0) < spawn_rate && self.material[n_i] == Material::Empty {
                        spawn_fire.push(n_i);
                    }
                }

                if self.fuel_fraction[i] <= 0.0 {
                    self.fuel_fraction[i] = 0.0;
                    self.material[i] = match self.material[i] {
                        Material::Gasoline => Material::Empty, // benzyna całkowicie wypala się bez pozostałości
                        _ => Material::Ash,
                    };
                    self.temperature[i] = self.temperature[i].max(400.0);
                }
            }
        }

        // ── Faza 4: spawning ognia i detonacje (po głównej pętli) ─────────────────
        for &fire_i in &spawn_fire {
            if self.material[fire_i] == Material::Empty {
                self.material[fire_i] = Material::Fire;
                self.temperature[fire_i] = flame_t * 0.7; // start przy 70% docelowej temp
                self.fuel_fraction[fire_i] = 0.0;
                self.oxygen[fire_i] = 0.0; // brak tlenu wewnątrz płomienia
            }
        }
        for (sx, sy) in spawn_shockwave {
            self.inject_shockwave(sx, sy, 5, heat::GUNPOWDER_BLAST_V);
        }
    }

    // ---------------------------------------------------------------
    // Faza 1.5 pipeline (specyfikacja, sekcja 5): solver ciśnienia
    // (Stable Fluids) — TYLKO gaz (komórki Empty); ciała stałe i woda są
    // dla przepływu nieprzepuszczalne. To źródło prawdziwej konwekcji:
    // gorące powietrze faktycznie się unosi (unoszenie wyporowe z różnicy
    // gęstości), zamiast tylko dyfundować jak w kroku 3.
    // ---------------------------------------------------------------

    /// Ciśnienie "nagłowia" nad/obok cieczy — używane przez wrzenie (krok 6/7),
    /// które musi wiedzieć, jakie ciśnienie panuje NAD konkretną wodą, nie
    /// jakieś jedno globalne. Ciecz sama nie niesie gas_moles (nie jest
    /// gazem), więc bierzemy średnią z sąsiadujących komórek gazowych; jeśli
    /// woda jest szczelnie zamknięta bez żadnego sąsiada-gazu (otoczona samym
    /// ciałem stałym/wodą), nie ma z czym uśredniać — spadamy z powrotem na
    /// ambient_pressure_pa jako rozsądną wartość domyślną dla tego brzegowego
    /// przypadku, zamiast dzielić przez zero.
    fn local_headspace_pressure_pa(&self, i: usize) -> f32 {
        let x = (i % self.width) as isize;
        let y = (i / self.width) as isize;
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for (dx, dy) in [(0, -1), (-1, 0), (1, 0), (0, 1)] {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                continue;
            }
            let n_i = self.idx(nx as usize, ny as usize);
            if properties(self.material[n_i]).is_gas {
                sum += gas::pressure_from_moles(self.gas_moles[n_i], self.temperature[n_i]);
                count += 1;
            }
        }
        if count > 0 {
            sum / count as f32
        } else {
            self.ambient_pressure_pa
        }
    }

    /// Transport masy gazu (sprężanie/rozprężanie) — patrz simulation/gas.rs po
    /// pełne uzasadnienie. Relaksacja jawna napędzana różnicą CIŚNIEŃ (nie
    /// stężeń moli wprost — inaczej dwie komórki o różnej temperaturze, ale tym
    /// samym ciśnieniu, sztucznie by się "wymieniały"): dla każdego sąsiada
    /// liczymy, ile moli MUSIAŁABY mieć komórka `i` przy SWOJEJ temperaturze,
    /// żeby dorównać ciśnieniu tego sąsiada, i relaksujemy w tamtą stronę.
    /// Granice dokładnie jak w diffuse_gas_in_air/pressure_ghost: ciało
    /// stałe/woda = nieprzepuszczalne (brak członu), poza siatką = otwarta
    /// atmosfera przy ambient_pressure_pa (rezerwuar Dirichleta).
    /// Relaksacja ciśnienia gazu między sąsiadami (patrz simulation/gas.rs).
    /// Liczona tylko w wierszach [y0, y1) (aktywne chunki + halo, patrz
    /// `active_row_range`) i równolegle per wiersz: każda komórka czyta
    /// wyłącznie `gas_moles` z poprzedniej iteracji, więc kolejność nie ma
    /// znaczenia, a wynik jest bit-identyczny z wersją sekwencyjną. Poza
    /// zakresem `gas_moles` nie jest dotykane (jak w `project`), dlatego
    /// zamiast swapu całych buforów kopiujemy z powrotem tylko ten zakres.
    fn step_gas_transport(&mut self, y0: usize, y1: usize) {
        let width = self.width;
        let height = self.height;
        let ambient = self.ambient_pressure_pa;
        let (row0, row1) = (y0 * width, y1 * width);
        for _ in 0..gas::TRANSPORT_ITERATIONS {
            let gas_moles = &self.gas_moles;
            let material = &self.material;
            let temperature = &self.temperature;
            let process_mask = &self.process_mask;
            self.gas_moles_scratch[row0..row1]
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(local_y, out_row)| {
                    let y = (y0 + local_y) as isize;
                    for (x, out) in out_row.iter_mut().enumerate() {
                        let i = y as usize * width + x;
                        if !process_mask[i] || !properties(material[i]).is_gas {
                            *out = gas_moles[i];
                            continue;
                        }
                        let x = x as isize;
                        let t_self = temperature[i];
                        let mut delta = 0.0f32;
                        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                            let (nx, ny) = (x + dx, y + dy);
                            let neighbor_pressure = if nx < 0 || ny < 0
                                || nx as usize >= width
                                || ny as usize >= height
                            {
                                ambient
                            } else {
                                let n_i = ny as usize * width + nx as usize;
                                if !properties(material[n_i]).is_gas {
                                    continue; // ciało stałe/woda: nieprzepuszczalne, brak wymiany
                                }
                                gas::pressure_from_moles(gas_moles[n_i], temperature[n_i])
                            };
                            let target_moles = gas::moles_at(neighbor_pressure, t_self);
                            delta += gas::PRESSURE_RELAXATION_PER_NEIGHBOR * (target_moles - gas_moles[i]);
                        }
                        *out = (gas_moles[i] + delta).max(0.0);
                    }
                });
            self.gas_moles[row0..row1].copy_from_slice(&self.gas_moles_scratch[row0..row1]);
        }
    }

    /// Zakres indeksów [y0*width, y1*width) obejmujący WSZYSTKIE przetwarzane
    /// w tym ticku wiersze (aktywne chunki + 1-chunkowe halo z `begin_tick`),
    /// albo `None`, gdy żaden chunk nie jest aktywny.
    ///
    /// Powód istnienia: `project()` woła swoje pętle par_iter aż 2× (raz na
    /// wywołanie `project`, `step_pressure` woła `project` 2×, do tego 20
    /// iteracji Jacobiego w środku) = 40 pełnych przejść po CAŁEJ tablicy na
    /// tick, każde z osobnym sprawdzeniem `process_mask[i]` per komórka.
    /// Inne kroki (np. `diffuse_temperature`) robią ten sam wzorzec (pełna
    /// tablica + maska) tylko 1×/tick — stąd solver ciśnienia kosztował ~10×
    /// więcej niż cokolwiek innego, NAWET gdy świat jest całkowicie
    /// bezczynny (zmierzone: pusty świat = 0/135 aktywnych chunków, a
    /// pressure i tak kosztowało ~14.7ms z ~17.5ms całego ticku — sam koszt
    /// przejścia przez tablicę, nie żadnej realnej pracy).
    ///
    /// Ograniczenie iteracji do faktycznie przetwarzanego zakresu wierszy
    /// (dokładnie tego samego, którego już używa `process_mask`, więc wynik
    /// identyczny — po prostu nie odwiedzamy komórek, o których
    /// `process_mask` i tak by nam powiedziało "nic tu nie rób") usuwa ten
    /// koszt tam, gdzie aktywna jest tylko część świata w pionie — w tym
    /// skrajny przypadek "nic aktywne" → solver ciśnienia pomija całą pracę
    /// zamiast robić 40 pustych przejść.
    fn active_row_range(&self) -> Option<(usize, usize)> {
        let cx_n = self.chunks_x;
        let mut y0_chunk = None;
        let mut y1_chunk = 0usize;
        for cy in 0..self.chunks_y {
            let row_active = (0..cx_n).any(|cx| self.process_chunks[cy * cx_n + cx]);
            if row_active {
                if y0_chunk.is_none() {
                    y0_chunk = Some(cy);
                }
                y1_chunk = cy + 1;
            }
        }
        let y0_chunk = y0_chunk?;
        let y0 = y0_chunk * CHUNK_SIZE;
        let y1 = (y1_chunk * CHUNK_SIZE).min(self.height);
        Some((y0, y1))
    }

    pub fn step_pressure(&mut self, dt: f32) {
        // Nic aktywne → cały poniższy pipeline byłby no-opem (wszystkie jego
        // pętle i tak wcześnie wracają przy process_mask==false wszędzie) —
        // pomijamy go w całości zamiast płacić za przejście przez tablicę.
        let Some((y0, y1)) = self.active_row_range() else {
            return;
        };

        self.step_gas_transport(y0, y1);
        self.apply_buoyancy(dt, y0, y1);
        self.enforce_solid_velocity_boundary(y0, y1);
        self.project(dt, y0, y1);
        self.advect_velocity(dt);
        self.enforce_solid_velocity_boundary(y0, y1);
        self.project(dt, y0, y1);
        self.advect_scalars_by_velocity(dt);

        // ── Tłumienie prędkości — KLUCZOWY FIX ────────────────────────────────
        // Bez tego: siła wyporu (Boussinesq) dodaje prędkość co tick bez żadnego
        // mechanizmu hamującego → hot air accelerates forever → "shockwave z niczego".
        // Fizyczny odpowiednik: straty lepkościowe + turbulentna dysypacja na skali
        // siatki (podgrid). DAMPING=0.97/tick → prędkość terminalna dla gorącego
        // powietrza ≈ a_buoyancy / (60·(1−0.97)) ≈ 4 m/s dla 1200K. MAX_SPEED
        // ogranicza oscylacje, ale nie zabija fal uderzeniowych (pressure jest
        // liczone PRZED clampem wewnątrz project(), więc detonacje nadal działają).
        const DAMPING: f32 = 0.97;
        const MAX_SPEED_M_S: f32 = 50.0;
        let max_sq = MAX_SPEED_M_S * MAX_SPEED_M_S;
        for i in y0 * self.width..y1 * self.width {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas {
                continue;
            }
            self.velocity_x[i] *= DAMPING;
            self.velocity_y[i] *= DAMPING;
            let sq = self.velocity_x[i].powi(2) + self.velocity_y[i].powi(2);
            if sq > max_sq {
                let s = MAX_SPEED_M_S / sq.sqrt();
                self.velocity_x[i] *= s;
                self.velocity_y[i] *= s;
            }
        }
    }

    /// Siła wyporu (Boussinesq): przyspieszenie proporcjonalne do względnej
    /// różnicy gęstości lokalnej i otoczenia, gęstość z prawa gazu doskonałego
    /// (ρ=P/RT, przybliżenie: bez sprzężenia zwrotnego od lokalnych wahań
    /// ciśnienia — patrz komentarz w simulation/pressure.rs).
    fn apply_buoyancy(&mut self, dt: f32, y0: usize, y1: usize) {
        let rho_ambient =
            self.ambient_pressure_pa / (pressure::R_SPECIFIC_AIR * AMBIENT_TEMPERATURE);
        for i in y0 * self.width..y1 * self.width {
            if !self.process_mask[i] { continue; }
            let props = properties(self.material[i]);
            if !props.is_gas || self.rotating_body_mask[i] {
                continue;
            }
            // R_specific per gaz (nie tylko powietrze) — para wodna jest lżejsza
            // od powietrza także dlatego, że ma mniejszą masę molową (18 vs
            // ~29 g/mol), niezależnie od różnicy temperatur.
            let r_specific = pressure::R_UNIVERSAL / (props.molar_mass_g_per_mol / 1000.0).max(1e-6);
            // Gęstość lokalna z LOKALNEGO ciśnienia bezwzględnego (gas_moles),
            // nie z globalnego skalaru otoczenia: sprężony gaz jest realnie
            // gęstszy i przez to cięższy, więc opada względem otoczenia — czego
            // poprzednia wersja (ambient_pressure_pa wszędzie) nie potrafiła
            // oddać. Patrz simulation/gas.rs.
            let p_local = gas::pressure_from_moles(self.gas_moles[i], self.temperature[i]);
            let rho_local = p_local / (r_specific * self.temperature[i].max(1.0));
            // dodatnie a_y = w dół (nasza konwencja y+ = dół): zimne/gęste opada,
            // gorące/lekkie przyspiesza w stronę -y (w górę).
            let a_y = (self.gravity_m_s2 * (rho_local - rho_ambient) / rho_ambient)
                      .clamp(-15.0, 15.0); // cap: przy g=9.81 i bardzo gorącym gazie
            self.velocity_y[i] += a_y * dt;
        }
    }

    /// Ciała stałe i woda są nieprzepuszczalne dla przepływu gazu — ich
    /// prędkość jest zawsze zerowana. Uproszczenie: siatka kolokowana (jedna
    /// prędkość na środek komórki, nie osobne prędkości na ściankach jak w
    /// pełnym MAC grid) — standardowe uproszczenie w prostych solverach gry,
    /// kosztem odrobiny "przeciekania" przy samej granicy z ciałem stałym.
    fn enforce_solid_velocity_boundary(&mut self, y0: usize, y1: usize) {
        for i in y0 * self.width..y1 * self.width {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas || self.rotating_body_mask[i] {
                self.velocity_x[i] = 0.0;
                self.velocity_y[i] = 0.0;
            }
        }
    }

    /// Warunek brzegowy ciśnienia na sąsiedzie: komórka Empty -> jej aktualna
    /// wartość; ciało stałe/woda -> wartość własna komórki (Neumann, zerowy
    /// gradient na granicy z przeszkodą); poza siatką -> 0 (Dirichlet, otwarta
    /// atmosfera na krawędzi świata — spójne z warunkiem brzegowym dyfuzji
    /// gazów z kroku 3).
    #[allow(dead_code)] // używane przez testy; wersja inline żyje w project() dla rayon
    fn pressure_ghost(&self, x: isize, y: isize, self_pressure: f32) -> f32 {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            0.0
        } else {
            let i = self.idx(x as usize, y as usize);
            if properties(self.material[i]).is_gas && !self.rotating_body_mask[i] {
                self.pressure[i]
            } else {
                self_pressure
            }
        }
    }

    /// Prędkość sąsiada spoza siatki = 0 (spokojne, niezaburzone powietrze
    /// daleko poza symulowanym obszarem). Ciała stałe mają już wyzerowaną
    /// prędkość przez enforce_solid_velocity_boundary, więc czytamy je wprost.
    #[allow(dead_code)] // jw. — zachowane dla testów i przyszłej refaktoryzacji
    fn velocity_ghost(&self, x: isize, y: isize) -> (f32, f32) {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            (0.0, 0.0)
        } else {
            let i = self.idx(x as usize, y as usize);
            (self.velocity_x[i], self.velocity_y[i])
        }
    }

    /// Projekcja na pole bezdywergencyjne: ∇²p=(ρ/dt)∇·u, potem u -= (dt/ρ)∇p.
    /// ρ = stała gęstość odniesienia (otoczenia) dla samej projekcji — sama
    /// projekcja zakłada w przybliżeniu stałą gęstość (tylko unoszenie wyporowe
    /// widzi różnice gęstości, standardowe przybliżenie Boussinesqa).
    /// `y0`/`y1`: patrz `active_row_range` — solver operuje TYLKO na tym
    /// zakresie wierszy (aktywne chunki + halo), nie na całej siatce.
    ///
    /// Uwaga dot. bufora `pressure_scratch` w pętli Jacobiego: celowo NIE
    /// używamy już `std::mem::swap(&mut self.pressure, &mut
    /// self.pressure_scratch)` na całych buforach. Wcześniej (pełna
    /// tablica) było to bezpieczne, bo KAŻDA komórka poza maską i tak
    /// dostawała `*out = pressure[i]` (kopię samej siebie) w każdej
    /// iteracji — więc obie strony swapu zawsze miały identyczną treść dla
    /// nieaktywnego obszaru. Teraz piszemy tylko do `pressure_scratch[y0..y1]`
    /// — reszta `pressure_scratch` nigdy nie jest odświeżana, więc swap
    /// całych buforów wpuściłby tam nieaktualne śmieci. Zamiast tego
    /// kopiujemy z powrotem WYŁĄCZNIE przetworzony zakres —
    /// `self.pressure` poza [y0,y1) w ogóle nie jest dotykane, więc
    /// zamrożone ciśnienie uśpionych obszarów (odczytywane m.in. przez
    /// sensory automatyki) zostaje poprawnie zachowane.
    fn project(&mut self, dt: f32, y0: usize, y1: usize) {
        let dx = heat::CELL_SIZE_M;
        let rho = self.ambient_pressure_pa / (pressure::R_SPECIFIC_AIR * AMBIENT_TEMPERATURE);
        let width = self.width;
        let height = self.height;
        let row0 = y0 * width;
        let row1 = y1 * width;

        // Divergence — parallelizable (reads velocity fields, writes divergence).
        {
            let velocity_x = &self.velocity_x;
            let velocity_y = &self.velocity_y;
            let material = &self.material;
            let mask = &self.process_mask;
            let rotating_mask = &self.rotating_body_mask;
            self.divergence[row0..row1].par_iter_mut().enumerate().for_each(|(local_i, div)| {
                let i = row0 + local_i;
                if !mask[i] {
                    // divergence spoczętego obszaru już jest ~0 z poprzednich
                    // ticków (Jacobi zbiega do bezdywergencyjnego pola) —
                    // zostawiamy bez zmian, taniej niż przeliczać na nowo.
                    return;
                }
                if !properties(material[i]).is_gas || rotating_mask[i] {
                    *div = 0.0;
                    // pressure reset done below in same pass
                    return;
                }
                let x = (i % width) as isize;
                let y = (i / width) as isize;
                let vx_l = if x > 0 { velocity_x[i - 1] } else { 0.0 };
                let vx_r = if x + 1 < width as isize { velocity_x[i + 1] } else { 0.0 };
                let vy_u = if y > 0 { velocity_y[i - width] } else { 0.0 };
                let vy_d = if y + 1 < height as isize { velocity_y[i + width] } else { 0.0 };
                *div = (vx_r - vx_l) / (2.0 * dx) + (vy_d - vy_u) / (2.0 * dx);
            });
            // Reset pressure on solid cells (must be separate since we borrow material above).
        }
        // Maska "otwarty gaz" (gaz i nie zajęty przez obracającą się bryłę)
        // liczona RAZ na wywołanie, zamiast `properties()` + `rotating_body_mask`
        // dla komórki i 4 sąsiadów w każdej z JACOBI_ITERATIONS iteracji.
        // Obejmuje [y0-1, y1+1), bo pętle niżej czytają sąsiadów o 1 wiersz
        // poza przetwarzanym zakresem.
        {
            let m0 = y0.saturating_sub(1) * width;
            let m1 = (y1 + 1).min(height) * width;
            let material = &self.material;
            let rotating_mask = &self.rotating_body_mask;
            self.open_gas_scratch[m0..m1]
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(r, out_row)| {
                    let base = m0 + r * width;
                    for (x, out) in out_row.iter_mut().enumerate() {
                        let i = base + x;
                        *out = properties(material[i]).is_gas && !rotating_mask[i];
                    }
                });
        }
        let open = &self.open_gas_scratch;

        for ((p, &active), &is_open) in self.pressure[row0..row1]
            .iter_mut()
            .zip(&self.process_mask[row0..row1])
            .zip(&open[row0..row1])
        {
            if active && !is_open {
                *p = 0.0;
            }
        }

        // Inline pressure_ghost: gaz → jego ciśnienie; ciało stałe → Neumann
        // (self_p); poza siatką → Dirichlet (0).
        #[inline(always)]
        fn p_neighbor(
            pressure: &[f32], open: &[bool], width: usize, height: usize,
            nx: isize, ny: isize, self_p: f32,
        ) -> f32 {
            if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                0.0
            } else {
                let n_i = ny as usize * width + nx as usize;
                if open[n_i] { pressure[n_i] } else { self_p }
            }
        }

        // Jacobi iterations — each iteration is fully parallelizable.
        for _ in 0..pressure::JACOBI_ITERATIONS {
            let pressure = &self.pressure;
            let divergence = &self.divergence;
            let mask = &self.process_mask;
            self.pressure_scratch[row0..row1]
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(local_y, out_row)| {
                    let y = (y0 + local_y) as isize;
                    for (x, out) in out_row.iter_mut().enumerate() {
                        let i = y as usize * width + x;
                        if !mask[i] {
                            // Spoczęty obszar: ciśnienie już zbiegło w poprzednich
                            // tickach, nie ma sensu przeliczać Jacobiego 20×/tick.
                            *out = pressure[i];
                            continue;
                        }
                        if !open[i] {
                            *out = 0.0;
                            continue;
                        }
                        let x = x as isize;
                        let self_p = pressure[i];
                        let p_l = p_neighbor(pressure, open, width, height, x - 1, y, self_p);
                        let p_r = p_neighbor(pressure, open, width, height, x + 1, y, self_p);
                        let p_u = p_neighbor(pressure, open, width, height, x, y - 1, self_p);
                        let p_d = p_neighbor(pressure, open, width, height, x, y + 1, self_p);
                        *out = (p_l + p_r + p_u + p_d - dx * dx * (rho / dt) * divergence[i]) / 4.0;
                    }
                });
            self.pressure[row0..row1].copy_from_slice(&self.pressure_scratch[row0..row1]);
        }

        // Velocity correction — każda komórka pisze tylko własną prędkość,
        // czyta tylko ciśnienie, więc równolegle po wierszach.
        let pressure = &self.pressure;
        let mask = &self.process_mask;
        self.velocity_x[row0..row1]
            .par_chunks_mut(width)
            .zip(self.velocity_y[row0..row1].par_chunks_mut(width))
            .enumerate()
            .for_each(|(local_y, (vx_row, vy_row))| {
                let y = (y0 + local_y) as isize;
                for x in 0..width {
                    let i = y as usize * width + x;
                    if !mask[i] || !open[i] { continue; }
                    let xi = x as isize;
                    let self_p = pressure[i];
                    let pn = |nx, ny| p_neighbor(pressure, open, width, height, nx, ny, self_p);
                    vx_row[x] -= (dt / rho) * (pn(xi + 1, y) - pn(xi - 1, y)) / (2.0 * dx);
                    vy_row[x] -= (dt / rho) * (pn(xi, y + 1) - pn(xi, y - 1)) / (2.0 * dx);
                }
            });
    }

    /// Adwekcja semi-Lagrange'a własnej prędkości: dla każdej komórki cofamy
    /// się wzdłuż jej bieżącej prędkości i próbkujemy tam pole biliniowo —
    /// to (nie jawne "przesuwanie" wartości) daje Stable Fluids bezwarunkową
    /// stabilność przy dużym dt, kosztem pewnej dyfuzji numerycznej.
    /// Wariant `project()` z podmienialnym solverem Jacobiego (Faza 4 TODO:
    /// GPU dla solvera ciśnienia). NIE dotyka oryginalnego `project()` —
    /// osobna, dodatkowa ścieżka: `project()` jest sprawdzoną, przetestowaną
    /// drogą CPU, to jest nowa ścieżka pod GPU (patrz ostrzeżenie w
    /// main.rs / GPU_PRESSURE.md o braku możliwości przetestowania samego
    /// dispatchu w tym środowisku). Cała reszta logiki poniżej (dywergencja,
    /// reset ciśnienia na ciałach stałych, korekcja prędkości) jest
    /// DOSŁOWNĄ kopią `project()` — jedyna różnica to podmieniona pętla
    /// Jacobiego. Test
    /// `project_with_external_jacobi_matches_project_given_equivalent_cpu_solver`
    /// dowodzi, że przy domknięciu robiącym dokładnie to samo co oryginalna
    /// pętla CPU, wynik jest BIT-IDENTYCZNY z `project()` — to sprawdza CAŁĄ
    /// resztę tego szwu (budowę cell_kind, przekazanie danych, zapis
    /// wyniku), zostawiając nieprzetestowanym TYLKO sam dispatch na GPU.
    ///
    /// Wołać ZAWSZE z y0=0, y1=self.height (pełna siatka) — halo wymagane
    /// przez sąsiedztwo na granicy [y0,y1) jest poprawne tylko wtedy, gdy
    /// nie ma żadnego "na zewnątrz" w obrębie samej siatki. Ograniczenie do
    /// aktywnego zakresu wierszy (jak w zwykłym `project()`) jest tu
    /// świadomie pominięte — GPU dostaje całą siatkę za każdym razem,
    /// zgodnie z własną sugestią TODO Fazy 4 ("nie zakładać z góry" czy
    /// dispatch na cały grid czy tylko bounding box jest szybszy).
    ///
    /// `jacobi_solve(divergence, cell_kind, initial_pressure, width, height, coeff)`
    /// musi zwrócić tablicę o tej samej długości z ciśnieniem po DOKŁADNIE
    /// `pressure::JACOBI_ITERATIONS` iteracjach wzoru
    /// `out[i] = (p_l+p_r+p_u+p_d - coeff*divergence[i]) / 4`, gdzie sąsiad
    /// nie-gazowy/zablokowany odbija się jak Neumann (self_p), sąsiad poza
    /// siatką to Dirichlet (0). `cell_kind[i]`: 0 = nieaktywna (kopiuj bez
    /// zmian), 1 = gaz aktywny, 2 = ciało stałe aktywne (wymuś 0).
    fn project_with_external_jacobi(
        &mut self,
        dt: f32,
        y0: usize,
        y1: usize,
        jacobi_solve: &mut dyn FnMut(&[f32], &[u8], &[f32], usize, usize, f32) -> Vec<f32>,
    ) {
        let dx = heat::CELL_SIZE_M;
        let rho = self.ambient_pressure_pa / (pressure::R_SPECIFIC_AIR * AMBIENT_TEMPERATURE);
        let width = self.width;
        let height = self.height;
        let row0 = y0 * width;
        let row1 = y1 * width;

        {
            let velocity_x = &self.velocity_x;
            let velocity_y = &self.velocity_y;
            let material = &self.material;
            let mask = &self.process_mask;
            let rotating_mask = &self.rotating_body_mask;
            self.divergence[row0..row1].par_iter_mut().enumerate().for_each(|(local_i, div)| {
                let i = row0 + local_i;
                if !mask[i] { return; }
                if !properties(material[i]).is_gas || rotating_mask[i] {
                    *div = 0.0;
                    return;
                }
                let x = (i % width) as isize;
                let y = (i / width) as isize;
                let vx_l = if x > 0 { velocity_x[i - 1] } else { 0.0 };
                let vx_r = if x + 1 < width as isize { velocity_x[i + 1] } else { 0.0 };
                let vy_u = if y > 0 { velocity_y[i - width] } else { 0.0 };
                let vy_d = if y + 1 < height as isize { velocity_y[i + width] } else { 0.0 };
                *div = (vx_r - vx_l) / (2.0 * dx) + (vy_d - vy_u) / (2.0 * dx);
            });
        }
        for i in row0..row1 {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas || self.rotating_body_mask[i] {
                self.pressure[i] = 0.0;
            }
        }

        let mut cell_kind = vec![0u8; row1 - row0];
        for i in row0..row1 {
            cell_kind[i - row0] = if !self.process_mask[i] {
                0
            } else if properties(self.material[i]).is_gas && !self.rotating_body_mask[i] {
                1
            } else {
                2
            };
        }

        let coeff = dx * dx * (rho / dt);
        let initial_pressure = self.pressure[row0..row1].to_vec();
        let divergence_slice = self.divergence[row0..row1].to_vec();
        let result = jacobi_solve(&divergence_slice, &cell_kind, &initial_pressure, width, y1 - y0, coeff);
        assert_eq!(result.len(), row1 - row0, "jacobi_solve zwrócił złą długość wyniku");
        self.pressure[row0..row1].copy_from_slice(&result);

        for i in row0..row1 {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas || self.rotating_body_mask[i] { continue; }
            let x = (i % width) as isize;
            let y = (i / width) as isize;
            let self_p = self.pressure[i];
            let p_neighbor = |nx: isize, ny: isize| -> f32 {
                if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                    0.0
                } else {
                    let n_i = ny as usize * width + nx as usize;
                    if properties(self.material[n_i]).is_gas && !self.rotating_body_mask[n_i] { self.pressure[n_i] } else { self_p }
                }
            };
            self.velocity_x[i] -= (dt / rho) * (p_neighbor(x+1,y) - p_neighbor(x-1,y)) / (2.0 * dx);
            self.velocity_y[i] -= (dt / rho) * (p_neighbor(x,y+1) - p_neighbor(x,y-1)) / (2.0 * dx);
        }
    }

    /// Faza 4 (TODO): odpowiednik `step_pressure`, ale z solverem Jacobiego
    /// podmienialnym na zewnętrzny (docelowo GPU) — patrz
    /// `project_with_external_jacobi`. Zawsze operuje na CAŁEJ siatce (nie
    /// ogranicza się do aktywnego zakresu wierszy), stąd inna kolejność
    /// kroków niż `step_pressure` nie jest potrzebna — po prostu pełny
    /// odpowiednik z y0=0,y1=height wszędzie.
    pub fn step_pressure_gpu(
        &mut self,
        dt: f32,
        mut jacobi_solve: impl FnMut(&[f32], &[u8], &[f32], usize, usize, f32) -> Vec<f32>,
    ) {
        let y0 = 0;
        let y1 = self.height;
        self.step_gas_transport(y0, y1);
        self.apply_buoyancy(dt, y0, y1);
        self.enforce_solid_velocity_boundary(y0, y1);
        self.project_with_external_jacobi(dt, y0, y1, &mut jacobi_solve);
        self.advect_velocity(dt);
        self.enforce_solid_velocity_boundary(y0, y1);
        self.project_with_external_jacobi(dt, y0, y1, &mut jacobi_solve);
        self.advect_scalars_by_velocity(dt);

        const DAMPING: f32 = 0.97;
        const MAX_SPEED_M_S: f32 = 50.0;
        let max_sq = MAX_SPEED_M_S * MAX_SPEED_M_S;
        for i in y0 * self.width..y1 * self.width {
            if !self.process_mask[i] { continue; }
            if !properties(self.material[i]).is_gas {
                continue;
            }
            self.velocity_x[i] *= DAMPING;
            self.velocity_y[i] *= DAMPING;
            let sq = self.velocity_x[i].powi(2) + self.velocity_y[i].powi(2);
            if sq > max_sq {
                let s = MAX_SPEED_M_S / sq.sqrt();
                self.velocity_x[i] *= s;
                self.velocity_y[i] *= s;
            }
        }
    }

    /// Referencyjny solver Jacobiego w Rust, o DOKŁADNIE tym samym
    /// kontrakcie co oczekiwany od GPU (patrz `project_with_external_jacobi`)
    /// — używany (a) jako argument w teście dowodzącym poprawności szwu,
    /// (b) jako gotowy do użycia fallback, gdyby GPU okazało się
    /// niedostępne/zepsute na czyjejś maszynie.
    pub fn cpu_reference_jacobi_solve(
        divergence: &[f32],
        cell_kind: &[u8],
        initial_pressure: &[f32],
        width: usize,
        rows: usize,
        coeff: f32,
    ) -> Vec<f32> {
        let mut pressure = initial_pressure.to_vec();
        let mut scratch = vec![0.0f32; pressure.len()];
        let height = rows;
        for _ in 0..pressure::JACOBI_ITERATIONS {
            for i in 0..pressure.len() {
                match cell_kind[i] {
                    0 => scratch[i] = pressure[i],
                    2 => scratch[i] = 0.0,
                    _ => {
                        let x = (i % width) as isize;
                        let y = (i / width) as isize;
                        let self_p = pressure[i];
                        let p_neighbor = |nx: isize, ny: isize| -> f32 {
                            if nx < 0 || ny < 0 || nx as usize >= width || ny as usize >= height {
                                0.0
                            } else {
                                let n_i = ny as usize * width + nx as usize;
                                if cell_kind[n_i] == 1 { pressure[n_i] } else { self_p }
                            }
                        };
                        let p_l = p_neighbor(x - 1, y);
                        let p_r = p_neighbor(x + 1, y);
                        let p_u = p_neighbor(x, y - 1);
                        let p_d = p_neighbor(x, y + 1);
                        scratch[i] = (p_l + p_r + p_u + p_d - coeff * divergence[i]) / 4.0;
                    }
                }
            }
            std::mem::swap(&mut pressure, &mut scratch);
        }
        pressure
    }

    fn advect_velocity(&mut self, dt: f32) {
        let dx = heat::CELL_SIZE_M;
        let (width, height) = (self.width, self.height);
        let velocity_x = &self.velocity_x;
        let velocity_y = &self.velocity_y;
        let material = &self.material;
        let process_mask = &self.process_mask;
        self.vx_scratch
            .par_chunks_mut(width)
            .zip(self.vy_scratch.par_chunks_mut(width))
            .enumerate()
            .for_each(|(y, (vx_row, vy_row))| {
                for x in 0..width {
                    let i = y * width + x;
                    if !process_mask[i] {
                        vx_row[x] = velocity_x[i];
                        vy_row[x] = velocity_y[i];
                        continue;
                    }
                    if !properties(material[i]).is_gas {
                        vx_row[x] = 0.0;
                        vy_row[x] = 0.0;
                        continue;
                    }
                    let back_x = x as f32 - dt * velocity_x[i] / dx;
                    let back_y = y as f32 - dt * velocity_y[i] / dx;
                    let (svx, svy) =
                        sample_vector_bilinear(velocity_x, velocity_y, back_x, back_y, width, height);
                    vx_row[x] = svx;
                    vy_row[x] = svy;
                }
            });
        std::mem::swap(&mut self.velocity_x, &mut self.vx_scratch);
        std::mem::swap(&mut self.velocity_y, &mut self.vy_scratch);
    }

    /// Ta sama adwekcja semi-Lagrange'a co powyżej, tym razem dla temperatury/
    /// tlenu/dymu — to jest dokładnie ta "prawdziwa konwekcja" obiecana (i
    /// świadomie odłożona) w kroku 3: gaz w polu velocity faktycznie się
    /// przemieszcza, nie tylko dyfunduje.
    fn advect_scalars_by_velocity(&mut self, dt: f32) {
        advect_scalar_in_air(
            &self.material,
            &self.velocity_x,
            &self.velocity_y,
            &self.temperature,
            &mut self.temp_scratch,
            &self.process_mask,
            self.width,
            self.height,
            dt,
            is_gas_phase,
        );
        std::mem::swap(&mut self.temperature, &mut self.temp_scratch);

        advect_scalar_in_air(
            &self.material,
            &self.velocity_x,
            &self.velocity_y,
            &self.oxygen,
            &mut self.oxy_scratch,
            &self.process_mask,
            self.width,
            self.height,
            dt,
            is_air,
        );
        std::mem::swap(&mut self.oxygen, &mut self.oxy_scratch);

        advect_scalar_in_air(
            &self.material,
            &self.velocity_x,
            &self.velocity_y,
            &self.smoke,
            &mut self.smoke_scratch,
            &self.process_mask,
            self.width,
            self.height,
            dt,
            is_air,
        );
        std::mem::swap(&mut self.smoke, &mut self.smoke_scratch);
    }

    /// Ciepło utajone (krok 6) + zależność wrzenia od SKŁADU i CIŚNIENIA
    /// (krok 7, spec. sekcja 7): przejście fazowe Water<->Steam liczone teraz
    /// przez prawo Raoulta + Clausius-Clapeyron zamiast sztywnego progu 373.15K.
    /// Wywoływane PO dyfuzji ciepła i adwekcji (żeby złapać przegrzanie z obu
    /// źródeł) — nadmiarowa energia NIE podnosi dalej temperatury, tylko idzie
    /// w `latent_energy_buffer`, aż zbierze się dość na dokonanie przemiany.
    /// To płaskie "plateau" temperatury podczas wrzenia — realny efekt.
    ///
    /// "Lokalne ciśnienie" to tu globalny `ambient_pressure_pa` (parametr
    /// zmienialny w locie od kroku 4, klawisze PageUp/PageDown) — obniżenie
    /// go daje więc naprawdę grywalną destylację próżniową, dokładnie jak w
    /// sekcji 7 spec.; nie ma jeszcze osobnej, przestrzennie lokalnej pompy
    /// próżniowej (to bardziej pasuje do automatyki z kroku 8).
    pub fn step_phase_transitions(&mut self) {
        for i in 0..self.material.len() {
            if !self.process_mask[i] { continue; }
            match self.material[i] {
                Material::Water => {
                    // Lokalne ciśnienie nagłowia (patrz local_headspace_pressure_pa),
                    // nie globalny ambient_pressure_pa: zamknięta, sprężona komora
                    // realnie podnosi punkt wrzenia wody pod nią; podciśnienie go
                    // obniża — bez ręcznego PageUp/PageDown.
                    let local_pressure = self.local_headspace_pressure_pa(i);
                    let boiling_temp = composition::mixture_boiling_temperature(
                        &self.composition[i],
                        local_pressure,
                    );
                    let overshoot = self.temperature[i] - boiling_temp;
                    if overshoot <= 0.0 {
                        continue;
                    }
                    let c_liquid = composition::weighted_liquid_specific_heat(&self.composition[i]);
                    let latent = composition::weighted_latent_heat(&self.composition[i]);
                    self.temperature[i] = boiling_temp;
                    self.latent_energy_buffer[i] += c_liquid * overshoot;
                    if self.latent_energy_buffer[i] >= latent {
                        let overflow = self.latent_energy_buffer[i] - latent;
                        // Sedno destylacji frakcyjnej: skład pary w RÓWNOWADZE
                        // z tą cieczą jest wzbogacony w bardziej lotny składnik
                        // (niższy punkt wrzenia -> wyższe ciśnienie cząstkowe
                        // przy tej samej T) — nie jest identyczny ze składem cieczy.
                        let vapor_comp =
                            composition::vapor_equilibrium_composition(&self.composition[i], boiling_temp);
                        let c_vapor = composition::weighted_vapor_specific_heat(&vapor_comp);
                        // Przeliczone dla NOWEGO składu pary, nie starego składu
                        // cieczy — inaczej gałąź skraplania czytałaby niespójny próg.
                        let vapor_latent = composition::weighted_latent_heat(&vapor_comp);
                        self.material[i] = Material::Steam;
                        self.composition[i] = vapor_comp;
                        self.latent_energy_buffer[i] = vapor_latent;
                        self.temperature[i] = boiling_temp + overflow / c_vapor.max(1.0);
                        self.oxygen[i] = 0.0; // para nie niesie tlenu w tym modelu (jak każdy nie-Empty gaz)
                        // Wrzenie DODAJE masę gazu do układu — jeśli ta komórka
                        // jest częścią zamkniętej kieszeni, kolejne wrzenie będzie
                        // dalej podnosić w niej ciśnienie (dodatnie sprzężenie
                        // zwrotne aż do równowagi), co jest fizycznie poprawne.
                        self.gas_moles[i] = gas::moles_at(local_pressure, self.temperature[i]);
                    }
                }
                Material::Steam => {
                    // Steam JEST gazem, więc ma już własne, lokalne gas_moles —
                    // bierzemy jej rzeczywiste ciśnienie wprost, bez uśredniania
                    // po sąsiadach (to dobre tylko dla Water, które gazem nie jest).
                    let local_pressure = gas::pressure_from_moles(self.gas_moles[i], self.temperature[i]);
                    let condensation_temp = composition::mixture_boiling_temperature(
                        &self.composition[i],
                        local_pressure,
                    );
                    let undershoot = condensation_temp - self.temperature[i];
                    if undershoot <= 0.0 {
                        continue;
                    }
                    let c_vapor = composition::weighted_vapor_specific_heat(&self.composition[i]);
                    self.temperature[i] = condensation_temp;
                    self.latent_energy_buffer[i] -= c_vapor * undershoot;
                    if self.latent_energy_buffer[i] <= 0.0 {
                        let overflow = -self.latent_energy_buffer[i];
                        // Skraplanie zachowuje skład pary bez zmian (uproszczenie —
                        // brak modelowania frakcyjnej kondensacji w jednej komórce).
                        let c_liquid = composition::weighted_liquid_specific_heat(&self.composition[i]);
                        self.material[i] = Material::Water;
                        self.latent_energy_buffer[i] = 0.0;
                        self.temperature[i] = condensation_temp - overflow / c_liquid.max(1.0);
                        // Woda nie jest gazem — nie śledzimy dla niej gas_moles.
                        self.gas_moles[i] = 0.0;
                    }
                }
                _ => {}
            }

            // ── Ice: topi się przy 273.15K pobierając ciepło utajone ──────────
            match self.material[i] {
                Material::Ice => {
                    let overshoot = self.temperature[i] - 273.15;
                    if overshoot <= 0.0 { continue; }
                    let ice_props = properties(Material::Ice);
                    self.temperature[i] = 273.15;
                    let energy = ice_props.specific_heat * ice_props.density * combustion::CELL_VOLUME_M3 * overshoot;
                    self.latent_energy_buffer[i] += energy;
                    let latent_needed = ice_props.density * combustion::CELL_VOLUME_M3 * 334_000.0;
                    if self.latent_energy_buffer[i] >= latent_needed {
                        let overflow_e = self.latent_energy_buffer[i] - latent_needed;
                        let water_props = properties(Material::Water);
                        self.material[i] = Material::Water;
                        self.composition[i] = composition::pure(SubstanceId::Water);
                        self.latent_energy_buffer[i] = 0.0;
                        let water_hc = water_props.specific_heat * water_props.density * combustion::CELL_VOLUME_M3;
                        self.temperature[i] = 273.15 + overflow_e / water_hc.max(1.0);
                    }
                }
                // ── LiquidNitrogen: wrze turbulentnie, aktywnie chłodzi sąsiadów ──
                Material::LiquidNitrogen => {
                    const BOIL_T: f32 = 77.0;
                    // Nadmiar temperatury → ciepło utajone (plateau 77K)
                    let overshoot = self.temperature[i] - BOIL_T;
                    if overshoot > 0.0 {
                        let ln2_props = properties(Material::LiquidNitrogen);
                        let ln2_hc = ln2_props.specific_heat * ln2_props.density * combustion::CELL_VOLUME_M3;
                        self.temperature[i] = BOIL_T;
                        self.latent_energy_buffer[i] += ln2_hc * overshoot;
                    }

                    // Turbulentne wrzenie: absorbuj ciepło z ciepłych sąsiadów BEZPOŚREDNIO.
                    // k_molekularne LN2 (~0.14) jest za małe żeby dobrze działać w 5cm
                    // komórkach — turbulencja przy wrzeniu (nucleate boiling) zwiększa
                    // efektywne HTC o rzędy wielkości, modelowane tu jako stały
                    // "rate per Kelvin różnicy" żeby LN2 czuło się zimno i natychmiast.
                    let (xi, yi) = (i % self.width, i / self.width);
                    for (nx, ny) in [(xi as isize-1, yi as isize), (xi as isize+1, yi as isize),
                                     (xi as isize, yi as isize-1), (xi as isize, yi as isize+1)] {
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height { continue; }
                        let n_i = ny as usize * self.width + nx as usize;
                        let t_n = self.temperature[n_i];
                        if t_n <= BOIL_T { continue; }
                        let n_props = properties(self.material[n_i]);
                        let n_hc = n_props.density * n_props.specific_heat * combustion::CELL_VOLUME_M3;
                        // 0.4 J/tick per Kelvin różnicy → przy 293K sąsiedzie: 86 J/tick
                        // Czas wrzenia ~1.5s dla typowej komórki (v2 "gameplay" kalibracja)
                        let absorbed = (0.4 * (t_n - BOIL_T)).min(n_hc * (t_n - BOIL_T).max(0.0));
                        self.temperature[n_i] -= absorbed / n_hc.max(1.0);
                        self.latent_energy_buffer[i] += absorbed;
                    }

                    // Sprawdź czy cały bufor latent jest wypełniony → zamień w zimny gaz
                    let ln2_props = properties(Material::LiquidNitrogen);
                    let latent_needed = ln2_props.density * combustion::CELL_VOLUME_M3 * 198_800.0;
                    if self.latent_energy_buffer[i] >= latent_needed {
                        self.material[i] = Material::Empty;
                        self.temperature[i] = BOIL_T; // bardzo zimny gaz
                        self.latent_energy_buffer[i] = 0.0;
                        self.oxygen[i] = 0.0; // to jest azot, nie powietrze
                    }
                }
                _ => {}
            }
        }
    }

    /// Próg zniszczeń (krok 5, spec. sekcja 5): dla każdego "łamliwego" ciała
    /// stałego (skończony destruction_threshold_pa) bierzemy NAJWYŻSZE ciśnienie
    /// wśród sąsiednich komórek Empty — jeśli przekracza próg materiału, komórka
    /// pęka i zamienia się w Rubble. Materiały sypkie/płynne (Sand/Water) i już
    /// zniszczone (Rubble) mają destruction_threshold_pa=INFINITY, więc nigdy
    /// tu nie "pękają" — fizycznie są tylko przemieszczane, nie łamane.
    pub fn step_destruction(&mut self) {
        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                let threshold = properties(self.material[i]).destruction_threshold_pa;
                if !threshold.is_finite() {
                    continue;
                }
                let (xi, yi) = (x as isize, y as isize);
                let mut max_neighbor_pressure = 0.0f32;
                for (nx, ny) in [(xi - 1, yi), (xi + 1, yi), (xi, yi - 1), (xi, yi + 1)] {
                    if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height
                    {
                        let n_i = self.idx(nx as usize, ny as usize);
                        if properties(self.material[n_i]).is_gas {
                            max_neighbor_pressure = max_neighbor_pressure.max(self.pressure[n_i].abs());
                        }
                    }
                }
                if max_neighbor_pressure > threshold {
                    self.set_material(x, y, Material::Rubble);
                }
            }
        }
    }

    // ---------------------------------------------------------------
    // Faza 2 pipeline: automat komórkowy (grawitacja)
    // ---------------------------------------------------------------

    /// Krok grawitacji dla cieczy (Water/Gasoline/LiquidNitrogen).
    /// Wywoływany 3× per tick z main.rs — daje cieczy 3× większą efektywną prędkość
    /// przepływu bez przyspieszania ciał stałych. To najprościejsza i najskuteczniejsza
    /// metoda na "galaretowatość" wody: woda może pokonać 3 komórki w jednym ticku.
    pub fn step_gravity_liquid(&mut self) {
        let prefer_left = self.tick % 2 == 0;
        for y in (0..self.height).rev() {
            for raw_x in 0..self.width {
                let x = if prefer_left { raw_x } else { self.width - 1 - raw_x };
                self.step_cell_liquid(x, y);
            }
        }
    }

    /// Wyrównywanie poziomu cieczy w naczyniach połączonych (np. rura w
    /// kształcie U — dwie komory połączone kanałem u dołu).
    /// step_cell_liquid/step_gravity_liquid to czysty automat komórkowy:
    /// ciecz spada i rozlewa się TYLKO na boki, do sąsiada — nie ma
    /// mechanizmu, który wypychałby ją W GÓRĘ przez połączony kanał, żeby
    /// zrównać poziom w drugiej komorze (żadna lokalna, per-komórkowa
    /// reguła CA nie "wie", że gdzieś dalej jest niższy poziom). Dlatego ten
    /// krok działa GLOBALNIE na spójnym zbiorniku:
    /// 1. Flood-fill (4-spójność, TYLKO w obrębie aktualnie przetwarzanego
    ///    process_mask — inaczej modyfikowalibyśmy komórki w chunku, który
    ///    nie jest w tym ticku przetwarzany), DWUFAZOWY: najpierw sama ciecz
    ///    (Water), co daje poziom najwyższego lustra, a dopiero potem komórki
    ///    Empty i to wyłącznie te NA POZIOMIE LUSTRA LUB NIŻEJ — to jest
    ///    "zbiornik". Bez tego rozdziału pojemnik z otwartą górą łączył się
    ///    przez niebo z całą resztą mapy (patrz komentarz w kodzie niżej).
    /// 2. Sortujemy jego komórki od najniższej fizycznie (największe y).
    ///    Pierwsze `total_water` z nich to docelowo Water, reszta Empty —
    ///    to jest płaski poziom równowagi zachowujący całkowitą objętość.
    /// 3. Przesuwamy NIEWIELKĄ, ograniczoną liczbę komórek w stronę tego
    ///    stanu na tick (swap_all, zachowuje temperaturę/skład/etc.) —
    ///    stopniowo, żeby wyglądało to jak przepływ, nie teleportacja.
    ///    Rozbieżność zerowa (już płasko) = nic się nie rusza = chunk
    ///    poprawnie usypia (cell_is_active nie widzi żadnej rozbieżności).
    ///
    /// Na razie tylko Material::Water (najczęstszy przypadek). Inne ciecze
    /// (Gasoline, LiquidNitrogen) nie są jeszcze objęte — wymagałyby
    /// odrębnych, nie mieszanych ze sobą zbiorników.
    pub fn step_liquid_pressure_equalize(&mut self) {
        const MAX_TRANSFERS_PER_BODY_PER_TICK: usize = 12;
        // Poprzedni limit (200 000) był praktycznie "bez limitu" na typowej
        // mapie (~130-150 tys. komórek) — w otwartym świecie "puste niebo"
        // jest topologicznie połączone ze wszystkim przez byle szczelinę,
        // więc flood-fill obejmował całą mapę jako "jeden zbiornik" i ciągnął
        // wodę do najniższego osiągalnego punktu CAŁEJ MAPY, niezależnie od
        // wizualnej odległości (stąd wygląd "przenikania przez ściany" i
        // ciągła aktywność ~100% chunków). Teraz: DWA niezależne twarde limity
        // — liczba komórek ORAZ rozpiętość (bounding box) — żeby złapać
        // zarówno "wielką otwartą przestrzeń", jak i "długi wąski korytarz"
        // (mało komórek, ale absurdalny dystans). Przekroczenie któregokolwiek
        // = zero transferów dla tego zbiornika w tym ticku (spada z powrotem
        // na zwykłą grawitację/CA, bez hydrostatycznej korekty) — bezpieczny,
        // przewidywalny fallback zamiast błędnego częściowego wyniku.
        //
        // AKTUALIZACJA: próba podniesienia limitów (40 000 / 300) dla
        // wygody na większych konstrukcjach okazała się NIEBEZPIECZNA —
        // zweryfikowany testem regresyjnym (sadzawka spoczywająca na półce,
        // otoczona otwartą przestrzenią sięgającą do odległego dna mapy)
        // pokazał, że przy tych wyższych progach katastrofalny bug ("cała
        // mapa to jeden zbiornik") WRACA. Rozmiar "dużego, ale zamkniętego
        // zbiornika gracza" i "kawałka otwartego nieba sięgającego daleko w
        // dół" są topologicznie NIEODRÓŻNIALNE samą liczbą komórek/rozpiętością
        // — to nie kwestia dobrania "lepszej" liczby, tylko fundamentalne
        // ograniczenie tej metody wykrywania. Wracamy do zweryfikowanych,
        // bezpiecznych wartości. Więksi gracze (kontenery > 128×128) nie
        // dostaną hydrostatycznego wyrównania — świadomy kompromis,
        // bezpieczniejszy niż odwrócenie oryginalnego buga.
        //
        // AKTUALIZACJA 2: limity zostają, ale po wprowadzeniu dwufazowego
        // flood-filla (najpierw ciecz, potem powietrze tylko do poziomu
        // lustra) dotyczą już WNĘTRZA naczynia, a nie nieba nad nim.
        // Wcześniej każdy pojemnik z otwartą górą postawiony w otwartym
        // świecie 480x270 przebijał je natychmiast i nie dostawał ANI JEDNEGO
        // transferu — czyli limit "128" w praktyce znaczył "wyrównywanie nie
        // działa nigdzie poza szczelnie zamkniętym pudełkiem". Teraz 128 to
        // realnie 128 komórek konstrukcji.
        const MAX_BODY_CELLS: usize = 6_000;
        const MAX_BODY_SPAN_CELLS: i64 = 128;

        for v in self.liquid_equalize_scratch.iter_mut() { *v = false; }
        for v in self.liquid_pending_chunks.iter_mut() { *v = false; }

        let mut members: Vec<usize> = Vec::new();
        let mut stack: Vec<usize> = Vec::new();

        for seed in 0..self.material.len() {
            if self.liquid_equalize_scratch[seed] || !self.process_mask[seed] { continue; }
            if self.material[seed] != Material::Water { continue; }

            members.clear();
            stack.clear();
            stack.push(seed);
            self.liquid_equalize_scratch[seed] = true;

            let (seed_x, seed_y) = ((seed % self.width) as i64, (seed / self.width) as i64);
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (seed_x, seed_x, seed_y, seed_y);
            let mut too_big = false;

            // ── FAZA 1: sama CIECZ ────────────────────────────────────────────
            // Flood-fill wyłącznie po komórkach Water. Rozmiar tej fazy jest z
            // natury ograniczony ilością wody, jaka realnie istnieje w świecie —
            // nie da się tu "uciec" w otwartą przestrzeń. Wynikiem jest m.in.
            // `water_top_y`: najwyższe (najmniejsze y) lustro tego zbiornika.
            let mut water_top_y = seed_y;
            while let Some(idx) = stack.pop() {
                members.push(idx);
                if members.len() > MAX_BODY_CELLS { too_big = true; break; }
                let x = (idx % self.width) as isize;
                let y = (idx / self.width) as isize;
                min_x = min_x.min(x as i64); max_x = max_x.max(x as i64);
                min_y = min_y.min(y as i64); max_y = max_y.max(y as i64);
                water_top_y = water_top_y.min(y as i64);
                if max_x - min_x > MAX_BODY_SPAN_CELLS || max_y - min_y > MAX_BODY_SPAN_CELLS {
                    too_big = true;
                    break;
                }
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                        continue;
                    }
                    let n_i = self.idx(nx as usize, ny as usize);
                    if self.liquid_equalize_scratch[n_i] || !self.process_mask[n_i] {
                        continue;
                    }
                    if self.material[n_i] != Material::Water { continue; }
                    self.liquid_equalize_scratch[n_i] = true;
                    stack.push(n_i);
                }
            }

            // ── FAZA 2: PUSTA przestrzeń, ale tylko DO POZIOMU LUSTRA ─────────
            // Dopiero teraz dobieramy komórki Empty, do których woda może się
            // przelać — i wyłącznie te na wysokości `water_top_y` lub NIŻEJ.
            // Uzasadnienie fizyczne (nie heurystyka): poziom równowagi naczyń
            // połączonych nigdy nie leży wyżej niż najwyższe istniejące lustro
            // tego zbiornika, więc komórki ponad nim NIGDY nie są celem
            // transferu — są wyłącznie balastem dla flood-filla.
            //
            // To jest sedno poprawki: poprzednia wersja traktowała Water i
            // Empty jednakowo, więc przy pojemniku z OTWARTĄ GÓRĄ (czyli w
            // praktyce każdym normalnym pojemniku gracza) flood-fill wychodził
            // szczytem w otwarte niebo i obejmował całą resztę mapy. Na świecie
            // 480x270 z main.rs przebijało to limity MAX_BODY_CELLS/SPAN
            // natychmiast → `too_big` → ZERO transferów → poziom nigdy się nie
            // wyrównywał. Odcięcie na wysokości lustra sprawia, że zbiornik to
            // znowu realnie wnętrze naczynia, a limity poniżej wracają do swojej
            // pierwotnej roli: łapania patologii "cała mapa to jeden zbiornik"
            // (np. sadzawka na półce w otwartym świecie), a nie blokowania
            // normalnych konstrukcji.
            if !too_big {
                stack.clear();
                stack.extend_from_slice(&members);
                while let Some(idx) = stack.pop() {
                    let x = (idx % self.width) as isize;
                    let y = (idx / self.width) as isize;
                    for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                            continue;
                        }
                        if (ny as i64) < water_top_y { continue; } // ponad lustrem — nie dotyczy
                        let n_i = self.idx(nx as usize, ny as usize);
                        if self.liquid_equalize_scratch[n_i] || !self.process_mask[n_i] {
                            continue;
                        }
                        if self.material[n_i] != Material::Empty { continue; }
                        self.liquid_equalize_scratch[n_i] = true;
                        members.push(n_i);
                        if members.len() > MAX_BODY_CELLS { too_big = true; break; }
                        min_x = min_x.min(nx as i64); max_x = max_x.max(nx as i64);
                        min_y = min_y.min(ny as i64); max_y = max_y.max(ny as i64);
                        if max_x - min_x > MAX_BODY_SPAN_CELLS || max_y - min_y > MAX_BODY_SPAN_CELLS {
                            too_big = true;
                            break;
                        }
                        stack.push(n_i);
                    }
                    if too_big { break; }
                }
            }

            // Zbiornik za duży (komórki LUB rozpiętość) — nie ryzykujemy
            // wyliczenia równowagi z niepełnego/naciętego obrazu zbiornika.
            // Komórki już odwiedzone zostają oznaczone (nie próbujemy ich
            // ponownie w tym ticku), ale bez ŻADNEGO transferu.
            if too_big || members.len() < 2 { continue; }

            let total_water = members.iter().filter(|&&i| self.material[i] == Material::Water).count();
            if total_water == 0 || total_water == members.len() { continue; } // pełny lub pusty — nic do wyrównania

            // Sort: fizycznie najniższe (największe y) najpierw; przy równym y,
            // po x dla determinizmu (żeby nie "migotało" między tickami).
            members.sort_unstable_by(|&a, &b| {
                let (ay, ax) = (a / self.width, a % self.width);
                let (by, bx) = (b / self.width, b % self.width);
                by.cmp(&ay).then(ax.cmp(&bx))
            });

            let mut transfers_done = 0usize;
            // "lose": obecnie Water, ale w docelowym (górnym) segmencie [0..total_water)
            // powinna być Empty — nadmiar. "gain": obecnie Empty w dolnym/mokrym
            // segmencie [total_water..] — niedobór. Materializujemy do Vec (nie
            // iterator z closure), żeby zwolnić borrow self.material przed swap_all.
            // Pełne listy (NIE ucięte limitem) — potrzebujemy prawdziwej długości,
            // żeby wiedzieć, czy zostaje coś do zrobienia w kolejnym ticku.
            let gain: Vec<usize> = members[..total_water].iter().copied()
                .filter(|&i| self.material[i] != Material::Water)
                .collect();
            let lose: Vec<usize> = members[total_water..].iter().copied()
                .filter(|&i| self.material[i] == Material::Water)
                .collect();
            // gain.len() == lose.len() zawsze (zachowanie objętości: total_water
            // stałe, więc niedobór w dolnym segmencie musi równać się nadmiarowi
            // w górnym) — ale bez asercji na to, defensywnie bierzemy min().
            let n_transfer = gain.len().min(lose.len()).min(MAX_TRANSFERS_PER_BODY_PER_TICK);

            for i in 0..n_transfer {
                let gain_i = gain[i];
                let lose_i = lose[i];
                let (gx, gy) = ((gain_i % self.width) as isize, (gain_i / self.width) as isize);
                let (lx, ly) = ((lose_i % self.width) as isize, (lose_i / self.width) as isize);
                self.swap_all(gx, gy, lx, ly);
                transfers_done += 1;
            }

            // Zostało więcej do zrobienia niż mogliśmy przenieść w tym ticku —
            // oznacz WSZYSTKIE chunki tego zbiornika jako "z zaległą pracą",
            // żeby end_tick nie usypiał ich na podstawie samej lokalnej
            // (CA) aktywności, która dla gęsto upakowanej wody bywa fałszywie
            // spokojna, mimo że globalne wyrównanie jeszcze trwa.
            if gain.len() > n_transfer || lose.len() > n_transfer {
                for &m in &members {
                    let (mx, my) = (m % self.width, m / self.width);
                    let c = self.chunk_of(mx, my);
                    self.liquid_pending_chunks[c] = true;
                }
            }
            let _ = transfers_done;
        }
    }

    /// Krok grawitacji dla ciał stałych (Sand/Ash/Rubble/Gunpowder/Coal).
    /// Wywoływany 1× per tick.
    pub fn step_gravity_solid(&mut self) {
        self.tick += 1;
        let prefer_left = self.tick % 2 == 0;
        for y in (0..self.height).rev() {
            for raw_x in 0..self.width {
                let x = if prefer_left { raw_x } else { self.width - 1 - raw_x };
                self.step_cell_solid(x, y);
            }
        }
    }

    /// Backward-compatible wrapper wołany przez kod testów.
    #[cfg(test)]
    pub fn step_gravity(&mut self) {
        self.step_gravity_solid();
        for _ in 0..3 { self.step_gravity_liquid(); }
    }

    // ── Faza 1 (TODO): FallingBody — obiekty grawitacyjne, tylko translacja ──

    /// Tworzy nową, aktywną `FallingBody` z listy komórek dostarczonej przez
    /// UI (bufor rysowania z włączonym checkboxem "gravity" — samo zbieranie
    /// kliknięć w bufor to Faza UI, poza zakresem tego modułu, patrz
    /// komentarz w `simulation::falling_body`). `anchor_x`/`anchor_y` to
    /// początkowa pozycja kotwicy W KOMÓRKACH.
    ///
    /// Zwraca `false` (i nic nie robi) gdy `cells` jest puste, przekracza
    /// `MAX_FALLING_BODY_CELLS`, albo limit jednoczesnych brył
    /// (`MAX_FALLING_BODIES`) już jest osiągnięty — patrz TODO, "Limity".
    pub fn spawn_falling_body(
        &mut self,
        anchor_x: f32,
        anchor_y: f32,
        cells: Vec<FallingBodyCellSpec>,
    ) -> bool {
        if cells.is_empty() || cells.len() > MAX_FALLING_BODY_CELLS {
            return false;
        }
        if self.falling_bodies.len() >= MAX_FALLING_BODIES {
            return false;
        }
        let body = FallingBody::new(anchor_x, anchor_y, cells);
        // Zapisujemy komórki do siatki OD RAZU (patrz architektura w
        // simulation::falling_body) — bez tego pierwszy tick zastałby bryłę
        // "niewidoczną" aż do własnego wywołania step_falling_bodies.
        self.write_falling_body_cells(&body);
        self.falling_bodies.push(body);
        true
    }

    /// Ile aktywnych (jeszcze nie skamieniałych) brył — do testów/UI.
    #[allow(dead_code)]
    pub fn falling_body_count(&self) -> usize {
        self.falling_bodies.len()
    }

    fn falling_body_write_cell(&mut self, x: usize, y: usize, m: Material, temperature: f32, fuel_fraction: f32) {
        self.wake_cell(x, y);
        let i = self.idx(x, y);
        self.material[i] = m;
        self.temperature[i] = temperature;
        self.fuel_fraction[i] = fuel_fraction;
        self.oxygen[i] = if m == Material::Empty { ambient_o2_density() } else { 0.0 };
        self.smoke[i] = 0.0;
    }

    fn falling_body_clear_cell(&mut self, x: usize, y: usize) {
        self.falling_body_write_cell(x, y, Material::Empty, AMBIENT_TEMPERATURE, 0.0);
    }

    /// Zapisuje WSZYSTKIE komórki bryły do siatki na jej BIEŻĄCEJ
    /// (zaokrąglonej w dół) pozycji + budzi odpowiednie chunki. Nie
    /// sprawdza kolizji — wołający (spawn/step) odpowiada za to, że
    /// docelowe komórki są wolne.
    fn write_falling_body_cells(&mut self, body: &FallingBody) {
        let ax = body.pos_x.floor() as isize;
        let ay = body.pos_y.floor() as isize;
        for cell in &body.cells {
            let wx = ax + cell.dx as isize;
            let wy = ay + cell.dy as isize;
            if wx < 0 || wy < 0 || wx as usize >= self.width || wy as usize >= self.height {
                continue; // poza siatką — kolizja z Wall powinna to wykluczyć wcześniej
            }
            self.falling_body_write_cell(wx as usize, wy as usize, cell.material, cell.temperature, cell.fuel_fraction);
        }
    }

    /// Czyści WSZYSTKIE komórki bryły z siatki (ustawia na Empty) na jej
    /// BIEŻĄCEJ pozycji — wołane PRZED próbą ruchu, żeby test kolizji nie
    /// widział własnych, starych komórek bryły jako przeszkody (TODO:
    /// "pomijając komórki należące do tego samego obiektu").
    fn clear_falling_body_cells(&mut self, body: &FallingBody) {
        let ax = body.pos_x.floor() as isize;
        let ay = body.pos_y.floor() as isize;
        for cell in &body.cells {
            let wx = ax + cell.dx as isize;
            let wy = ay + cell.dy as isize;
            if wx < 0 || wy < 0 || wx as usize >= self.width || wy as usize >= self.height {
                continue;
            }
            self.falling_body_clear_cell(wx as usize, wy as usize);
        }
    }

    /// Czy WSZYSTKIE komórki bryły zmieściłyby się w świecie na kotwicy
    /// (ax, ay)? Ciecz jest "przepuszczalna" (bryła ją wypiera, patrz TODO
    /// "Wejście w wodę"), wszystko inne poza Empty blokuje. Wołać TYLKO gdy
    /// własne komórki tej bryły są już wyczyszczone z siatki (patrz
    /// `clear_falling_body_cells`), inaczej bryła kolidowałaby sama ze sobą.
    fn falling_body_fits_at(&self, body: &FallingBody, ax: isize, ay: isize) -> bool {
        for cell in &body.cells {
            let wx = ax + cell.dx as isize;
            let wy = ay + cell.dy as isize;
            let m = self.material_i(wx, wy); // Wall poza siatką — poprawnie blokuje
            let displaceable = m == Material::Empty
                || matches!(m, Material::Water | Material::Gasoline | Material::LiquidNitrogen);
            if !displaceable {
                return false;
            }
        }
        true
    }

    /// Przesuwa kotwicę bryły o JEDNĄ oś, komórka po komórce, aż do `target`
    /// albo do pierwszej kolizji (TODO: "test kolizji per-oś (X, Y osobno)").
    /// `fixed_other`: bieżąca CAŁKOWITA pozycja na drugiej osi, trzymana
    /// stała przez całe to wywołanie — realizacja "osobno X, potem Y", nie
    /// ruchu po przekątnej w jednym kroku. Zwraca (nowa_pozycja, zablokowano).
    fn falling_body_step_axis(
        &self,
        body: &FallingBody,
        current: f32,
        target: f32,
        fixed_other: isize,
        is_x_axis: bool,
    ) -> (f32, bool) {
        let start_i = current.floor() as isize;
        let target_i = target.floor() as isize;
        if target_i == start_i {
            return (target, false); // ten sam komórkowy krok — sam ułamek, bez testu kolizji
        }
        let step = if target_i > start_i { 1 } else { -1 };
        let mut cur_i = start_i;
        loop {
            if cur_i == target_i {
                return (target, false);
            }
            let next_i = cur_i + step;
            let (ax, ay) = if is_x_axis { (next_i, fixed_other) } else { (fixed_other, next_i) };
            if !self.falling_body_fits_at(body, ax, ay) {
                return (cur_i as f32, true); // zablokowane — zostajemy na ostatniej wolnej całkowitej pozycji
            }
            cur_i = next_i;
        }
    }

    /// Patrz `step_falling_bodies` — wołane PO ruchu, PRZED zapisem nowych
    /// komórek bryły, więc widzi jeszcze prawdziwą zawartość docelowych
    /// komórek. TODO: "Wejście w wodę: usuń przykryte komórki Water, lekko
    /// zaburz sąsiednie (losowe przesunięcie w puste miejsca)".
    fn falling_body_displace_liquid(&mut self, body: &FallingBody) {
        let ax = body.pos_x.floor() as isize;
        let ay = body.pos_y.floor() as isize;
        const NEIGHBORS: [(isize, isize); 8] =
            [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
        for cell in &body.cells {
            let wx = ax + cell.dx as isize;
            let wy = ay + cell.dy as isize;
            if wx < 0 || wy < 0 || wx as usize >= self.width || wy as usize >= self.height {
                continue;
            }
            let m = self.material_i(wx, wy);
            if !matches!(m, Material::Water | Material::Gasoline | Material::LiquidNitrogen) {
                continue;
            }
            let displaced_temp = self.temperature[self.idx(wx as usize, wy as usize)];
            // Najbliższy wolny (Empty) sąsiad w promieniu 1 — prosty,
            // deterministyczny obchód zamiast RNG (Grid nie trzyma dotąd
            // generatora liczb losowych jako pola). Jeśli gęsto upakowana
            // ciecz nie zostawia wolnego miejsca, ta jedna komórka masy po
            // prostu znika — akceptowalne uproszczenie (TODO mówi o
            // "lekkim zaburzeniu", nie o ścisłym zachowaniu masy).
            for (ddx, ddy) in NEIGHBORS {
                let nx = wx + ddx;
                let ny = wy + ddy;
                if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                    continue;
                }
                if self.material_i(nx, ny) == Material::Empty {
                    self.falling_body_write_cell(nx as usize, ny as usize, m, displaced_temp, 0.0);
                    break;
                }
            }
        }
    }

    /// Faza 1 (TODO): integruje grawitację + ruch wszystkich aktywnych
    /// `FallingBody`, obsługuje wejście w wodę i skamienienie w spoczynku.
    /// MIEJSCE W PĘTLI GRY: przed `step_gravity_liquid`/`step_gravity_solid`
    /// — żeby `falling_body_mask` był aktualny, gdy te kroki się wykonają, i
    /// żeby woda wyparta w tym ticku zdążyła zacząć się rozchodzić jeszcze w
    /// tym samym ticku.
    pub fn step_falling_bodies(&mut self, dt: f32) {
        self.falling_body_mask.iter_mut().for_each(|b| *b = false);
        if self.falling_bodies.is_empty() {
            return;
        }

        let mut bodies = std::mem::take(&mut self.falling_bodies);
        let mut still_falling = Vec::with_capacity(bodies.len());

        for mut body in bodies.drain(..) {
            self.clear_falling_body_cells(&body);

            body.vel_y += self.gravity_m_s2 * dt;
            if body.vel_y > TERMINAL_VELOCITY_M_S {
                body.vel_y = TERMINAL_VELOCITY_M_S;
            } else if body.vel_y < -TERMINAL_VELOCITY_M_S {
                body.vel_y = -TERMINAL_VELOCITY_M_S;
            }

            // Siła normalna: jeśli bryła TU I TERAZ ma podparcie bezpośrednio
            // pod sobą, grawitacja jest znoszona natychmiast — bez tego
            // vel_y rosłaby bez końca, a jej wpływ na pozycję ujawniałby się
            // dopiero leniwie, gdy ułamkowa część pozycji w końcu przekroczy
            // granicę komórki (patrz `falling_body_step_axis`, gałąź "ten
            // sam komórkowy krok"). To dawało piłowany ("sawtooth") przebieg
            // prędkości: rosła aż do przekroczenia granicy, wtedy się zerowała
            // i cykl zaczynał od nowa — `rest_ticks` nigdy nie doliczał do
            // `REST_TICKS`, bo prędkość w danym ticku prawie zawsze była
            // powyżej `REST_SPEED_M_S`, mimo że wizualnie bryła stała w
            // miejscu. Sprawdzenie podparcia PRZED integracją pozycji usuwa
            // ten efekt u źródła, zamiast łatać objaw.
            let cur_ax = body.pos_x.floor() as isize;
            let cur_ay = body.pos_y.floor() as isize;
            if body.vel_y >= 0.0 && !self.falling_body_fits_at(&body, cur_ax, cur_ay + 1) {
                body.vel_y = 0.0;
            }

            let cell_size = heat::CELL_SIZE_M;
            let target_x = body.pos_x + body.vel_x * dt / cell_size;
            let (new_pos_x, blocked_x) =
                self.falling_body_step_axis(&body, body.pos_x, target_x, cur_ay, true);
            body.pos_x = new_pos_x;
            if blocked_x { body.vel_x = 0.0; }
            let new_ax = body.pos_x.floor() as isize;

            let target_y = body.pos_y + body.vel_y * dt / cell_size;
            let (new_pos_y, blocked_y) =
                self.falling_body_step_axis(&body, body.pos_y, target_y, new_ax, false);
            body.pos_y = new_pos_y;
            if blocked_y { body.vel_y = 0.0; }

            self.falling_body_displace_liquid(&body);
            self.write_falling_body_cells(&body);

            let ax = body.pos_x.floor() as isize;
            let ay = body.pos_y.floor() as isize;
            for cell in &body.cells {
                let wx = ax + cell.dx as isize;
                let wy = ay + cell.dy as isize;
                if wx >= 0 && wy >= 0 && (wx as usize) < self.width && (wy as usize) < self.height {
                    let i = self.idx(wx as usize, wy as usize);
                    self.falling_body_mask[i] = true;
                }
            }

            let speed = (body.vel_x * body.vel_x + body.vel_y * body.vel_y).sqrt();
            if speed < REST_SPEED_M_S {
                body.rest_ticks += 1;
            } else {
                body.rest_ticks = 0;
            }

            if body.rest_ticks < REST_TICKS {
                still_falling.push(body);
            }
            // Skamienienie (rest_ticks >= REST_TICKS): komórki są JUŻ w
            // grid.material (zapisane wyżej) — nic więcej do zrobienia poza
            // przestaniem śledzić bryłę. Jej falling_body_mask wróci na
            // `false` od następnego ticku (przeliczane od zera na starcie
            // tej funkcji), więc step_cell_solid/step_cell_liquid od razu
            // przejmą te komórki, jeśli materiał się kwalifikuje.
        }

        self.falling_bodies = still_falling;
    }

    // ── Faza 2 (TODO): RotatingBody — swobodna rotacja ──────────────────

    /// Zwraca indeks nowej bryły (do użycia w `add_pivot_joint`/
    /// `add_slider_joint`/`add_rod_joint`), albo `None` gdy odrzucona
    /// (limity, puste `cells`, albo zerowa masa całkowita).
    pub fn spawn_rotating_body(
        &mut self,
        anchor_x: f32,
        anchor_y: f32,
        cells: Vec<RotatingBodyCellSpec>,
    ) -> Option<usize> {
        if cells.is_empty() || cells.len() > MAX_ROTATING_BODY_CELLS {
            return None;
        }
        if self.rotating_bodies.len() >= MAX_ROTATING_BODIES {
            return None;
        }

        let cell_size = heat::CELL_SIZE_M;
        let cell_volume = combustion::CELL_VOLUME_M3;

        // Masa całkowita i środek masy, w ORYGINALNYCH (dx,dy) współrzędnych.
        let mut total_mass = 0.0f32;
        let mut com_dx = 0.0f32;
        let mut com_dy = 0.0f32;
        for c in &cells {
            let m = properties(c.material).density * cell_volume;
            total_mass += m;
            com_dx += m * c.dx as f32;
            com_dy += m * c.dy as f32;
        }
        if total_mass <= 0.0 {
            return None; // np. bryła złożona wyłącznie z materiału o zerowej gęstości
        }
        com_dx /= total_mass;
        com_dy /= total_mass;

        // Komórki brzegowe: 4-sąsiedztwo w ORYGINALNEJ (nieobróconej) siatce
        // lokalnej — tylko one biorą udział w teście kolizji (TODO: "3-5x
        // mniej pracy niż cała bryła").
        let member_set: std::collections::HashSet<(i32, i32)> =
            cells.iter().map(|c| (c.dx, c.dy)).collect();
        let mut boundary = Vec::new();
        for (i, c) in cells.iter().enumerate() {
            let is_boundary = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .any(|&(ddx, ddy)| !member_set.contains(&(c.dx + ddx, c.dy + ddy)));
            if is_boundary {
                boundary.push(i);
            }
        }

        // Komórki wewnętrzne (przesunięcie od środka masy w METRACH) + moment bezwładności.
        let mut body_cells = Vec::with_capacity(cells.len());
        let mut moment_of_inertia = 0.0f32;
        let mut max_r2 = 0.0f32;
        for c in &cells {
            let lx = (c.dx as f32 - com_dx) * cell_size;
            let ly = (c.dy as f32 - com_dy) * cell_size;
            let m = properties(c.material).density * cell_volume;
            let r2 = lx * lx + ly * ly;
            moment_of_inertia += m * r2;
            if r2 > max_r2 {
                max_r2 = r2;
            }
            body_cells.push(RotatingBodyCell {
                local_x_m: lx,
                local_y_m: ly,
                material: c.material,
                temperature: c.temperature,
                fuel_fraction: c.fuel_fraction,
            });
        }
        // UWAGA: świadomie NIE ma tu sztucznego dolnego progu na
        // moment_of_inertia — wcześniejsza wersja miała `total_mass *
        // (cell_size*0.5)²`, co wydawało się bezpieczne, ale w
        // rzeczywistości ZAWYŻAŁO wynik dla całkiem zwykłych,
        // niezdegenerowanych brył: bryła z dominującą masą blisko środka
        // masy (np. ciężki Iron + lekki Wood, środek masy wypada tuż przy
        // Iron) ma NISKI prawdziwy moment bezwładności, bo większość masy
        // ma mały promień — a próg skalowany przez `total_mass` i tak go
        // przebijał, dając fizycznie błędny wynik (złapane testem
        // `rotating_body_mass_and_com_correct_for_two_different_materials`).
        // Prawdziwy przypadek zdegenerowany (I≈0, np. pojedyncza komórka
        // dokładnie w środku masy) jest zabezpieczony NIŻEJ, w miejscu
        // dzielenia przy impulsie kolizyjnym — nie tutaj.
        let bounding_radius_cells = (max_r2.sqrt() / cell_size) + 1.0;

        // Cache zdyskretyzowanych orientacji — policzone RAZ tutaj (TODO:
        // "co 2-4°, policzone raz przy tworzeniu").
        let mut orientations = Vec::with_capacity(ORIENTATION_BUCKETS);
        for k in 0..ORIENTATION_BUCKETS {
            let theta = k as f32 * (std::f32::consts::TAU / ORIENTATION_BUCKETS as f32);
            let (s, c) = theta.sin_cos();
            let mut rotated = Vec::with_capacity(body_cells.len());
            for bc in &body_cells {
                let rx = bc.local_x_m * c - bc.local_y_m * s;
                let ry = bc.local_x_m * s + bc.local_y_m * c;
                rotated.push(((rx / cell_size).round() as i32, (ry / cell_size).round() as i32));
            }
            orientations.push(rotated);
        }

        self.rotating_bodies.push(RotatingBody {
            cells: body_cells,
            boundary,
            orientations,
            bounding_radius_cells,
            pos_x: anchor_x + com_dx,
            pos_y: anchor_y + com_dy,
            angle: 0.0,
            vel_x: 0.0,
            vel_y: 0.0,
            angular_vel: 0.0,
            mass_kg: total_mass,
            moment_of_inertia,
            sleep_ticks: 0,
            sleeping: false,
        });
        Some(self.rotating_bodies.len() - 1)
    }

    /// Wszystkie komórki wszystkich aktywnych `RotatingBody`, gotowe do
    /// narysowania: (x, y, materiał, temperatura). TANIE — iteruje
    /// bezpośrednio po ciałach i ich już-scache'owanej orientacji, NIE
    /// skanuje siatki (w przeciwieństwie do `rotating_body_material_at`,
    /// które jest do pojedynczych zapytań, nie do rysowania całej klatki).
    pub fn rotating_body_render_cells(&self) -> Vec<(usize, usize, Material, f32)> {
        let mut out = Vec::new();
        for body in &self.rotating_bodies {
            let ax = body.pos_x.round() as isize;
            let ay = body.pos_y.round() as isize;
            let bucket = Self::rotating_angle_bucket(body.angle);
            for (ci, &(ox, oy)) in body.orientations[bucket].iter().enumerate() {
                let wx = ax + ox as isize;
                let wy = ay + oy as isize;
                if wx >= 0 && wy >= 0 && (wx as usize) < self.width && (wy as usize) < self.height {
                    out.push((wx as usize, wy as usize, body.cells[ci].material, body.cells[ci].temperature));
                }
            }
        }
        out
    }

    #[allow(dead_code)]
    pub fn rotating_body_count(&self) -> usize {
        self.rotating_bodies.len()
    }

    /// Materiał w komórce świata, JEŚLI jest aktualnie zajęta przez jakąś
    /// `RotatingBody` — `None` inaczej. TODO: renderowanie (i docelowo
    /// gaz/ciepło, patrz known-limitation w simulation::rotating_body) musi
    /// to sprawdzać OSOBNO od `material_at`, bo te bryły nigdy nie trafiają
    /// do `grid.material`. Nie na gorącej ścieżce co-tick — liniowe po
    /// bryłach, do użytku z UI/renderera, nie z solverów.
    pub fn rotating_body_material_at(&self, x: usize, y: usize) -> Option<Material> {
        let i = self.idx(x, y);
        if !self.rotating_body_mask[i] {
            return None;
        }
        for body in &self.rotating_bodies {
            let ax = body.pos_x.round() as isize;
            let ay = body.pos_y.round() as isize;
            let bucket = Self::rotating_angle_bucket(body.angle);
            for (ci, &(ox, oy)) in body.orientations[bucket].iter().enumerate() {
                if ax + ox as isize == x as isize && ay + oy as isize == y as isize {
                    return Some(body.cells[ci].material);
                }
            }
        }
        None
    }

    fn rotating_angle_bucket(angle: f32) -> usize {
        let two_pi = std::f32::consts::TAU;
        let a = angle.rem_euclid(two_pi);
        ((a / (two_pi / ORIENTATION_BUCKETS as f32)).round() as usize) % ORIENTATION_BUCKETS
    }

    /// Broad-phase: czy prostokąt [x0..=x1]×[y0..=y1] (współrzędne KOMÓRKOWE,
    /// mogą wychodzić poza siatkę) zawiera COKOLWIEK poza Empty/cieczą? Poza
    /// siatką liczy się jak "tak" (odpowiednik Wall na granicy).
    fn aabb_has_solid_or_oob(&self, x0: isize, y0: isize, x1: isize, y1: isize) -> bool {
        if x0 < 0 || y0 < 0 || x1 as usize >= self.width || y1 as usize >= self.height {
            return true;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let m = self.material_at(x as usize, y as usize);
                if m != Material::Empty
                    && !matches!(m, Material::Water | Material::Gasoline | Material::LiquidNitrogen)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Narrow-phase: pozycje świata (integer) WSZYSTKICH penetrujących
    /// komórek brzegowych bryły na kotwicy (ax,ay) i orientacji `bucket`.
    /// Pusty wynik = brak kolizji.
    fn rotating_body_collisions(
        &self,
        body: &RotatingBody,
        ax: isize,
        ay: isize,
        bucket: usize,
        occupancy: &std::collections::HashMap<(isize, isize), usize>,
        own_idx: usize,
    ) -> Vec<(isize, isize)> {
        let mut hits = Vec::new();
        for &bi in &body.boundary {
            let (ox, oy) = body.orientations[bucket][bi];
            let wx = ax + ox as isize;
            let wy = ay + oy as isize;
            let m = self.material_i(wx, wy); // Wall poza siatką
            let blocked_by_terrain = m != Material::Empty
                && !matches!(m, Material::Water | Material::Gasoline | Material::LiquidNitrogen);
            // Zgłoszony brak: kolizja bryła-bryła — komórka zajęta przez
            // INNĄ RotatingBody (nie tę, którą właśnie przesuwamy) blokuje
            // tak samo jak teren. Reużywa dokładnie tego samego, już
            // sprawdzonego mechanizmu step-po-kroku, zamiast osobnego
            // przejścia korygującego (patrz komentarz przy
            // `rotating_body_occupancy`).
            let blocked_by_body = occupancy.get(&(wx, wy)).is_some_and(|&owner| owner != own_idx);
            if blocked_by_terrain || blocked_by_body {
                hits.push((wx, wy));
            }
        }
        hits
    }

    /// Faza 2 (TODO): integruje grawitację + swobodny ruch/rotację
    /// wszystkich aktywnych `RotatingBody`, z kolizją i odbiciem od terenu.
    ///
    /// ZAKRES TEGO PRZEJŚCIA (patrz też `simulation::rotating_body`):
    /// kolizja TYLKO z `grid.material` (teren + `FallingBody`, bo te siedzą
    /// w grid.material) — kolizja RotatingBody-z-RotatingBody NIE jest tu
    /// zaimplementowana (dwie obracające się bryły mogą się teraz
    /// bezkarnie przenikać). Budzenie śpiącej bryły przez zewnętrzne
    /// zaburzenie też nie — uśpienie jest jednokierunkowe.
    /// Migawka: która komórka świata jest zajęta przez KTÓRĄ `RotatingBody`
    /// (indeks). Przeliczana na nowo przed przetwarzaniem KAŻDEGO ciała w
    /// `step_rotating_bodies`, żeby późniejsze ciała w tym samym ticku
    /// widziały już zaktualizowane pozycje wcześniejszych — zgłoszony brak
    /// (kolizja bryła-bryła) korzysta z tego samego, już sprawdzonego
    /// mechanizmu step-po-kroku co kolizja z terenem, zamiast osobnego,
    /// wyłącznie-prędkościowego przejścia korygującego (które okazało się
    /// dawać drganie zamiast stabilnego opierania się jednej bryły na
    /// drugiej — złapane testem `two_rotating_bodies_collide_...`).
    fn rotating_body_occupancy(&self, bodies: &[RotatingBody]) -> std::collections::HashMap<(isize, isize), usize> {
        let mut map = std::collections::HashMap::new();
        for (idx, body) in bodies.iter().enumerate() {
            let ax = body.pos_x.round() as isize;
            let ay = body.pos_y.round() as isize;
            let bucket = Self::rotating_angle_bucket(body.angle);
            for &(ox, oy) in &body.orientations[bucket] {
                map.insert((ax + ox as isize, ay + oy as isize), idx);
            }
        }
        map
    }

    pub fn step_rotating_bodies(&mut self, dt: f32) {
        self.rotating_body_mask.iter_mut().for_each(|b| *b = false);
        if self.rotating_bodies.is_empty() {
            return;
        }

        let mut bodies = std::mem::take(&mut self.rotating_bodies);
        let cell_size = heat::CELL_SIZE_M;

        for idx in 0..bodies.len() {
            let jointed = self.pivot_joints.iter().any(|j| j.body == idx)
                || self.slider_joints.iter().any(|j| j.body == idx);
            let sleeping = bodies[idx].sleeping;
            if !sleeping && !jointed {
                // Migawka INNYCH ciał na start przetwarzania tego — własne
                // stare komórki tego ciała mogą tu być, ale są ignorowane
                // niżej przez porównanie właściciela z `idx`.
                let occupancy = self.rotating_body_occupancy(&bodies);

                let body = &mut bodies[idx];
                body.vel_y += self.gravity_m_s2 * dt;

                body.vel_x *= LINEAR_DAMPING;
                body.vel_y *= LINEAR_DAMPING;
                body.angular_vel *= ANGULAR_DAMPING;

                let speed_sq = body.vel_x * body.vel_x + body.vel_y * body.vel_y;
                let max_speed_sq = ROTATING_TERMINAL_VELOCITY_M_S * ROTATING_TERMINAL_VELOCITY_M_S;
                if speed_sq > max_speed_sq {
                    let s = ROTATING_TERMINAL_VELOCITY_M_S / speed_sq.sqrt();
                    body.vel_x *= s;
                    body.vel_y *= s;
                }
                body.angular_vel = body
                    .angular_vel
                    .clamp(-MAX_ANGULAR_VELOCITY_RAD_S, MAX_ANGULAR_VELOCITY_RAD_S);

                let proposed_x = body.pos_x + body.vel_x * dt / cell_size;
                let proposed_y = body.pos_y + body.vel_y * dt / cell_size;
                let proposed_angle = body.angle + body.angular_vel * dt;
                let ax = proposed_x.round() as isize;
                let ay = proposed_y.round() as isize;
                let bucket = Self::rotating_angle_bucket(proposed_angle);

                let r = body.bounding_radius_cells.ceil() as isize;
                let maybe_colliding = self.aabb_has_solid_or_oob(ax - r, ay - r, ax + r, ay + r)
                    || (ax - r..=ax + r).any(|x| {
                        (ay - r..=ay + r).any(|y| {
                            occupancy.get(&(x, y)).is_some_and(|&owner| owner != idx)
                        })
                    });

                let hits = if maybe_colliding {
                    self.rotating_body_collisions(&bodies[idx], ax, ay, bucket, &occupancy, idx)
                } else {
                    Vec::new()
                };

                let body = &mut bodies[idx];
                if hits.is_empty() {
                    body.pos_x = proposed_x;
                    body.pos_y = proposed_y;
                    body.angle = proposed_angle;
                } else {
                    // Punkt kontaktu = centroid penetrujących komórek brzegu (TODO).
                    let (mut cx, mut cy) = (0.0f32, 0.0f32);
                    for &(hx, hy) in &hits {
                        cx += hx as f32;
                        cy += hy as f32;
                    }
                    let n_hits = hits.len() as f32;
                    cx /= n_hits;
                    cy /= n_hits;
                    let rx = (cx - ax as f32) * cell_size;
                    let ry = (cy - ay as f32) * cell_size;

                    // Normalna uśredniona z lokalnego terenu: dla każdej
                    // trafionej komórki sumujemy wektory KU jej otwartym
                    // (Empty/ciecz) sąsiadom — przybliżenie gradientu terenu
                    // bez pełnego SDF (TODO: "normalna = uśredniona z
                    // lokalnego terenu").
                    let mut nx = 0.0f32;
                    let mut ny = 0.0f32;
                    for &(hx, hy) in &hits {
                        for (ddx, ddy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                            let nxy = (hx + ddx, hy + ddy);
                            let m = self.material_i(nxy.0, nxy.1);
                            let open_terrain = m == Material::Empty
                                || matches!(m, Material::Water | Material::Gasoline | Material::LiquidNitrogen);
                            // Sąsiad zajęty przez inną bryłę też nie liczy
                            // się jako "otwarty" — inaczej normalna
                            // kolizji bryła-bryła byłaby licz z pustej
                            // (materiałowo) przestrzeni, w której faktycznie
                            // jest druga bryła.
                            let blocked_by_other_body = occupancy.get(&nxy).is_some_and(|&owner| owner != idx);
                            if open_terrain && !blocked_by_other_body {
                                let len = ((ddx * ddx + ddy * ddy) as f32).sqrt();
                                nx += ddx as f32 / len;
                                ny += ddy as f32 / len;
                            }
                        }
                    }
                    let nlen = (nx * nx + ny * ny).sqrt();
                    let (nx, ny) = if nlen > 1e-6 {
                        (nx / nlen, ny / nlen)
                    } else {
                        // Bryła całkowicie zagrzebana (brak jakiegokolwiek
                        // otwartego sąsiada) — fallback: odbij wzdłuż
                        // kierunku ruchu zamiast dzielić przez zero.
                        let vlen = (body.vel_x * body.vel_x + body.vel_y * body.vel_y).sqrt();
                        if vlen > 1e-6 {
                            (-body.vel_x / vlen, -body.vel_y / vlen)
                        } else {
                            (0.0, -1.0)
                        }
                    };

                    // Standardowy 2D impuls liniowy+kątowy w jednym punkcie
                    // kontaktu (TODO: "bez pełnego manifoldu kontaktów jak
                    // w Box2D — świadome uproszczenie").
                    let vpx = body.vel_x - body.angular_vel * ry;
                    let vpy = body.vel_y + body.angular_vel * rx;
                    let vrel_n = vpx * nx + vpy * ny;
                    if vrel_n < 0.0 {
                        let r_cross_n = rx * ny - ry * nx;
                        // Prawdziwy przypadek zdegenerowany (bryła bez
                        // realnego rozkładu masy wokół środka, I≈0) —
                        // pomijamy wkład kątowy do efektywnej masy zamiast
                        // dzielić przez (blisko) zero. Fizycznie: taka
                        // "bryła" nie ma sensownej orientacji do zachowania.
                        let angular_term = if body.moment_of_inertia > 1e-12 {
                            (r_cross_n * r_cross_n) / body.moment_of_inertia
                        } else {
                            0.0
                        };
                        let denom = 1.0 / body.mass_kg + angular_term;
                        let j = -(1.0 + RESTITUTION) * vrel_n / denom;
                        body.vel_x += (j / body.mass_kg) * nx;
                        body.vel_y += (j / body.mass_kg) * ny;
                        if body.moment_of_inertia > 1e-12 {
                            body.angular_vel += (rx * (j * ny) - ry * (j * nx)) / body.moment_of_inertia;
                        }
                    }
                    // Pozycja/kąt NIE zmieniają się w tym ticku — zostajemy
                    // na ostatniej bezkolizyjnej; następny tick zintegruje
                    // już odbitą prędkość ("test-then-response" zamiast
                    // ciągłej detekcji kolizji/TOI — świadome uproszczenie).
                }

                let lin_speed = (body.vel_x * body.vel_x + body.vel_y * body.vel_y).sqrt();
                if lin_speed < SLEEP_LINEAR_SPEED_M_S && body.angular_vel.abs() < SLEEP_ANGULAR_SPEED_RAD_S {
                    body.sleep_ticks += 1;
                } else {
                    body.sleep_ticks = 0;
                }
                if body.sleep_ticks >= SLEEP_TICKS {
                    body.sleeping = true;
                    body.vel_x = 0.0;
                    body.vel_y = 0.0;
                    body.angular_vel = 0.0;
                }
            }

            // Zaznacz aktualnie zajmowane komórki (śpiące bryły też — nadal
            // fizycznie tam są, tylko przestały się ruszać) — WSZYSTKIE
            // komórki bryły, nie tylko brzegowe (maska służy do blokowania
            // innych systemów, potrzebuje pełnego odcisku, nie tylko obrysu).
            let body = &bodies[idx];
            let ax = body.pos_x.round() as isize;
            let ay = body.pos_y.round() as isize;
            let bucket = Self::rotating_angle_bucket(body.angle);
            for &(ox, oy) in &body.orientations[bucket] {
                let wx = ax + ox as isize;
                let wy = ay + oy as isize;
                if wx >= 0 && wy >= 0 && (wx as usize) < self.width && (wy as usize) < self.height {
                    let i = self.idx(wx as usize, wy as usize);
                    self.rotating_body_mask[i] = true;
                    self.wake_cell(wx as usize, wy as usize);
                }
            }
        }

        // Zgłoszony brak: kolizje bryła-bryła. Broad-phase (odległość
        // środków vs suma promieni opisanych) -> narrow-phase (czy
        // faktycznie nakładają się komórki) -> symetryczny impuls 2-ciałowy
        // w jednym punkcie kontaktu (ten sam wzór co kolizja z terenem,
        // teraz obie strony mają skończoną masę/moment bezwładności zamiast
        // nieskończonej ściany). Działa na pozycjach JUŻ ustalonych przez
        // kolizję z terenem powyżej — zmienia tylko prędkości (efekt widoczny
        // od następnego ticku), nie przesuwa ciał w tym samym ticku w którym
        // wykryto kolizję (ta sama uproszczona strategia "test-then-response"
        // co reszta tego modułu, patrz komentarze wyżej).
        for i in 0..bodies.len() {
            for j in (i + 1)..bodies.len() {
                if bodies[i].sleeping && bodies[j].sleeping {
                    continue;
                }
                let dx = bodies[j].pos_x - bodies[i].pos_x;
                let dy = bodies[j].pos_y - bodies[i].pos_y;
                let dist_sq = dx * dx + dy * dy;
                let r_sum = bodies[i].bounding_radius_cells + bodies[j].bounding_radius_cells;
                if dist_sq > r_sum * r_sum {
                    continue; // broad-phase: na pewno za daleko
                }

                let ax_i = bodies[i].pos_x.round() as isize;
                let ay_i = bodies[i].pos_y.round() as isize;
                let bucket_i = Self::rotating_angle_bucket(bodies[i].angle);
                let cells_i: std::collections::HashSet<(isize, isize)> = bodies[i].orientations[bucket_i]
                    .iter()
                    .map(|&(ox, oy)| (ax_i + ox as isize, ay_i + oy as isize))
                    .collect();

                let ax_j = bodies[j].pos_x.round() as isize;
                let ay_j = bodies[j].pos_y.round() as isize;
                let bucket_j = Self::rotating_angle_bucket(bodies[j].angle);
                let mut hits: Vec<(isize, isize)> = Vec::new();
                for &bi in &bodies[j].boundary {
                    let (ox, oy) = bodies[j].orientations[bucket_j][bi];
                    let p = (ax_j + ox as isize, ay_j + oy as isize);
                    if cells_i.contains(&p) {
                        hits.push(p);
                    }
                }
                if hits.is_empty() {
                    continue;
                }

                let cell_size = heat::CELL_SIZE_M;
                let (mut cx, mut cy) = (0.0f32, 0.0f32);
                for &(hx, hy) in &hits {
                    cx += hx as f32;
                    cy += hy as f32;
                }
                let n_hits = hits.len() as f32;
                cx /= n_hits;
                cy /= n_hits;

                // Normalna: od środka i do środka j — solidny wybór dla
                // brył zbliżonych do bryłowych; mniej precyzyjny dla bardzo
                // podłużnych kształtów, ale bez patologicznych przypadków
                // (zawsze dobrze zdefiniowana, o ile środki się nie pokrywają).
                let nlen = dist_sq.sqrt();
                let (nx, ny) = if nlen > 1e-6 { (dx / nlen, dy / nlen) } else { (0.0, -1.0) };

                let ri_x = (cx - bodies[i].pos_x) * cell_size;
                let ri_y = (cy - bodies[i].pos_y) * cell_size;
                let rj_x = (cx - bodies[j].pos_x) * cell_size;
                let rj_y = (cy - bodies[j].pos_y) * cell_size;

                let vi_x = bodies[i].vel_x - bodies[i].angular_vel * ri_y;
                let vi_y = bodies[i].vel_y + bodies[i].angular_vel * ri_x;
                let vj_x = bodies[j].vel_x - bodies[j].angular_vel * rj_y;
                let vj_y = bodies[j].vel_y + bodies[j].angular_vel * rj_x;
                let vrel_n = (vj_x - vi_x) * nx + (vj_y - vi_y) * ny;
                if vrel_n >= 0.0 {
                    continue; // już się oddalają
                }

                let ri_cross_n = ri_x * ny - ri_y * nx;
                let rj_cross_n = rj_x * ny - rj_y * nx;
                // Ta sama ochrona przed dzieleniem przez (blisko) zero co w
                // kolizji z terenem (patrz komentarz tam) — bryła
                // jednokomórkowa ma moment_of_inertia DOKŁADNIE 0, co bez
                // tego dawało 0/0 = NaN już przy pierwszej kolizji.
                let angular_i = if bodies[i].moment_of_inertia > 1e-12 {
                    (ri_cross_n * ri_cross_n) / bodies[i].moment_of_inertia
                } else {
                    0.0
                };
                let angular_j = if bodies[j].moment_of_inertia > 1e-12 {
                    (rj_cross_n * rj_cross_n) / bodies[j].moment_of_inertia
                } else {
                    0.0
                };
                let inv_mass_sum = 1.0 / bodies[i].mass_kg + 1.0 / bodies[j].mass_kg + angular_i + angular_j;
                let j_imp = -(1.0 + RESTITUTION) * vrel_n / inv_mass_sum;

                bodies[i].vel_x -= (j_imp / bodies[i].mass_kg) * nx;
                bodies[i].vel_y -= (j_imp / bodies[i].mass_kg) * ny;
                if bodies[i].moment_of_inertia > 1e-12 {
                    bodies[i].angular_vel -= (ri_x * (j_imp * ny) - ri_y * (j_imp * nx)) / bodies[i].moment_of_inertia;
                }

                bodies[j].vel_x += (j_imp / bodies[j].mass_kg) * nx;
                bodies[j].vel_y += (j_imp / bodies[j].mass_kg) * ny;
                if bodies[j].moment_of_inertia > 1e-12 {
                    bodies[j].angular_vel += (rj_x * (j_imp * ny) - rj_y * (j_imp * nx)) / bodies[j].moment_of_inertia;
                }

                // Korekta POZYCYJNA, nie tylko prędkościowa: sam impuls nie
                // gwarantuje realnego rozsunięcia w tym samym ticku (zwłaszcza
                // dla brył 1-komórkowych, gdzie detekcja i tak trafia dopiero
                // przy pełnym nałożeniu na tę samą komórkę) — bez tego obie
                // strony mogły zasnąć wciąż nakładając się na siebie. Pchamy
                // każdą stronę o pół komórki wzdłuż normalnej (razem więcej
                // niż 1 komórka odstępu — margines na zaokrąglanie do
                // najbliższej całkowitej pozycji przy renderze/kolizji).
                bodies[i].pos_x -= 0.6 * nx;
                bodies[i].pos_y -= 0.6 * ny;
                bodies[j].pos_x += 0.6 * nx;
                bodies[j].pos_y += 0.6 * ny;

                bodies[i].sleeping = false;
                bodies[i].sleep_ticks = 0;
                bodies[j].sleeping = false;
                bodies[j].sleep_ticks = 0;
            }
        }

        self.rotating_bodies = bodies;
    }

    // ── Faza 3 (TODO): jointy ────────────────────────────────────────────

    pub fn add_pivot_joint(&mut self, joint: PivotJoint) -> bool {
        if joint.body >= self.rotating_bodies.len() {
            return false;
        }
        self.pivot_joints.push(joint);
        true
    }

    pub fn add_slider_joint(&mut self, joint: SliderJoint) -> bool {
        if joint.body >= self.rotating_bodies.len() {
            return false;
        }
        self.slider_joints.push(joint);
        true
    }

    /// Wymaga, żeby `body_a` miał już dodany `PivotJoint`, a `body_b`
    /// `SliderJoint` (patrz ograniczenia zakresu w `simulation::joints`) —
    /// inaczej odrzucone.
    pub fn add_rod_joint(&mut self, joint: RodJoint) -> bool {
        if joint.body_a >= self.rotating_bodies.len() || joint.body_b >= self.rotating_bodies.len() {
            return false;
        }
        if !self.pivot_joints.iter().any(|j| j.body == joint.body_a) {
            return false;
        }
        if !self.slider_joints.iter().any(|j| j.body == joint.body_b) {
            return false;
        }
        self.rod_joints.push(joint);
        true
    }

    fn rotating_body_pin_world_cells(&self, body_idx: usize, local_point_m: (f32, f32)) -> (f32, f32) {
        let body = &self.rotating_bodies[body_idx];
        let cell_size = heat::CELL_SIZE_M;
        let (lx, ly) = local_point_m;
        let (s, c) = body.angle.sin_cos();
        let rx = lx * c - ly * s;
        let ry = lx * s + ly * c;
        (body.pos_x + rx / cell_size, body.pos_y + ry / cell_size)
    }

    /// Faza 3 (TODO): rozwiązuje wszystkie jointy geometrycznie (zamknięte
    /// wzory, nie iteracyjny solver — patrz `simulation::joints` co do
    /// zakresu i dlaczego). Wołać PRZED `step_rotating_bodies` (ciała z
    /// jointem są w niej całkowicie wyłączone ze swobodnej fizyki, ale i
    /// tak muszą mieć ustawioną pozycję na TEN tick, zanim maska zajętości
    /// zostanie przeliczona).
    pub fn step_joints(&mut self, dt: f32) {
        let cell_size = heat::CELL_SIZE_M;

        // 1) Piwoty napędzane — kąt narasta kinematycznie, pozycja wynika
        //    wprost z ograniczenia "punkt lokalny = kotwica".
        for j in &self.pivot_joints {
            let body = &mut self.rotating_bodies[j.body];
            body.angle += j.angular_velocity_rad_s * dt;
            let (lx, ly) = j.local_point_m;
            let (s, c) = body.angle.sin_cos();
            let rx = lx * c - ly * s;
            let ry = lx * s + ly * c;
            body.pos_x = j.anchor_cells.0 - rx / cell_size;
            body.pos_y = j.anchor_cells.1 - ry / cell_size;
            body.vel_x = 0.0;
            body.vel_y = 0.0;
            body.angular_vel = j.angular_velocity_rad_s;
            body.sleeping = false;
            body.sleep_ticks = 0;
        }

        // 2) Sztywne pręty: pin na body_a (już zaktualizowanym przez (1)
        //    powyżej) jest TERAZ znany -> pozycja body_b wynika z
        //    przecięcia okrąg (środek=pin_a, r=długość pręta) × prosta
        //    (oś slidera body_b). Dwa możliwe rozwiązania -- wybieramy to
        //    bliższe BIEŻĄCEJ pozycji body_b, żeby tłok nie "przeskakiwał"
        //    na drugą stronę korby z ticku na tick.
        for j in &self.rod_joints {
            let pin_a = self.rotating_body_pin_world_cells(j.body_a, j.local_point_a_m);
            let Some(slider) = self.slider_joints.iter().find(|s| s.body == j.body_b) else {
                continue; // add_rod_joint to gwarantuje, ale bądźmy defensywni
            };
            let (ax, ay) = slider.axis_point_cells;
            let (dx, dy) = slider.axis_dir;
            let r_cells = j.length_m / cell_size;

            let wx = ax - pin_a.0;
            let wy = ay - pin_a.1;
            let b = dx * wx + dy * wy; // W·D (D już znormalizowany)
            let c_coef = wx * wx + wy * wy - r_cells * r_cells;
            let discriminant = b * b - c_coef;

            let body_b = &self.rotating_bodies[j.body_b];
            let cur_t = (body_b.pos_x - ax) * dx + (body_b.pos_y - ay) * dy;

            let t = if discriminant < 0.0 {
                // Pręt geometrycznie nie sięga do osi slidera z tej pozycji
                // korby (błąd konfiguracji mechanizmu) — najlepsze
                // przybliżenie: punkt najbliższego podejścia, żeby nie
                // produkować NaN; mechanizm będzie "naciągnięty", nie
                // wybuchnie numerycznie.
                -b
            } else {
                let sq = discriminant.sqrt();
                let t1 = -b - sq;
                let t2 = -b + sq;
                if (t1 - cur_t).abs() <= (t2 - cur_t).abs() { t1 } else { t2 }
            };

            let new_pin_bx = ax + t * dx;
            let new_pin_by = ay + t * dy;
            let (lbx, lby) = j.local_point_b_m;
            // body_b (tłok) ma kąt zablokowany na 0 przez slider (patrz
            // niżej) -> rotate(local_point_b_m, 0) = local_point_b_m,
            // bez potrzeby liczenia sinusa/kosinusa tutaj.
            let body_b = &mut self.rotating_bodies[j.body_b];
            let old_x = body_b.pos_x;
            let old_y = body_b.pos_y;
            body_b.pos_x = new_pin_bx - lbx / cell_size;
            body_b.pos_y = new_pin_by - lby / cell_size;
            body_b.angle = 0.0;
            body_b.vel_x = (body_b.pos_x - old_x) / dt * cell_size;
            body_b.vel_y = (body_b.pos_y - old_y) / dt * cell_size;
            body_b.angular_vel = 0.0;
            body_b.sleeping = false;
            body_b.sleep_ticks = 0;
        }

        // 3) Slidery BEZ pręta (np. tłok w trybie testowym/manualnym) —
        //    rzutujemy bieżącą pozycję na oś i blokujemy obrót. Ciała z
        //    prętem już mają poprawną pozycję z (2) i tak wypadałyby na osi
        //    z definicji (przecięcie było liczone WZGLĘDEM tej osi), ale
        //    przechodzimy przez wszystkie slidery dla bezpieczeństwa
        //    (np. drobny błąd numeryczny, albo slider bez pręta wcale).
        for j in &self.slider_joints {
            let body = &mut self.rotating_bodies[j.body];
            let (ax, ay) = j.axis_point_cells;
            let (dx, dy) = j.axis_dir;
            let t = (body.pos_x - ax) * dx + (body.pos_y - ay) * dy;
            body.pos_x = ax + t * dx;
            body.pos_y = ay + t * dy;
            body.angle = 0.0;
            body.angular_vel = 0.0;
        }
    }

    fn step_cell_liquid(&mut self, x: usize, y: usize) {
        let base_i = self.idx(x, y);
        if !self.process_mask[base_i] { return; }
        if self.falling_body_mask[base_i] { return; } // patrz simulation::falling_body
        if self.rotating_body_mask[base_i] { return; } // patrz simulation::rotating_body
        let m = self.material_at(x, y);
        let is_liquid = matches!(m, Material::Water | Material::Gasoline | Material::LiquidNitrogen);
        if !is_liquid { return; }

        let props = properties(m);
        let (xi, yi) = (x as isize, y as isize);

        // Spada pionowo
        let below = self.material_i(xi, yi + 1);
        if Self::can_displace(m, below) {
            self.swap_all(xi, yi, xi, yi + 1);
            return;
        }

        let prefer_left = (x as u64 + y as u64 + self.tick) % 2 == 0;
        let (dx1, dx2) = if prefer_left { (-1isize, 1isize) } else { (1isize, -1isize) };

        // Skok po skosie
        for dx in [dx1, dx2] {
            let target = self.material_i(xi + dx, yi + 1);
            if Self::can_displace(m, target) {
                self.swap_all(xi, yi, xi + dx, yi + 1);
                return;
            }
        }

        // Rozlewanie boczne — skanujemy do 3 komórek w każdą stronę.
        // Ciecz spod presji (woda pod wodą) płynie przez wiele komórek per tick.
        // Bardziej naturalne zachowanie niż maksymalnie 1 komórka/tick.
        let water_above = self.count_liquid_above(xi, yi, 5);
        let max_spread = (1 + water_above / 2).min(3) as isize;

        for dx in [dx1, dx2] {
            let mut moved = false;
            for reach in 1..=max_spread {
                let tx = xi + dx * reach;
                let tm = self.material_i(tx, yi);
                if !properties(tm).is_gas { break; } // zablokowane — nie przelatujemy przez ściany
                if reach == max_spread || !properties(self.material_i(tx + dx, yi)).is_gas {
                    // To jest najdalszy osiągalny pusty cel (albo granica skanu)
                    self.swap_all(xi, yi, tx, yi);
                    moved = true;
                    break;
                }
            }
            if moved { return; }
        }

        // Benzyna unosi się na wodzie (gęstość 700 < 1000) — handled przez can_displace
        // LiquidNitrogen jest też ruchoma, to samo zachowanie
        let _ = props; // suppress unused
    }

    fn step_cell_solid(&mut self, x: usize, y: usize) {
        let i = self.idx(x, y);
        if !self.process_mask[i] { return; }
        if self.falling_body_mask[i] { return; } // patrz simulation::falling_body
        if self.rotating_body_mask[i] { return; } // patrz simulation::rotating_body
        let m = self.material_at(x, y);
        // Tylko granulaty: piasek, popiół, gruz, proch
        let is_solid_granule = matches!(m, Material::Sand | Material::Ash | Material::Rubble | Material::Gunpowder);
        if !is_solid_granule { return; }

        let (xi, yi) = (x as isize, y as isize);
        let below = self.material_i(xi, yi + 1);
        if Self::can_displace(m, below) {
            self.swap_all(xi, yi, xi, yi + 1);
            return;
        }

        let prefer_left = (x as u64 + y as u64 + self.tick) % 2 == 0;
        let (dx1, dx2) = if prefer_left { (-1isize, 1isize) } else { (1isize, -1isize) };

        for dx in [dx1, dx2] {
            let target = self.material_i(xi + dx, yi + 1);
            if Self::can_displace(m, target) {
                self.swap_all(xi, yi, xi + dx, yi + 1);
                return;
            }
        }
    }

    /// Liczy komórki cieczy bezpośrednio nad (x,y) — do obliczenia ciśnienia
    /// hydrostatycznego dla bocznego rozlewania.
    fn count_liquid_above(&self, x: isize, y: isize, max_depth: usize) -> usize {
        let mut count = 0;
        for d in 1..=max_depth as isize {
            let cy = y - d;
            if cy < 0 { break; }
            let m = self.material_i(x, cy);
            if matches!(m, Material::Water | Material::Gasoline | Material::LiquidNitrogen) {
                count += 1;
            } else {
                break; // przerwa — nie liczymy dalej
            }
        }
        count
    }

    fn can_displace(mover: Material, other: Material) -> bool {
        if properties(other).is_gas {
            return true;
        }
        let other_props = properties(other);
        other_props.movable && properties(mover).density > other_props.density
    }

    fn swap_all(&mut self, x1: isize, y1: isize, x2: isize, y2: isize) {
        // Zawsze w granicach: swap_all jest wołane tylko po can_displace, a
        // material_i poza siatką zwraca Wall, dla którego can_displace jest false.
        let i1 = self.idx(x1 as usize, y1 as usize);
        let i2 = self.idx(x2 as usize, y2 as usize);
        self.material.swap(i1, i2);
        self.temperature.swap(i1, i2);
        self.oxygen.swap(i1, i2);
        self.smoke.swap(i1, i2);
        self.fuel_fraction.swap(i1, i2);
        self.velocity_x.swap(i1, i2);
        self.velocity_y.swap(i1, i2);
        self.pressure.swap(i1, i2);
        self.latent_energy_buffer.swap(i1, i2);
        self.composition.swap(i1, i2);
    }

    // ---------------------------------------------------------------
    // CA dla gazów (krok "stabilność"): Steam unosi się wzwyż.
    // Przyczyna istnienia osobnego kroku: step_gravity obsługuje TYLKO
    // komórki z `movable:true` (piasek, woda), a Steam ma `movable:false`
    // bo porusza się polem velocity (solver ciśnienia). Problem w tym, że
    // solver przesuwa SKALARY (T, O2, dym), nie komórki Material::Steam —
    // więc Steam "nie istnieje" dla CA i stał w miejscu. Ten krok iteruje
    // TOP→BOTTOM (odwrotnie niż grawitacja, która jest BOTTOM→TOP), żeby
    // każda cząstka pary poruszyła się co najwyżej raz na tick.
    // ---------------------------------------------------------------

    // ---------------------------------------------------------------
    // Promieniowanie Stefana-Boltzmanna (poprawka: ogień się nie rozchodzi)
    // Bez tego: kondukcja drewno→powietrze→drewno jest za wolna (czas rzędu
    // minut w 5cm komórkach). Radiacja od płomienia (1200K) podgrzewa sąsiednie
    // powietrze o ~230K/tick (z game_scale=8), co pozwala zapalić drewno w ciągu
    // kilku sekund symulacji.
    // ---------------------------------------------------------------

    pub fn step_radiation(&mut self, dt: f32) {
        let scale = heat::RADIATION_GAME_SCALE;
        let sigma = heat::SIGMA;
        let eps = heat::RADIATION_EMISSIVITY;
        let thresh = heat::RADIATION_THRESHOLD_K;
        let dx = heat::CELL_SIZE_M;
        let range = heat::RADIATION_MAX_RANGE_CELLS;

        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.temperature[i] < thresh { continue; }

                let props_hot = properties(self.material[i]);
                let hc_hot = props_hot.density * props_hot.specific_heat * combustion::CELL_VOLUME_M3;

                let (xi, yi) = (x as isize, y as isize);
                for dy in -range..=range {
                    for dx_off in -range..=range {
                        if dx_off == 0 && dy == 0 { continue; }
                        let dist_sq = (dx_off * dx_off + dy * dy) as f32;
                        if dist_sq > (range * range) as f32 { continue; } // krąg, nie kwadrat

                        let (nx, ny) = (xi + dx_off as isize, yi + dy as isize);
                        if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                            continue;
                        }
                        let n_i = self.idx(nx as usize, ny as usize);

                        // Odświeżamy t_hot z bieżącego stanu (nie z wartości sprzed
                        // pętli) — inaczej przy wielu sąsiadach w zasięgu nie
                        // uwzględnialibyśmy energii już wypromieniowanej w tym samym
                        // ticku do wcześniej odwiedzonych sąsiadów, co przy zasięgu
                        // >4 sąsiadów mogłoby oddać więcej energii, niż źródło
                        // faktycznie ma (naruszenie zachowania energii).
                        let t_hot = self.temperature[i];
                        let t_cold = self.temperature[n_i];
                        if t_cold >= t_hot { continue; }

                        // Strumień radiacji: q = ε·σ·(T_hot⁴ - T_cold⁴) [W/m²]
                        let q = eps * sigma * (t_hot.powi(4) - t_cold.powi(4));
                        // Energia na tick: E = q·A_ściany·dt·scale; A = dx*dx (ściana komórki).
                        // Dla sąsiadów w odległości r>1 (poza bezpośrednim kontaktem)
                        // skalujemy przez 1/r² — uproszczone prawo odwrotnych
                        // kwadratów (bez wyliczania pełnego kąta widzenia).
                        let falloff = if dist_sq > 1.0 { 1.0 / dist_sq } else { 1.0 };
                        let energy = q * dx * dx * dt * scale * falloff;

                        let props_cold = properties(self.material[n_i]);
                        let hc_cold = props_cold.density * props_cold.specific_heat * combustion::CELL_VOLUME_M3;

                        if hc_cold > 0.0 {
                            // Ograniczamy tak, żeby nie przekroczyć równowagi (T_hot)
                            let max_e = hc_cold * (t_hot - t_cold);
                            let e = energy.min(max_e);
                            self.temperature[n_i] += e / hc_cold;
                            if hc_hot > 0.0 { self.temperature[i] -= e / hc_hot; }
                        }
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------
    // Pompa — aktywny blok wstrzykujący prędkość do sąsiednich gas/cieczy
    // ---------------------------------------------------------------

    pub fn step_pumps(&mut self) {
        // Prędkość gazu wstrzykiwana przez pompę co tick.
        // 30 m/s > próg dampingu (DAMPING=0.97 → prędkość terminalna = 30/(60·0.03) = 16.7 m/s)
        // Wystarczy do utrzymania stałego przepływu nawet przy oporze ścian.
        const PUMP_GAS_V: f32 = 30.0;

        for y in 0..self.height {
            for x in 0..self.width {
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.material[i] != Material::Pump { continue; }
                let dir = self.fuel_fraction[i].round() as u8;
                let (dvx, dvy, ddx, ddy): (f32, f32, isize, isize) = match dir {
                    0 => ( PUMP_GAS_V,  0.0,  1,  0),
                    1 => (-PUMP_GAS_V,  0.0, -1,  0),
                    2 => ( 0.0,  PUMP_GAS_V,  0,  1),
                    _ => ( 0.0, -PUMP_GAS_V,  0, -1),
                };
                let (xi, yi) = (x as isize, y as isize);

                // Aplikuj prędkość do WSZYSTKICH sąsiednich komórek gazu (nie tylko
                // tych w kierunku pompy) — ciśnienie rozchodzi się we wszystkich kierunkach.
                for (nx, ny) in [(xi-1,yi),(xi+1,yi),(xi,yi-1),(xi,yi+1)] {
                    if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height { continue; }
                    let n_i = self.idx(nx as usize, ny as usize);
                    if properties(self.material[n_i]).is_gas {
                        self.velocity_x[n_i] = dvx;
                        self.velocity_y[n_i] = dvy;
                    }
                }

                // Realne sprężanie: pompa przenosi MOLE z komórki za sobą
                // (zasysanie) do komórki przed sobą (tłoczenie), nie tylko
                // nadaje prędkość. To jest to, co pozwala zbudować rzeczywiste
                // nadciśnienie w zamkniętym zbiorniku — a pompująca w drugą
                // stronę (zasysanie z zamkniętej komory) działa jako lokalna
                // pompa próżniowa, obniżając tam ciśnienie i punkt wrzenia.
                let (intake_x, intake_y) = (xi - ddx, yi - ddy);
                let (outlet_x, outlet_y) = (xi + ddx, yi + ddy);
                let in_bounds = |x: isize, y: isize| {
                    x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height
                };
                if in_bounds(intake_x, intake_y) && in_bounds(outlet_x, outlet_y) {
                    let intake_i = self.idx(intake_x as usize, intake_y as usize);
                    let outlet_i = self.idx(outlet_x as usize, outlet_y as usize);
                    if properties(self.material[intake_i]).is_gas
                        && properties(self.material[outlet_i]).is_gas
                    {
                        let moved = self.gas_moles[intake_i] * gas::PUMP_MOLES_FRACTION_PER_TICK;
                        self.gas_moles[intake_i] = (self.gas_moles[intake_i] - moved).max(0.0);
                        self.gas_moles[outlet_i] += moved;
                    }
                }

                // Dla cieczy: bezpośrednie przepychanie CA — jeśli komórka w kierunku
                // pompy to ciecz, przesuń ją dalej (1 krok CA per tick).
                let nx_pump = xi + ddx;
                let ny_pump = yi + ddy;
                if nx_pump >= 0 && ny_pump >= 0 && (nx_pump as usize) < self.width && (ny_pump as usize) < self.height {
                    let n_i = self.idx(nx_pump as usize, ny_pump as usize);
                    let nm = self.material[n_i];
                    if matches!(nm, Material::Water | Material::Gasoline | Material::LiquidNitrogen) {
                        let target_x = nx_pump + ddx;
                        let target_y = ny_pump + ddy;
                        if target_x >= 0 && target_y >= 0 && (target_x as usize) < self.width && (target_y as usize) < self.height {
                            let t_i = self.idx(target_x as usize, target_y as usize);
                            if properties(self.material[t_i]).is_gas {
                                self.swap_all(nx_pump, ny_pump, target_x, target_y);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Ustaw kierunek pompy (0=prawo 1=lewo 2=dół 3=góra).
    pub fn set_pump_direction(&mut self, x: usize, y: usize, dir: u8) {
        if self.material_at(x, y) == Material::Pump {
            self.wake_cell(x, y);
            let i = self.idx(x, y);
            self.fuel_fraction[i] = dir as f32;
        }
    }

    pub fn step_gas_ca(&mut self) {
        let prefer_left = self.tick % 2 == 0;

        for raw_y in 0..self.height {
            for raw_x in 0..self.width {
                let x = if prefer_left { raw_x } else { self.width - 1 - raw_x };
                let y = raw_y;
                let i = self.idx(x, y);
                if !self.process_mask[i] { continue; }
                if self.material[i] != Material::Steam && self.material[i] != Material::Fire {
                    continue;
                }
                let (xi, yi) = (x as isize, y as isize);
                let vy = self.velocity_y[i];

                // Para domyślnie unosi się. Tylko silna prędkość w dół
                // (vy > 2 m/s, czyli mocna turbulencja/podmuch) zmienia kierunek.
                let dy: isize = if vy > 2.0 { 1 } else { -1 };

                // Próbuj ruch w głównym kierunku (góra lub dół)
                if self.material_i(xi, yi + dy) == Material::Empty {
                    self.swap_all(xi, yi, xi, yi + dy);
                    continue;
                }

                // Próbuj skos — lewy potem prawy (kierunek alternuje z tickiem)
                let (dx1, dx2) = if prefer_left { (-1isize, 1isize) } else { (1isize, -1isize) };
                for dx in [dx1, dx2] {
                    if self.material_i(xi + dx, yi + dy) == Material::Empty {
                        self.swap_all(xi, yi, xi + dx, yi + dy);
                        break;
                    }
                }
            }
        }
    }

    /// Narzędzie ciśnienia (krok "stabilność + UI"): wstrzykuje ciągły strumień
    /// prędkości radialnej. Positive = źródło (nadciśnienie), negative = ujście
    /// (podciśnienie/wentylator). Wywoływane co tick przy trzymaniu przycisku,
    /// więc impulsy są dużo mniejsze niż jednorazowy inject_shockwave.
    pub fn inject_pressure_delta(&mut self, cx: isize, cy: isize, radius: isize, source: bool) {
        const VELOCITY_PER_TICK: f32 = 80.0; // m/s per tick; mniejsze niż shockwave (8000 m/s shot)
        let v = if source { VELOCITY_PER_TICK } else { -VELOCITY_PER_TICK };
        self.inject_shockwave(cx, cy, radius, v);
    }

    // ---------------------------------------------------------------
    // Faza 3 pipeline (specyfikacja, sekcja 9): automatyka —
    // odczyt czujników, przełączanie siłowników
    // ---------------------------------------------------------------

    pub fn add_automation_rule(&mut self, rule: AutomationRule) {
        self.automation_rules.push(rule);
    }

    pub fn step_automation(&mut self, dt: f32) {
        // Reguły skopiowane na bok: apply_actuator potrzebuje &mut self, więc
        // trzymanie pożyczonego &self.automation_rules podczas iteracji by
        // się z tym pogryzło. Wszystkie warianty tu są Copy, więc to tanie.
        let rules = self.automation_rules.clone();
        for rule in &rules {
            let value = self.read_sensor(&rule.sensor);
            let active = rule.mode.is_active(value, rule.threshold);
            self.apply_actuator(&rule.actuator, active, dt);
        }
    }

    fn read_sensor(&self, sensor: &Sensor) -> f32 {
        match *sensor {
            Sensor::Temperature { x, y } => self.temperature_at(x, y),
            Sensor::Pressure { x, y } => self.absolute_pressure_at(x, y),
            Sensor::LiquidLevel { x, y_top, y_bottom } => {
                let (lo, hi) = (y_top.min(y_bottom), y_top.max(y_bottom));
                let total = hi - lo + 1;
                let filled = (lo..=hi).filter(|&y| self.material_at(x, y) == Material::Water).count();
                filled as f32 / total as f32
            }
        }
    }

    fn apply_actuator(&mut self, actuator: &Actuator, active: bool, dt: f32) {
        match *actuator {
            Actuator::Valve { x, y } => {
                if active {
                    self.set_material(x, y, Material::Wall);
                } else if self.material_at(x, y) == Material::Wall {
                    // Otwórz TYLKO jeśli to zawór tu wcześniej postawił Wall —
                    // nie ruszamy ściany, która i tak tam zawsze była.
                    self.set_material(x, y, Material::Empty);
                }
            }
            Actuator::Heater { x, y, radius, power_watts } => {
                if !active {
                    return;
                }
                self.wake_rect(x as isize - radius, y as isize - radius, x as isize + radius, y as isize + radius);
                let (xi, yi) = (x as isize, y as isize);
                let mut targets: Vec<usize> = Vec::new();
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        if dx * dx + dy * dy > radius * radius {
                            continue;
                        }
                        let (nx, ny) = (xi + dx, yi + dy);
                        if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height
                        {
                            targets.push(self.idx(nx as usize, ny as usize));
                        }
                    }
                }
                if targets.is_empty() {
                    return;
                }
                let power_per_cell = power_watts / targets.len() as f32;
                for i in targets {
                    let props = properties(self.material[i]);
                    let mass = props.density * combustion::CELL_VOLUME_M3;
                    let heat_capacity = mass * props.specific_heat;
                    if heat_capacity > 0.0 {
                        self.temperature[i] += power_per_cell * dt / heat_capacity;
                    }
                }
            }
            Actuator::Pump { x, y, radius, vx, vy } => {
                if !active {
                    return;
                }
                self.wake_rect(x as isize - radius, y as isize - radius, x as isize + radius, y as isize + radius);
                let (xi, yi) = (x as isize, y as isize);
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        if dx * dx + dy * dy > radius * radius {
                            continue;
                        }
                        let (nx, ny) = (xi + dx, yi + dy);
                        if nx >= 0 && ny >= 0 && (nx as usize) < self.width && (ny as usize) < self.height
                        {
                            let i = self.idx(nx as usize, ny as usize);
                            if properties(self.material[i]).is_gas {
                                self.velocity_x[i] = vx;
                                self.velocity_y[i] = vy;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Kolor pojedynczej komórki do wyświetlenia — wydzielone z render_rgba,
    /// żeby dzielić logikę z render_rgba_viewport (krok "duże płótno + kamera")
    /// bez duplikacji.
    fn cell_color(&self, i: usize, visual_smoke_scale: f32) -> [u8; 4] {
        match self.material[i] {
            Material::Water | Material::Gasoline => {
                let base = composition::weighted_liquid_color(&self.composition[i]);
                crate::materials::tint_with_heat(base, self.temperature[i])
            }
            Material::Fire => {
                // Migotanie: pseudo-losowe na podstawie pozycji+tick, bez stanu RNG.
                let x = i % self.width;
                let y = i / self.width;
                let flicker = (((x as u64).wrapping_mul(7).wrapping_add((y as u64).wrapping_mul(13)).wrapping_add(self.tick.wrapping_mul(17))) % 256) as f32 / 256.0;
                let life = self.fuel_fraction[i]; // 0=świeży, 1=dogasający
                // Temperatura wizualna: od flame_target_k (świeży) do 700K (dogasający)
                let display_t = self.temperature[i] * (1.0 - life * 0.5) * (0.85 + flicker * 0.3);
                crate::materials::color_for(Material::Fire, display_t)
            }
            Material::Empty => {
                let base = crate::materials::color_for(Material::Empty, self.temperature[i]);
                crate::materials::database::tint_with_smoke(base, self.smoke[i], visual_smoke_scale)
            }
            _ => crate::materials::color_for(self.material[i], self.temperature[i]),
        }
    }

    /// Renderuje CAŁY świat — zakłada, że `out` ma dokładnie width×height×4 bajtów.
    #[allow(dead_code)] // zastąpione przez render_rgba_viewport w main.rs (duże płótno + kamera), zostawione dla testów/mniejszych scenariuszy
    pub fn render_rgba(&self, out: &mut [u8]) {
        self.render_rgba_viewport(out, 0, 0, self.width, self.height);
    }

    /// Renderuje tylko PROSTOKĄT [cam_x..cam_x+vp_w) × [cam_y..cam_y+vp_h) do
    /// bufora o rozmiarze vp_w×vp_h×4 — to jest właściwy render kroku "duże
    /// płótno + kamera": świat (`self`) może być dużo większy niż to, co
    /// faktycznie trafia na ekran, więc kolorujemy tylko widoczny wycinek
    /// zamiast całości (mimowolny, ale realny zysk wydajności jeszcze przed
    /// właściwym chunkowaniem z kroku 9). Współrzędne kamery przycinane do
    /// granic świata — wywołujący (main.rs) i tak je clampuje, to tylko
    /// dodatkowa asekuracja.
    pub fn render_rgba_viewport(&self, out: &mut [u8], cam_x: usize, cam_y: usize, vp_w: usize, vp_h: usize) {
        let visual_smoke_scale = ambient_o2_density();
        let cam_x = cam_x.min(self.width.saturating_sub(1));
        let cam_y = cam_y.min(self.height.saturating_sub(1));
        for vy in 0..vp_h {
            let wy = cam_y + vy;
            for vx in 0..vp_w {
                let wx = cam_x + vx;
                let out_i = (vy * vp_w + vx) * 4;
                let c = if wx < self.width && wy < self.height {
                    self.cell_color(self.idx(wx, wy), visual_smoke_scale)
                } else {
                    [0, 0, 0, 255] // poza granicami świata — nie powinno się zdarzyć przy poprawnym clampowaniu kamery
                };
                out[out_i..out_i + 4].copy_from_slice(&c);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heat_flows_from_hot_to_cold_neighbor() {
        let mut g = Grid::new(5, 5);
        g.set_material(2, 2, Material::Wall);
        g.set_material(3, 2, Material::Wall);
        g.set_temperature(2, 2, 1000.0);
        g.set_temperature(3, 2, AMBIENT_TEMPERATURE);

        g.step_heat_and_combustion(1.0 / 60.0);

        assert!(g.temperature_at(2, 2) < 1000.0, "gorąca komórka powinna stygnąć");
        assert!(
            g.temperature_at(3, 2) > AMBIENT_TEMPERATURE,
            "zimna komórka powinna się ogrzać"
        );
    }

    #[test]
    fn uniform_temperature_field_stays_uniform() {
        let mut g = Grid::new(6, 6);
        for y in 0..6 {
            for x in 0..6 {
                g.set_material(x, y, Material::Water);
                g.set_temperature(x, y, 350.0);
            }
        }
        for _ in 0..10 {
            g.step_heat_and_combustion(1.0 / 60.0);
        }
        assert!((g.temperature_at(3, 3) - 350.0).abs() < 1.0);
    }

    #[test]
    fn sand_sinks_through_water_by_density() {
        let mut g = Grid::new(1, 3);
        g.set_material(0, 0, Material::Sand);
        g.set_material(0, 1, Material::Water);
        g.set_material(0, 2, Material::Wall);

        for _ in 0..5 {
            g.step_gravity();
        }

        assert_eq!(g.material_at(0, 1), Material::Sand, "piasek powinien zatonąć w wodzie");
        assert_eq!(g.material_at(0, 0), Material::Water, "woda powinna wypłynąć na wierzch");
    }

    #[test]
    fn temperature_travels_with_the_material_when_it_moves() {
        let mut g = Grid::new(1, 3);
        g.set_material(0, 0, Material::Sand);
        g.set_temperature(0, 0, 500.0);
        g.set_material(0, 1, Material::Empty);
        g.set_material(0, 2, Material::Wall);

        g.step_gravity();

        assert_eq!(g.material_at(0, 1), Material::Sand);
        assert!((g.temperature_at(0, 1) - 500.0).abs() < 1e-3);
    }

    #[test]
    fn walled_in_wood_never_ignites_for_lack_of_air_contact() {
        let mut g = Grid::new(3, 3);
        g.set_material(1, 1, Material::Wood);
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            g.set_material((1 + dx) as usize, (1 + dy) as usize, Material::Wall);
        }
        g.set_temperature(1, 1, 900.0); // dużo powyżej progu zapłonu

        for _ in 0..600 {
            g.step_heat_and_combustion(1.0 / 60.0);
        }

        assert_eq!(g.material_at(1, 1), Material::Wood, "bez kontaktu z powietrzem drewno nie może się spalić");
        assert_eq!(g.fuel_fraction_at(1, 1), 1.0);
    }

    #[test]
    fn wood_with_open_air_access_burns_fuel_and_eventually_becomes_ash() {
        let mut g = Grid::new(5, 5);
        g.set_material(2, 2, Material::Wood);
        g.set_temperature(2, 2, 900.0);
        // Otoczone powietrzem (domyślne Empty) ze wszystkich stron — pełen dostęp do O2.

        // Bez konwekcji (dopiero kroki 4-5) dopływ świeżego powietrza do płomienia
        // jest z natury wolny — nawet z efektywną dyfuzyjnością "pod mikrokonwekcję"
        // pełne spalenie jednej komórki drewna to rząd dziesiątek sekund symulacji,
        // nie ułamek sekundy jak w placeholderze z kroku 2. To oczekiwana, poprawna
        // różnica (realny ogień "oddycha" głównie dzięki ciągowi, nie samej dyfuzji),
        // nie regresja. Duży limit ticków tu i tak kończy się w ułamku sekundy
        // rzeczywistego czasu testu (to tylko pętla obliczeniowa na siatce 5×5).
        let mut ticks = 0u32;
        while g.material_at(2, 2) == Material::Wood && ticks < 200_000 {
            g.step_heat_and_combustion(1.0 / 60.0);
            ticks += 1;
        }

        assert_eq!(
            g.material_at(2, 2),
            Material::Ash,
            "drewno z dostępem do powietrza powinno się dopalić do popiołu (po {ticks} tickach)"
        );
    }

    #[test]
    fn fire_crosses_an_air_gap_between_two_wood_blocks() {
        // Odtwarza realny scenariusz "ogień nie chce się rozprzestrzeniać":
        // dwa oddzielne bloki drewna (tak buduje gracz), przez pełen
        // otagowany pipeline. Przed naprawą (zasięg promieniowania 1
        // komórka + gaszenie po ŚREDNIEJ tlenu z sąsiednich stron) blok B
        // nie ogrzewał się NAWET O UŁAMEK STOPNIA przez 30 000 ticków.
        let mut g = Grid::new(24, 10);
        for x in 0..10 { g.set_material(x, 5, Material::Wood); }
        for x in 12..15 { g.set_material(x, 5, Material::Wood); }
        g.set_temperature(0, 5, 900.0);

        let mut peak_b_temp: f32 = 0.0;
        for t in 0..20_000u32 {
            g.begin_tick();
            g.step_heat_and_combustion(1.0 / 60.0);
            g.step_radiation(1.0 / 60.0);
            g.step_pressure(1.0 / 60.0);
            g.step_phase_transitions();
            g.step_destruction();
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.step_liquid_pressure_equalize();
            g.step_gravity_solid();
            g.step_gas_ca();
            g.step_pumps();
            g.step_automation(1.0 / 60.0);
            g.end_tick();
            peak_b_temp = peak_b_temp.max(g.temperature_at(12, 5));
            let _ = t;
        }

        assert!(
            peak_b_temp > 600.0,
            "blok B (12 komórek od źródła, przez przerwę powietrzną) powinien w pewnym \
             momencie nagrzać się powyżej progu zapłonu drewna (600K) — szczyt wyniósł: {peak_b_temp:.0}K"
        );
    }

    #[test]
    fn mixed_scene_stays_numerically_stable_no_nan_or_infinity() {
        // Test stabilności numerycznej na realistycznej, mieszanej scenie przez
        // pełen pipeline main.rs. NaN/nieskończoność w polu fizyki propaguje
        // się po cichu (każde działanie z NaN daje NaN) i objawia się jako
        // "błędy graficzne" — renderer liczy kolor z temperatury, więc NaN
        // daje śmieci kolorystyczne zamiast crasha. Ten test łapie to u
        // źródła, zanim zobaczy to gracz.
        let mut g = Grid::new(64, 40);
        // Podłoga + ściany zbiornika
        for x in 0..64 { g.set_material(x, 39, Material::Wall); }
        for y in 20..39 { g.set_material(10, y, Material::Wall); }
        for y in 20..39 { g.set_material(30, y, Material::Wall); }
        // Woda w zbiorniku
        for x in 11..30 { for y in 30..39 { g.set_material(x, y, Material::Water); } }
        // Drewniana konstrukcja + benzyna + zapłon
        for x in 40..55 { g.set_material(x, 30, Material::Wood); }
        for x in 42..46 { g.set_material(x, 29, Material::Gasoline); }
        g.set_temperature(42, 29, 900.0);
        // Piasek do opadania i fala uderzeniowa dla turbulencji
        for x in 20..25 { g.set_material(x, 5, Material::Sand); }
        g.inject_shockwave(35, 20, 12, 3000.0);

        for _ in 0..3000 {
            g.begin_tick();
            g.step_heat_and_combustion(1.0 / 60.0);
            g.step_radiation(1.0 / 60.0);
            g.step_pressure(1.0 / 60.0);
            g.step_phase_transitions();
            g.step_destruction();
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.step_liquid_pressure_equalize();
            g.step_gravity_solid();
            g.step_gas_ca();
            g.step_pumps();
            g.step_automation(1.0 / 60.0);
            g.end_tick();
        }

        // Każde pole fizyki musi zostać skończoną liczbą.
        for y in 0..40 {
            for x in 0..64 {
                let t = g.temperature_at(x, y);
                assert!(t.is_finite(), "temperatura NaN/inf w ({x},{y}): {t}");
                assert!(t > 0.0 && t < 100_000.0, "temperatura poza fizycznym zakresem w ({x},{y}): {t}");
                let p = g.pressure_at(x, y);
                assert!(p.is_finite(), "ciśnienie NaN/inf w ({x},{y}): {p}");
                let o2 = g.oxygen_at(x, y);
                assert!(o2.is_finite() && o2 >= 0.0, "tlen NaN/inf/ujemny w ({x},{y}): {o2}");
                let smoke = g.smoke_at(x, y);
                assert!(smoke.is_finite() && smoke >= 0.0, "dym NaN/inf/ujemny w ({x},{y}): {smoke}");
            }
        }
    }

    #[test]
    fn liquid_equalize_does_not_drain_across_a_wide_open_world() {
        // Regresja na realny bug zgłoszony przez użytkownika: mała, płytka
        // sadzawka na DUŻEJ, w większości otwartej mapie (jak "niebo" w
        // prawdziwej rozgrywce) nie powinna zostać potraktowana jako "jeden
        // wielki zbiornik" sięgający najniższego punktu całej mapy — bo
        // technicznie puste komórki są ze sobą połączone przez otwartą
        // przestrzeń. WAŻNE: sadzawka musi SPOCZYWAĆ na półce (nie unosić
        // się w otwartym powietrzu) — inaczej zwykła grawitacja (nie
        // wyrównywanie) i tak ściągnęłaby ją w dół, maskując prawdziwy wynik.
        let mut g = Grid::new(200, 200);
        for x in 0..200 { g.set_material(x, 199, Material::Wall); } // dno daleko w dole
        for x in 45..60 { g.set_material(x, 12, Material::Wall); } // półka POD sadzawką
        // Mała sadzawka wody wysoko, spoczywająca na półce, otoczona OTWARTĄ
        // przestrzenią ze wszystkich stron poza dnem.
        for x in 50..55 { for y in 10..12 { g.set_material(x, y, Material::Water); } }

        for _ in 0..300 {
            g.begin_tick();
            g.step_pressure(1.0 / 60.0);
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.step_liquid_pressure_equalize();
            g.end_tick();
        }

        // Sadzawka spoczywa na półce — zwykła grawitacja nie ma czego robić.
        // Jeśli po 300 tickach woda zniknęła stąd i pojawiła się przy dnie
        // (~187 komórek niżej), to WYŁĄCZNIE wina flood-filla traktującego
        // całą mapę jako jeden zbiornik.
        let still_on_shelf = (50..55).any(|x| g.material_at(x, 10) == Material::Water || g.material_at(x, 11) == Material::Water);
        assert!(
            still_on_shelf,
            "sadzawka spoczywająca na półce nie powinna zostać wessana do odległego dna mapy"
        );
    }

    #[test]
    fn liquid_equalize_does_not_stall_partway_on_a_large_vessel() {
        // Regresja na subtelny bug: end_tick usypiał chunk na podstawie
        // WYŁĄCZNIE lokalnej (CA) aktywności (cell_is_active), która nic nie
        // wie o globalnym wyrównywaniu poziomu — gęsto upakowana woda bardzo
        // szybko wygląda "spokojnie" lokalnie (żadna komórka nie ma gdzie
        // spaść), więc chunk usypiał, zanim step_liquid_pressure_equalize
        // (ograniczony do MAX_TRANSFERS_PER_BODY_PER_TICK=6/tick) zdążył
        // dokończyć wyrównanie większego zbiornika — wyrównywanie utykało w
        // połowie na stałe. Zbiornik rozciągnięty na 3+ chunki (szeroki kanał
        // u dołu, daleka komora docelowa) — potrzeba wielu ticków transferu.
        let mut g = Grid::new(100, 20);
        for x in 0..100 { g.set_material(x, 19, Material::Wall); }
        for y in 0..15 { g.set_material(5, y, Material::Wall); }
        for y in 3..15 { g.set_material(90, y, Material::Wall); } // przegroda nie sięga dna
        for y in 0..15 { g.set_material(95, y, Material::Wall); }
        // Prawa komora (x=91..95) wypełniona wodą wysoko, daleko od lewej.
        for x in 91..95 { for y in 4..19 { g.set_material(x, y, Material::Water); } }

        for _ in 0..6000 {
            g.begin_tick();
            g.step_pressure(1.0 / 60.0);
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.step_liquid_pressure_equalize();
            g.end_tick();
        }

        let left_chamber_water = (6..90).filter(|&x| (4..19).any(|y| g.material_at(x, y) == Material::Water)).count();
        assert!(
            left_chamber_water > 10,
            "duży, rozciągnięty na wiele chunków zbiornik powinien się wypoziomować, nie utknąć \
             w połowie (woda dotarła do {left_chamber_water} kolumn z 84 w lewej komorze)"
        );
    }

    #[test]
    fn u_tube_with_open_top_levels_out_on_a_real_sized_open_world() {
        // Regresja na realny bug: naczynia połączone z OTWARTĄ GÓRĄ, postawione
        // w normalnym, otwartym świecie o rozmiarze z main.rs (480x270).
        // Poprzednia wersja flood-filla wychodziła otwartym szczytem w niebo,
        // obejmowała całą mapę, przebijała MAX_BODY_CELLS/SPAN i nie robiła
        // ANI JEDNEGO transferu — poziom nigdy się nie wyrównywał, mimo że ten
        // sam układ zamknięty sufitem działał poprawnie.
        let mut g = Grid::new(480, 270);
        for x in 0..480 { g.set_material(x, 269, Material::Wall); }    // dno świata
        for y in 178..269 { g.set_material(200, y, Material::Wall); }  // lewa ściana zewn.
        for y in 220..262 { g.set_material(210, y, Material::Wall); }  // przegroda, NIE sięga dna
        for y in 178..269 { g.set_material(220, y, Material::Wall); }  // prawa ściana zewn.
        // Prawa komora pełna wody + kanał na dole wypełniony wodą (rzędy 262..268),
        // lewa komora pusta powyżej kanału. BEZ sufitu nad żadną z komór.
        for x in 211..220 { for y in 228..269 { g.set_material(x, y, Material::Water); } }
        for x in 201..211 { for y in 262..269 { g.set_material(x, y, Material::Water); } }

        for _ in 0..3000 {
            g.begin_tick();
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.step_liquid_pressure_equalize();
            g.end_tick();
        }

        let left: usize = (201..210).map(|x| (178..269).filter(|&y| g.material_at(x, y) == Material::Water).count()).sum();
        let right: usize = (211..220).map(|x| (178..269).filter(|&y| g.material_at(x, y) == Material::Water).count()).sum();
        assert!(left > 0, "woda nie weszła do lewej komory mimo otwartej góry");
        // Poziomy powinny być zbliżone — dopuszczamy margines na trwający transfer.
        let diff = left.abs_diff(right);
        assert!(
            diff * 5 < left + right,
            "poziomy powinny się wyrównać (lewa {left}, prawa {right} komórek wody)"
        );
    }

    #[test]
    fn u_tube_water_rises_in_the_empty_chamber_to_match_the_full_one() {
        // Odtwarza scenariusz ze screenshotu: dwie komory (lewa pusta, prawa
        // pełna wody) połączone kanałem u dołu, jak rura w kształcie U.
        // Bez step_liquid_pressure_equalize woda NIGDY nie wejdzie do lewej
        // komory (step_cell_liquid nie umie pchać cieczy w górę).
        let mut g = Grid::new(20, 15);
        for x in 0..20 { g.set_material(x, 14, Material::Wall); } // dno
        for y in 0..12 { g.set_material(3, y, Material::Wall); }  // lewa ściana zewnętrzna
        for y in 2..12 { g.set_material(10, y, Material::Wall); } // środkowa przegroda (nie sięga dna!)
        for y in 0..12 { g.set_material(16, y, Material::Wall); } // prawa ściana zewnętrzna
        // Prawa komora (x=11..16) wypełniona wodą od góry.
        for x in 11..16 { for y in 3..12 { g.set_material(x, y, Material::Water); } }

        for _ in 0..3000 {
            g.begin_tick();
            g.step_pressure(1.0 / 60.0);
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.step_liquid_pressure_equalize();
            g.end_tick();
        }

        let left_has_water = (4..10).any(|x| (3..12).any(|y| g.material_at(x, y) == Material::Water));
        assert!(
            left_has_water,
            "woda powinna wznieść się w pustej lewej komorze, tak jak w naczyniach połączonych"
        );
    }

    #[test]
    fn wood_ignites_and_burns_through_full_gated_pipeline() {
        // Regresja na CAŁYM pipeline'ie main.rs (begin_tick/step_*/end_tick
        // razem, nie pojedynczo jak w innych testach) — to jedyny test w
        // tym pliku, który faktycznie przechodzi tą samą ścieżką co żywa
        // gra. Sprawdza, że zapłon i spalanie działają identycznie jak w
        // izolowanym `wood_with_open_air_access_burns_fuel...` również w
        // obecności reszty fizyki (ciśnienie, grawitacja, promieniowanie...).
        let mut g = Grid::new(24, 10);
        for x in 2..5 { g.set_material(x, 5, Material::Wood); }
        g.set_temperature(2, 5, 900.0);

        let mut ticks = 0u32;
        while g.material_at(2, 5) == Material::Wood && ticks < 60_000 {
            g.begin_tick();
            g.step_heat_and_combustion(1.0 / 60.0);
            g.step_radiation(1.0 / 60.0);
            g.step_pressure(1.0 / 60.0);
            g.step_phase_transitions();
            g.step_destruction();
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.step_gravity_solid();
            g.step_gas_ca();
            g.step_pumps();
            g.step_automation(1.0 / 60.0);
            g.end_tick();
            ticks += 1;
        }

        assert_ne!(
            g.material_at(2, 5),
            Material::Wood,
            "drewno powinno się dopalić (Ash) lub spłonąć (Empty) także przy pełnym pipeline (po {ticks} tickach)"
        );
    }

    #[test]
    fn shockwave_destroys_wood_across_a_chunk_boundary() {
        // Test celowany w MOJĄ zmianę: cel zniszczenia leży w INNYM chunku
        // niż epicentrum wybuchu, więc to sprawdza, czy wake_rect() +
        // halo w begin_tick() poprawnie budzą sąsiedni chunk, żeby
        // step_destruction() w ogóle go przetworzył. Parametry (peak_v,
        // promień, odległość) skalibrowane na tę samą siłę względną co
        // przechodzący `moderate_shockwave_breaks_wood_but_not_wall`
        // (tam: promień 14, cel w odległości 10 od epicentrum, peak_v 2500).
        let mut g = Grid::new(80, 10);
        // Epicentrum w chunku 0 (x=15), cel w chunku 1 (x=40, odległość 25, promień 35).
        for y in 3..7 { g.set_material(40, y, Material::Wood); }

        g.begin_tick();
        g.inject_shockwave(15, 5, 35, 2500.0);
        for _ in 0..5 {
            g.step_pressure(1.0 / 60.0);
            g.step_destruction();
        }
        g.end_tick();

        assert_ne!(
            g.material_at(40, 5),
            Material::Wood,
            "fala uderzeniowa powinna zniszczyć drewno nawet w sąsiednim chunku"
        );
    }

    #[test]
    fn liquid_chunk_stays_active_while_water_is_still_spreading() {
        // Nie testujemy TU, czy woda w N tickach osiągnie idealnie płaski
        // poziom (to zależy od tempa zbieżności samego modelu CA cieczy,
        // niezwiązanego z dirty-chunk trackingiem) — testujemy WŁAŚCIWOŚĆ
        // MOJEJ zmiany: dopóki woda faktycznie się przemieszcza, jej chunk
        // NIE MOŻE zostać usypiany. Zamrożenie w trakcie ruchu byłoby błędem
        // w cell_is_active/end_tick.
        let mut g = Grid::new(40, 12);
        for x in 0..40 { g.set_material(x, 11, Material::Wall); }
        for x in 0..5 { for y in 4..10 { g.set_material(x, y, Material::Water); } }

        let mut still_spreading_and_active = false;
        for _ in 0..300 {
            g.begin_tick();
            g.step_pressure(1.0 / 60.0);
            for _ in 0..3 { g.step_gravity_liquid(); }
            let (active, _) = g.active_chunk_stats();
            let spread_beyond_start = g.material_at(8, 10) == Material::Water;
            if spread_beyond_start && active > 0 {
                still_spreading_and_active = true;
            }
            g.end_tick();
        }

        assert!(
            g.material_at(8, 10) == Material::Water || g.material_at(6, 10) == Material::Water,
            "woda powinna rozlać się poza swoją początkową 5-komórkową kolumnę"
        );
        assert!(
            still_spreading_and_active,
            "chunk z aktywnie rozlewającą się wodą nie powinien zostać usypiany w trakcie ruchu"
        );
    }


    #[test]
    fn burning_wood_depletes_neighboring_oxygen_and_produces_smoke() {
        let mut g = Grid::new(5, 5);
        g.set_material(2, 2, Material::Wood);
        g.set_temperature(2, 2, 900.0);
        let o2_before = g.oxygen_at(3, 2);

        for _ in 0..30 {
            g.step_heat_and_combustion(1.0 / 60.0);
        }

        assert!(g.oxygen_at(3, 2) < o2_before, "tlen obok płonącego drewna powinien się zmniejszać");
        assert!(g.smoke_at(3, 2) > 0.0, "obok płonącego drewna powinien pojawić się dym");
    }

    #[test]
    fn low_oxygen_neighborhood_prevents_fuel_consumption() {
        let mut g = Grid::new(3, 3);
        g.set_material(1, 1, Material::Wood);
        g.set_temperature(1, 1, 900.0);
        // Sztucznie duszymy otoczenie poniżej progu gaśnięcia, zanim spalanie ruszy.
        for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
            g.set_oxygen((1 + dx) as usize, (1 + dy) as usize, 0.0);
        }

        g.step_heat_and_combustion(1.0 / 60.0);

        assert_eq!(g.fuel_fraction_at(1, 1), 1.0, "bez tlenu w sąsiedztwie paliwo nie powinno się zużywać");
        assert_eq!(g.material_at(1, 1), Material::Wood);
    }

    #[test]
    fn hot_air_accelerates_upward_via_buoyancy() {
        let mut g = Grid::new(5, 5);
        g.set_temperature(2, 2, 800.0); // dużo cieplejsze niż otoczenie (293.15K)

        g.step_pressure(1.0 / 60.0);

        let (_, vy) = g.velocity_at(2, 2);
        assert!(vy < 0.0, "gorące powietrze powinno przyspieszać w górę (y- w naszej konwencji), wyszło {vy}");
    }

    #[test]
    fn cold_air_accelerates_downward_via_buoyancy() {
        let mut g = Grid::new(5, 5);
        g.set_temperature(2, 2, 150.0); // dużo zimniejsze niż otoczenie

        g.step_pressure(1.0 / 60.0);

        let (_, vy) = g.velocity_at(2, 2);
        assert!(vy > 0.0, "zimne/gęste powietrze powinno przyspieszać w dół, wyszło {vy}");
    }

    #[test]
    fn solid_and_water_cells_never_carry_velocity() {
        let mut g = Grid::new(5, 5);
        g.set_material(2, 2, Material::Wall);
        g.set_material(2, 3, Material::Water);
        g.set_temperature(1, 2, 900.0); // sąsiedni silny gradient, żeby było co zerować

        for _ in 0..10 {
            g.step_pressure(1.0 / 60.0);
        }

        assert_eq!(g.velocity_at(2, 2), (0.0, 0.0), "ściana nie powinna nigdy nieść prędkości");
        assert_eq!(g.velocity_at(2, 3), (0.0, 0.0), "woda nie powinna nigdy nieść prędkości");
    }

    #[test]
    fn single_projection_pass_measurably_reduces_divergence() {
        let mut g = Grid::new(8, 8);
        // Sztuczne, mocno dywergentne pole: "źródło" na środku, cztery komórki
        // z prędkością skierowaną na zewnątrz.
        g.set_velocity_for_test(4, 4, 5.0, 0.0);
        g.set_velocity_for_test(3, 4, -5.0, 0.0);
        g.set_velocity_for_test(4, 3, 0.0, -5.0);
        g.set_velocity_for_test(4, 5, 0.0, 5.0);

        let div_before = g.measure_divergence_for_test(4, 4);
        let h = g.height;
        g.project(1.0 / 60.0, 0, h);
        let div_after = g.measure_divergence_for_test(4, 4);

        // Pojedyncze wywołanie project() (JACOBI_ITERATIONS przebiegów Jacobiego)
        // NIE zbiega w pełni — to znana, zaakceptowana cecha solverów Jacobiego
        // w czasie rzeczywistym (Stam i inni): zbieżność przychodzi z
        // POWTARZANIA co tick, nie z większej liczby iteracji w jednym wywołaniu
        // (sprawdzone empirycznie: podwojenie JACOBI_ITERATIONS z 20 do 40 dało
        // różnicę <1%). Test niżej (`repeated_projection_...`) sprawdza to
        // realistyczne, wieloticzkowe zachowanie.
        assert!(
            div_after.abs() < div_before.abs() * 0.7,
            "pojedyncza projekcja powinna dać zauważalną (choć częściową) redukcję: przed={div_before}, po={div_after}"
        );
    }

    #[test]
    fn repeated_projection_over_many_ticks_drives_divergence_toward_zero() {
        let mut g = Grid::new(8, 8);
        g.set_velocity_for_test(4, 4, 5.0, 0.0);
        g.set_velocity_for_test(3, 4, -5.0, 0.0);
        g.set_velocity_for_test(4, 3, 0.0, -5.0);
        g.set_velocity_for_test(4, 5, 0.0, 5.0);

        let div_before = g.measure_divergence_for_test(4, 4).abs();
        let h = g.height;
        for _ in 0..100 {
            g.project(1.0 / 60.0, 0, h);
        }
        let div_after = g.measure_divergence_for_test(4, 4).abs();

        assert!(
            div_after < div_before * 0.05,
            "solver wołany co tick (jak w rzeczywistej rozgrywce) powinien z czasem \
             sprowadzić dywergencję blisko zera: przed={div_before}, po={div_after}"
        );
    }

    // ── Regresje dla ograniczenia solvera ciśnienia do aktywnego zakresu ──
    // (Faza 0 profilowania: `project()` robił 40 pełnych przejść po całej
    // siatce na tick niezależnie od tego, ile było realnie aktywne —
    // `active_row_range` ogranicza to do wierszy faktycznie przetwarzanych
    // chunków. Te testy pilnują, żeby to ograniczenie nie psuło fizyki.)

    #[test]
    fn step_pressure_does_nothing_on_a_completely_idle_world() {
        let mut g = Grid::new(96, 96);
        for _ in 0..10 {
            g.begin_tick();
            g.step_pressure(1.0 / 60.0);
            g.end_tick();
        }
        let (active, total) = g.active_chunk_stats();
        assert_eq!(
            active, 0,
            "świat bez żadnego zaburzenia powinien w pełni usnąć po kilku tickach \
             (aktywne={active}/{total})"
        );
        for y in 0..96 {
            for x in 0..96 {
                // Tolerancja, nie bit-exact 0.0: nawet czysto jednorodne pole
                // startowe przechodzi przez łańcuch dzieleń/mnożeń w solverze
                // na ticku 1 (zanim cokolwiek zdąży usnąć) i może zostawić
                // szum zaokrągleń rzędu ~1e-4 — to nie jest błąd tej poprawki.
                assert!(
                    g.pressure_at(x, y).abs() < 1e-3,
                    "bezczynny świat nie powinien generować realnego ciśnienia (x={x}, y={y}, p={})",
                    g.pressure_at(x, y)
                );
                let (vx, vy) = g.velocity_at(x, y);
                assert!(
                    vx.abs() < 1e-3 && vy.abs() < 1e-3,
                    "bezczynny świat nie powinien generować realnej prędkości (x={x}, y={y}, v=({vx}, {vy}))"
                );
            }
        }
    }

    #[test]
    fn dormant_region_pressure_stays_bit_exact_while_a_distant_region_stays_active() {
        // Trzy chunki w jednym rzędzie (96 = 3×32): chunk 0 dostaje z góry
        // wstrzyknięte, PODPROGOWE ciśnienie (poniżej PRESSURE_EPS=1.0 z
        // `cell_is_active`) — więc usypia praktycznie od razu i już nigdy nie
        // powinien być ruszany. Chunk 2 (daleko, bez wspólnego halo) dostaje
        // realny, ciągły ogień — zostaje aktywny przez cały test. Oba chunki
        // leżą w TYM SAMYM paśmie wierszy, więc `active_row_range` (który
        // tnie tylko po Y, nie po X) i tak obejmie cały wiersz — to właśnie
        // sprawdza, czy ograniczona do wiersza pętla solvera POPRAWNIE
        // zostawia nietknięte komórki nieaktywnego chunka w tym samym
        // paśmie (przez `process_mask`), zamiast je przypadkiem nadpisać.
        // Szeroki świat (10 chunków w poziomie), duży odstęp (8 chunków /
        // 256 komórek) między obserwowanym punktem a ogniem — z dużym
        // marginesem na to, żeby dyfuzja/konwekcja z ognia fizycznie nie
        // zdążyła tam dotrzeć w oknie czasowym tego testu.
        let mut g = Grid::new(320, 32);
        let watch_idx = g.idx(10, 10);
        // Realne (nie ręcznie wstrzyknięte w pole solvera) zaburzenie —
        // publiczne API gry, jak w prawdziwej rozgrywce.
        g.inject_pressure_delta(10, 10, 3, true);

        g.set_material(300, 16, Material::Wood);
        g.heat_circle(300, 16, 3, 900.0);

        // Czekamy, aż chunk 0 faktycznie uśnie (fizyczne osiadanie fali
        // ciśnienia trwa kilka-kilkanaście ticków — nie zgadujemy liczby,
        // sprawdzamy realny stan chunk_active). Chunk z ogniem zostaje
        // aktywny niezależnie od tego, ile to zajmie.
        let mut ticks = 0u32;
        while g.chunk_active_at_for_test(10, 10) && ticks < 10_000 {
            g.begin_tick();
            g.step_heat_and_combustion(1.0 / 60.0);
            g.step_pressure(1.0 / 60.0);
            g.end_tick();
            ticks += 1;
        }
        assert!(
            ticks < 10_000,
            "chunk z falą ciśnienia powinien w końcu osiąść i usnąć"
        );
        let frozen_value = g.pressure[watch_idx];

        // 1 symulowana sekunda dalszej pracy solvera na odległym chunku —
        // krótkie okno celowo: chcemy sprawdzić zamrożenie, nie testować
        // (osobna sprawa) jak daleko realnie sięga dyfuzja w dłuższej grze.
        for _ in 0..60 {
            g.begin_tick();
            g.step_heat_and_combustion(1.0 / 60.0);
            g.step_pressure(1.0 / 60.0);
            g.end_tick();
        }

        assert!(
            !g.chunk_active_at_for_test(10, 10),
            "kontrola: chunk z obserwowanym punktem nie powinien zdążyć się \
             wybudzić przez odległy o 8 chunków ogień w ciągu 1s symulacji"
        );
        assert_eq!(
            g.pressure[watch_idx], frozen_value,
            "ciśnienie w uśpionym chunku (w tym samym paśmie wierszy co aktywny, \
             odległy chunk z ogniem) musi zostać bit-dokładnie zamrożone, mimo że \
             solver ciśnienia aktywnie liczy resztę tego samego pasma wierszy"
        );
        assert_ne!(
            g.fuel_fraction_at(300, 16),
            1.0,
            "kontrola: odległy chunk faktycznie coś robił przez ten czas (drewno się pali)"
        );
    }

    #[test]
    fn convection_speeds_up_oxygen_resupply_compared_to_pure_diffusion() {
        // To jest test spinający krok 3 i krok 4: ten sam scenariusz płonącego
        // drewna, raz z solverem ciśnienia (konwekcja) w pętli, raz bez —
        // z konwekcją tlen powinien odnawiać się szybciej wokół płomienia,
        // dokładnie to, co obiecywał komentarz w README z kroku 3.
        let ticks = 600u32; // 10s symulacji

        let mut with_pressure = Grid::new(9, 9);
        with_pressure.set_material(4, 4, Material::Wood);
        with_pressure.set_temperature(4, 4, 900.0);
        for _ in 0..ticks {
            with_pressure.step_heat_and_combustion(1.0 / 60.0);
            with_pressure.step_pressure(1.0 / 60.0);
        }

        let mut without_pressure = Grid::new(9, 9);
        without_pressure.set_material(4, 4, Material::Wood);
        without_pressure.set_temperature(4, 4, 900.0);
        for _ in 0..ticks {
            without_pressure.step_heat_and_combustion(1.0 / 60.0);
        }

        let fuel_with = with_pressure.fuel_fraction_at(4, 4);
        let fuel_without = without_pressure.fuel_fraction_at(4, 4);
        assert!(
            fuel_with < fuel_without,
            "z konwekcją drewno powinno spalić WIĘCEJ paliwa w tym samym czasie (z={fuel_with}, bez={fuel_without})"
        );
    }

    /// Wspólny scenariusz dla testów zniszczeń: epicentrum na (15,15),
    /// łamliwy materiał w odległości ~10 komórek nad nim, kilka ticków
    /// solvera ciśnienia + sprawdzenie progu zniszczeń.
    fn run_shockwave_scenario(material: Material, peak_velocity: f32) -> Material {
        let mut g = Grid::new(31, 31);
        g.set_material(15, 5, material);
        g.inject_shockwave(15, 15, 14, peak_velocity);
        for _ in 0..5 {
            g.step_pressure(1.0 / 60.0);
            g.step_destruction();
        }
        g.material_at(15, 5)
    }

    #[test]
    fn weak_shockwave_does_not_destroy_wood_or_wall() {
        // <232 Pa (poniżej progu drewna 500 Pa i ściany 1500 Pa)
        assert_eq!(run_shockwave_scenario(Material::Wood, 100.0), Material::Wood);
        assert_eq!(run_shockwave_scenario(Material::Wall, 100.0), Material::Wall);
    }

    #[test]
    fn moderate_shockwave_breaks_wood_but_not_wall() {
        // ~762 Pa (peak_v=2500): > próg drewna (500) ale < próg ściany (1500)
        assert_eq!(run_shockwave_scenario(Material::Wood, 2500.0), Material::Rubble);
        assert_eq!(run_shockwave_scenario(Material::Wall, 2500.0), Material::Wall);
    }

    #[test]
    fn strong_shockwave_breaks_both_wood_and_wall() {
        // ~2605 Pa (peak_v=8000): > próg ściany (1500)
        assert_eq!(run_shockwave_scenario(Material::Wood, 8000.0), Material::Rubble);
        assert_eq!(run_shockwave_scenario(Material::Wall, 8000.0), Material::Rubble);
    }

    #[test]
    fn rubble_is_movable_and_falls_after_destruction() {
        let mut g = Grid::new(31, 31);
        g.set_material(15, 5, Material::Wall);
        for x in 0..31 {
            g.set_material(x, 30, Material::Wall); // podłoga, żeby gruz miał na czym wylądować
        }
        g.inject_shockwave(15, 15, 14, 8000.0);
        for _ in 0..5 {
            g.step_pressure(1.0 / 60.0);
            g.step_destruction();
        }
        assert_eq!(g.material_at(15, 5), Material::Rubble, "test zakłada, że w tym scenariuszu ściana pęka");

        for _ in 0..120 {
            g.step_gravity();
        }
        assert_ne!(
            g.material_at(15, 5),
            Material::Rubble,
            "gruz jest ruchomy — po dwóch sekundach grawitacji nie powinien wisieć w tym samym miejscu"
        );
    }

    #[test]
    fn shockwave_never_injects_velocity_into_solid_cells() {
        let mut g = Grid::new(9, 9);
        g.set_material(4, 4, Material::Wall);
        g.inject_shockwave(4, 4, 5, 8000.0);
        assert_eq!(g.velocity_at(4, 4), (0.0, 0.0), "epicentrum w ścianie nie powinno nadać jej prędkości");
    }

    #[test]
    fn water_temperature_plateaus_at_boiling_point_instead_of_rising_further() {
        let mut g = Grid::new(3, 3);
        g.set_material(1, 1, Material::Water);
        g.set_temperature(1, 1, 400.0); // wyraźnie powyżej 373.15K

        g.step_phase_transitions();

        assert!(
            (g.temperature_at(1, 1) - 373.15).abs() < 1e-3,
            "temperatura powinna zostać przycięta dokładnie do punktu wrzenia, wyszło {}",
            g.temperature_at(1, 1)
        );
        assert_eq!(g.material_at(1, 1), Material::Water, "pojedyncze przegrzanie nie powinno od razu odparować całej komórki");
    }

    #[test]
    fn enough_accumulated_heat_eventually_boils_water_into_steam() {
        let mut g = Grid::new(3, 3);
        g.set_material(1, 1, Material::Water);

        let mut became_steam_at = None;
        for i in 1..=30 {
            g.set_temperature(1, 1, 400.0); // symuluje ciągłe podgrzewanie z zewnątrz
            g.step_phase_transitions();
            if g.material_at(1, 1) == Material::Steam {
                became_steam_at = Some(i);
                break;
            }
            // Dopóki wciąż jest wodą, temperatura MUSI zostać na plateau —
            // to sedno mechanizmu ciepła utajonego.
            assert!(
                (g.temperature_at(1, 1) - 373.15).abs() < 1e-3,
                "temperatura uciekła z plateau przed dokończeniem wrzenia (krok {i})"
            );
        }

        assert!(became_steam_at.is_some(), "woda powinna w końcu odparować przy ciągłym dogrzewaniu");
        assert!(g.temperature_at(1, 1) > 373.15, "para po dokończeniu wrzenia powinna mieć nadmiarową energię jako temperaturę powyżej punktu wrzenia");
    }

    #[test]
    fn steam_rises_even_at_ambient_temperature_due_to_lower_molar_mass() {
        // Izoluje wkład składu (masa molowa pary < masa molowa powietrza) od
        // wkładu temperatury: para dokładnie w temperaturze otoczenia wciąż
        // powinna być lżejsza od powietrza i przyspieszać w górę.
        let mut g = Grid::new(5, 5);
        g.set_material(2, 2, Material::Steam);
        g.set_temperature(2, 2, AMBIENT_TEMPERATURE);

        g.step_pressure(1.0 / 60.0);

        let (_, vy) = g.velocity_at(2, 2);
        assert!(vy < 0.0, "para powinna się unosić nawet w temperaturze otoczenia (mniejsza masa molowa niż powietrze), wyszło {vy}");
    }

    #[test]
    fn steam_condenses_back_to_water_when_cooled_below_boiling_point() {
        let mut g = Grid::new(3, 3);
        g.set_material(1, 1, Material::Steam);
        // Symuluje stan "świeżo odparowanej" komórki: bufor pełny, temperatura na progu.
        g.set_temperature(1, 1, 373.15);

        let mut became_water_at = None;
        for i in 1..=30 {
            g.set_temperature(1, 1, 350.0); // ciągłe chłodzenie poniżej punktu wrzenia
            g.step_phase_transitions();
            if g.material_at(1, 1) == Material::Water {
                became_water_at = Some(i);
                break;
            }
        }

        assert!(became_water_at.is_some(), "para powinna w końcu skroplić się przy ciągłym chłodzeniu");
        assert!(g.temperature_at(1, 1) < 373.15, "woda po skropleniu powinna być chłodniejsza niż punkt wrzenia");
    }

    #[test]
    fn water_can_flow_into_a_steam_filled_cell() {
        let mut g = Grid::new(1, 3);
        g.set_material(0, 0, Material::Water);
        g.set_material(0, 1, Material::Steam);
        g.set_material(0, 2, Material::Wall);

        g.step_gravity();

        assert_eq!(g.material_at(0, 1), Material::Water, "woda powinna swobodnie wejść w miejsce pary, tak jak w powietrze");
    }

    #[test]
    fn boiling_mash_produces_ethanol_enriched_vapor_via_grid_pipeline() {
        let mut g = Grid::new(5, 5);
        g.paint_liquid_mixture(2, 2, 0, composition::binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol));
        g.set_temperature(2, 2, 400.0); // ciągłe dogrzewanie ponad punkt wrzenia mieszaniny

        let mut boiled = false;
        for _ in 0..30 {
            g.set_temperature(2, 2, 400.0);
            g.step_phase_transitions();
            if g.material_at(2, 2) == Material::Steam {
                boiled = true;
                break;
            }
        }
        assert!(boiled, "zacier powinien w końcu zawrzeć przy ciągłym dogrzewaniu");

        let vapor = g.composition_at(2, 2);
        let ethanol_in_vapor = vapor
            .iter()
            .find_map(|e| e.filter(|(s, _)| *s == SubstanceId::Ethanol))
            .map(|(_, f)| f)
            .unwrap_or(0.0);
        assert!(
            ethanol_in_vapor > 0.3,
            "para z zacieru 70/30 powinna być wzbogacona w etanol powyżej jego udziału w cieczy, wyszło {ethanol_in_vapor}"
        );
    }

    #[test]
    fn vacuum_lets_water_boil_well_below_373k() {
        let mut g = Grid::new(3, 3);
        g.set_material(1, 1, Material::Water);
        g.set_ambient_pressure(30_000.0); // silna próżnia (~0.3 atm)
        g.set_temperature(1, 1, 350.0); // dużo poniżej 373.15K, ale sprawdzamy przy tym ciśnieniu

        g.step_phase_transitions();

        // Przy takim ciśnieniu prawdziwa temperatura wrzenia wody jest wyraźnie
        // poniżej 373.15K — więc 350K powinno już wystarczyć, żeby zacząć wrzeć
        // (albo zostać przycięte do niższego punktu wrzenia, nie zostać nietknięte).
        assert!(
            g.temperature_at(1, 1) < 373.0,
            "pod próżnią woda powinna wrzeć/plateau'ować poniżej normalnego punktu wrzenia"
        );
    }

    use crate::simulation::automation::{Actuator, AutomationRule, Sensor, ThresholdMode};

    #[test]
    fn temperature_sensor_reads_the_cell_temperature() {
        let mut g = Grid::new(3, 3);
        g.set_temperature(1, 1, 555.0);
        assert!((g.read_sensor(&Sensor::Temperature { x: 1, y: 1 }) - 555.0).abs() < 1e-6);
    }

    #[test]
    fn pressure_sensor_vs_real_compression_in_a_static_sealed_tank() {
        // Buduje realne nadciśnienie w zamkniętym zbiorniku (tak jak sprawdziłem
        // wcześniej: step_pumps realnie przenosi gas_moles), czeka aż prędkości
        // wygasną (DAMPING w step_pressure), i porównuje co widzi:
        //   (a) Sensor::Pressure (pressure_at -> self.pressure, pole Stable Fluids)
        //   (b) rzeczywiste ciśnienie bezwzględne z gas_moles (to, co faktycznie
        //       napędza wrzenie/skraplanie i wypór)
        let mut g = Grid::new(12, 10);
        for x in 2..9 { g.set_material(x, 2, Material::Wall); }
        for x in 2..9 { g.set_material(x, 8, Material::Wall); }
        for y in 2..9 { g.set_material(2, y, Material::Wall); }
        for y in 2..9 { g.set_material(8, y, Material::Wall); }
        // Pompa WBUDOWANA w lewą ścianę, tłoczy w kierunku +x (dir=0):
        // zasysa z (1,5) - otwarty świat na zewnątrz, tłoczy do (3,5) -
        // wnętrze szczelnego zbiornika (x=3..7, y=3..7, otoczone ścianami).
        g.set_material(2, 5, Material::Pump);
        g.set_pump_direction(2, 5, 0);

        // Sprężamy przez wiele sekund realnego czasu.
        for _ in 0..600 {
            g.step_pumps();
            g.step_pressure(1.0 / 60.0);
        }

        let sensed = g.read_sensor(&Sensor::Pressure { x: 5, y: 5 });
        let real_pressure = g.absolute_pressure_at(5, 5);

        println!("Sensor::Pressure = {sensed:.1} Pa | rzeczywiste (gas_moles) = {real_pressure:.1} Pa");
        assert!(
            (sensed - real_pressure).abs() < real_pressure * 0.1,
            "Sensor::Pressure ({sensed:.1} Pa) powinien odzwierciedlać realne ciśnienie \
             ze sprężenia ({real_pressure:.1} Pa), a nie tylko pole korekcji Stable Fluids"
        );
    }

    #[test]
    fn pressure_sensor_reads_the_cell_pressure() {
        let mut g = Grid::new(9, 9);
        g.inject_shockwave(4, 4, 4, 6000.0);
        g.step_pressure(1.0 / 60.0);
        let sensed = g.read_sensor(&Sensor::Pressure { x: 4, y: 4 });
        // Sensor::Pressure to teraz rzeczywiste ciśnienie bezwzględne (gas_moles),
        // NIE surowe pole korekcji Stable Fluids (patrz
        // pressure_sensor_vs_real_compression_in_a_static_sealed_tank powyżej
        // za uzasadnienie tej zmiany).
        assert!((sensed - g.absolute_pressure_at(4, 4)).abs() < 1e-6);
    }

    #[test]
    fn liquid_level_sensor_reports_continuous_fill_fraction() {
        let mut g = Grid::new(3, 10);
        for y in 5..10 {
            g.set_material(1, y, Material::Water);
        }
        let level = g.read_sensor(&Sensor::LiquidLevel { x: 1, y_top: 0, y_bottom: 9 });
        assert!((level - 0.5).abs() < 1e-6, "5 z 10 komórek wypełnionych powinno dać 0.5, wyszło {level}");
    }

    #[test]
    fn valve_closes_above_threshold_and_reopens_below() {
        let mut g = Grid::new(3, 3);
        g.set_temperature(1, 1, 500.0);
        g.add_automation_rule(AutomationRule {
            sensor: Sensor::Temperature { x: 1, y: 1 },
            threshold: 400.0,
            mode: ThresholdMode::ActivateAbove,
            actuator: Actuator::Valve { x: 1, y: 2 },
        });

        g.step_automation(1.0 / 60.0);
        assert_eq!(g.material_at(1, 2), Material::Wall, "powyżej progu zawór powinien się zamknąć");

        g.set_temperature(1, 1, 300.0);
        g.step_automation(1.0 / 60.0);
        assert_eq!(g.material_at(1, 2), Material::Empty, "poniżej progu zawór powinien się otworzyć");
    }

    #[test]
    fn heater_raises_temperature_using_real_thermal_mass() {
        let mut g = Grid::new(3, 3);
        // Wall ma dużą masę cieplną (gęstość×ciepło właściwe) — sprawdzamy,
        // że grzałka faktycznie dzieli moc przez masę, nie dodaje stałego ΔT.
        g.set_material(1, 1, Material::Wall);
        let props = properties(Material::Wall);
        let mass = props.density * combustion::CELL_VOLUME_M3;
        let heat_capacity = mass * props.specific_heat;
        let dt = 1.0 / 60.0;
        let power = 500.0;

        g.apply_actuator(&Actuator::Heater { x: 1, y: 1, radius: 0, power_watts: power }, true, dt);

        let expected_delta = power * dt / heat_capacity;
        let actual_delta = g.temperature_at(1, 1) - AMBIENT_TEMPERATURE;
        assert!(
            (actual_delta - expected_delta).abs() < 1e-3,
            "oczekiwano ΔT={expected_delta}, wyszło {actual_delta}"
        );
    }

    #[test]
    fn pump_sets_velocity_of_gas_cells_but_not_solids() {
        let mut g = Grid::new(5, 5);
        g.set_material(2, 3, Material::Wall);

        g.apply_actuator(&Actuator::Pump { x: 2, y: 2, radius: 2, vx: 10.0, vy: -5.0 }, true, 1.0 / 60.0);

        assert_eq!(g.velocity_at(2, 2), (10.0, -5.0), "gaz w zasięgu pompy powinien dostać wymuszoną prędkość");
        assert_eq!(g.velocity_at(2, 3), (0.0, 0.0), "ściana nigdy nie niesie prędkości, nawet w zasięgu pompy");
    }

    #[test]
    fn thermostat_keeps_water_temperature_stable_near_target() {
        let mut g = Grid::new(5, 5);
        g.set_material(2, 2, Material::Water);
        g.add_automation_rule(AutomationRule {
            sensor: Sensor::Temperature { x: 2, y: 2 },
            threshold: 320.0,
            mode: ThresholdMode::ActivateBelow,
            actuator: Actuator::Heater { x: 2, y: 2, radius: 0, power_watts: 2000.0 },
        });

        let mut max_temp = 0.0f32;
        for _ in 0..3000 {
            g.step_heat_and_combustion(1.0 / 60.0);
            g.step_automation(1.0 / 60.0);
            max_temp = max_temp.max(g.temperature_at(2, 2));
        }

        // Termostat powinien utrzymać temperaturę W POBLIŻU progu, nie pozwolić
        // jej uciec bez ograniczeń (prawdziwa pętla sprzężenia zwrotnego, nie
        // tylko "grzałka zawsze włączona").
        assert!(
            max_temp < 340.0,
            "termostat powinien ograniczyć maksymalną temperaturę blisko progu 320K, wyszło {max_temp}"
        );
        assert!(
            g.temperature_at(2, 2) > 300.0,
            "po wielu tickach z aktywnym termostatem temperatura powinna być wyraźnie powyżej startowej otoczenia"
        );
    }

    #[test]
    fn valve_opens_once_liquid_level_crosses_threshold() {
        let mut g = Grid::new(3, 10);
        g.add_automation_rule(AutomationRule {
            sensor: Sensor::LiquidLevel { x: 1, y_top: 5, y_bottom: 8 }, // 4 komórki
            threshold: 0.5,
            // Zawór ZAMKNIĘTY (blokuje wylot), dopóki zbiornik nie jest dość
            // pełny — to najpierw wygląda na odwrotność "drenuj gdy pełne",
            // ale to właśnie ta odwrotność: Valve aktywny=zamknięty, więc
            // "aktywny gdy PUSTY" (ActivateBelow) daje "otwarty gdy PEŁNY".
            mode: ThresholdMode::ActivateBelow,
            actuator: Actuator::Valve { x: 2, y: 8 }, // wylot w osobnej kolumnie od zbiornika
        });

        g.step_automation(1.0 / 60.0);
        assert_eq!(g.material_at(2, 8), Material::Wall, "pusty zbiornik: zawór powinien być zamknięty");

        g.set_material(1, 6, Material::Water);
        g.set_material(1, 7, Material::Water);
        g.set_material(1, 8, Material::Water); // 3/4 = 0.75, nie < 0.5
        g.step_automation(1.0 / 60.0);
        assert_eq!(g.material_at(2, 8), Material::Empty, "pełny (3/4) zbiornik: zawór powinien się otworzyć (drenaż)");
    }

    #[test]
    fn copper_conducts_heat_faster_than_stone_wall() {
        // Miedź to najlepszy przewodnik w bazie (401 vs 2.8 W/(m·K) dla Wall,
        // dyfuzyjność cieplna ~90× wyższa) — sprawdzamy, że to faktycznie
        // przekłada się na szybsze nagrzewanie sąsiada w symulacji, nie tylko
        // na papierze w bazie materiałów.
        let mut copper_bar = Grid::new(5, 1);
        let mut wall_bar = Grid::new(5, 1);
        for x in 0..5 {
            copper_bar.set_material(x, 0, Material::Copper);
            wall_bar.set_material(x, 0, Material::Wall);
        }
        copper_bar.set_temperature(0, 0, 1000.0);
        wall_bar.set_temperature(0, 0, 1000.0);

        // ~5s symulacji — tyle potrzeba, żeby długość dyfuzji miedzi (rząd
        // sqrt(4·α·t)) dotarła do sąsiedniej komórki (5cm); kamień w tym
        // czasie ledwo drgnie, co jest właśnie sprawdzaną tu różnicą.
        for _ in 0..300 {
            copper_bar.step_heat_and_combustion(1.0 / 60.0);
            wall_bar.step_heat_and_combustion(1.0 / 60.0);
        }

        let copper_neighbor = copper_bar.temperature_at(1, 0);
        let wall_neighbor = wall_bar.temperature_at(1, 0);
        assert!(
            copper_neighbor > wall_neighbor + 10.0,
            "sąsiad miedzianej komórki powinien nagrzać się wyraźnie bardziej niż sąsiad kamiennej: miedź={copper_neighbor}, kamień={wall_neighbor}"
        );
    }

    #[test]
    fn iron_and_copper_survive_blasts_that_shatter_stone() {
        // Metale są ciągliwe (bardzo wysoki próg zniszczeń w tym uproszczonym
        // modelu), więc ten sam wybuch, który łamie kamień, nie powinien
        // niszczyć żelaza ani miedzi.
        assert_eq!(run_shockwave_scenario(Material::Wall, 8000.0), Material::Rubble);
        assert_eq!(run_shockwave_scenario(Material::Iron, 8000.0), Material::Iron);
        assert_eq!(run_shockwave_scenario(Material::Copper, 8000.0), Material::Copper);
    }

    // ── Faza 1 (TODO): FallingBody ──────────────────────────────────────

    fn run_falling_body_until_rest(g: &mut Grid, max_ticks: u32) -> u32 {
        let mut ticks = 0;
        while g.falling_body_count() > 0 && ticks < max_ticks {
            g.begin_tick();
            g.step_falling_bodies(1.0 / 60.0);
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.step_gravity_solid();
            g.end_tick();
            ticks += 1;
        }
        ticks
    }

    #[test]
    fn falling_body_lands_on_flat_terrain_and_petrifies() {
        let mut g = Grid::new(40, 40);
        for x in 0..40 {
            g.set_material(x, 39, Material::Wall);
        }
        // Mała "kłoda" 2×1 z Wood, upuszczona kilka komórek nad podłogą.
        let cells = vec![
            FallingBodyCellSpec { dx: 0, dy: 0, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0 },
            FallingBodyCellSpec { dx: 1, dy: 0, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0 },
        ];
        assert!(g.spawn_falling_body(10.0, 10.0, cells));
        assert_eq!(g.falling_body_count(), 1);

        let ticks = run_falling_body_until_rest(&mut g, 2000);
        assert!(ticks < 2000, "bryła powinna w końcu osiąść na podłodze");
        assert_eq!(g.falling_body_count(), 0, "po spoczynku bryła znika z listy aktywnych (skamienienie)");

        // Podłoga na y=39 (Wall) -> bryła powinna osiąść na y=38.
        assert_eq!(g.material_at(10, 38), Material::Wood);
        assert_eq!(g.material_at(11, 38), Material::Wood);
    }

    #[test]
    fn falling_body_displaces_water_on_entry_and_settles() {
        let mut g = Grid::new(40, 40);
        for x in 0..40 {
            g.set_material(x, 39, Material::Wall);
        }
        for y in 30..38 {
            for x in 10..20 {
                g.set_material(x, y, Material::Water);
            }
        }
        let count_water = |g: &Grid| {
            (0..40u16)
                .flat_map(|x| (0..40u16).map(move |y| (x as usize, y as usize)))
                .filter(|&(x, y)| g.material_at(x, y) == Material::Water)
                .count()
        };
        let water_before = count_water(&g);

        let cells = vec![FallingBodyCellSpec {
            dx: 0, dy: 0, material: Material::Sand, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
        }];
        assert!(g.spawn_falling_body(15.0, 5.0, cells));

        let ticks = run_falling_body_until_rest(&mut g, 3000);
        assert!(ticks < 3000, "gruz powinien w końcu osiąść w/na basenie");

        // Kilka dodatkowych ticków, żeby plusk zdążył osiąść.
        for _ in 0..60 {
            g.begin_tick();
            for _ in 0..3 { g.step_gravity_liquid(); }
            g.end_tick();
        }

        let water_after = count_water(&g);
        assert!(
            water_after >= water_before - 1 && water_after <= water_before,
            "woda wyparta przez bryłę powinna w większości zostać zachowana (przeniesiona, nie znikać): \
             przed={water_before}, po={water_after}"
        );

        let sand_in_pool_area = (10..20).any(|x| (0..39).any(|y| g.material_at(x, y) == Material::Sand));
        assert!(sand_in_pool_area, "gruz powinien wylądować w rejonie basenu, nie zniknąć/przelecieć przez wodę");
    }

    #[test]
    fn spawn_falling_body_respects_cell_and_body_count_limits() {
        let mut g = Grid::new(400, 400);

        let too_many_cells: Vec<_> = (0..(MAX_FALLING_BODY_CELLS + 1))
            .map(|i| FallingBodyCellSpec {
                dx: (i % 100) as i32,
                dy: (i / 100) as i32,
                material: Material::Rubble,
                temperature: AMBIENT_TEMPERATURE,
                fuel_fraction: 0.0,
            })
            .collect();
        assert!(
            !g.spawn_falling_body(5.0, 5.0, too_many_cells),
            "bryła większa niż MAX_FALLING_BODY_CELLS powinna zostać odrzucona"
        );
        assert_eq!(g.falling_body_count(), 0);

        for i in 0..MAX_FALLING_BODIES {
            let ok = g.spawn_falling_body(
                (10 + i * 3) as f32,
                5.0,
                vec![FallingBodyCellSpec {
                    dx: 0, dy: 0, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
                }],
            );
            assert!(ok, "bryła nr {i} w granicach limitu powinna się udać");
        }
        assert_eq!(g.falling_body_count(), MAX_FALLING_BODIES);

        let rejected = g.spawn_falling_body(
            390.0,
            5.0,
            vec![FallingBodyCellSpec {
                dx: 0, dy: 0, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
            }],
        );
        assert!(!rejected, "przekroczenie MAX_FALLING_BODIES powinno zostać odrzucone");
        assert_eq!(g.falling_body_count(), MAX_FALLING_BODIES);
    }

    #[test]
    fn falling_body_material_is_usable_immediately_after_landing() {
        // TODO Faza 1, kryterium akceptacji: "właściwości materiału
        // (palność) działają od razu po lądowaniu".
        let mut g = Grid::new(40, 40);
        for x in 0..40 {
            g.set_material(x, 39, Material::Wall);
        }
        let cells = vec![FallingBodyCellSpec {
            dx: 0, dy: 0, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0,
        }];
        assert!(g.spawn_falling_body(20.0, 10.0, cells));

        let ticks = run_falling_body_until_rest(&mut g, 2000);
        assert!(ticks < 2000);
        assert_eq!(g.material_at(20, 38), Material::Wood);

        g.heat_circle(20, 38, 1, 900.0);
        for _ in 0..600 {
            g.begin_tick();
            g.step_heat_and_combustion(1.0 / 60.0);
            g.end_tick();
        }
        assert!(
            g.fuel_fraction_at(20, 38) < 1.0,
            "wylądowana kłoda powinna zapalać się i spalać paliwo tak samo jak zwykłe namalowane drewno"
        );
    }

    // ── Faza 2 (TODO): RotatingBody ─────────────────────────────────────

    #[test]
    fn rotating_body_mass_and_com_correct_for_two_different_materials() {
        let mut g = Grid::new(50, 50);
        let cells = vec![
            RotatingBodyCellSpec { dx: 0, dy: 0, material: Material::Iron, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0 },
            RotatingBodyCellSpec { dx: 1, dy: 0, material: Material::Wood, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 1.0 },
        ];
        assert!(g.spawn_rotating_body(10.0, 10.0, cells).is_some());
        assert_eq!(g.rotating_body_count(), 1);

        let cell_volume = combustion::CELL_VOLUME_M3;
        let m_iron = properties(Material::Iron).density * cell_volume;
        let m_wood = properties(Material::Wood).density * cell_volume;
        let expected_mass = m_iron + m_wood;

        let body = &g.rotating_bodies[0];
        assert!(
            (body.mass_kg - expected_mass).abs() < expected_mass * 1e-4,
            "masa: oczekiwano {expected_mass}, jest {}", body.mass_kg
        );

        // Iron jest dużo gęstsze niż Wood, więc środek masy powinien
        // wypaść bliżej komórki Iron (dx=0) niż geometrycznego środka (0.5).
        let expected_com_dx = (m_iron * 0.0 + m_wood * 1.0) / expected_mass;
        let actual_com_dx = body.pos_x - 10.0; // anchor_x = 10.0
        assert!(
            (actual_com_dx - expected_com_dx).abs() < 1e-3,
            "środek masy: oczekiwano dx={expected_com_dx}, jest dx={actual_com_dx}"
        );
        assert!(expected_com_dx < 0.5, "środek masy powinien być przesunięty w stronę cięższego Iron");

        // Moment bezwładności: suma m_i * r_i^2 względem środka masy (patrz
        // uproszczenie udokumentowane w simulation::rotating_body).
        let cell_size = heat::CELL_SIZE_M;
        let r_iron = expected_com_dx * cell_size;
        let r_wood = (1.0 - expected_com_dx) * cell_size;
        let expected_i = m_iron * r_iron * r_iron + m_wood * r_wood * r_wood;
        assert!(
            (body.moment_of_inertia - expected_i).abs() < expected_i.max(1e-9) * 1e-2,
            "moment bezwładności: oczekiwano {expected_i}, jest {}", body.moment_of_inertia
        );
    }

    #[test]
    fn rotating_body_drops_collides_at_an_angle_and_settles_without_numerical_blowup() {
        let mut g = Grid::new(60, 60);
        for x in 0..60 {
            g.set_material(x, 59, Material::Wall);
        }
        // Prostokąt 3×2 z Rubble ("gruz" — dokładny przykład z TODO).
        let mut cells = Vec::new();
        for dx in 0..3 {
            for dy in 0..2 {
                cells.push(RotatingBodyCellSpec {
                    dx, dy, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
                });
            }
        }
        assert!(g.spawn_rotating_body(20.0, 10.0, cells).is_some());
        // Startowa rotacja — bez tego test sprawdzałby tylko prosty spadek,
        // nie kolizję pod kątem i impuls kątowy.
        g.rotating_bodies[0].angular_vel = 2.0;

        let max_ticks = 3000;
        let mut ticks = 0;
        while !g.rotating_bodies[0].sleeping && ticks < max_ticks {
            g.begin_tick();
            g.step_rotating_bodies(1.0 / 60.0);
            g.end_tick();
            ticks += 1;

            let b = &g.rotating_bodies[0];
            assert!(
                b.pos_x.is_finite() && b.pos_y.is_finite() && b.angle.is_finite()
                    && b.vel_x.is_finite() && b.vel_y.is_finite() && b.angular_vel.is_finite(),
                "NaN/Inf w ticku {ticks}: pos=({},{}) angle={} vel=({},{}) angular_vel={}",
                b.pos_x, b.pos_y, b.angle, b.vel_x, b.vel_y, b.angular_vel
            );
            assert!(
                b.pos_y < 59.0,
                "bryła przeleciała przez podłogę (tunelowanie) w ticku {ticks}: pos_y={}", b.pos_y
            );
        }
        assert!(ticks < max_ticks, "bryła powinna w końcu usnąć (nie osiągnęła spoczynku w {max_ticks} ticków)");
        assert_eq!(
            g.rotating_body_count(), 1,
            "RotatingBody, w przeciwieństwie do FallingBody, NIE skamienieje - zostaje aktywną encją nawet śpiąc"
        );

        // Po uśnięciu nie powinna dryfować dalej.
        let pos_after_sleep = (g.rotating_bodies[0].pos_x, g.rotating_bodies[0].pos_y);
        for _ in 0..60 {
            g.begin_tick();
            g.step_rotating_bodies(1.0 / 60.0);
            g.end_tick();
        }
        let pos_later = (g.rotating_bodies[0].pos_x, g.rotating_bodies[0].pos_y);
        assert_eq!(pos_after_sleep, pos_later, "śpiąca bryła nie powinna się dalej ruszać");
    }

    // ── Faza 3 (TODO): jointy — dokładny scenariusz akceptacyjny ────────

    #[test]
    fn crank_rod_piston_mechanism_produces_correct_reciprocating_period() {
        let mut g = Grid::new(200, 100);
        let cell_size = heat::CELL_SIZE_M;

        let anchor = (50.0f32, 50.0f32); // wał korby, świato-stały
        let r_cells = 5.0f32;
        let l_cells = 15.0f32;
        let r_m = r_cells * cell_size;
        let l_m = l_cells * cell_size;
        let omega = 2.0f32; // rad/s, wymuszony obrót korby

        // Korba: pojedyncza komórka -- jej środek masy JEST czopem, do
        // którego dołączony jest korbowód; pivot (wał) jest przesunięty o
        // promień w lokalnym układzie ciała.
        let crank_idx = g
            .spawn_rotating_body(anchor.0 - r_cells, anchor.1, vec![RotatingBodyCellSpec {
                dx: 0, dy: 0, material: Material::Iron, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
            }])
            .expect("spawn korby");
        assert!(g.add_pivot_joint(PivotJoint {
            body: crank_idx,
            local_point_m: (-r_m, 0.0),
            anchor_cells: anchor,
            angular_velocity_rad_s: omega,
        }));

        // Tłok: pojedyncza komórka, ograniczona do poziomej osi na
        // wysokości wału korby (najprostsza, symetryczna geometria).
        let piston_start_x = anchor.0 + r_cells + l_cells; // theta=0: pełne wysunięcie
        let piston_idx = g
            .spawn_rotating_body(piston_start_x, anchor.1, vec![RotatingBodyCellSpec {
                dx: 0, dy: 0, material: Material::Iron, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
            }])
            .expect("spawn tłoka");
        assert!(g.add_slider_joint(SliderJoint {
            body: piston_idx,
            axis_point_cells: anchor,
            axis_dir: (1.0, 0.0),
        }));

        assert!(g.add_rod_joint(RodJoint {
            body_a: crank_idx,
            local_point_a_m: (0.0, 0.0),
            body_b: piston_idx,
            local_point_b_m: (0.0, 0.0),
            length_m: l_m,
        }));

        let dt = 1.0 / 60.0;
        let period_ticks = ((std::f32::consts::TAU / omega) / dt).round() as usize;

        let mut xs = Vec::new();
        let total_ticks = period_ticks * 2 + 10;
        for t in 0..total_ticks {
            g.step_joints(dt);
            g.step_rotating_bodies(dt);
            let b = &g.rotating_bodies[piston_idx];
            assert!(
                b.pos_x.is_finite() && b.pos_y.is_finite(),
                "NaN/Inf w pozycji tłoka, tick {t}"
            );
            xs.push(b.pos_x);
        }

        let max_x = xs.iter().cloned().fold(f32::MIN, f32::max);
        let min_x = xs.iter().cloned().fold(f32::MAX, f32::min);
        let expected_max = anchor.0 + r_cells + l_cells;
        let expected_min = anchor.0 - r_cells + l_cells;
        assert!(
            (max_x - expected_max).abs() < 0.05,
            "skok tłoka: max_x={max_x}, oczekiwano {expected_max} (klasyczna kinematyka korbowa: x_max = px+r+L)"
        );
        assert!(
            (min_x - expected_min).abs() < 0.05,
            "skok tłoka: min_x={min_x}, oczekiwano {expected_min} (x_min = px-r+L)"
        );
        // Skok = 2×promień korby -- podstawowe twierdzenie mechanizmu korbowo-suwakowego.
        assert!((max_x - min_x - 2.0 * r_cells).abs() < 0.05);

        // Okres: pozycja tłoka po jednym pełnym okresie obrotu korby
        // powinna wrócić do (prawie) tej samej wartości.
        let x0 = xs[10];
        let x_after_period = xs[10 + period_ticks];
        assert!(
            (x0 - x_after_period).abs() < 0.05,
            "okres niezgodny: x0={x0}, x_po_jednym_okresie={x_after_period}"
        );
    }

    // ── Zgłoszony brak: RotatingBody powinno blokować gaz/ciśnienie ─────

    #[test]
    fn rotating_body_plugs_a_gap_and_blocks_pressure_leak() {
        let mut g = Grid::new(60, 20);
        // Ściana z jedną szparą na y=10.
        for y in 0..20 {
            if y != 10 {
                g.set_material(30, y, Material::Wall);
            }
        }
        // Bryła dokładnie zatykająca szparę, przypięta pivotem o zerowej
        // prędkości kątowej — nieruchoma, dokładnie w otworze.
        let body_idx = g
            .spawn_rotating_body(30.0, 10.0, vec![RotatingBodyCellSpec {
                dx: 0, dy: 0, material: Material::Iron, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
            }])
            .expect("spawn zatyczki");
        assert!(g.add_pivot_joint(PivotJoint {
            body: body_idx,
            local_point_m: (0.0, 0.0),
            anchor_cells: (30.0, 10.0),
            angular_velocity_rad_s: 0.0,
        }));

        // Wstrzykujemy ciśnienie daleko po LEWEJ stronie zatyczki.
        g.inject_pressure_delta(10, 10, 5, true);

        for _ in 0..300 {
            g.begin_tick();
            g.step_joints(1.0 / 60.0);
            g.step_rotating_bodies(1.0 / 60.0);
            g.step_pressure(1.0 / 60.0);
            g.end_tick();
        }

        let right_pressure = g.pressure_at(50, 10).abs();
        assert!(
            right_pressure < 1.0,
            "ciśnienie przeciekło przez zatkaną szparę mimo RotatingBody: {right_pressure} Pa po prawej stronie"
        );
    }

    #[test]
    fn two_rotating_bodies_collide_with_each_other_instead_of_overlapping() {
        let mut g = Grid::new(60, 60);
        for x in 0..60 {
            g.set_material(x, 59, Material::Wall);
        }

        // Bryła A: osiada na podłodze pierwsza.
        let a = g
            .spawn_rotating_body(28.0, 40.0, vec![RotatingBodyCellSpec {
                dx: 0, dy: 0, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
            }])
            .expect("spawn A");

        let mut ticks = 0;
        while !g.rotating_bodies[a].sleeping && ticks < 3000 {
            g.begin_tick();
            g.step_rotating_bodies(1.0 / 60.0);
            g.end_tick();
            ticks += 1;
        }
        assert!(ticks < 3000, "bryła A powinna osiąść na podłodze");
        let a_y_settled = g.rotating_bodies[a].pos_y;

        // Bryła B: spada DOKŁADNIE nad A -- bez kolizji bryła-bryła
        // przeleciałaby przez A i osiadła na podłodze obok/pod nią (błędnie
        // przenikając), z kolizją powinna wylądować NA A, czyli wyraźnie
        // wyżej (mniejsze y) niż podłoga.
        let b = g
            .spawn_rotating_body(28.0, 10.0, vec![RotatingBodyCellSpec {
                dx: 0, dy: 0, material: Material::Rubble, temperature: AMBIENT_TEMPERATURE, fuel_fraction: 0.0,
            }])
            .expect("spawn B");

        let mut ticks = 0;
        while !g.rotating_bodies[b].sleeping && ticks < 3000 {
            g.begin_tick();
            g.step_rotating_bodies(1.0 / 60.0);
            g.end_tick();
            ticks += 1;

            for &idx in &[a, b] {
                let bd = &g.rotating_bodies[idx];
                assert!(
                    bd.pos_x.is_finite() && bd.pos_y.is_finite() && bd.angle.is_finite(),
                    "NaN/Inf w ticku {ticks}, ciało {idx}"
                );
            }
        }
        assert!(ticks < 3000, "bryła B powinna osiąść (na A albo obok)");

        let b_y_settled = g.rotating_bodies[b].pos_y;
        assert!(
            b_y_settled < a_y_settled - 0.5,
            "bryła B powinna osiąść WYŻEJ niż A (na niej), nie przeniknąć na tę samą wysokość: \
             a_y={a_y_settled}, b_y={b_y_settled}"
        );
    }

    // ── Faza 4 (TODO): szew pod solver ciśnienia na GPU ──────────────────
    // Te testy NIE dowodzą, że jakikolwiek faktyczny kod GPU jest poprawny
    // (nie ma tu GPU) — dowodzą, że gdyby zewnętrzny solver Jacobiego robił
    // DOKŁADNIE to samo co pętla CPU, cała otaczająca go logika
    // (`project_with_external_jacobi`/`step_pressure_gpu`) daje identyczny
    // wynik co sprawdzona ścieżka `step_pressure`. To jedyna część tego
    // mechanizmu, którą da się tu zweryfikować.

    fn build_gpu_seam_test_scene() -> Grid {
        let mut g = Grid::new(80, 60);
        for x in 0..80 {
            g.set_material(x, 59, Material::Wall);
        }
        g.set_material(40, 40, Material::Wood);
        g.heat_circle(40, 40, 3, 900.0);
        g.paint_liquid_mixture(20, 50, 6, composition::pure(SubstanceId::Water));
        g.inject_pressure_delta(60, 30, 5, true);
        g
    }

    #[test]
    fn project_with_external_jacobi_matches_project_given_equivalent_cpu_solver() {
        let mut g_reference = build_gpu_seam_test_scene();
        let mut g_seam = build_gpu_seam_test_scene();

        // Kilka ticków rozgrzewki na OBU identycznie, tą samą (sprawdzoną)
        // ścieżką — samo powstanie sceny (ognisko, woda, wstrzyknięcie
        // ciśnienia) powinno przebiec identycznie na obu, zanim w ogóle
        // dojdzie do rozjazdu między project() a project_with_external_jacobi().
        for _ in 0..30 {
            g_reference.begin_tick();
            g_reference.step_heat_and_combustion(1.0 / 60.0);
            g_reference.step_pressure(1.0 / 60.0);
            g_reference.end_tick();

            g_seam.begin_tick();
            g_seam.step_heat_and_combustion(1.0 / 60.0);
            g_seam.step_pressure(1.0 / 60.0);
            g_seam.end_tick();
        }

        // Od TEGO ticku: reference dalej idzie sprawdzoną ścieżką,
        // seam przechodzi na step_pressure_gpu z referencyjnym (CPU)
        // solverem Jacobiego jako "GPU".
        for _ in 0..30 {
            g_reference.begin_tick();
            g_reference.step_heat_and_combustion(1.0 / 60.0);
            g_reference.step_pressure(1.0 / 60.0);
            g_reference.end_tick();

            g_seam.begin_tick();
            g_seam.step_heat_and_combustion(1.0 / 60.0);
            g_seam.step_pressure_gpu(1.0 / 60.0, Grid::cpu_reference_jacobi_solve);
            g_seam.end_tick();
        }

        let mut max_pressure_diff = 0.0f32;
        let mut max_velocity_diff = 0.0f32;
        for y in 0..60 {
            for x in 0..80 {
                let dp = (g_reference.pressure_at(x, y) - g_seam.pressure_at(x, y)).abs();
                max_pressure_diff = max_pressure_diff.max(dp);
                let (rvx, rvy) = g_reference.velocity_at(x, y);
                let (svx, svy) = g_seam.velocity_at(x, y);
                max_velocity_diff = max_velocity_diff.max((rvx - svx).abs()).max((rvy - svy).abs());
            }
        }
        assert!(
            max_pressure_diff < 1e-3,
            "project_with_external_jacobi rozjechał się z project() o {max_pressure_diff} Pa \
             mimo identycznego solvera Jacobiego — błąd w szwie (budowa cell_kind, przekazanie \
             danych, zapis wyniku), nie w samym Jacobim"
        );
        assert!(
            max_velocity_diff < 1e-3,
            "prędkość rozjechała się o {max_velocity_diff} m/s mimo identycznego solvera Jacobiego"
        );
    }

    /// Profil kosztu poszczególnych kroków pipeline'u na scenie zbliżonej do
    /// rozgrywki (pełny świat 480x270, dwa ogniska, woda, piasek). Nie jest
    /// testem poprawności — uruchamiaj ręcznie:
    /// `cargo test --release profile_pipeline -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn profile_pipeline_steps_on_gameplay_scene() {
        use std::time::{Duration, Instant};
        let (w, h) = (480usize, 270usize);
        let mut g = Grid::new(w, h);
        for x in 0..w { g.set_material(x, h - 1, Material::Wall); }
        for (cx, cy) in [(120isize, 255isize), (330, 255)] {
            g.paint_circle(cx, cy, 8, Material::Wood);
            g.heat_circle(cx, cy - 8, 3, 1400.0);
        }
        g.paint_circle(220, 250, 12, Material::Water);
        g.paint_circle(420, 200, 10, Material::Sand);

        const NAMES: [&str; 13] = [
            "begin_tick", "heat_and_combustion", "radiation", "pressure",
            "phase_transitions", "destruction", "falling_bodies", "joints",
            "rotating_bodies", "gravity_liquid x3", "liquid_equalize",
            "gravity_solid", "gas_ca+pumps+automation+end_tick",
        ];
        let mut acc = [Duration::ZERO; 13];
        let dt = 1.0 / 60.0;
        let (warmup, measured) = (120, 300);
        for tick in 0..warmup + measured {
            let mut t = Instant::now();
            let mut lap = |acc: &mut [Duration; 13], k: usize| {
                let now = Instant::now();
                if tick >= warmup { acc[k] += now - t; }
                t = now;
            };
            g.begin_tick(); lap(&mut acc, 0);
            g.step_heat_and_combustion(dt); lap(&mut acc, 1);
            g.step_radiation(dt); lap(&mut acc, 2);
            g.step_pressure(dt); lap(&mut acc, 3);
            g.step_phase_transitions(); lap(&mut acc, 4);
            g.step_destruction(); lap(&mut acc, 5);
            g.step_falling_bodies(dt); lap(&mut acc, 6);
            g.step_joints(dt); lap(&mut acc, 7);
            g.step_rotating_bodies(dt); lap(&mut acc, 8);
            for _ in 0..3 { g.step_gravity_liquid(); } lap(&mut acc, 9);
            g.step_liquid_pressure_equalize(); lap(&mut acc, 10);
            g.step_gravity_solid(); lap(&mut acc, 11);
            g.step_gas_ca(); g.step_pumps(); g.step_automation(dt); g.end_tick(); lap(&mut acc, 12);
        }
        let total: Duration = acc.iter().sum();
        let (active, all) = g.active_chunk_stats();
        println!("\n[profile] {measured} ticków, aktywne chunki na końcu: {active}/{all}");
        println!("[profile] średnio {:.2} ms/tick", total.as_secs_f64() * 1000.0 / measured as f64);
        let mut order: Vec<usize> = (0..13).collect();
        order.sort_by(|&a, &b| acc[b].cmp(&acc[a]));
        for k in order {
            println!(
                "[profile] {:>36}: {:7.3} ms/tick ({:4.1}%)",
                NAMES[k],
                acc[k].as_secs_f64() * 1000.0 / measured as f64,
                100.0 * acc[k].as_secs_f64() / total.as_secs_f64()
            );
        }
    }
}
