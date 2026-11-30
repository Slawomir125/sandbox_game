//! Gaz (krok 6, M1): ściśliwy, wieloskładnikowy, na siatce MAC.
//!
//! Stan komórki gazowej: gęstości cząstkowe gatunków (`gas[i]`, kg/m³,
//! patrz `simulation::species`) + temperatura (`temperature[i]`, wspólna z
//! ciałami stałymi). Prędkości leżą na ściankach komórek: `face_u` na
//! ściankach pionowych (przepływ w osi x), `face_v` na poziomych (oś y, +y = w
//! dół). Ciśnienie wynika z prawa gazu doskonałego — nie jest osobnym,
//! "magicznym" polem.
//!
//! Jeden krok `step_pressure(dt)` (metoda semi-implicit w duchu Kwatra et al.
//! 2009 — bez ograniczenia kroku akustycznego):
//! 1. adwekcja prędkości semi-Lagrange'em, grawitacja ρ·g, lepkość
//!    (molekularna + Smagorinsky),
//! 2. implicit solve ciśnienia: (p−p*)/(γp*·dt) + ∇·u* − dt·∇·(∇p/ρ) = 0,
//!    PCG z prekondycjonerem MIC(0), w f64,
//! 3. korekcja prędkości na ściankach: u = u* − dt/ρ·∇p,
//! 4. konserwatywny transport (strumienie MUSCL) gęstości gatunków i energii
//!    wewnętrznej tymi prędkościami, w podkrokach CFL — masa zachowana
//!    dokładnie,
//! 5. praca ciśnienia −p·∇·u w energii, temperatura z energii i składu,
//! 6. dyfuzja gatunków (molekularna + turbulentna).
//!
//! Warunki brzegowe: ścianka zamknięta (ciało stałe/ciecz/bryła) → prędkość
//! normalna = 0; krawędź świata → atmosfera o hydrostatycznym ciśnieniu
//! otoczenia (`p_amb_row`).
//!
//! Wszystko liczone tylko w wierszach aktywnych chunków (`active_row_range`)
//! i tylko dla komórek z `process_mask` — uśpiony gaz jest warunkiem
//! brzegowym Dirichleta o swoim bieżącym ciśnieniu.

use super::*;
use crate::simulation::isentropic::{self, Expansion};
use crate::simulation::species::{self, GasState, NS};

/// Liczba wielkości transportowanych: gatunki + energia wewnętrzna.
const NQ: usize = NS + 1;

/// Przewodzenie ciepła na karcie razem z transportem (SBX_GPU_HEAT=0 wyłącza).
pub(crate) fn gpu_heat_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SBX_GPU_HEAT").map(|v| v != "0").unwrap_or(true))
}
type Q = [f32; NQ];

/// Stała Smagorinsky'ego (typowa wartość dla przepływów swobodnych).
const SMAGORINSKY_CS: f32 = 0.17;
/// Lepkość kinematyczna powietrza [m²/s].
const AIR_KINEMATIC_VISCOSITY: f32 = 1.5e-5;
/// Dyfuzyjność molekularna gatunków w powietrzu [m²/s] (rząd O₂/N₂/CO₂).
const MOLECULAR_DIFFUSIVITY: f32 = 2.0e-5;
/// Turbulentna liczba Schmidta.
const TURBULENT_SCHMIDT: f32 = 0.7;
/// Docelowa liczba Couranta dla transportu (2D, nierozdzielony MUSCL).
const TRANSPORT_CFL: f32 = 0.45;
/// Maks. podkroków transportu na krok gazu.
const MAX_TRANSPORT_SUBSTEPS: usize = 1024;
/// Poniżej tego ułamka otwartej objętości komórka (zajęta prawie w całości
/// przez bryłę) jest dla gazu zamknięta.
pub(super) const PHI_MIN: f32 = 0.05;
/// Tolerancja solvera ciśnienia — maks. residuum dywergencji [1/s].
/// Dopuszczalny błąd ciśnienia po rozwiązaniu [Pa]. Resztę równania
/// (jednostki dywergencji, 1/s) przelicza się na błąd ciśnienia przez
/// δp ≈ r·γ·p·Δt — próg ≪ PRESSURE_EPS aktywności i skal fizycznych.
const PRESSURE_ERROR_PA: f64 = 0.05;
/// Względny próg reszty (wobec największego członu prawej strony).
const RELATIVE_RESIDUAL: f64 = 1e-9;
/// Względna tolerancja reszty komórki wobec jej własnej prawej strony.
const CELL_RELATIVE_RESIDUAL: f64 = 1e-6;
/// Obszar (komórki prostokąta niewiadomych), od którego opłaca się GPU.
const GPU_MIN_CELLS: usize = 4096;
/// Maks. rund poprawiania (każda = jedno rozwiązanie na GPU).
const GPU_MAX_OUTER: usize = 6;
/// Typowa redukcja reszty na iterację MG-PCG na GPU.
const GPU_RATE: f64 = 0.47;
/// Zakładane tempo zbieżności MG-PCG w f32 na karcie (pomiar ~0,31/iterację;
/// 0,36 — najmniej iteracji + rund w scenie Otto).
const GPU_RESIDENT_RATE: f64 = 0.36;
/// Zakładane tempo ciągłego PCG w f64 z dwuliniowym MG (~0,22 w `mg_lab`).
const GPU_CG_RATE: f64 = 0.25;
/// Najmniej iteracji w partii kontynuacji ciągłego PCG.
const GPU_CG_MIN_ITERS_LATER: f64 = 2.0;
/// Najmniej iteracji w rundzie poprawiania po pierwszej.
const GPU_MIN_ITERS_LATER: f64 = 6.0;
/// Najmniejsza względna redukcja reszty osiągalna w jednej rundzie f32.
const F32_ROUND_FLOOR: f64 = 3e-7;
const PRESSURE_MAX_ITERATIONS: usize = 600;

/// Bufory robocze solvera ciśnienia (f64) — trzymane w `Grid`, żeby nie
/// alokować co tick.
#[derive(Default)]
pub(crate) struct PressureScratch {
    /// Transport na GPU wykonał już dyfuzję gatunków w tym kroku.
    diffused_on_gpu: bool,
    /// Geometria komórek dla GPU (φ_old, φ, otwarta, przetwarzana) —
    /// budowana raz na podkrok (prędkości i transport).
    gpu_cell: Vec<[f32; 4]>,
    /// Etap prędkości i człon konwekcyjny zostały na karcie — face_u/face_v
    /// i ν_t na CPU są nieaktualne do odczytu transportu (albo
    /// `read_velocity`, gdy solve wraca na CPU).
    faces_on_gpu: bool,
    /// Poprawka q na karcie pochodzi z poprzedniego rozwiązania (rozgrzewka
    /// na GPU dozwolona); jej zakres i Δt.
    gpu_q_fresh: bool,
    gpu_q_range: (usize, usize),
    gpu_q_dt: f64,
    /// Ciśnienie rozwiązane i prędkości poprawione na karcie w tym kroku:
    /// największa prędkość ścianki (CFL transportu).
    gpu_corrected: Option<f32>,
    pub(super) p_star: Vec<f64>,
    pub(super) rho_tot: Vec<f32>,
    pub(super) unknown: Vec<bool>,
    adiag: Vec<f64>,
    ax: Vec<f64>,
    ay: Vec<f64>,
    /// Wejście do budowy hierarchii wielosiatkowej (lokalne dla wierszy
    /// [y0, y1), indeks = globalny − y0·width).
    mg_extra: Vec<f64>,
    mg_unk: Vec<bool>,
    mg_r: Vec<f64>,
    mg_z: Vec<f64>,
    mg_kx: Vec<f64>,
    mg_ky: Vec<f64>,
    mg: crate::simulation::multigrid::Multigrid,
    pub(super) q: Vec<f64>,
    /// Waga reszty komórki: 1 / tolerancja komórki (zbieżność ⇔ max |rᵢ|·wᵢ ≤ 1).
    wt: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    s: Vec<f64>,
    as_: Vec<f64>,
    pub(super) nu_t: Vec<f32>,
    state: Vec<Q>,
    state_new: Vec<Q>,
    /// Stan fizyczny (na objętość otwartą) = stan / φ — do strumieni.
    phys: Vec<Q>,
    /// Stan gazu komórki po izentropowym rozprężeniu od p* do ciśnienia
    /// z rozwiązania (gaz wypływa w tym stanie; transport na CPU).
    expansion: Vec<Expansion>,
    /// Ogranicznik wypływu per komórka i składnik (≤ 1): strumienie
    /// wypływające z komórki skalowane tak, żeby nie oddała więcej, niż ma.
    lim: Vec<Q>,
    /// Ułamek otwartej objętości φ (1 − zajęcie przez bryły), geometria
    /// po ruchu brył.
    pub(super) phi: Vec<f32>,
    /// φ zajmowane przez gaz przed ruchem brył w tym ticku.
    pub(super) phi_old: Vec<f32>,
    flux_u: Vec<Q>,
    flux_v: Vec<Q>,
    pub(super) last_iterations: usize,
    /// Rozgrzewka PCG: zakres wierszy [r0, r1) i krok, z którym policzono
    /// obecne `q` (korekta ciśnienia ~ ∝ Δt).
    pub(super) q_range: (usize, usize),
    pub(super) q_dt: f64,
    /// Prędkości ścianek z końca poprzedniego kroku (przed adwekcją) —
    /// punkt linearyzacji członu konwekcyjnego.
    u_prev: Vec<f32>,
    v_prev: Vec<f32>,
    /// Mianownik członu konwekcyjnego ścianki (≥ 1): u = (u*' − Δt/ρ·∂p)/f.
    pub(super) f_u: Vec<f32>,
    pub(super) f_v: Vec<f32>,
}


impl PressureScratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            gpu_cell: Vec::new(),
            faces_on_gpu: false,
            p_star: vec![0.0; n],
            rho_tot: vec![0.0; n],
            unknown: vec![false; n],
            adiag: vec![0.0; n],
            ax: vec![0.0; n],
            ay: vec![0.0; n],
            mg_extra: vec![0.0; n],
            mg_unk: Vec::new(),
            mg_r: Vec::new(),
            mg_z: Vec::new(),
            mg_kx: vec![0.0; n],
            mg_ky: vec![0.0; n],
            mg: Default::default(),
            q: vec![0.0; n],
            wt: vec![0.0; n],
            r: vec![0.0; n],
            z: vec![0.0; n],
            s: vec![0.0; n],
            as_: vec![0.0; n],
            nu_t: vec![0.0; n],
            diffused_on_gpu: false,
            gpu_q_fresh: false,
            gpu_q_range: (0, 0),
            gpu_q_dt: 0.0,
            gpu_corrected: None,
            state: vec![[0.0; NQ]; n],
            state_new: vec![[0.0; NQ]; n],
            phys: vec![[0.0; NQ]; n],
            expansion: vec![Expansion::NONE; n],
            lim: vec![[1.0; NQ]; n],
            phi: vec![1.0; n],
            phi_old: vec![1.0; n],
            flux_u: Vec::new(),
            flux_v: Vec::new(),
            last_iterations: 0,
            q_range: (0, 0),
            q_dt: 0.0,
            u_prev: Vec::new(),
            v_prev: Vec::new(),
            f_u: Vec::new(),
            f_v: Vec::new(),
        }
    }
}

/// Komórki przepuszczające gaz (`open_gas_scratch`) i warunek brzegowy
/// świata — klasyfikacja ścianek w jednym miejscu (`u_face_open`).
#[derive(Clone, Copy)]
pub(super) struct GasMask<'a> {
    cells: &'a [bool],
    /// Brzeg świata jest ścianą (inaczej — atmosferą).
    pub sealed: bool,
}

impl<'a> GasMask<'a> {
    /// `cells` — `open_gas_scratch` (pożycza tylko to pole, nie całą siatkę).
    #[inline]
    pub(super) fn new(cells: &'a [bool], boundary: WorldBoundary) -> Self {
        Self { cells, sealed: boundary == WorldBoundary::Sealed }
    }
}

impl std::ops::Index<usize> for GasMask<'_> {
    type Output = bool;
    #[inline]
    fn index(&self, i: usize) -> &bool {
        &self.cells[i]
    }
}

/// Sąsiad ścianki z perspektywy transportu.
#[derive(Clone, Copy)]
enum Side {
    Cell(usize),
    /// Poza siatką — atmosfera w danym wierszu.
    Outside(isize),
    Closed,
}

/// Punkt linearyzacji członu konwekcyjnego: prędkość z poprzedniego kroku,
/// ale co do modułu nie mniejsza niż prędkość Bernoulliego ze skoku ciśnienia.
#[inline]
fn lin_point(prev: f32, bern: f32) -> f32 {
    if prev.abs() >= bern.abs() { prev } else { bern }
}

/// Człon konwekcyjny włączony (SBX_NO_CONV wyłącza — diagnostyka).
fn conv_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SBX_NO_CONV").is_none())
}

#[inline]
fn minmod(a: f32, b: f32) -> f32 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

/// Profilowanie etapów kroku gazu [ns]: thermo, advect, visc, solve, transport, diffuse.
pub(crate) static STAGE_NS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
/// Statystyka ścieżki GPU: (rozwiązania, rundy, iteracje).
/// Układ ciśnienia (prostokąt niewiadomych) przechwycony do eksperymentów
/// z prekondycjonerem: A x = extra·x + Σ k (x − x_sąsiada), prawa strona r,
/// wagi tolerancji wt (zbieżność: max |r|·wt ≤ 1).
#[allow(dead_code)]
pub(crate) struct CapturedSystem {
    pub w: usize,
    pub h: usize,
    pub unk: Vec<bool>,
    pub extra: Vec<f64>,
    pub kx: Vec<f64>,
    pub ky: Vec<f64>,
    pub r: Vec<f64>,
    pub wt: Vec<f64>,
}
pub(crate) static MG_CAPTURE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static MG_CAPTURE: std::sync::Mutex<Vec<CapturedSystem>> = std::sync::Mutex::new(Vec::new());

/// Transport: liczba wywołań i suma podkroków CFL (profilowanie).
pub(crate) static SOLVE_STATS_T: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub(crate) static SOLVE_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
fn stage_add(k: usize, t: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    STAGE_NS[k].fetch_add((now - *t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *t = now;
}

impl Grid {
    #[inline]
    pub(super) fn u_idx(&self, x: usize, y: usize) -> usize {
        y * (self.width + 1) + x
    }

    #[inline]
    pub(super) fn v_idx(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    /// Gęstość fizyczna gazu w komórce [kg/m³] (masa / zajmowana objętość).
    #[inline]
    pub(super) fn cell_gas_density(&self, i: usize) -> f64 {
        species::total_density(&self.gas[i]) / self.phi_prev[i].max(PHI_MIN) as f64
    }

    /// Ułamek objętości komórki niezajęty przez bryły.
    #[inline]
    pub(super) fn cell_phi(&self, i: usize) -> f32 {
        (1.0 - self.body_fraction[i]).clamp(0.0, 1.0)
    }

    /// Czy komórka przepuszcza gaz (gaz i nie zajęta prawie w całości przez
    /// bryłę). Gaz w komórce częściowo zajętej ma objętość φ·V.
    #[inline]
    pub(super) fn gas_open(&self, i: usize) -> bool {
        properties(self.material[i]).is_gas && self.cell_phi(i) >= PHI_MIN
    }

    /// Hydrostatyczny profil ciśnienia otoczenia, wiersze -1..=height
    /// (indeks y+1). Referencja: `ambient_pressure_pa` w najniższym wierszu
    /// świata. Gęstość ścianki = średnia dwóch komórek — dokładnie tak, jak
    /// liczy ją solver, więc spoczywające powietrze jest dyskretnie w
    /// równowadze (zero sztucznego przepływu).
    pub(super) fn rebuild_ambient_profile(&mut self) {
        let h = self.height;
        let t = AMBIENT_TEMPERATURE as f64;
        let g = self.gravity_m_s2 as f64;
        let dx = heat::CELL_SIZE_M as f64;
        let mut p = vec![0.0f64; h + 2];
        let mut rho = vec![0.0f64; h + 2];
        let kref = h; // y = h-1
        p[kref] = self.ambient_pressure_pa as f64;
        rho[kref] = species::air_density(p[kref], t);
        for k in (0..kref).rev() {
            let mut pk = p[k + 1] - g * dx * rho[k + 1];
            for _ in 0..4 {
                let rk = species::air_density(pk, t);
                pk = p[k + 1] - g * dx * 0.5 * (rk + rho[k + 1]);
            }
            p[k] = pk;
            rho[k] = species::air_density(pk, t);
        }
        for k in kref + 1..h + 2 {
            let mut pk = p[k - 1] + g * dx * rho[k - 1];
            for _ in 0..4 {
                let rk = species::air_density(pk, t);
                pk = p[k - 1] + g * dx * 0.5 * (rk + rho[k - 1]);
            }
            p[k] = pk;
            rho[k] = species::air_density(pk, t);
        }
        self.p_amb_row = p;
    }

    /// Ciśnienie otoczenia (hydrostatyczne) w wierszu y ∈ [-1, height].
    #[inline]
    pub(super) fn ambient_pressure_row(&self, y: isize) -> f64 {
        self.p_amb_row[(y + 1) as usize]
    }

    /// Skład powietrza otoczenia w wierszu y.
    pub(super) fn ambient_gas_row(&self, y: isize) -> GasState {
        species::air_state(self.ambient_pressure_row(y), AMBIENT_TEMPERATURE as f64)
    }

    /// Ciśnienie bezwzględne komórki gazowej z równania stanu.
    #[inline]
    pub(super) fn cell_gas_pressure(&self, i: usize) -> f64 {
        // `gas` to masa na PEŁNĄ objętość komórki; gaz zajmuje φ·V.
        species::pressure(&self.gas[i], self.temperature[i] as f64) / self.phi_prev[i].max(PHI_MIN) as f64
    }

    /// Ciśnienie "nagłowia" nad/obok cieczy — średnia z sąsiednich komórek
    /// gazowych; zamknięta ciecz bez gazu obok → ciśnienie otoczenia.
    pub(super) fn local_headspace_pressure_pa(&self, i: usize) -> f32 {
        let x = (i % self.width) as isize;
        let y = (i / self.width) as isize;
        let mut sum = 0.0f64;
        let mut count = 0;
        for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
            if nx < 0 || ny < 0 || nx as usize >= self.width || ny as usize >= self.height {
                continue;
            }
            let n_i = ny as usize * self.width + nx as usize;
            if properties(self.material[n_i]).is_gas {
                sum += self.cell_gas_pressure(n_i);
                count += 1;
            }
        }
        if count == 0 {
            self.ambient_pressure_row(y) as f32
        } else {
            (sum / count as f64) as f32
        }
    }

    /// Zakres wierszy [y0, y1) obejmujący wszystkie przetwarzane w tym ticku
    /// chunki, albo `None`, gdy nic nie jest aktywne.
    pub(super) fn active_row_range(&self) -> Option<(usize, usize)> {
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
        Some((y0_chunk * CHUNK_SIZE, (y1_chunk * CHUNK_SIZE).min(self.height)))
    }

    // ── Klasyfikacja ścianek ─────────────────────────────────────────────

    /// Ścianka u przepuszcza gaz: gaz po obu stronach, a na brzegu świata —
    /// po stronie wewnętrznej, gdy świat jest otwarty na atmosferę.
    #[inline]
    fn u_face_open(open: GasMask, w: usize, x: usize, y: usize) -> bool {
        let l = x > 0 && open[y * w + x - 1];
        let r = x < w && open[y * w + x];
        if x == 0 {
            r && !open.sealed
        } else if x == w {
            l && !open.sealed
        } else {
            l && r
        }
    }

    #[inline]
    fn v_face_open(open: GasMask, w: usize, h: usize, x: usize, y: usize) -> bool {
        let u = y > 0 && open[(y - 1) * w + x];
        let d = y < h && open[y * w + x];
        if y == 0 {
            d && !open.sealed
        } else if y == h {
            u && !open.sealed
        } else {
            u && d
        }
    }

    #[inline]
    fn u_face_active(pm: &[bool], w: usize, x: usize, y: usize) -> bool {
        (x > 0 && pm[y * w + x - 1]) || (x < w && pm[y * w + x])
    }

    #[inline]
    fn v_face_active(pm: &[bool], w: usize, h: usize, x: usize, y: usize) -> bool {
        (y > 0 && pm[(y - 1) * w + x]) || (y < h && pm[y * w + x])
    }

    /// Prędkość w środku komórki (średnia ścianek) — do diagnostyki/sensorów.
    pub(super) fn cell_velocity(&self, x: usize, y: usize) -> (f32, f32) {
        if !self.gas_open(self.idx(x, y)) {
            return (0.0, 0.0);
        }
        let u = 0.5 * (self.face_u[self.u_idx(x, y)] + self.face_u[self.u_idx(x + 1, y)]);
        let v = 0.5 * (self.face_v[self.v_idx(x, y)] + self.face_v[self.v_idx(x, y + 1)]);
        (u, v)
    }

    /// Ustawia prędkość na wszystkich 4 ściankach komórki (pompy, siłowniki).
    /// Tylko ścianki otwarte (gaz po obu stronach albo brzeg świata) —
    /// ścianka przy przeszkodzie zawsze ma zerową prędkość normalną.
    pub(super) fn set_cell_face_velocity(&mut self, x: usize, y: usize, vx: f32, vy: f32) {
        let (w, h) = (self.width, self.height);
        let open = |g: &Self, xx: isize, yy: isize| -> bool {
            if xx < 0 || yy < 0 || xx as usize >= w || yy as usize >= h {
                true
            } else {
                g.gas_open(yy as usize * w + xx as usize)
            }
        };
        let (xi, yi) = (x as isize, y as isize);
        let me = open(self, xi, yi);
        let (a, b) = (self.u_idx(x, y), self.u_idx(x + 1, y));
        let (c, d) = (self.v_idx(x, y), self.v_idx(x, y + 1));
        self.face_u[a] = if me && open(self, xi - 1, yi) { vx } else { 0.0 };
        self.face_u[b] = if me && open(self, xi + 1, yi) { vx } else { 0.0 };
        self.face_v[c] = if me && open(self, xi, yi - 1) { vy } else { 0.0 };
        self.face_v[d] = if me && open(self, xi, yi + 1) { vy } else { 0.0 };
    }

    /// Przenosi ułamek gazu z komórki `from` do `to` (wszystkie gatunki),
    /// mieszając energię — temperatura celu = średnia ważona pojemnością
    /// cieplną. Masa i energia zachowane.
    pub(super) fn move_gas(&mut self, from: usize, to: usize, fraction: f32) {
        let f = fraction.clamp(0.0, 1.0);
        let moved: GasState = self.gas[from].map(|v| v * f);
        let e_moved = species::internal_energy(&moved, self.temperature[from] as f64);
        let e_to = species::internal_energy(&self.gas[to], self.temperature[to] as f64);
        for (k, m) in moved.iter().enumerate() {
            self.gas[from][k] -= m;
            self.gas[to][k] += m;
        }
        let t_new = species::temperature_from_energy(&self.gas[to], e_to + e_moved);
        if t_new > 0.0 {
            self.temperature[to] = t_new as f32;
        }
    }

    /// Dodaje energię [J] do komórki gazowej (podnosi T przy stałej masie).
    pub(super) fn add_gas_energy(&mut self, i: usize, joules: f64) {
        let v = combustion::CELL_VOLUME_M3 as f64;
        let e0 = species::internal_energy(&self.gas[i], self.temperature[i] as f64);
        // Nie odbieramy więcej niż połowę energii komórki naraz (ochrona
        // przed zerem bezwzględnym przy skrajnie małej masie).
        let e = (e0 + joules / v).max(0.5 * e0);
        let t = species::temperature_from_energy(&self.gas[i], e);
        if t > 0.0 {
            self.temperature[i] = t as f32;
        }
    }

    // ── Główny krok ──────────────────────────────────────────────────────

    pub fn step_pressure(&mut self, dt: f32) {
        let Some((y0, y1)) = self.active_row_range() else {
            return;
        };
        let w = self.width;
        let h = self.height;
        // Wiersze z halo: komórki sąsiadujące z przetwarzanymi (warunki
        // brzegowe, strumienie przez ich ścianki).
        let ya = y0.saturating_sub(2);
        let yb = (y1 + 2).min(h);

        let mut t = std::time::Instant::now();
        let mut lap = |k: usize| {
            let now = std::time::Instant::now();
            STAGE_NS[k].fetch_add((now - t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            t = now;
        };
        if let Some(g) = self.gpu.as_mut() {
            g.transport.invalidate_sync();
        }
        self.compute_open_and_thermo(ya, yb);
        let gpu_velocity = self.gpu.is_some() && (yb - ya) * w >= GPU_MIN_CELLS;
        if !gpu_velocity {
            self.compute_thermo(ya, yb);
        }
        lap(0);
        self.save_prev_face_velocities();
        if let Some(gpu) = self.gpu.as_mut().filter(|_| gpu_velocity) {
            // Adwekcja, lepkość + grawitacja i ścianki na karcie (ten sam schemat).
            let ps = &mut self.pressure_scratch;
            let (og, pm) = (&self.open_gas_scratch, &self.process_mask);
            let mut cell = std::mem::take(&mut ps.gpu_cell);
            cell.resize(w * h, [0.0; 4]);
            {
                let (phi_old, phi) = (&ps.phi_old, &ps.phi);
                cell.par_iter_mut().enumerate().for_each(|(i, c)| *c = [phi_old[i], phi[i], og[i] as u8 as f32, pm[i] as u8 as f32]);
            }
            let g = self.gravity_m_s2;
            let sealed = self.world_boundary == WorldBoundary::Sealed;
            gpu.transport.velocity(w, h, (&self.gas, &self.temperature, og), &cell, y0, y1, dt, heat::CELL_SIZE_M, g, sealed, &self.face_u, &self.face_v);
            self.pressure_scratch.gpu_cell = cell;
            // Człon konwekcyjny liczy karta przy składaniu układu (bez
            // odczytu ścianek); CPU doczytuje je tylko, gdy solve wraca na CPU.
            self.pressure_scratch.faces_on_gpu = true;
            if std::env::var_os("SBX_CHECK_CONV").is_some() {
                self.check_gpu_convective(dt, y0, y1, ya, yb);
            }
            lap(1);
        } else {
            self.advect_face_velocities(dt, y0, y1);
            lap(1);
            self.apply_gravity_and_viscosity(dt, y0, y1);
            self.enforce_wall_faces(y0, y1);
            self.apply_convective_acceleration(dt, y0, y1);
        }
        lap(2);
        self.solve_pressure(dt, y0, y1);
        lap(3);
        if self.pressure_scratch.gpu_corrected.is_none() {
            self.correct_face_velocities(dt, y0, y1);
        }
        self.transport_conserved(dt, y0, y1, ya, yb);
        self.pressure_scratch.gpu_corrected = None;
        // Na karcie dyfuzja liczy się razem z transportem (etap `Diffusion`
        // obejmuje wtedy oba).
        self.audit_stage(Stage::Transport);
        lap(4);
        if !std::mem::take(&mut self.pressure_scratch.diffused_on_gpu) {
            self.diffuse_species(dt, y0, y1, ya, yb);
        }
        // Przewodzenie następnego podkroku zaraz po transporcie (na karcie
        // liczy je transport, tu — ścieżka CPU), ta sama kolejność na obu.
        if self.heat_ahead_allowed && !self.heat_done_ahead {
            self.step_heat_conduction(dt);
            self.heat_done_ahead = true;
        }
        lap(5);
        let _ = (w, h);
    }

    /// Maska komórek biorących udział w kroku (gaz, nie bryła, przetwarzany
    /// chunk) + p*, ρ (z równania stanu) dla wierszy [ya, yb).
    ///
    /// Uśpiony gaz NIE jest w masce: granica obszaru przetwarzanego działa
    /// jak ścianka (zerowy przepływ). Dzięki temu masa jest zachowana,
    /// uśpione komórki zostają nietknięte, a zaburzenie, które dotrze do
    /// pierścienia halo, budzi następny chunk w kolejnym ticku. (Warunek
    /// Dirichleta "uśpiona komórka = stałe ciśnienie" przy jednoczesnym
    /// strumieniu masy do niej był niespójny i wysadzał solver.)
    fn compute_open_and_thermo(&mut self, ya: usize, yb: usize) {
        let w = self.width;
        let (r0, r1) = (ya * w, yb * w);
        let material = &self.material;
        let body_fraction = &self.body_fraction;
        let pm = &self.process_mask;
        {
            let ps = &mut self.pressure_scratch;
            ps.phi[r0..r1].par_iter_mut().enumerate().for_each(|(k, f)| {
                *f = (1.0 - body_fraction[r0 + k]).clamp(0.0, 1.0);
            });
            ps.phi_old[r0..r1].copy_from_slice(&self.phi_prev[r0..r1]);
        }
        let phi = &self.pressure_scratch.phi;
        self.open_gas_scratch[r0..r1]
            .par_iter_mut()
            .enumerate()
            .for_each(|(k, o)| {
                let i = r0 + k;
                *o = pm[i] && properties(material[i]).is_gas && phi[i] >= PHI_MIN;
            });
        let _ = (r0, r1);
    }

    /// p*, ρ (równanie stanu) dla wierszy [ya, yb) — tylko na ścieżkach CPU
    /// (na GPU liczy je karta przy składaniu układu).
    fn compute_thermo(&mut self, ya: usize, yb: usize) {
        let w = self.width;
        let (r0, r1) = (ya * w, yb * w);
        let open = &self.open_gas_scratch;
        let gas = &self.gas;
        let temperature = &self.temperature;
        let ps = &mut self.pressure_scratch;
        let phi = &ps.phi_old;
        ps.p_star[r0..r1]
            .par_iter_mut()
            .zip(ps.rho_tot[r0..r1].par_iter_mut())
            .enumerate()
            .for_each(|(k, (p, rho))| {
                let i = r0 + k;
                if open[i] {
                    let f = phi[i].max(PHI_MIN) as f64;
                    *p = species::pressure(&gas[i], temperature[i] as f64) / f;
                    *rho = (species::total_density(&gas[i]) / f) as f32;
                } else {
                    *p = 0.0;
                    *rho = 0.0;
                }
            });
    }

    /// Komórka bez bryły w tym kroku (φ = φ_old = 1): tylko w niej liniowe
    /// rozwiązanie jest dość pewne, żeby z niego wyznaczać stan rozprężony i
    /// sieczną ściśliwości. W komórkach przeciętych przez ruchome bryły
    /// (szczeliny przy tłoku) p z rozwiązania potrafi być bliskie zera albo
    /// kilkukrotnie za duże — tam zostaje styczna i stan sprzed rozprężenia.
    #[inline]
    fn body_free(phi: f32, phi_old: f32) -> bool {
        phi >= 1.0 && phi_old >= 1.0
    }

    /// Stan po rozprężeniu do ciśnienia z rozwiązania dla wierszy [ya, yb)
    /// (transport na CPU; na GPU liczy go `fill_aux`).
    fn compute_expansion(&mut self, ya: usize, yb: usize) {
        let w = self.width;
        let (gas, temperature) = (&self.gas, &self.temperature);
        let ps = &mut self.pressure_scratch;
        let (unknown, p_star, q, phi, phi_old) = (&ps.unknown, &ps.p_star, &ps.q, &ps.phi, &ps.phi_old);
        ps.expansion[ya * w..yb * w].par_iter_mut().enumerate().for_each(|(k, e)| {
            let i = ya * w + k;
            *e = if unknown[i] && Self::body_free(phi[i], phi_old[i]) {
                Expansion::new(p_star[i], p_star[i] + q[i], species::gamma(&gas[i], temperature[i] as f64))
            } else {
                Expansion::NONE
            };
        });
    }

    /// Gęstość na ściance u (x, y) — średnia przepuszczających sąsiadów.
    #[inline]
    fn u_face_rho(&self, x: usize, y: usize) -> f32 {
        let w = self.width;
        let open = &self.open_gas_scratch;
        let rho = &self.pressure_scratch.rho_tot;
        let l = (x > 0 && open[y * w + x - 1]).then(|| rho[y * w + x - 1]);
        let r = (x < w && open[y * w + x]).then(|| rho[y * w + x]);
        match (l, r) {
            (Some(a), Some(b)) => 0.5 * (a + b),
            (Some(a), None) | (None, Some(a)) => a,
            _ => 1.0,
        }
    }

    #[inline]
    fn v_face_rho(&self, x: usize, y: usize) -> f32 {
        let w = self.width;
        let h = self.height;
        let open = &self.open_gas_scratch;
        let rho = &self.pressure_scratch.rho_tot;
        let u = (y > 0 && open[(y - 1) * w + x]).then(|| rho[(y - 1) * w + x]);
        let d = (y < h && open[y * w + x]).then(|| rho[y * w + x]);
        match (u, d) {
            (Some(a), Some(b)) => 0.5 * (a + b),
            (Some(a), None) | (None, Some(a)) => a,
            _ => 1.0,
        }
    }

    /// Apertura ścianki u (x, y): ułamek powierzchni otwarty dla gazu.
    #[inline]
    fn u_aperture(phi: &[f32], w: usize, x: usize, y: usize) -> f32 {
        let l = if x > 0 { phi[y * w + x - 1] } else { 1.0 };
        let r = if x < w { phi[y * w + x] } else { 1.0 };
        l.min(r)
    }

    #[inline]
    fn v_aperture(phi: &[f32], w: usize, h: usize, x: usize, y: usize) -> f32 {
        let u = if y > 0 { phi[(y - 1) * w + x] } else { 1.0 };
        let d = if y < h { phi[y * w + x] } else { 1.0 };
        u.min(d)
    }

    // ── 1. Adwekcja prędkości ────────────────────────────────────────────

    fn advect_face_velocities(&mut self, dt: f32, y0: usize, y1: usize) {
        let w = self.width;
        let h = self.height;
        let k = dt / heat::CELL_SIZE_M;
        let fu = &self.face_u;
        let fv = &self.face_v;
        let pm = &self.process_mask;
        let open = GasMask::new(&self.open_gas_scratch, self.world_boundary);

        // Próbkowanie biliniowe pól ścianek w układzie "środek komórki = (x,y)".
        let sample_u = |px: f32, py: f32| -> f32 {
            let gx = (px + 0.5).clamp(0.0, w as f32);
            let gy = py.clamp(0.0, (h - 1) as f32);
            let x0 = (gx.floor() as usize).min(w.saturating_sub(1));
            let y0_ = (gy.floor() as usize).min(h.saturating_sub(1));
            let x1 = (x0 + 1).min(w);
            let y1_ = (y0_ + 1).min(h - 1);
            let tx = gx - x0 as f32;
            let ty = gy - y0_ as f32;
            let a = fu[y0_ * (w + 1) + x0];
            let b = fu[y0_ * (w + 1) + x1];
            let c = fu[y1_ * (w + 1) + x0];
            let d = fu[y1_ * (w + 1) + x1];
            bilerp(a, b, c, d, tx, ty)
        };
        let sample_v = |px: f32, py: f32| -> f32 {
            let gx = px.clamp(0.0, (w - 1) as f32);
            let gy = (py + 0.5).clamp(0.0, h as f32);
            let x0 = (gx.floor() as usize).min(w.saturating_sub(1));
            let y0_ = (gy.floor() as usize).min(h.saturating_sub(1));
            let x1 = (x0 + 1).min(w - 1);
            let y1_ = (y0_ + 1).min(h);
            let tx = gx - x0 as f32;
            let ty = gy - y0_ as f32;
            let a = fv[y0_ * w + x0];
            let b = fv[y0_ * w + x1];
            let c = fv[y1_ * w + x0];
            let d = fv[y1_ * w + x1];
            bilerp(a, b, c, d, tx, ty)
        };

        let (u0, u1) = (y0 * (w + 1), y1 * (w + 1));
        self.face_u_scratch[u0..u1]
            .par_chunks_mut(w + 1)
            .enumerate()
            .for_each(|(ly, row)| {
                let y = y0 + ly;
                for (x, out) in row.iter_mut().enumerate() {
                    let cur = fu[y * (w + 1) + x];
                    if !Self::u_face_active(pm, w, x, y) || !Self::u_face_open(open, w, x, y) {
                        *out = cur;
                        continue;
                    }
                    let (px, py) = (x as f32 - 0.5, y as f32);
                    let vel_v = sample_v(px, py);
                    // RK2 (punkt środkowy) dla dokładniejszego śladu wstecz.
                    let (mx, my) = (px - 0.5 * k * cur, py - 0.5 * k * vel_v);
                    let (um, vm) = (sample_u(mx, my), sample_v(mx, my));
                    *out = sample_u(px - k * um, py - k * vm);
                }
            });
        let (v0, v1) = (y0 * w, (y1 + 1).min(h + 1) * w);
        self.face_v_scratch[v0..v1]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(ly, row)| {
                let y = y0 + ly;
                for (x, out) in row.iter_mut().enumerate() {
                    let cur = fv[y * w + x];
                    if !Self::v_face_active(pm, w, h, x, y) || !Self::v_face_open(open, w, h, x, y) {
                        *out = cur;
                        continue;
                    }
                    let (px, py) = (x as f32, y as f32 - 0.5);
                    let vel_u = sample_u(px, py);
                    let (mx, my) = (px - 0.5 * k * vel_u, py - 0.5 * k * cur);
                    let (um, vm) = (sample_u(mx, my), sample_v(mx, my));
                    *out = sample_v(px - k * um, py - k * vm);
                }
            });
        self.face_u[u0..u1].copy_from_slice(&self.face_u_scratch[u0..u1]);
        self.face_v[v0..v1].copy_from_slice(&self.face_v_scratch[v0..v1]);
    }

    // ── 2. Grawitacja i lepkość ──────────────────────────────────────────

    fn apply_gravity_and_viscosity(&mut self, dt: f32, y0: usize, y1: usize) {
        let w = self.width;
        let h = self.height;
        let dx = heat::CELL_SIZE_M;
        let g = self.gravity_m_s2;

        // Lepkość turbulentna Smagorinsky'ego per komórka (z prędkości w
        // środkach komórek, różnice centralne).
        {
            let fu = &self.face_u;
            let fv = &self.face_v;
            let open = &self.open_gas_scratch;
            let pm = &self.process_mask;
            let cu = |x: usize, y: usize| 0.5 * (fu[y * (w + 1) + x] + fu[y * (w + 1) + x + 1]);
            let cv = |x: usize, y: usize| 0.5 * (fv[y * w + x] + fv[(y + 1) * w + x]);
            let ys = y0.saturating_sub(1);
            let ye = (y1 + 1).min(h);
            self.pressure_scratch.nu_t[ys * w..ye * w]
                .par_chunks_mut(w)
                .enumerate()
                .for_each(|(ly, row)| {
                    let y = ys + ly;
                    for (x, nu) in row.iter_mut().enumerate() {
                        let i = y * w + x;
                        if !open[i] || !pm[i] {
                            *nu = 0.0;
                            continue;
                        }
                        let dudx = (fu[y * (w + 1) + x + 1] - fu[y * (w + 1) + x]) / dx;
                        let dvdy = (fv[(y + 1) * w + x] - fv[y * w + x]) / dx;
                        let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
                        let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
                        let dudy = (cu(x, yd) - cu(x, yu)) / (dx * (yd - yu).max(1) as f32);
                        let dvdx = (cv(xr, y) - cv(xl, y)) / (dx * (xr - xl).max(1) as f32);
                        let s2 = 2.0 * (dudx * dudx + dvdy * dvdy) + (dudy + dvdx) * (dudy + dvdx);
                        let l = SMAGORINSKY_CS * dx;
                        *nu = l * l * s2.sqrt();
                    }
                });
        }

        let nu_max = 0.2 * dx * dx / dt;
        let nu_cell = &self.pressure_scratch.nu_t;
        let open = GasMask::new(&self.open_gas_scratch, self.world_boundary);
        let pm = &self.process_mask;
        let fu = &self.face_u;
        let fv = &self.face_v;

        // u: tylko lepkość.
        let (u0, u1) = (y0 * (w + 1), y1 * (w + 1));
        self.face_u_scratch[u0..u1]
            .par_chunks_mut(w + 1)
            .enumerate()
            .for_each(|(ly, row)| {
                let y = y0 + ly;
                for (x, out) in row.iter_mut().enumerate() {
                    let cur = fu[y * (w + 1) + x];
                    *out = cur;
                    if !Self::u_face_active(pm, w, x, y) || !Self::u_face_open(open, w, x, y) {
                        continue;
                    }
                    let nl = if x > 0 { nu_cell[y * w + x - 1] } else { 0.0 };
                    let nr = if x < w { nu_cell[y * w + x] } else { 0.0 };
                    let nu = (AIR_KINEMATIC_VISCOSITY + 0.5 * (nl + nr)).min(nu_max);
                    let left = if x > 0 { fu[y * (w + 1) + x - 1] } else { cur };
                    let right = if x < w { fu[y * (w + 1) + x + 1] } else { cur };
                    // Sąsiad przez ścianę = 0 (brak poślizgu), poza światem = cur.
                    let up = if y == 0 {
                        cur
                    } else if Self::u_face_open(open, w, x, y - 1) {
                        fu[(y - 1) * (w + 1) + x]
                    } else {
                        0.0
                    };
                    let down = if y + 1 >= h {
                        cur
                    } else if Self::u_face_open(open, w, x, y + 1) {
                        fu[(y + 1) * (w + 1) + x]
                    } else {
                        0.0
                    };
                    *out = cur + dt * nu * (left + right + up + down - 4.0 * cur) / (dx * dx);
                }
            });
        // v: lepkość + grawitacja.
        let (v0, v1) = (y0 * w, (y1 + 1).min(h + 1) * w);
        self.face_v_scratch[v0..v1]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(ly, row)| {
                let y = y0 + ly;
                for (x, out) in row.iter_mut().enumerate() {
                    let cur = fv[y * w + x];
                    *out = cur;
                    if !Self::v_face_active(pm, w, h, x, y) || !Self::v_face_open(open, w, h, x, y) {
                        continue;
                    }
                    let nu_ = if y > 0 { nu_cell[(y - 1) * w + x] } else { 0.0 };
                    let nd = if y < h { nu_cell[y * w + x] } else { 0.0 };
                    let nu = (AIR_KINEMATIC_VISCOSITY + 0.5 * (nu_ + nd)).min(nu_max);
                    let up = if y > 0 { fv[(y - 1) * w + x] } else { cur };
                    let down = if y < h { fv[(y + 1) * w + x] } else { cur };
                    let left = if x == 0 {
                        cur
                    } else if Self::v_face_open(open, w, h, x - 1, y) {
                        fv[y * w + x - 1]
                    } else {
                        0.0
                    };
                    let right = if x + 1 >= w {
                        cur
                    } else if Self::v_face_open(open, w, h, x + 1, y) {
                        fv[y * w + x + 1]
                    } else {
                        0.0
                    };
                    *out = cur + dt * nu * (left + right + up + down - 4.0 * cur) / (dx * dx) + g * dt;
                }
            });
        self.face_u[u0..u1].copy_from_slice(&self.face_u_scratch[u0..u1]);
        self.face_v[v0..v1].copy_from_slice(&self.face_v_scratch[v0..v1]);
    }

    /// Ścianki zamknięte (ciało stałe/ciecz/bryła po którejś stronie) mają
    /// zerową prędkość normalną.
    fn enforce_wall_faces(&mut self, y0: usize, y1: usize) {
        let w = self.width;
        let h = self.height;
        let open = GasMask::new(&self.open_gas_scratch, self.world_boundary);
        let pm = &self.process_mask;
        let (u0, u1) = (y0 * (w + 1), y1 * (w + 1));
        self.face_u[u0..u1]
            .par_chunks_mut(w + 1)
            .enumerate()
            .for_each(|(ly, row)| {
                let y = y0 + ly;
                for (x, f) in row.iter_mut().enumerate() {
                    if Self::u_face_active(pm, w, x, y) && !Self::u_face_open(open, w, x, y) {
                        *f = 0.0;
                    }
                }
            });
        let (v0, v1) = (y0 * w, (y1 + 1).min(h + 1) * w);
        self.face_v[v0..v1]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(ly, row)| {
                let y = y0 + ly;
                for (x, f) in row.iter_mut().enumerate() {
                    if Self::v_face_active(pm, w, h, x, y) && !Self::v_face_open(open, w, h, x, y) {
                        *f = 0.0;
                    }
                }
            });
    }

    // ── 2b. Niejawny człon konwekcyjny (przyspieszanie w przewężeniach) ──
    //
    // Semi-Lagrange przy CFL ≫ 1 (strumień setek m/s, krok 1/60 s) cofa się
    // ze ścianki gardła daleko w spokojny zbiornik: u* ≈ 0, a ścianka dostaje
    // impuls Δt·Δp/(ρΔx) za cały krok, choć cząstka spędza w gardle ułamek
    // kroku. Wydatek przez szczelinę rósł przez to kilkanaście razy ponad
    // teorię i zależał od Δt. Dokładamy człon ∂(u²/2)/∂x pod prąd wzdłuż
    // normalnej ścianki, zlinearyzowany wokół u₀ (prędkość z końca
    // poprzedniego kroku, nie mniej niż prędkość Bernoulliego) — Picard:
    //   u·(1 + β) = u* + β·u_up − Δt/ρ·∂p,  β = max(0, Δt|u₀|/(2Δx) − 1)
    // (ten sam β po obu stronach — kombinacja wypukła jak niejawny upwind;
    // osobny β_up dla u_up wzmacniał i wysadzał przy małym Δt; „− 1”: przy
    // CFL < 2 semi-Lagrange sam niesie przyspieszenie, nie liczymy podwójnie).
    // Gaz w spoczynku (hydrostatyka) — bez zmian; jednorodny przepływ
    // (u = u₀ = u_up) — bez zmian; w przewężeniu ze spokojnego zbiornika
    // daje Bernoulliego (u² → 2Δp/ρ). Do tego miękki limit przepływu
    // krytycznego (β podniesione tak, żeby strumień masy ≤ K(γ)·ρ₀·c₀).
    // Mianownik f = 1 + β dzieli przewodność ścianki w macierzy — zostaje
    // symetryczna i dodatnio określona; bilans masy spójny z transportem.
    // Test: `diag_orifice_discharge` (wydatek/teoria 0,85–1,3 dla p0/pa
    // 1,05–10, Δt 1/60–1/480; wcześniej 5–33× przy 1/60).

    fn save_prev_face_velocities(&mut self) {
        let ps = &mut self.pressure_scratch;
        ps.u_prev.clear();
        ps.u_prev.extend_from_slice(&self.face_u);
        ps.v_prev.clear();
        ps.v_prev.extend_from_slice(&self.face_v);
    }

    #[inline]
    fn conv_f_u(&self, x: usize, y: usize) -> f32 {
        self.pressure_scratch.f_u.get(self.u_idx(x, y)).copied().unwrap_or(1.0)
    }

    #[inline]
    fn conv_f_v(&self, x: usize, y: usize) -> f32 {
        self.pressure_scratch.f_v.get(self.v_idx(x, y)).copied().unwrap_or(1.0)
    }

    fn apply_convective_acceleration(&mut self, dt: f32, y0: usize, y1: usize) {
        let w = self.width;
        let h = self.height;
        let mut f_u = std::mem::take(&mut self.pressure_scratch.f_u);
        let mut f_v = std::mem::take(&mut self.pressure_scratch.f_v);
        f_u.clear();
        f_u.resize(self.face_u.len(), 1.0);
        f_v.clear();
        f_v.resize(self.face_v.len(), 1.0);
        if !conv_enabled() || self.pressure_scratch.u_prev.len() != self.face_u.len() {
            self.pressure_scratch.f_u = f_u;
            self.pressure_scratch.f_v = f_v;
            return;
        }
        let mut fu = std::mem::take(&mut self.face_u);
        let mut fv = std::mem::take(&mut self.face_v);
        {
            let this = &*self;
            let open = GasMask::new(&self.open_gas_scratch, self.world_boundary);
            let pm = &self.process_mask;
            let (up, vp) = (&self.pressure_scratch.u_prev, &self.pressure_scratch.v_prev);
            let (u0, u1) = (y0 * (w + 1), y1 * (w + 1));
            fu[u0..u1]
                .par_chunks_mut(w + 1)
                .zip(f_u[u0..u1].par_chunks_mut(w + 1))
                .enumerate()
                .for_each(|(ly, (row, frow))| {
                    let y = y0 + ly;
                    for x in 0..=w {
                        if !Self::u_face_active(pm, w, x, y) || !Self::u_face_open(open, w, x, y) {
                            continue;
                        }
                        let minus = (x > 0 && Self::u_face_open(open, w, x - 1, y)).then(|| up[y * (w + 1) + x - 1]);
                        let plus = (x < w && Self::u_face_open(open, w, x + 1, y)).then(|| up[y * (w + 1) + x + 1]);
                        let l = if x == 0 { Side::Outside(y as isize) } else { Side::Cell(y * w + x - 1) };
                        let r = if x == w { Side::Outside(y as isize) } else { Side::Cell(y * w + x) };
                        let (u, f) = this.convective_face(dt, row[x], up[y * (w + 1) + x], minus, plus, l, r, this.u_face_rho(x, y));
                        row[x] = u;
                        frow[x] = f;
                    }
                });
            let (v0, v1) = (y0 * w, (y1 + 1).min(h + 1) * w);
            fv[v0..v1]
                .par_chunks_mut(w)
                .zip(f_v[v0..v1].par_chunks_mut(w))
                .enumerate()
                .for_each(|(ly, (row, frow))| {
                    let y = y0 + ly;
                    for x in 0..w {
                        if !Self::v_face_active(pm, w, h, x, y) || !Self::v_face_open(open, w, h, x, y) {
                            continue;
                        }
                        let minus = (y > 0 && Self::v_face_open(open, w, h, x, y - 1)).then(|| vp[(y - 1) * w + x]);
                        let plus = (y < h && Self::v_face_open(open, w, h, x, y + 1)).then(|| vp[(y + 1) * w + x]);
                        let u = if y == 0 { Side::Outside(-1) } else { Side::Cell((y - 1) * w + x) };
                        let d = if y == h { Side::Outside(h as isize) } else { Side::Cell(y * w + x) };
                        let (v, f) = this.convective_face(dt, row[x], vp[y * w + x], minus, plus, u, d, this.v_face_rho(x, y));
                        row[x] = v;
                        frow[x] = f;
                    }
                });
        }
        self.face_u = fu;
        self.face_v = fv;
        self.pressure_scratch.f_u = f_u;
        self.pressure_scratch.f_v = f_v;
    }

    /// Człon konwekcyjny jednej ścianki: (u*', f) takie, że po rozwiązaniu
    /// u = u*' − Δt/(ρ·f)·∂p. `ustar` — prędkość po adwekcji/lepkości,
    /// `prev` — z końca poprzedniego kroku, `minus`/`plus` — poprzednie
    /// prędkości sąsiednich ścianek wzdłuż normalnej (None = zamknięta),
    /// `a`/`b` — komórki po stronie ujemnej/dodatniej, `rho` — gęstość ścianki.
    #[allow(clippy::too_many_arguments)]
    fn convective_face(&self, dt: f32, ustar: f32, prev: f32, minus: Option<f32>, plus: Option<f32>, a: Side, b: Side, rho: f32) -> (f32, f32) {
        let dx = heat::CELL_SIZE_M;
        let c = dt / (2.0 * dx);
        // Przyspieszenie od skoku ciśnienia rozwiązanego w poprzednim kroku
        // (`pressure_solved`, zapisywane w scenie). Nie p*: równanie stanu po
        // transporcie ma w gorącym, niejednorodnym gazie szum rzędu kPa,
        // który udawał przepływ (dolna granica u₀ poniżej) i podtrzymywał
        // cyrkulację w zamkniętej komorze; a w gardle skok p* bywa
        // wielokrotnie mniejszy niż ten, który solver faktycznie wytwarza.
        let p_of = |side: Side| -> f64 {
            match side {
                Side::Cell(i) => self.pressure_solved[i] as f64,
                Side::Outside(row) => self.ambient_pressure_row(row),
                Side::Closed => 0.0,
            }
        };
        let d = (dt as f64 * (p_of(a) - p_of(b)) / (rho.max(1e-6) as f64 * dx as f64)) as f32;
        // Punkt linearyzacji nie mniejszy niż prędkość Bernoulliego (stan
        // ustalony u·(c·u) = |d|) — inaczej pierwszy krok ze spoczynku
        // (u₀ = 0) nie miałby żadnego ograniczenia.
        let ub = (d.abs() / c).sqrt();
        let u0 = lin_point(prev, ub.copysign(d));
        let u_up = if u0 > 0.0 { minus.unwrap_or(0.0) } else { plus.unwrap_or(0.0) };
        // Tylko część nierozwiązana przez semi-Lagrange'a (CFL > 2): przy
        // wolnym przepływie adwekcja już niesie przyspieszenie — podwójne
        // liczenie tłumiło np. konwekcję nad płomieniem.
        let mut beta = (c * u0.abs() - 1.0).max(0.0);
        // Przepływ krytyczny (miękko, bez odcinania ścianki): strumień masy
        // ≤ K(γ)·ρ₀·c₀ (spiętrzenie komórki, z której płynie gaz). Gardło w
        // jednej komórce ma gęstość prawie spiętrzenia, więc limit prędkości
        // ≈ 0,58·c. Gdy przewidywana prędkość przekracza limit, β rośnie
        // tak, żeby ścianka ustaliła się na limicie. (Twarde zadanie u = limit
        // jako warunek Neumanna rozprzęgało komórki i wysadzało przy małym Δt.)
        let pred = (ustar + beta * u_up + d) / (1.0 + beta);
        let mut u_up_used = u_up;
        if pred.abs() > 100.0 {
            let s = pred.signum();
            let (from, up_vel) = if s > 0.0 { (a, minus.unwrap_or(0.0)) } else { (b, plus.unwrap_or(0.0)) };
            let (g, cs) = match from {
                Side::Cell(i) => {
                    let ps = &self.pressure_scratch;
                    let g = species::gamma(&self.gas[i], self.temperature[i] as f64);
                    let p = ps.p_star[i].max(1.0);
                    (g as f32, (g * p / ps.rho_tot[i].max(1e-6) as f64).sqrt() as f32)
                }
                _ => (1.4, 340.0),
            };
            let m2 = (up_vel / cs).powi(2).min(1.0);
            let t0 = 1.0 + 0.5 * (g - 1.0) * m2;
            let k = (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
            let cap = k * cs * t0.sqrt() * t0.powf(1.0 / (g - 1.0));
            if pred.abs() > cap && cap.is_finite() {
                u_up_used = u_up.clamp(-cap, cap);
                let need = (s * (ustar + d) - cap) / (cap - s * u_up_used).max(0.05 * cap);
                beta = beta.max(need.min(1e4));
            }
        }
        let f = 1.0 + beta;
        ((ustar + beta * u_up_used) / f, f)
    }

    // ── 3. Ciśnienie: składanie układu i PCG/MIC(0) ─────────────────────

    /// Ciśnienie po drugiej stronie ścianki dla komórki, która NIE jest
    /// niewiadomą: komórka gazowa → jej bieżące p* (Dirichlet), poza światem
    /// → atmosfera w danym wierszu.
    #[inline]
    fn fixed_pressure(&self, side: Side) -> f64 {
        match side {
            Side::Cell(i) => self.pressure_scratch.p_star[i],
            Side::Outside(row) => self.ambient_pressure_row(row),
            Side::Closed => 0.0,
        }
    }

    /// Wiersz macierzy i prawa strona dla komórki (x, y):
    /// (diagonala, sprzężenie z x+1, sprzężenie z y+1, prawa strona).
    /// Komórka nie będąca niewiadomą → same zera.
    fn assemble_cell(&self, x: usize, y: usize, dtd: f64, dx: f64) -> (f64, f64, f64, f64) {
        let w = self.width;
        let h = self.height;
        let i = y * w + x;
        let ps = &self.pressure_scratch;
        if !ps.unknown[i] {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let p_c = ps.p_star[i];
        let phi = &ps.phi;
        let mut ax = 0.0;
        let mut ay = 0.0;
        let (al, ar) = (Self::u_aperture(phi, w, x, y), Self::u_aperture(phi, w, x + 1, y));
        let (au, ad) = (Self::v_aperture(phi, w, h, x, y), Self::v_aperture(phi, w, h, x, y + 1));
        // Dywergencja (ważona aperturami) prędkości tymczasowej.
        let div = (ar * self.face_u[self.u_idx(x + 1, y)] - al * self.face_u[self.u_idx(x, y)]
            + ad * self.face_v[self.v_idx(x, y + 1)]
            - au * self.face_v[self.v_idx(x, y)]) as f64
            / dx;
        // Ruch brył zmienił objętość gazu w komórce: źródło dywergencji.
        let mut b = -div - (phi[i] - ps.phi_old[i]) as f64 / dtd;
        let apertures = [al, ar, au, ad];
        let open = GasMask::new(&self.open_gas_scratch, self.world_boundary);
        let faces: [(bool, f32, Side, u8); 4] = [
            (
                Self::u_face_open(open, w, x, y),
                self.u_face_rho(x, y),
                if x == 0 { Side::Outside(y as isize) } else { Side::Cell(i - 1) },
                0,
            ),
            (
                Self::u_face_open(open, w, x + 1, y),
                self.u_face_rho(x + 1, y),
                if x + 1 == w { Side::Outside(y as isize) } else { Side::Cell(i + 1) },
                1,
            ),
            (
                Self::v_face_open(open, w, h, x, y),
                self.v_face_rho(x, y),
                if y == 0 { Side::Outside(-1) } else { Side::Cell(i - w) },
                2,
            ),
            (
                Self::v_face_open(open, w, h, x, y + 1),
                self.v_face_rho(x, y + 1),
                if y + 1 == h { Side::Outside(h as isize) } else { Side::Cell(i + w) },
                3,
            ),
        ];
        // Wiersz pomnożony przez φ (objętość gazu w komórce) — macierz
        // zostaje symetryczna: φ·κ·(p−p*)/Δt + Σ aₛ·u*ₛ/Δx + Σ aₛ·kₛ·(p−pₙ) = 0,
        // κ — ściśliwość izentropowa z siecznej przez p* i ciśnienie komórki
        // z poprzedniego rozwiązania (`isentropic::compressibility`); przy
        // bryle — styczna w p* (`body_free`).
        let gamma = species::gamma(&self.gas[i], self.temperature[i] as f64);
        let p_guess = if Self::body_free(phi[i], ps.phi_old[i]) { self.pressure_solved[i] as f64 } else { p_c };
        let mut diag = phi[i] as f64 * isentropic::compressibility(p_c, p_guess, gamma) / dtd;
        let fconv = [self.conv_f_u(x, y), self.conv_f_u(x + 1, y), self.conv_f_v(x, y), self.conv_f_v(x, y + 1)];
        for (is_open, rho_f, side, dir) in faces {
            if !is_open {
                continue;
            }
            let k = apertures[dir as usize] as f64 * dtd / (rho_f.max(1e-6) as f64 * dx * dx * fconv[dir as usize] as f64);
            diag += k;
            match side {
                Side::Cell(n) if ps.unknown[n] => {
                    b -= k * (p_c - ps.p_star[n]);
                    if dir == 1 {
                        ax = -k;
                    } else if dir == 3 {
                        ay = -k;
                    }
                }
                other => {
                    b -= k * (p_c - self.fixed_pressure(other));
                }
            }
        }
        (diag, ax, ay, b)
    }

    fn solve_pressure(&mut self, dt: f32, y0: usize, y1: usize) {
        let w = self.width;
        let dx = heat::CELL_SIZE_M as f64;
        let dtd = dt as f64;
        let (r0, r1) = (y0 * w, y1 * w);

        let mut tt = std::time::Instant::now();
        // Niewiadome = przepuszczające komórki przetwarzane w tym ticku.
        for i in r0..r1 {
            self.pressure_scratch.unknown[i] = self.open_gas_scratch[i] && self.process_mask[i];
        }
        if self.solve_pressure_gpu(dt, y0, y1) {
            stage_add(8, &mut tt);
            return;
        }
        if std::mem::take(&mut self.pressure_scratch.faces_on_gpu) {
            // Solve na CPU: ścianki po etapie prędkości z karty, człon
            // konwekcyjny tutaj.
            let (w, h) = (self.width, self.height);
            if let Some(g) = self.gpu.as_mut() {
                g.transport.read_velocity(w, h, y0, y1, &mut self.face_u, &mut self.face_v, &mut self.pressure_scratch.nu_t);
            }
            self.compute_thermo(y0.saturating_sub(2), (y1 + 2).min(h));
            self.apply_convective_acceleration(dt, y0, y1);
        }
        self.pressure_scratch.gpu_q_fresh = false;

        // Składanie: diag, sprzężenia +x/+y, prawa strona — równolegle po
        // wierszach (każda komórka pisze tylko swoje wpisy).
        {
            let mut adiag = std::mem::take(&mut self.pressure_scratch.adiag);
            let mut axv = std::mem::take(&mut self.pressure_scratch.ax);
            let mut ayv = std::mem::take(&mut self.pressure_scratch.ay);
            let mut rv = std::mem::take(&mut self.pressure_scratch.r);
            let this = &*self;
            adiag[r0..r1]
                .par_chunks_mut(w)
                .zip(axv[r0..r1].par_chunks_mut(w))
                .zip(ayv[r0..r1].par_chunks_mut(w))
                .zip(rv[r0..r1].par_chunks_mut(w))
                .enumerate()
                .for_each(|(ly, (((d_row, ax_row), ay_row), r_row))| {
                    let y = y0 + ly;
                    for x in 0..w {
                        let (d, ax, ay, b) = this.assemble_cell(x, y, dtd, dx);
                        d_row[x] = d;
                        ax_row[x] = ax;
                        ay_row[x] = ay;
                        r_row[x] = b;
                    }
                });
            let ps = &mut self.pressure_scratch;
            ps.adiag = adiag;
            ps.ax = axv;
            ps.ay = ayv;
            ps.r = rv;
        }

        stage_add(6, &mut tt);
        if std::env::var_os("SBX_CHECK_ASM").is_some() {
            self.check_gpu_assembly(dt, y0, y1);
        }
        // PCG z MIC(0) (Bridson, "Fluid Simulation for Computer Graphics").
        let ps = &mut self.pressure_scratch;
        // Rozgrzewka: q z poprzedniego rozwiązania (przeskalowane o Δt/Δt_poprz),
        // r ← b − A·q. Między podkrokami przepływ zmienia się niewiele.
        let (qr0, qr1) = ps.q_range;
        let max_b = (r0..r1).map(|i| ps.r[i].abs()).fold(0.0, f64::max);
        // |bᵢ| zapamiętane w wagach (zamienione na wagi niżej, gdy znana
        // jest tolerancja bazowa).
        for i in r0..r1 {
            ps.wt[i] = ps.r[i].abs();
        }
        let scale = if ps.q_dt > 0.0 { dtd / ps.q_dt } else { 0.0 };
        let mut warm = false;
        for i in r0..r1 {
            if ps.unknown[i] && i >= qr0 && i < qr1 && scale > 0.0 {
                ps.q[i] *= scale;
                warm |= ps.q[i] != 0.0;
            } else {
                ps.q[i] = 0.0;
            }
        }
        if warm {
            let PressureScratch { adiag, ax, ay, q, unknown, as_, r, .. } = &mut *ps;
            Self::matvec(adiag, ax, ay, unknown, q, as_, r0, r1, w);
            r[r0..r1].par_iter_mut().zip(as_[r0..r1].par_iter()).for_each(|(rv, av)| *rv -= av);
        }
        if warm {
            // Rozgrzewka, która pogarsza resztę (np. zawór właśnie zmienił stan
            // albo tłok zawrócił) — odrzucamy ją: r = b, q = 0.
            let max_warm = (r0..r1).map(|i| ps.r[i].abs()).fold(0.0, f64::max);
            if max_warm > max_b {
                let PressureScratch { q, as_, r, .. } = &mut *ps;
                for i in r0..r1 {
                    r[i] += as_[i];
                    q[i] = 0.0;
                }
            }
        }
        ps.q_range = (r0, r1);
        ps.q_dt = dtd;
        let tolerance = PRESSURE_ERROR_PA / (1.4 * crate::simulation::pressure::DEFAULT_AMBIENT_PRESSURE_PA as f64 * dtd);
        let max_r = (r0..r1).map(|i| ps.r[i].abs()).fold(0.0, f64::max);
        // Zawsze co najmniej 20× redukcji reszty (spokojne sceny zostają
        // dokładne), ale nie ponad fizyczną potrzebę w scenach gwałtownych.
        // W scenach z dużymi różnicami ciśnień (wydmuch spalin przy 10 bar)
        // wystarcza błąd dywergencji 1e-6 największego członu prawej strony —
        // 0,05 Pa wobec 10 bar wymagałoby redukcji reszty o 10 rzędów.
        let tolerance = tolerance.max(RELATIVE_RESIDUAL * max_b).min(0.05 * max_r).max(1e-9);
        if max_r <= 1e-9 {
            ps.last_iterations = 0;
            return;
        }
        // Tolerancja per komórka: tam, gdzie prawa strona jest ogromna (komora
        // spalania, wydmuch przy 10 bar), wystarcza błąd 1e-6 jej wartości;
        // w spokojnym gazie zostaje pełne 0,05 Pa.
        // Tylko pełne komórki: w komórkach ciętych przez bryłę duża prawa
        // strona pochodzi ze zmiany φ i luźniejsza tolerancja dawała tam
        // skoki ciśnienia (setki barów przy brzegu koła zamachowego).
        for i in r0..r1 {
            let rel = if ps.phi[i] >= 0.99 && ps.phi_old[i] >= 0.99 { CELL_RELATIVE_RESIDUAL * ps.wt[i] } else { 0.0 };
            ps.wt[i] = 1.0 / tolerance.max(rel);
        }
        let weighted_max = |ps: &PressureScratch| -> f64 { (r0..r1).map(|i| ps.r[i].abs() * ps.wt[i]).fold(0.0, f64::max) };
        // Prekondycjoner wielosiatkowy (patrz simulation::multigrid) na
        // prostokącie obejmującym niewiadome (nie całych wierszach — przy
        // kilku aktywnych chunkach to rząd wielkości mniej pracy):
        // człon własny = diagonala − Σ współczynników ścianek do niewiadomych.
        let (mut bx0, mut bx1, mut by0, mut by1) = (w, 0usize, y1, y0);
        for y in y0..y1 {
            for x in 0..w {
                if ps.unknown[y * w + x] {
                    bx0 = bx0.min(x);
                    bx1 = bx1.max(x + 1);
                    by0 = by0.min(y);
                    by1 = by1.max(y + 1);
                }
            }
        }
        if bx1 <= bx0 || by1 <= by0 {
            ps.last_iterations = 0;
            return;
        }
        let (wl, hl) = (bx1 - bx0, by1 - by0);
        let nl = wl * hl;
        for v in [&mut ps.mg_extra, &mut ps.mg_kx, &mut ps.mg_ky, &mut ps.mg_r, &mut ps.mg_z] {
            if v.len() < nl {
                v.resize(nl, 0.0);
            }
        }
        ps.mg_unk.clear();
        ps.mg_unk.resize(nl, false);
        {
            let PressureScratch { mg_unk, mg_extra, mg_kx, mg_ky, unknown, ax, ay, adiag, .. } = &mut *ps;
            let (unknown, ax, ay, adiag) = (&*unknown, &*ax, &*ay, &*adiag);
            mg_unk[..nl]
                .par_chunks_mut(wl)
                .zip(mg_extra[..nl].par_chunks_mut(wl))
                .zip(mg_kx[..nl].par_chunks_mut(wl))
                .zip(mg_ky[..nl].par_chunks_mut(wl))
                .enumerate()
                .for_each(|(ly, (((u_row, e_row), kx_row), ky_row))| {
                    let y = by0 + ly;
                    for lx in 0..wl {
                        let x = bx0 + lx;
                        let i = y * w + x;
                        u_row[lx] = unknown[i];
                        if !unknown[i] {
                            e_row[lx] = 0.0;
                            kx_row[lx] = 0.0;
                            ky_row[lx] = 0.0;
                            continue;
                        }
                        let kx = if x + 1 < bx1 { -ax[i] } else { 0.0 };
                        let ky = if y + 1 < by1 { -ay[i] } else { 0.0 };
                        let mut incident = -ax[i] + if y + 1 < y1 { -ay[i] } else { 0.0 };
                        if x > 0 {
                            incident += -ax[i - 1];
                        }
                        if y > y0 {
                            incident += -ay[i - w];
                        }
                        e_row[lx] = adiag[i] - incident;
                        kx_row[lx] = kx;
                        ky_row[lx] = ky;
                    }
                });
        }
        if MG_CAPTURE_ON.load(std::sync::atomic::Ordering::Relaxed) {
            // Układ do eksperymentów z prekondycjonerem (testy).
            let mut r = vec![0.0f64; nl];
            let mut wt = vec![0.0f64; nl];
            for y in by0..by1 {
                for x in bx0..bx1 {
                    r[(y - by0) * wl + x - bx0] = ps.r[y * w + x];
                    wt[(y - by0) * wl + x - bx0] = ps.wt[y * w + x];
                }
            }
            MG_CAPTURE.lock().unwrap().push(CapturedSystem {
                w: wl,
                h: hl,
                unk: ps.mg_unk[..nl].to_vec(),
                extra: ps.mg_extra[..nl].to_vec(),
                kx: ps.mg_kx[..nl].to_vec(),
                ky: ps.mg_ky[..nl].to_vec(),
                r,
                wt,
            });
        }
        // Na GPU hierarchię buduje karta z samego poziomu 0.
        let gpu_path = nl >= GPU_MIN_CELLS && self.gpu.is_some();
        if !gpu_path {
            let PressureScratch { mg, mg_unk, mg_extra, mg_kx, mg_ky, .. } = &mut *ps;
            mg.build(wl, hl, mg_unk, &mg_extra[..nl], &mg_kx[..nl], &mg_ky[..nl]);
        }
        for i in r0..r1 {
            ps.z[i] = 0.0;
        }
        stage_add(7, &mut tt);
        // Ścieżka GPU: MG-PCG w f32 na karcie, iteracyjne poprawianie w f64
        // (reszta liczona tu dokładnie) — ten sam wynik co CPU z dokładnością
        // tolerancji, a dla dużych obszarów wielokrotnie szybciej.
        if nl >= GPU_MIN_CELLS {
            if let Some(gf) = self.gpu.as_mut() {
                let crate::simulation::gpu_fluid::GpuFluid { pcg, refine, .. } = &mut **gf;
                if let Some(refine) = refine.as_mut() {
                    // Poprawianie w f64 na karcie: układ lokalnego prostokąta
                    // wysłany raz, na rundę wraca tylko max-norma reszty.
                    let mut a0 = vec![0.0f64; nl];
                    let mut axl = vec![0.0f64; nl];
                    let mut ayl = vec![0.0f64; nl];
                    let mut rl = vec![0.0f64; nl];
                    let mut wl_ = vec![0.0f64; nl];
                    for y in by0..by1 {
                        for x in bx0..bx1 {
                            let (i, k) = (y * w + x, (y - by0) * wl + (x - bx0));
                            a0[k] = ps.adiag[i];
                            axl[k] = if x + 1 < bx1 { ps.ax[i] } else { 0.0 };
                            ayl[k] = if y + 1 < by1 { ps.ay[i] } else { 0.0 };
                            rl[k] = ps.r[i];
                            wl_[k] = ps.wt[i];
                        }
                    }
                    // Reszta poza prostokątem (bez niewiadomych) się nie zmienia.
                    let mut outside = 0.0f64;
                    for i in r0..r1 {
                        let (x, y) = (i % w, i / w);
                        if !(bx0..bx1).contains(&x) || !(by0..by1).contains(&y) {
                            outside = outside.max(ps.r[i].abs() * ps.wt[i]);
                        }
                    }
                    pcg.set_matrix_fine(wl, hl, &ps.mg_unk[..nl], &ps.mg_extra[..nl], &ps.mg_kx[..nl], &ps.mg_ky[..nl], crate::simulation::gpu_pcg::COARSE_SCALE);
                    refine.upload(pcg, wl, hl, &a0, &axl, &ayl, &rl, &wl_, &ps.mg_unk[..nl]);
                    let mut max_r = weighted_max(ps);
                    let (mut iters, mut rounds) = (0usize, 0usize);
                    let mut rate = GPU_RATE;
                    let mut prev: Option<(f64, usize)> = None;
                    for round in 0..GPU_MAX_OUTER {
                        if max_r <= 1.0 {
                            break;
                        }
                        if let Some((r_before, it)) = prev {
                            rate = (max_r / r_before).powf(1.0 / it as f64).clamp(0.3, 0.9);
                        }
                        let ratio = (0.5 / max_r).clamp(1e-12, 1.0);
                        let min_it = if round == 0 { 2.0 } else { 6.0 };
                        let inner = (ratio.ln() / rate.ln()).ceil().clamp(min_it, 24.0) as usize;
                        prev = Some((max_r, inner));
                        max_r = (refine.round(pcg, inner) as f64).max(outside);
                        iters += inner;
                        rounds += 1;
                    }
                    if rounds > 0 {
                        let ql = refine.download_q(pcg);
                        for y in by0..by1 {
                            for x in bx0..bx1 {
                                ps.q[y * w + x] += ql[(y - by0) * wl + (x - bx0)];
                            }
                        }
                    }
                    ps.last_iterations = iters;
                    SOLVE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    SOLVE_STATS[1].fetch_add(rounds as u64, std::sync::atomic::Ordering::Relaxed);
                    SOLVE_STATS[2].fetch_add(iters as u64, std::sync::atomic::Ordering::Relaxed);
                    stage_add(8, &mut tt);
                    return;
                }
            }
            if let Some(gpu) = self.gpu.as_mut().map(|g| &mut g.pcg) {
                let mut iters = 0;
                let mut rate = GPU_RATE;
                let mut prev: Option<(f64, usize)> = None;
                let mut rounds = 0;
                for round in 0..GPU_MAX_OUTER {
                    let max_r = weighted_max(ps);
                    if max_r <= 1.0 {
                        break;
                    }
                    // Tempo zbieżności zmierzone w poprzedniej rundzie.
                    if let Some((r_before, it)) = prev {
                        rate = (max_r / r_before).powf(1.0 / it as f64).clamp(0.3, 0.9);
                    }
                    for y in by0..by1 {
                        ps.mg_r[(y - by0) * wl..(y - by0 + 1) * wl].copy_from_slice(&ps.r[y * w + bx0..y * w + bx1]);
                    }
                    // Iteracje dobrane do potrzebnej redukcji reszty (≈0,47/iterację).
                    let ratio = (0.5 / max_r).clamp(1e-12, 1.0);
                    let min_it = if round == 0 { 2.0 } else { 6.0 };
                    let inner = (ratio.ln() / rate.ln()).ceil().clamp(min_it, 24.0) as usize;
                    prev = Some((max_r, inner));
                    rounds += 1;
                    if round == 0 {
                        gpu.set_matrix_fine(wl, hl, &ps.mg_unk[..nl], &ps.mg_extra[..nl], &ps.mg_kx[..nl], &ps.mg_ky[..nl], crate::simulation::gpu_pcg::COARSE_SCALE);
                    }
                    let e = gpu.solve_rhs(&ps.mg_r[..nl], inner);
                    for i in r0..r1 {
                        ps.s[i] = 0.0;
                    }
                    for y in by0..by1 {
                        for x in bx0..bx1 {
                            let v = e[(y - by0) * wl + (x - bx0)] as f64;
                            ps.s[y * w + x] = v;
                            ps.q[y * w + x] += v;
                        }
                    }
                    {
                        let PressureScratch { adiag, ax, ay, s, unknown, as_, r, .. } = &mut *ps;
                        Self::matvec(adiag, ax, ay, unknown, s, as_, r0, r1, w);
                        r[r0..r1].par_iter_mut().zip(as_[r0..r1].par_iter()).for_each(|(rv, av)| *rv -= av);
                    }
                    iters += inner;
                }
                ps.last_iterations = iters;
                SOLVE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                SOLVE_STATS[1].fetch_add(rounds as u64, std::sync::atomic::Ordering::Relaxed);
                SOLVE_STATS[2].fetch_add(iters as u64, std::sync::atomic::Ordering::Relaxed);
                stage_add(8, &mut tt);
                return;
            }
        }
        let apply_precond = |ps: &mut PressureScratch| {
            let mut t = std::time::Instant::now();
            let PressureScratch { r, z, mg, mg_r, mg_z, .. } = ps;
            for y in by0..by1 {
                mg_r[(y - by0) * wl..(y - by0 + 1) * wl].copy_from_slice(&r[y * w + bx0..y * w + bx1]);
            }
            mg.apply(&mg_r[..nl], &mut mg_z[..nl]);
            for y in by0..by1 {
                z[y * w + bx0..y * w + bx1].copy_from_slice(&mg_z[(y - by0) * wl..(y - by0 + 1) * wl]);
            }
            stage_add(9, &mut t);
        };

        apply_precond(ps);
        for i in r0..r1 {
            ps.s[i] = ps.z[i];
        }
        let mut sigma: f64 = det_dot(&ps.z[r0..r1], &ps.r[r0..r1], w);
        let mut iters = 0;
        for it in 0..PRESSURE_MAX_ITERATIONS {
            iters = it + 1;
            // as = A s
            {
                let PressureScratch { adiag, ax, ay, s, unknown, as_, .. } = &mut *ps;
                Self::matvec(adiag, ax, ay, unknown, s, as_, r0, r1, w);
            }
            let denom: f64 = det_dot(&ps.s[r0..r1], &ps.as_[r0..r1], w);
            if denom.abs() < 1e-300 {
                break;
            }
            let alpha = sigma / denom;
            let max_res = {
                let PressureScratch { q, r, s, as_, wt, .. } = &mut *ps;
                q[r0..r1]
                    .par_chunks_mut(w)
                    .zip(r[r0..r1].par_chunks_mut(w))
                    .zip(s[r0..r1].par_chunks(w))
                    .zip(as_[r0..r1].par_chunks(w))
                    .zip(wt[r0..r1].par_chunks(w))
                    .map(|((((qr, rr), sr), ar), wr)| {
                        let mut m = 0.0f64;
                        for k in 0..qr.len() {
                            qr[k] += alpha * sr[k];
                            rr[k] -= alpha * ar[k];
                            m = m.max(rr[k].abs() * wr[k]);
                        }
                        m
                    })
                    .reduce(|| 0.0, f64::max)
            };
            if max_res <= 1.0 {
                break;
            }
            apply_precond(ps);
            let sigma_new: f64 = det_dot(&ps.z[r0..r1], &ps.r[r0..r1], w);
            let beta = sigma_new / sigma;
            {
                let PressureScratch { s, z, .. } = &mut *ps;
                s[r0..r1].par_iter_mut().zip(z[r0..r1].par_iter()).for_each(|(sv, zv)| {
                    *sv = zv + beta * *sv;
                });
            }
            sigma = sigma_new;
        }
        ps.last_iterations = iters;
        stage_add(8, &mut tt);
    }

    /// Całe rozwiązanie ciśnienia na karcie (równanie stanu, składanie,
    /// rozgrzewka, tolerancje, PCG z poprawianiem f64), gdy jest karta z f64,
    /// a obszar niewiadomych duży. Zwraca false, gdy zostaje ścieżka CPU.
    fn solve_pressure_gpu(&mut self, dt: f32, y0: usize, y1: usize) -> bool {
        let (w, h) = (self.width, self.height);
        if std::env::var_os("SBX_GPU_SOLVE_OFF").is_some() {
            return false;
        }
        let Some(gf) = self.gpu.as_ref() else { return false };
        if gf.pressure.is_none() {
            return false;
        }
        let mut tt = std::time::Instant::now();
        // Prostokąt niewiadomych.
        let ps = &self.pressure_scratch;
        let (mut bx0, mut bx1, mut by0, mut by1) = (w, 0usize, y1, y0);
        for y in y0..y1 {
            for x in 0..w {
                if ps.unknown[y * w + x] {
                    bx0 = bx0.min(x);
                    bx1 = bx1.max(x + 1);
                    by0 = by0.min(y);
                    by1 = by1.max(y + 1);
                }
            }
        }
        if bx1 <= bx0 || by1 <= by0 || (bx1 - bx0) * (by1 - by0) < GPU_MIN_CELLS {
            return false;
        }
        let dtd = dt as f64;
        let ya = y0.saturating_sub(2);
        let yb = (y1 + 2).min(h);
        let pamb: Vec<f64> = (-1..=h as isize).map(|r| self.ambient_pressure_row(r)).collect();
        let scale = if ps.gpu_q_fresh && ps.gpu_q_dt > 0.0 { dtd / ps.gpu_q_dt } else { 0.0 };
        let q_range = ps.gpu_q_range;
        let tol_base = PRESSURE_ERROR_PA / (1.4 * crate::simulation::pressure::DEFAULT_AMBIENT_PRESSURE_PA as f64 * dtd);
        let gf = self.gpu.as_mut().unwrap();
        let crate::simulation::gpu_fluid::GpuFluid { transport, pressure, pcg, .. } = &mut **gf;
        let pr = pressure.as_mut().unwrap();
        let ps = &self.pressure_scratch;
        let _ = ps;
        stage_add(7, &mut tt);
        pr.assemble(transport, pcg, w, h, y0, y1, ya, yb, dt, heat::CELL_SIZE_M, &pamb, self.world_boundary == WorldBoundary::Sealed, &self.pressure_solved, conv_enabled());
        stage_add(6, &mut tt);
        // Tempo zbieżności MG-PCG na karcie ≈ 0,3/iterację; runda f32 nie
        // zejdzie poniżej ~3e-7 względnie (precyzja) — dalsze iteracje w tej
        // rundzie nic nie dają, resztę robi następna runda poprawiania f64.
        static TUNE: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
        // Ciągły PCG w f64 (domyślnie): bez podłogi f32, kolejne partie krótkie.
        let cg = std::env::var_os("SBX_GPU_ROUNDS").is_none();
        let (rate0, f32_floor) = *TUNE.get_or_init(|| {
            let e = |n: &str, d: f64| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            if cg {
                (e("SBX_GPU_RATE", GPU_CG_RATE), e("SBX_F32_FLOOR", 1e-12))
            } else {
                (e("SBX_GPU_RATE", GPU_RESIDENT_RATE), e("SBX_F32_FLOOR", F32_ROUND_FLOOR))
            }
        });
        let mut rate = rate0;
        let mut prev: Option<(f64, usize)> = None;
        let res = pr.solve(transport, pcg, w, h, y0, y1, ya, yb, dt, heat::CELL_SIZE_M, (bx0, by0, bx1 - bx0, by1 - by0), q_range, scale, tol_base, |round, max_r| {
            if round >= GPU_MAX_OUTER || max_r <= 1.0 {
                return None;
            }
            if let Some((r_before, it)) = prev {
                rate = (max_r / r_before).powf(1.0 / it as f64).clamp(0.2, 0.9);
            }
            let ratio = (0.5 / max_r).clamp(f32_floor, 1.0);
            static CAPS: std::sync::OnceLock<(f64, f64, f64)> = std::sync::OnceLock::new();
            let (cap0, cap, min_n) = *CAPS.get_or_init(|| {
                let e = |n: &str, d: f64| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
                (e("SBX_R0_MAX", if cg { 32.0 } else { 24.0 }), e("SBX_RN_MAX", 24.0), e("SBX_MIN_IT_N", if cg { GPU_CG_MIN_ITERS_LATER } else { GPU_MIN_ITERS_LATER }))
            });
            let min_it = if round == 0 { 2.0 } else { min_n };
            let inner = (ratio.ln() / rate.ln()).ceil().clamp(min_it, if round == 0 { cap0 } else { cap }) as usize;
            if std::env::var_os("SBX_TRACE_PCG").is_some() {
                eprintln!("pcg round {round} wmax {max_r:.3e} rate {rate:.3} inner {inner}");
            }
            prev = Some((max_r, inner));
            Some(inner)
        });
        let ps = &mut self.pressure_scratch;
        // q zostaje na karcie (korekcja i transport też tam); poprawka na CPU
        // jest nieaktualna — rozgrzewka CPU wyłączona.
        ps.q_dt = 0.0;
        ps.gpu_q_range = (y0 * w, y1 * w);
        ps.gpu_q_dt = dtd;
        ps.gpu_q_fresh = true;
        ps.gpu_corrected = Some(res.max_vel);
        ps.last_iterations = res.iterations;
        SOLVE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        SOLVE_STATS[1].fetch_add(res.rounds as u64, std::sync::atomic::Ordering::Relaxed);
        SOLVE_STATS[2].fetch_add(res.iterations as u64, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Kontrola: człon konwekcyjny na karcie wobec CPU na tym samym stanie
    /// (SBX_CHECK_CONV; stan siatki bez zmian).
    fn check_gpu_convective(&mut self, dt: f32, y0: usize, y1: usize, ya: usize, yb: usize) {
        let (w, h) = (self.width, self.height);
        let (fu0, fv0) = (self.face_u.clone(), self.face_v.clone());
        let nut0 = self.pressure_scratch.nu_t.clone();
        {
            let g = self.gpu.as_mut().unwrap();
            g.transport.read_velocity(w, h, y0, y1, &mut self.face_u, &mut self.face_v, &mut self.pressure_scratch.nu_t);
        }
        // Prędkości po etapie prędkości (u*) — wejście dla obu wersji.
        let (us, vs) = (self.face_u.clone(), self.face_v.clone());
        self.apply_convective_acceleration(dt, y0, y1);
        let (cu, cv) = (self.face_u.clone(), self.face_v.clone());
        let (cfu, cfv) = (self.pressure_scratch.f_u.clone(), self.pressure_scratch.f_v.clone());
        let pamb: Vec<f64> = (-1..=h as isize).map(|r| self.ambient_pressure_row(r)).collect();
        let gf = self.gpu.as_mut().unwrap();
        let crate::simulation::gpu_fluid::GpuFluid { transport, pressure, pcg, .. } = &mut **gf;
        let pr = pressure.as_mut().unwrap();
        pr.assemble(transport, pcg, w, h, y0, y1, ya, yb, dt, heat::CELL_SIZE_M, &pamb, self.world_boundary == WorldBoundary::Sealed, &self.pressure_solved, true);
        let nf = (w + 1) * h + w * (h + 1);
        let gff = pr.download_ffac(transport, nf);
        let (mut gu, mut gv, mut gn) = (vec![0.0f32; (w + 1) * h], vec![0.0f32; w * (h + 1)], vec![0.0f32; w * h]);
        transport.read_velocity(w, h, y0, y1, &mut gu, &mut gv, &mut gn);
        // Karta ma teraz u*' — etap prędkości trzeba by powtórzyć; tu tylko
        // porównanie (wynik kroku w trybie kontroli nie jest używany dalej).
        let mut worst = (0.0f32, 0usize, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut worst_f = (0.0f32, 0usize, 0.0f32, 0.0f32);
        let (mut su, mut sd) = (0.0f64, 0.0f64);
        for k in 0..nf {
            let (c, g, u0) = if k < cu.len() { (cu[k], gu[k], us[k]) } else { (cv[k - cu.len()], gv[k - cu.len()], vs[k - cu.len()]) };
            let (cf, gf_) = if k < cfu.len() { (cfu[k], gff[k]) } else { (cfv[k - cfu.len()], gff[k]) };
            let d = (c - g).abs();
            su += (c as f64).powi(2);
            sd += (d as f64).powi(2);
            if d > worst.0 {
                worst = (d, k, c, g, u0, 0.0);
            }
            if (cf - gf_).abs() > worst_f.0 {
                worst_f = ((cf - gf_).abs(), k, cf, gf_);
            }
        }
        eprintln!("conv check: rms rel {:.2e}; worst u at face {} cpu {} gpu {} (u* {}); worst f at face {} cpu {} gpu {}", (sd / su.max(1e-30)).sqrt(), worst.1, worst.2, worst.3, worst.4, worst_f.1, worst_f.2, worst_f.3);
        let _ = (fu0, fv0, nut0);
    }

    /// Kontrola: równanie stanu i składanie układu na GPU wobec CPU (te same
    /// dane wejściowe), największe różnice na stderr.
    fn check_gpu_assembly(&mut self, dt: f32, y0: usize, y1: usize) {
        let (w, h) = (self.width, self.height);
        let ya = y0.saturating_sub(2);
        let yb = (y1 + 2).min(h);
        let pamb: Vec<f64> = (-1..=h as isize).map(|r| self.ambient_pressure_row(r)).collect();
        let Some(gf) = self.gpu.as_mut() else { return };
        let crate::simulation::gpu_fluid::GpuFluid { transport, pressure, pcg, .. } = &mut **gf;
        let Some(pr) = pressure.as_mut() else { return };
        let ps = &self.pressure_scratch;
        let _ = ps;
        pr.assemble(transport, pcg, w, h, y0, y1, ya, yb, dt, heat::CELL_SIZE_M, &pamb, self.world_boundary == WorldBoundary::Sealed, &self.pressure_solved, conv_enabled());
        let (pst, rho, a) = pr.download(transport);
        let n = w * h;
        let ps = &self.pressure_scratch;
        let mut worst = [(0.0f64, 0usize); 6];
        for y in ya..yb {
            for x in 0..w {
                let i = y * w + x;
                let rel = |c: f64, g: f64| (c - g).abs() / c.abs().max(1e-30);
                let vals = [
                    if self.open_gas_scratch[i] { rel(ps.p_star[i], pst[i]) } else { 0.0 },
                    if self.open_gas_scratch[i] { rel(ps.rho_tot[i] as f64, rho[i] as f64) } else { 0.0 },
                    if y >= y0 && y < y1 { rel(ps.adiag[i], a[i]) } else { 0.0 },
                    if y >= y0 && y < y1 { rel(ps.ax[i], a[n + i]) } else { 0.0 },
                    if y >= y0 && y < y1 { rel(ps.ay[i], a[2 * n + i]) } else { 0.0 },
                    if y >= y0 && y < y1 { (ps.r[i] - a[3 * n + i]).abs() } else { 0.0 },
                ];
                for (k, v) in vals.into_iter().enumerate() {
                    if v > worst[k].0 {
                        worst[k] = (v, i);
                    }
                }
            }
        }
        let names = ["p*", "rho", "diag", "ax", "ay", "b(abs)"];
        let msg: Vec<String> = worst.iter().zip(names).map(|((v, i), nm)| format!("{nm} {v:.2e}@({},{})", i % w, i / w)).collect();
        eprintln!("asm check: {}", msg.join("  "));
    }

    /// out = A·src w wierszach [r0, r1) (5-punktowy, symetryczny).
    #[allow(clippy::too_many_arguments)]
    fn matvec(adiag: &[f64], ax: &[f64], ay: &[f64], unk: &[bool], src: &[f64], out: &mut [f64], r0: usize, r1: usize, w: usize) {
        out[r0..r1].par_iter_mut().enumerate().for_each(|(k, out)| {
            let i = r0 + k;
            if !unk[i] {
                *out = 0.0;
                return;
            }
            let x = i % w;
            let mut v = adiag[i] * src[i];
            if x + 1 < w {
                v += ax[i] * src[i + 1];
            }
            if x > 0 {
                v += ax[i - 1] * src[i - 1];
            }
            if i + w < r1 {
                v += ay[i] * src[i + w];
            }
            if i >= r0 + w {
                v += ay[i - w] * src[i - w];
            }
            *out = v;
        });
    }

    /// Ciśnienie po rozwiązaniu (niewiadome: p*+q, reszta: warunek brzegowy).
    #[inline]
    fn solved_pressure(&self, side: Side) -> f64 {
        match side {
            Side::Cell(i) if self.pressure_scratch.unknown[i] => {
                self.pressure_scratch.p_star[i] + self.pressure_scratch.q[i]
            }
            other => self.fixed_pressure(other),
        }
    }

    // ── 4. Korekcja prędkości ────────────────────────────────────────────

    fn correct_face_velocities(&mut self, dt: f32, y0: usize, y1: usize) {
        let w = self.width;
        let h = self.height;
        let dx = heat::CELL_SIZE_M as f64;
        let dtd = dt as f64;
        // Poprawki liczone równolegle po wierszach (tylko odczyt), potem
        // zapis — każda ścianka zależy wyłącznie od ciśnień swoich komórek.
        let this = &*self;
        let du: Vec<(usize, f32)> = (y0..y1)
            .into_par_iter()
            .flat_map_iter(|y| {
                (0..=w).filter_map(move |x| {
                    if !Self::u_face_active(&this.process_mask, w, x, y) || !Self::u_face_open(GasMask::new(&this.open_gas_scratch, this.world_boundary), w, x, y) {
                        return None;
                    }
                    let left = if x == 0 { Side::Outside(y as isize) } else { Side::Cell(y * w + x - 1) };
                    let right = if x == w { Side::Outside(y as isize) } else { Side::Cell(y * w + x) };
                    let pl = this.solved_pressure(left);
                    let pr = this.solved_pressure(right);
                    let rho = this.u_face_rho(x, y).max(1e-6) as f64 * this.conv_f_u(x, y) as f64;
                    Some((this.u_idx(x, y), (dtd / (rho * dx) * (pr - pl)) as f32))
                })
            })
            .collect();
        let dv: Vec<(usize, f32)> = (y0..(y1 + 1).min(h + 1))
            .into_par_iter()
            .flat_map_iter(|y| {
                (0..w).filter_map(move |x| {
                    if !Self::v_face_active(&this.process_mask, w, h, x, y) || !Self::v_face_open(GasMask::new(&this.open_gas_scratch, this.world_boundary), w, h, x, y) {
                        return None;
                    }
                    let up = if y == 0 { Side::Outside(-1) } else { Side::Cell((y - 1) * w + x) };
                    let down = if y == h { Side::Outside(h as isize) } else { Side::Cell(y * w + x) };
                    let pu = this.solved_pressure(up);
                    let pd = this.solved_pressure(down);
                    let rho = this.v_face_rho(x, y).max(1e-6) as f64 * this.conv_f_v(x, y) as f64;
                    Some((this.v_idx(x, y), (dtd / (rho * dx) * (pd - pu)) as f32))
                })
            })
            .collect();
        for (fi, d) in du {
            self.face_u[fi] -= d;
        }
        for (fi, d) in dv {
            self.face_v[fi] -= d;
        }
    }

    // ── 5. Konserwatywny transport ───────────────────────────────────────

    #[inline]
    fn side_value(state: &[Q], amb: &[Q], side: Side) -> Option<Q> {
        match side {
            Side::Cell(i) => Some(state[i]),
            Side::Outside(row) => Some(amb[(row + 1) as usize]),
            Side::Closed => None,
        }
    }

    /// Strumień MUSCL przez ściankę: `a` przed, `b` za ścianką (w kierunku
    /// dodatniej prędkości), `aa`/`bb` dalsi sąsiedzi do nachylenia.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn muscl_flux(state: &[Q], amb: &[Q], aa: Side, a: Side, b: Side, bb: Side, vel: f32, cfl: f32, present: &[bool; NQ]) -> Q {
        let mut out = [0.0f32; NQ];
        if vel == 0.0 {
            return out;
        }
        let (donor, up, down) = if vel > 0.0 { (a, aa, b) } else { (b, bb, a) };
        let Some(qd) = Self::side_value(state, amb, donor) else {
            return out;
        };
        let qu = Self::side_value(state, amb, up);
        let qn = Self::side_value(state, amb, down);
        let f = 0.5 * (1.0 - cfl.abs().min(1.0));
        for k in 0..NQ {
            if !present[k] {
                continue;
            }
            let slope = match (qu, qn) {
                (Some(u), Some(n)) => minmod(qd[k] - u[k], n[k] - qd[k]),
                _ => 0.0,
            };
            out[k] = vel * (qd[k] + f * slope);
        }
        out
    }

    fn transport_conserved(&mut self, dt: f32, y0: usize, y1: usize, ya: usize, yb: usize) {
        let w = self.width;
        let h = self.height;
        let dx = heat::CELL_SIZE_M;

        let gpu_path = (yb - ya) * w >= GPU_MIN_CELLS && self.gpu.is_some();
        // Stan zachowawczy Q = [ρₖ…, E] dla wierszy z halo (CPU; na GPU E
        // liczy karta z gęstości i T).
        if !gpu_path {
            let gas = &self.gas;
            let temperature = &self.temperature;
            let open = &self.open_gas_scratch;
            self.pressure_scratch.state[ya * w..yb * w]
                .par_iter_mut()
                .enumerate()
                .for_each(|(k, q)| {
                    let i = ya * w + k;
                    if open[i] {
                        q[..NS].copy_from_slice(&gas[i]);
                        q[NS] = species::internal_energy(&gas[i], temperature[i] as f64) as f32;
                    } else {
                        *q = [0.0; NQ];
                    }
                });
        }
        // Atmosfera poza światem, per wiersz -1..=h.
        let amb: Vec<Q> = (-1..=h as isize)
            .map(|row| {
                let g = self.ambient_gas_row(row);
                let mut q = [0.0f32; NQ];
                q[..NS].copy_from_slice(&g);
                q[NS] = species::internal_energy(&g, AMBIENT_TEMPERATURE as f64) as f32;
                q
            })
            .collect();

        // Podkroki wg CFL.
        let (pm, og, fu_all, fv_all) = (&self.process_mask, GasMask::new(&self.open_gas_scratch, self.world_boundary), &self.face_u, &self.face_v);
        let cpu_max = || {
        let max_u = (y0..y1)
            .into_par_iter()
            .map(|y| {
                (0..=w)
                    .filter(|&x| Self::u_face_active(pm, w, x, y) && Self::u_face_open(og, w, x, y))
                    .map(|x| fu_all[y * (w + 1) + x].abs())
                    .fold(0.0f32, f32::max)
            })
            .reduce(|| 0.0, f32::max);
        let max_v = (y0..(y1 + 1).min(h + 1))
            .into_par_iter()
            .map(|y| {
                (0..w)
                    .filter(|&x| Self::v_face_active(pm, w, h, x, y) && Self::v_face_open(og, w, h, x, y))
                    .map(|x| fv_all[y * w + x].abs())
                    .fold(0.0f32, f32::max)
            })
            .reduce(|| 0.0, f32::max);
        max_u.max(max_v)
        };
        // Na GPU największą prędkość po korekcie podaje karta.
        let max_vel = self.pressure_scratch.gpu_corrected.unwrap_or_else(cpu_max);
        // Transport z jednakowymi podkrokami dla wszystkich ścianek (CFL ≤
        // TRANSPORT_CFL). Próby wielotempowe (wolne ścianki raz na krok,
        // szybkie w podkrokach) zachowywały masę, ale strumień wolnej ścianki
        // liczony z gęstości z początku kroku, przy zmieniającej się zawartości
        // dawcy, gromadził gaz — lokalnie kilkakrotne ciśnienie.
        let cfl_total = max_vel * dt / dx;
        let n_sub = ((cfl_total / TRANSPORT_CFL).ceil() as usize).clamp(1, MAX_TRANSPORT_SUBSTEPS);
        let dts = dt / n_sub as f32;
        SOLVE_STATS_T[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        SOLVE_STATS_T[1].fetch_add(n_sub as u64, std::sync::atomic::Ordering::Relaxed);
        let ratio = dts / dx;

        let ys = ya;
        let ye = yb;
        // Gatunki obecne gdziekolwiek w obszarze (łącznie z atmosferą za
        // brzegiem) — pozostałe pomijamy w strumieniach (zawsze zero).
        let (gas_all, open_all) = (&self.gas, &self.open_gas_scratch);
        let mut present = (ys..ye)
            .into_par_iter()
            .map(|y| {
                let mut pr = [false; NQ];
                for x in 0..w {
                    let i = y * w + x;
                    if !open_all[i] {
                        continue;
                    }
                    for k in 0..NS {
                        pr[k] |= gas_all[i][k] != 0.0;
                    }
                }
                pr
            })
            .reduce(|| [false; NQ], |mut a, b| {
                for k in 0..NQ {
                    a[k] |= b[k];
                }
                a
            });
        present[NS] = true;
        for q in &amb {
            for k in 0..NS {
                if q[k] != 0.0 {
                    present[k] = true;
                }
            }
        }

        // Ścieżka GPU: podkroki, praca ciśnienia, powrót do (ρₖ, T) i dyfuzja
        // gatunków na karcie (ten sam schemat), wynik wprost do siatki.
        if gpu_path {
            // Przewodzenie następnego podkroku na karcie, zaraz po transporcie
            // (z wymianą z bryłami jak w `step_heat_conduction`).
            let gpu_heat = gpu_heat_enabled() && self.heat_ahead_allowed;
            let heat_check = gpu_heat && std::env::var_os("SBX_CHECK_HEAT").is_some();
            if gpu_heat {
                self.body_temps_to_grid();
            }
            let heat_rec = if gpu_heat { self.gpu_heat_records() } else { Vec::new() };
            let gpu_solved = self.pressure_scratch.gpu_corrected.is_some();
            if !gpu_solved {
                self.compute_expansion(ys, ye);
            }
            let mut cell = std::mem::take(&mut self.pressure_scratch.gpu_cell);
            let ps = &self.pressure_scratch;
            let (gas, temperature, og, pm) = (&self.gas, &self.temperature, &self.open_gas_scratch, &self.process_mask);
            if cell.len() != w * h {
                // Bez etapu prędkości na karcie w tym podkroku — zbuduj.
                cell.resize(w * h, [0.0; 4]);
                cell.par_iter_mut().enumerate().for_each(|(i, c)| *c = [ps.phi_old[i], ps.phi[i], og[i] as u8 as f32, pm[i] as u8 as f32]);
            }
            let aux: Vec<[f32; 4]> = if gpu_solved {
                Vec::new()
            } else {
                (0..w * h)
                    .into_par_iter()
                    .map(|i| {
                        let p_new = if ps.unknown[i] { ps.p_star[i] + ps.q[i] } else { ps.p_star[i] };
                        let e = ps.expansion[i];
                        [p_new as f32, ps.nu_t[i], e.density, e.energy]
                    })
                    .collect()
            };
            let amb_flat: Vec<f32> = amb.iter().flat_map(|q| q.iter().copied()).collect();
            let present_mask = present.iter().enumerate().fold(0u32, |m, (k, &on)| if on { m | (1 << k) } else { m });
            let inp = crate::simulation::gpu_transport::TransportInput {
                gas,
                temperature,
                open: og,
                aux: (!gpu_solved).then_some(&aux[..]),
                dt,
                d_max: 0.2 * dx * dx / dt,
                dx,
                w,
                h,
                ys,
                ye,
                cell: &cell,
                fu: &[],
                fv: &[],
                amb: &amb_flat,
                n_sub,
                ratio,
                present: present_mask,
                heat: gpu_heat.then_some(&heat_rec[..]),
                t_amb: AMBIENT_TEMPERATURE,
                sealed: self.world_boundary == WorldBoundary::Sealed,
                heat_check,
            };
            let mut t = std::time::Instant::now();
            // Ścianki poprawione na karcie wracają razem z wynikiem transportu
            // (wprost do face_u/face_v — `inp` ich wtedy nie pożycza).
            let mut fu_new = std::mem::take(&mut self.face_u);
            let mut fv_new = std::mem::take(&mut self.face_v);
            // ν_t z etapu prędkości wraca razem z wynikiem (gdy nie był
            // doczytany wcześniej).
            let mut nu_t = std::mem::take(&mut self.pressure_scratch.nu_t);
            let want_nut = std::mem::take(&mut self.pressure_scratch.faces_on_gpu);
            {
                let tr = &mut self.gpu.as_mut().unwrap().transport;
                if gpu_solved {
                    tr.submit(&inp, true, want_nut);
                } else {
                    let inp = crate::simulation::gpu_transport::TransportInput { fu: &fu_new, fv: &fv_new, ..inp };
                    tr.submit(&inp, false, want_nut);
                }
            }
            // Zapis jak na CPU (komórki otwarte ⇒ przetwarzane, w wierszach)
            // wprost ze zmapowanego bufora odczytu.
            let ps = &self.pressure_scratch;
            let og = &self.open_gas_scratch;
            let rows = ys * w..ye * w;
            const NOUT: usize = crate::simulation::gpu_transport::NO;
            let (gas, temperature, pressure, phi_prev, peak, solved) = (&mut self.gas, &mut self.temperature, &mut self.pressure, &mut self.phi_prev, &mut self.pressure_peak, &mut self.pressure_solved);
            let faces_out = gpu_solved.then_some((&mut fu_new[..], &mut fv_new[..]));
            let nut_out = want_nut.then_some((&mut nu_t[..], y0, y1));
            let mut t_heat = if gpu_heat { vec![0.0f32; w * h] } else { Vec::new() };
            let heat_out = gpu_heat.then_some(&mut t_heat[..]);
            self.gpu.as_mut().unwrap().transport.finish(og, ys, ye, faces_out, nut_out, heat_out, |out| {
                gas[rows.clone()]
                    .par_chunks_mut(w)
                    .zip(temperature[rows.clone()].par_chunks_mut(w))
                    .zip(pressure[rows.clone()].par_chunks_mut(w))
                    .zip(phi_prev[rows.clone()].par_chunks_mut(w))
                    .zip(peak[rows.clone()].par_chunks_mut(w))
                    .zip(solved[rows].par_chunks_mut(w))
                    .enumerate()
                    .for_each(|(ly, (((((g_row, t_row), p_row), phi_row), peak_row), solved_row))| {
                        let y = ys + ly;
                        for x in 0..w {
                            let i = y * w + x;
                            if !og[i] {
                                continue;
                            }
                            let o = &out[i * NOUT..(i + 1) * NOUT];
                            g_row[x].copy_from_slice(&o[..NS]);
                            t_row[x] = o[NS];
                            p_row[x] = o[NS + 1];
                            phi_row[x] = ps.phi[i];
                            let p_solved = o[NS + 2];
                            peak_row[x] = peak_row[x].max(p_solved);
                            solved_row[x] = if ps.unknown[i] { p_solved } else { o[NS + 1] };
                        }
                    });
            });
            self.pressure_scratch.nu_t = nu_t;
            self.face_u = fu_new;
            self.face_v = fv_new;
            if gpu_heat {
                if heat_check {
                    // Kontrola: CPU liczy przewodzenie na tym samym stanie.
                    self.step_heat_conduction(dt);
                    let mut worst = (0.0f32, 0usize);
                    for i in ys * w..ye * w {
                        if self.process_mask[i] {
                            let d = (self.temperature[i] - t_heat[i]).abs();
                            if d > worst.0 {
                                worst = (d, i);
                            }
                        }
                    }
                    let (d, i) = worst;
                    eprintln!("heat check: max |ΔT| {d:.3e} K at ({},{}) T {:.2} gpu {:.2}", i % w, i / w, self.temperature[i], t_heat[i]);
                } else {
                    self.temperature[ys * w..ye * w].copy_from_slice(&t_heat[ys * w..ye * w]);
                    self.grid_temps_to_bodies();
                }
                self.heat_done_ahead = true;
            }
            stage_add(9, &mut t);
            self.pressure_scratch.diffused_on_gpu = true;
            self.pressure_scratch.gpu_cell = cell;
            return;
        }
        self.compute_expansion(ys, ye);
        let mut flux_u = std::mem::take(&mut self.pressure_scratch.flux_u);
        let mut flux_v = std::mem::take(&mut self.pressure_scratch.flux_v);
        flux_u.resize((w + 1) * h, [0.0; NQ]);
        flux_v.resize(w * (h + 1), [0.0; NQ]);
        for sub in 0..n_sub {
            let _ = sub;
            let (rs, re, xa, xb) = (ys, ye, 0, w);
            // Stan fizyczny (na objętość otwartą) do strumieni MUSCL.
            {
                let ps = &mut self.pressure_scratch;
                // Gęstość fizyczna w objętości zajmowanej na początku kroku
                // (φ sprzed ruchu brył), w stanie rozprężonym do ciśnienia z
                // rozwiązania — w tym stanie gaz przechodzi przez ściankę.
                let (state_ref, phi_ref, expansion) = (&ps.state, &ps.phi_old, &ps.expansion);
                ps.phys[rs * w..re * w].par_iter_mut().enumerate().for_each(|(k, out)| {
                    let i = rs * w + k;
                    let x = i % w;
                    if x < xa || x >= xb {
                        return;
                    }
                    let f = phi_ref[i].max(PHI_MIN);
                    let e = expansion[i];
                    for q in 0..NS {
                        out[q] = state_ref[i][q] * e.density / f;
                    }
                    out[NS] = state_ref[i][NS] * e.energy / f;
                });
            }
            let state = &self.pressure_scratch.state;
            let phys = &self.pressure_scratch.phys;
            let phi = &self.pressure_scratch.phi;
            let open = GasMask::new(&self.open_gas_scratch, self.world_boundary);
            let pm = &self.process_mask;
            let fu = &self.face_u;
            let fv = &self.face_v;
            let amb_ref = &amb;
            let present_ref = &present;
            let cell = |x: isize, y: isize| -> Side {
                let outside = x < 0 || x >= w as isize || y < 0 || y >= h as isize;
                if outside && open.sealed {
                    Side::Closed
                } else if x < 0 || x >= w as isize {
                    if y >= 0 && y < h as isize { Side::Outside(y) } else { Side::Closed }
                } else if y < 0 {
                    Side::Outside(-1)
                } else if y >= h as isize {
                    Side::Outside(h as isize)
                } else {
                    let i = y as usize * w + x as usize;
                    if open[i] { Side::Cell(i) } else { Side::Closed }
                }
            };
            // Strumienie przez każdą ściankę liczone RAZ (wiersze ys..ye).
            flux_u[rs * (w + 1)..re * (w + 1)]
                .par_chunks_mut(w + 1)
                .enumerate()
                .for_each(|(ly, row)| {
                    let y = rs + ly;
                    for (x, out) in row.iter_mut().enumerate().take(xb + 1).skip(xa) {
                        if !Self::u_face_active(pm, w, x, y) || !Self::u_face_open(open, w, x, y) {
                            *out = [0.0; NQ];
                            continue;
                        }
                        let vel = fu[y * (w + 1) + x];

                        let (xi, yi) = (x as isize, y as isize);
                        let a = Self::u_aperture(phi, w, x, y);
                        let cfl = vel * ratio;
                        *out = Self::muscl_flux(
                            phys, amb_ref,
                            cell(xi - 2, yi), cell(xi - 1, yi), cell(xi, yi), cell(xi + 1, yi),
                            vel, cfl, present_ref,
                        );
                        if a != 1.0 {
                            for v in out.iter_mut() {
                                *v *= a;
                            }
                        }
                    }
                });
            flux_v[rs * w..(re + 1).min(h + 1) * w]
                .par_chunks_mut(w)
                .enumerate()
                .for_each(|(ly, row)| {
                    let y = rs + ly;
                    for (x, out) in row.iter_mut().enumerate().take(xb).skip(xa) {
                        if !Self::v_face_active(pm, w, h, x, y) || !Self::v_face_open(open, w, h, x, y) {
                            *out = [0.0; NQ];
                            continue;
                        }
                        let vel = fv[y * w + x];

                        let (xi, yi) = (x as isize, y as isize);
                        let a = Self::v_aperture(phi, w, h, x, y);
                        let cfl = vel * ratio;
                        *out = Self::muscl_flux(
                            phys, amb_ref,
                            cell(xi, yi - 2), cell(xi, yi - 1), cell(xi, yi), cell(xi, yi + 1),
                            vel, cfl, present_ref,
                        );
                        if a != 1.0 {
                            for v in out.iter_mut() {
                                *v *= a;
                            }
                        }
                    }
                });
            let (fuv, fvv) = (&flux_u, &flux_v);
            // Ogranicznik dodatniości (zachowuje masę): wypływ z dawcy nie
            // większy niż jego zawartość — przy silnej ekspansji komórka
            // oddaje gaz wszystkimi ściankami naraz, a limit CFL pojedynczej
            // ścianki tego nie gwarantuje.
            {
                let mut lim = std::mem::take(&mut self.pressure_scratch.lim);
                lim[rs * w..re * w].par_chunks_mut(w).enumerate().for_each(|(ly, row)| {
                    let y = rs + ly;
                    for (x, l) in row.iter_mut().enumerate().take(xb).skip(xa) {
                        let i = y * w + x;
                        *l = [1.0; NQ];
                        if !open[i] {
                            continue;
                        }
                        let fl = &fuv[y * (w + 1) + x];
                        let fr = &fuv[y * (w + 1) + x + 1];
                        let fup = &fvv[y * w + x];
                        let fdn = &fvv[(y + 1) * w + x];
                        for k in 0..NQ {
                            if !present_ref[k] {
                                continue;
                            }
                            let out = ratio * (fr[k].max(0.0) + (-fl[k]).max(0.0) + fdn[k].max(0.0) + (-fup[k]).max(0.0));
                            if out > state[i][k] && out > 0.0 {
                                l[k] = (state[i][k] / out).max(0.0);
                            }
                        }
                    }
                });
                self.pressure_scratch.lim = lim;
            }
            let lim = &self.pressure_scratch.lim;
            self.pressure_scratch.state_new[rs * w..re * w]
                .par_chunks_mut(w)
                .enumerate()
                .for_each(|(ly, row)| {
                    let y = rs + ly;
                    for (x, out) in row.iter_mut().enumerate().take(xb).skip(xa) {
                        let i = y * w + x;
                        *out = state[i];
                        if !open[i] {
                            continue;
                        }
                        let fl = &fuv[y * (w + 1) + x];
                        let fr = &fuv[y * (w + 1) + x + 1];
                        let fup = &fvv[y * w + x];
                        let fdn = &fvv[(y + 1) * w + x];
                        // Skala strumienia = ogranicznik jego dawcy (strona
                        // pod prąd); poza światem — atmosfera, bez limitu.
                        let lim_at = |xx: isize, yy: isize, k: usize| -> f32 {
                            if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                                1.0
                            } else {
                                lim[yy as usize * w + xx as usize][k]
                            }
                        };
                        let (xi, yi) = (x as isize, y as isize);
                        for k in 0..NQ {
                            if !present_ref[k] {
                                continue;
                            }
                            let sl = fl[k] * if fl[k] > 0.0 { lim_at(xi - 1, yi, k) } else { lim[i][k] };
                            let sr = fr[k] * if fr[k] > 0.0 { lim[i][k] } else { lim_at(xi + 1, yi, k) };
                            let su = fup[k] * if fup[k] > 0.0 { lim_at(xi, yi - 1, k) } else { lim[i][k] };
                            let sd = fdn[k] * if fdn[k] > 0.0 { lim[i][k] } else { lim_at(xi, yi + 1, k) };
                            out[k] -= ratio * (sr - sl + sd - su);
                            if out[k] < 0.0 {
                                // Tylko zaokrąglenia (ogranicznik gwarantuje ≥ 0).
                                out[k] = 0.0;
                            }
                        }
                    }
                });
            let ps = &mut self.pressure_scratch;
            let (st, stn) = (&mut ps.state, &ps.state_new);
            for y in rs..re {
                st[y * w + xa..y * w + xb].copy_from_slice(&stn[y * w + xa..y * w + xb]);
            }
        }
        self.pressure_scratch.flux_u = flux_u;
        self.pressure_scratch.flux_v = flux_v;

        // Praca ciśnienia −p·∇·u·dt, powrót do (ρₖ, T), zapis ciśnienia.
        let ps = &self.pressure_scratch;
        let fu = &self.face_u;
        let fv = &self.face_v;
        let open = &self.open_gas_scratch;
        let pm = &self.process_mask;
        // Zapisujemy tylko komórki przetwarzane — uśpiony gaz zostaje
        // bit-identyczny (bez dryfu z zaokrągleń energii).
        let touched = |x: usize, y: usize| -> bool { pm[y * w + x] };
        let mut new_t = vec![0.0f32; (ye - ys) * w];
        let mut new_gas = vec![species::NO_GAS; (ye - ys) * w];
        let mut new_p = vec![0.0f32; (ye - ys) * w];
        new_t
            .par_chunks_mut(w)
            .zip(new_gas.par_chunks_mut(w))
            .zip(new_p.par_chunks_mut(w))
            .enumerate()
            .for_each(|(ly, ((trow, grow), prow))| {
                let y = ys + ly;
                for x in 0..w {
                    let i = y * w + x;
                    if !open[i] || !touched(x, y) {
                        continue;
                    }
                    let q = &ps.state[i];
                    let mut g = species::NO_GAS;
                    g.copy_from_slice(&q[..NS]);
                    let phi = &ps.phi;
                    let face_vel = |active: bool, v: f32, a: f32| if active { v * a } else { 0.0 };
                    let ul = face_vel(Self::u_face_active(pm, w, x, y), fu[y * (w + 1) + x], Self::u_aperture(phi, w, x, y));
                    let ur = face_vel(Self::u_face_active(pm, w, x + 1, y), fu[y * (w + 1) + x + 1], Self::u_aperture(phi, w, x + 1, y));
                    let vu = face_vel(Self::v_face_active(pm, w, h, x, y), fv[y * w + x], Self::v_aperture(phi, w, h, x, y));
                    let vd = face_vel(Self::v_face_active(pm, w, h, x, y + 1), fv[(y + 1) * w + x], Self::v_aperture(phi, w, h, x, y + 1));
                    let div = ((ur - ul + vd - vu) / dx) as f64 + (phi[i] - ps.phi_old[i]) as f64 / dt as f64;
                    let p_new = if ps.unknown[i] { ps.p_star[i] + ps.q[i] } else { ps.p_star[i] };
                    let e = q[NS] as f64 - p_new * div * dt as f64;
                    let t = species::temperature_from_energy(&g, e).max(1.0);
                    grow[x] = g;
                    trow[x] = t as f32;
                    prow[x] = (species::pressure(&g, t) / phi[i].max(PHI_MIN) as f64) as f32;
                }
            });
        // Zapis (równolegle po wierszach). Szczyt ciśnienia (kumulowany do
        // odczytu przez `step_destruction`) = ciśnienie z rozwiązania implicit
        // — nie p* (źródła dodane "przy stałej objętości" dałyby sztuczny
        // skok) ani ciśnienie z równania stanu po transporcie (przejściowe
        // przestrzelenie linearyzacji). Detonacje zapisują swój szczyt same.
        let ps = &self.pressure_scratch;
        let og = &self.open_gas_scratch;
        let pm = &self.process_mask;
        let rows = ys * w..ye * w;
        self.gas[rows.clone()]
            .par_chunks_mut(w)
            .zip(self.temperature[rows.clone()].par_chunks_mut(w))
            .zip(self.pressure[rows.clone()].par_chunks_mut(w))
            .zip(self.phi_prev[rows.clone()].par_chunks_mut(w))
            .zip(self.pressure_peak[rows.clone()].par_chunks_mut(w))
            .zip(self.pressure_solved[rows].par_chunks_mut(w))
            .enumerate()
            .for_each(|(ly, (((((g_row, t_row), p_row), phi_row), peak_row), solved_row))| {
                let y = ys + ly;
                for x in 0..w {
                    let i = y * w + x;
                    if !(og[i] && pm[i]) {
                        continue;
                    }
                    let k = ly * w + x;
                    g_row[x] = new_gas[k];
                    t_row[x] = new_t[k];
                    p_row[x] = new_p[k];
                    // Gaz zajmuje teraz geometrię po ruchu brył.
                    phi_row[x] = ps.phi[i];
                    let p_solved = if ps.unknown[i] { ps.p_star[i] + ps.q[i] } else { ps.p_star[i] };
                    peak_row[x] = peak_row[x].max(p_solved as f32);
                    solved_row[x] = if ps.unknown[i] { p_solved as f32 } else { new_p[k] };
                }
            });
    }

    // ── 6. Dyfuzja gatunków ──────────────────────────────────────────────

    fn diffuse_species(&mut self, dt: f32, y0: usize, y1: usize, ya: usize, yb: usize) {
        let w = self.width;
        let h = self.height;
        let dx = heat::CELL_SIZE_M;
        let d_max = 0.2 * dx * dx / dt;
        let gas = &self.gas;
        let open = &self.open_gas_scratch;
        let pm = &self.process_mask;
        let nu = &self.pressure_scratch.nu_t;
        let phi = &self.pressure_scratch.phi;
        let rho_of = |i: usize| (species::total_density(&gas[i]) / phi[i].max(PHI_MIN) as f64) as f32;
        let diff = |i: usize| (MOLECULAR_DIFFUSIVITY + nu[i] / TURBULENT_SCHMIDT).min(d_max);
        // Strumień masy gatunków przez ściankę między a i b (dodatni a→b),
        // na podstawie gradientu udziału masowego (zachowuje stratyfikację
        // hydrostatyczną — przy stałym składzie strumień = 0).
        let face_flux = |a: usize, b: usize| -> [f32; NS] {
            let mut f = [0.0f32; NS];
            if !open[a] || !open[b] || !(pm[a] || pm[b]) {
                return f;
            }
            let (ra, rb) = (rho_of(a), rho_of(b));
            if ra <= 0.0 || rb <= 0.0 {
                return f;
            }
            let d = 0.5 * (diff(a) + diff(b)) * phi[a].min(phi[b]);
            // Gęstość ścianki = mniejsza ze stron: wypływ gatunku przez
            // ściankę ≤ D·Δt/Δx² · φ·ρ·Y dawcy ≤ 0,2 jego zawartości (D ≤ d_max),
            // więc przez 4 ścianki komórka nie oddaje więcej, niż ma. Średnia
            // przy skoku gęstości (front płomienia) dawała ujemne gęstości, a
            // obcięcie do zera — masę z niczego.
            let rho_f = ra.min(rb);
            for k in 0..NS {
                let ya_ = gas[a][k] / ra;
                let yb_ = gas[b][k] / rb;
                f[k] = -rho_f * d * (yb_ - ya_) / dx;
            }
            f
        };
        let mut out = vec![species::NO_GAS; (yb - ya) * w];
        out.par_chunks_mut(w).enumerate().for_each(|(ly, row)| {
            let y = ya + ly;
            for (x, cell) in row.iter_mut().enumerate() {
                let i = y * w + x;
                *cell = gas[i];
                if !open[i] {
                    continue;
                }
                let mut net = [0.0f32; NS];
                if x > 0 {
                    let f = face_flux(i - 1, i);
                    for k in 0..NS { net[k] += f[k]; }
                }
                if x + 1 < w {
                    let f = face_flux(i, i + 1);
                    for k in 0..NS { net[k] -= f[k]; }
                }
                if y > 0 {
                    let f = face_flux(i - w, i);
                    for k in 0..NS { net[k] += f[k]; }
                }
                if y + 1 < h {
                    let f = face_flux(i, i + w);
                    for k in 0..NS { net[k] -= f[k]; }
                }
                for k in 0..NS {
                    cell[k] = (gas[i][k] + dt * net[k] / dx).max(0.0);
                }
            }
        });
        let _ = (y0, y1);
        for y in ya..yb {
            for x in 0..w {
                let i = y * w + x;
                if self.open_gas_scratch[i] {
                    // Mieszanie w stałej T (entalpia dyfuzji pominięta).
                    self.gas[i] = out[(y - ya) * w + x];
                }
            }
        }
    }

    /// Liczba iteracji PCG w ostatnim kroku — diagnostyka/testy.
    #[allow(dead_code)]
    pub fn last_pressure_iterations(&self) -> usize {
        self.pressure_scratch.last_iterations
    }

    /// Wybuch: deponuje `energy_j` dżuli w gazie w promieniu (równomiernie
    /// po komórkach gazowych) — realny skok temperatury i ciśnienia, fala
    /// rozchodzi się przez solver.
    pub fn inject_blast(&mut self, cx: isize, cy: isize, radius: isize, energy_j: f32) {
        self.wake_rect(cx - radius - 1, cy - radius - 1, cx + radius + 1, cy + radius + 1);
        let mut cells = Vec::new();
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let (x, y) = (cx + dx, cy + dy);
                if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
                    continue;
                }
                let i = self.idx(x as usize, y as usize);
                if self.gas_open(i) {
                    cells.push(i);
                }
            }
        }
        if cells.is_empty() {
            return;
        }
        let per_cell = energy_j as f64 / cells.len() as f64;
        for i in cells {
            self.add_gas_energy(i, per_cell);
            // Detonacja jest szybsza niż wyrównanie akustyczne — nadciśnienie
            // tuż po wyzwoleniu energii to realny szczyt obciążenia ścianek.
            let p = self.cell_gas_pressure(i) as f32;
            self.pressure[i] = p;
            self.pressure_peak[i] = self.pressure_peak[i].max(p);
        }
    }

    /// Narzędzie ciśnienia (pędzel): źródło dodaje powietrze (5% masy
    /// otoczenia na tick na komórkę), ujście usuwa 5% gazu komórki.
    pub fn inject_pressure_delta(&mut self, cx: isize, cy: isize, radius: isize, source: bool) {
        const FRACTION_PER_TICK: f32 = 0.05;
        self.wake_rect(cx - radius - 1, cy - radius - 1, cx + radius + 1, cy + radius + 1);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let (x, y) = (cx + dx, cy + dy);
                if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
                    continue;
                }
                let i = self.idx(x as usize, y as usize);
                if !self.gas_open(i) {
                    continue;
                }
                if source {
                    let add = self.ambient_gas_row(y);
                    let added: GasState = add.map(|v| v * FRACTION_PER_TICK);
                    let e_old = species::internal_energy(&self.gas[i], self.temperature[i] as f64);
                    let e_add = species::internal_energy(&added, AMBIENT_TEMPERATURE as f64);
                    for (k, a) in added.iter().enumerate() {
                        self.gas[i][k] += a;
                    }
                    let t = species::temperature_from_energy(&self.gas[i], e_old + e_add);
                    self.temperature[i] = t as f32;
                } else {
                    for k in 0..NS {
                        self.gas[i][k] *= 1.0 - FRACTION_PER_TICK;
                    }
                }
            }
        }
    }
}

/// Iloczyn skalarny deterministyczny niezależnie od liczby wątków: sumy
/// częściowe po wierszach liczone równolegle, składane w stałej kolejności.
fn det_dot(a: &[f64], b: &[f64], row: usize) -> f64 {
    let partial: Vec<f64> = a
        .par_chunks(row)
        .zip(b.par_chunks(row))
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f64>())
        .collect();
    partial.iter().sum()
}
