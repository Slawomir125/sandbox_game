//! Bryły sztywne (krok 6, M3/M4): dowolny kształt z komórek, swobodny ruch
//! i obrót, kontakty z terenem i innymi bryłami (impulsy z tarciem
//! Coulomba), więzy (`simulation::joints`), siły od gazu i cieczy.
//!
//! Bryła NIGDY nie trafia do `grid.material` — siatka widzi ją przez
//! ułamkowe zajęcie komórek (rasteryzacja z nadpróbkowaniem), które gaz
//! traktuje jako zmniejszoną objętość komórki (płynne sprężanie pod tłokiem).
//!
//! Krok fizyki (`Grid::step_rotating_bodies`) żyje w `world::grid::rotating`,
//! bo potrzebuje terenu do generowania kontaktów.

use crate::materials::Material;

/// Wejście do `Grid::spawn_rotating_body` — komórka bryły we współrzędnych
/// całkowitych względem dowolnej kotwicy. Środek masy liczony automatycznie.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct RotatingBodyCellSpec {
    pub dx: i32,
    pub dy: i32,
    pub material: Material,
    pub temperature: f32,
    #[allow(dead_code)] // paliwo komórki bryły — na razie bryły się nie spalają
    pub fuel_fraction: f32,
}

/// Komórka bryły: położenie środka komórki względem środka masy [m] w
/// układzie bryły (przy kącie 0), materiał i własna temperatura.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct RotatingBodyCell {
    pub local_x_m: f32,
    pub local_y_m: f32,
    pub material: Material,
    pub temperature: f32,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RotatingBody {
    pub(crate) cells: Vec<RotatingBodyCell>,
    /// Kształt w lokalnej siatce całkowitej (współrzędne jak w specyfikacji
    /// komórek): `bmp[(y−min_y)·w + (x−min_x)]` = indeks komórki albo −1.
    pub(crate) bmp_min: (i32, i32),
    pub(crate) bmp_w: i32,
    pub(crate) bmp_h: i32,
    pub(crate) bmp: Vec<i32>,
    /// Środek masy we współrzędnych lokalnej siatki (komórki).
    pub(crate) com_local: (f32, f32),
    /// Punkty próbkowania kontaktu: środki odsłoniętych ścianek komórek
    /// brzegowych (lokalnie, metry od środka masy) + normalna na zewnątrz.
    pub(crate) surface_points: Vec<(f32, f32, f32, f32)>,
    /// Promień okręgu opisanego [komórki] — broad-phase.
    pub(crate) bounding_radius_cells: f32,

    /// Środek masy [komórki świata], ciągły.
    pub(crate) pos_x: f32,
    pub(crate) pos_y: f32,
    /// [rad]
    pub(crate) angle: f32,
    /// [m/s], [rad/s]
    pub(crate) vel_x: f32,
    pub(crate) vel_y: f32,
    pub(crate) angular_vel: f32,

    pub(crate) mass_kg: f32,
    pub(crate) moment_of_inertia: f32,
    /// Siła [N] i moment [N·m] od gazu/cieczy, policzone po kroku gazu i
    /// działające przez cały następny tick.
    pub(crate) force: (f32, f32),
    pub(crate) torque: f32,
    /// Opór płynu (kwadratowy): F = −K·|v|·v, τ = −K_ω·|ω|·ω — K liczone z
    /// powierzchni bryły zanurzonej w cieczy/gazie (½·ρ·C_d·A).
    pub(crate) drag_k: f32,
    pub(crate) drag_k_ang: f32,
    /// Masa i moment bezwładności dodane przez ciecz [kg, kg·m²]: ciało
    /// przyspieszające w cieczy rozpędza też ciecz wokół siebie (C_a = 1 ×
    /// masa wypartej cieczy). Tylko bezwładność — ciężar bez zmian.
    pub(crate) added_mass: f32,
    pub(crate) added_inertia: f32,
    /// Bryła nieruchoma (nieskończona masa) — np. przykręcona do podłoża.
    pub(crate) fixed: bool,
    /// Bez kolizji: bryła przenika teren i inne bryły (nie ma z nimi
    /// kontaktów), ale dalej wypiera gaz i ciecz. Dla części prowadzonych
    /// więzami ciasno w obudowie (wirnik Wankla, uszczelnienia) — luz
    /// potrzebny, żeby kontakt nie walczył z więzami, przeciekałby. Zapisywane
    /// w scenie osobno (`SceneExt`), więc format bryły bez zmian.
    #[serde(skip)]
    pub(crate) no_collide: bool,

    pub(crate) sleep_ticks: u32,
    pub(crate) sleeping: bool,
}

impl RotatingBody {
    pub(crate) fn inv_mass(&self) -> f32 {
        if self.fixed || self.mass_kg <= 0.0 { 0.0 } else { 1.0 / self.mass_kg }
    }

    pub(crate) fn inv_inertia(&self) -> f32 {
        if self.fixed || self.moment_of_inertia <= 1e-12 { 0.0 } else { 1.0 / self.moment_of_inertia }
    }

    /// Punkt lokalny [m od środka masy] → świat [komórki].
    pub(crate) fn local_to_world_cells(&self, lx: f32, ly: f32, cell_size: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        (self.pos_x + (lx * c - ly * s) / cell_size, self.pos_y + (lx * s + ly * c) / cell_size)
    }

    /// Punkt świata [komórki] → lokalny [m od środka masy].
    pub(crate) fn world_cells_to_local(&self, wx: f32, wy: f32, cell_size: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        let dx = (wx - self.pos_x) * cell_size;
        let dy = (wy - self.pos_y) * cell_size;
        (dx * c + dy * s, -dx * s + dy * c)
    }

    /// Czy punkt lokalny [m od środka masy] leży wewnątrz bryły; zwraca
    /// indeks komórki.
    pub(crate) fn cell_at_local(&self, lx: f32, ly: f32, cell_size: f32) -> Option<usize> {
        let gx = (self.com_local.0 + lx / cell_size).round() as i32;
        let gy = (self.com_local.1 + ly / cell_size).round() as i32;
        let ix = gx - self.bmp_min.0;
        let iy = gy - self.bmp_min.1;
        if ix < 0 || iy < 0 || ix >= self.bmp_w || iy >= self.bmp_h {
            return None;
        }
        let v = self.bmp[(iy * self.bmp_w + ix) as usize];
        (v >= 0).then_some(v as usize)
    }

    /// Gładki kształt do rasteryzacji: interpolacja dwuliniowa zajętości
    /// komórek (1 w środku komórki bryły, 0 poza), wnętrze tam, gdzie ≥ 0,5.
    /// Brzeg to łamana z fazowanymi narożnikami zamiast schodków — obracająca
    /// się tarcza prawie nie zmienia zajęcia komórek siatki (schodki "zamiatały"
    /// komórki i wymuszały drobne podkroki).
    pub(crate) fn inside_smooth(&self, lx: f32, ly: f32, cell_size: f32) -> bool {
        self.shape_field(lx, ly, cell_size) >= 0.5
    }

    /// Pole kształtu: interpolacja dwuliniowa zajętości komórek (0..1).
    pub(crate) fn shape_field(&self, lx: f32, ly: f32, cell_size: f32) -> f32 {
        let gx = self.com_local.0 + lx / cell_size;
        let gy = self.com_local.1 + ly / cell_size;
        let (fx, fy) = (gx.floor(), gy.floor());
        let (tx, ty) = (gx - fx, gy - fy);
        let occ = |x: i32, y: i32| -> f32 {
            let ix = x - self.bmp_min.0;
            let iy = y - self.bmp_min.1;
            if ix < 0 || iy < 0 || ix >= self.bmp_w || iy >= self.bmp_h {
                return 0.0;
            }
            if self.bmp[(iy * self.bmp_w + ix) as usize] >= 0 { 1.0 } else { 0.0 }
        };
        let (x0, y0) = (fx as i32, fy as i32);
        occ(x0, y0) * (1.0 - tx) * (1.0 - ty) + occ(x0 + 1, y0) * tx * (1.0 - ty) + occ(x0, y0 + 1) * (1.0 - tx) * ty + occ(x0 + 1, y0 + 1) * tx * ty
    }

    /// Normalna zewnętrzna gładkiego kształtu w punkcie lokalnym (−∇pola,
    /// różnice centralne ±0,5 komórki). Okrąg — promieniowo, zęby koła
    /// zębatego — po bokach zębów.
    pub(crate) fn shape_normal(&self, lx: f32, ly: f32, cell_size: f32) -> Option<(f32, f32)> {
        let e = 0.5 * cell_size;
        let gx = self.shape_field(lx + e, ly, cell_size) - self.shape_field(lx - e, ly, cell_size);
        let gy = self.shape_field(lx, ly + e, cell_size) - self.shape_field(lx, ly - e, cell_size);
        let len = (gx * gx + gy * gy).sqrt();
        (len > 1e-6).then(|| (-gx / len, -gy / len))
    }

    /// Klasyfikacja zgrubna komórki świata o środku w punkcie lokalnym
    /// (lx, ly): Some(true) — całkiem wewnątrz gładkiego kształtu, Some(false)
    /// — całkiem na zewnątrz, None — brzeg (trzeba próbkować). Komórka świata
    /// sięga ≤ 0,71 komórki od środka w dowolnym obrocie, więc wystarcza
    /// blok 4×4 komórek mapy wokół floor(g).
    pub(crate) fn coarse_class(&self, lx: f32, ly: f32, cell_size: f32) -> Option<bool> {
        let gx = (self.com_local.0 + lx / cell_size).floor() as i32;
        let gy = (self.com_local.1 + ly / cell_size).floor() as i32;
        let (mut any_in, mut any_out) = (false, false);
        for y in gy - 1..=gy + 2 {
            for x in gx - 1..=gx + 2 {
                let ix = x - self.bmp_min.0;
                let iy = y - self.bmp_min.1;
                let occ = ix >= 0 && iy >= 0 && ix < self.bmp_w && iy < self.bmp_h && self.bmp[(iy * self.bmp_w + ix) as usize] >= 0;
                if occ { any_in = true } else { any_out = true }
                if any_in && any_out {
                    return None;
                }
            }
        }
        Some(any_in)
    }

    /// Wektor obrócony z układu bryły do świata.
    pub(crate) fn rotate(&self, x: f32, y: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        (x * c - y * s, x * s + y * c)
    }

    /// Prędkość punktu bryły o ramieniu r [m, w świecie] względem środka masy.
    pub(crate) fn point_velocity(&self, rx: f32, ry: f32) -> (f32, f32) {
        (self.vel_x - self.angular_vel * ry, self.vel_y + self.angular_vel * rx)
    }
}

/// Maks. jednoczesnych brył.
pub const MAX_ROTATING_BODIES: usize = 64;
/// Maks. komórek na bryłę.
pub const MAX_ROTATING_BODY_CELLS: usize = 4_000;

/// Podkroki fizyki brył na tick (więzy i kontakty liczone w każdym).
pub const BODY_SUBSTEPS: usize = 8;
/// Iteracje solvera impulsów na podkrok.
pub const SOLVER_ITERATIONS: usize = 10;
/// Współczynnik oporu ścianki bryły w płynie (płaska ścianka ⟂ przepływu).
pub const DRAG_COEFFICIENT: f32 = 1.0;
/// Współczynnik tarcia Coulomba w kontaktach.
pub const CONTACT_FRICTION: f32 = 0.5;
/// Restytucja kontaktów (0 = niesprężyste).
pub const RESTITUTION: f32 = 0.1;
/// Poniżej tej prędkości zderzenia [m/s] restytucja jest pomijana
/// (zapobiega drganiu spoczywających brył).
pub const RESTITUTION_THRESHOLD_M_S: f32 = 0.5;
/// Korekcja pozycji (Baumgarte): ułamek błędu usuwany na podkrok.
pub const BAUMGARTE: f32 = 0.2;
/// Dopuszczalne wnikanie bez korekcji [m].
pub const PENETRATION_SLOP_M: f32 = 0.005;

pub const SLEEP_LINEAR_SPEED_M_S: f32 = 0.02;
pub const SLEEP_ANGULAR_SPEED_RAD_S: f32 = 0.02;
pub const SLEEP_TICKS: u32 = 60;
