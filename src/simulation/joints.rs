//! Więzy między bryłami (krok 6, M4) rozwiązywane metodą sekwencyjnych
//! impulsów (jak Box2D): w każdym podkroku fizyki kilka iteracji, każda
//! poprawia prędkości tak, żeby spełnić warunek więzu, z korekcją dryfu
//! pozycji (Baumgarte) i akumulacją impulsów (warm starting).
//!
//! Typy:
//! - **Revolute** — przegub obrotowy (sworzeń) między bryłą a światem albo
//!   dwiema bryłami; opcjonalny silnik (prędkość docelowa, maks. moment) i
//!   tarcie łożyska,
//! - **Prismatic** — prowadnica: ruch tylko wzdłuż osi, obrót zablokowany;
//!   opcjonalne limity skoku i tarcie (pierścienie tłoka),
//! - **Distance** — sztywny pręt o stałej długości (korbowód),
//! - **Weld** — sztywne spojenie dwóch brył (wał + koło zamachowe),
//! - **Gear** — przekładnia zębata albo pasowa/łańcuchowa (stosunek obrotów),
//! - **RackPinion** — zębatka z listwą (obrót ↔ ruch postępowy),
//! - **Spring** — sprężyna z tłumieniem.

/// Silnik przegubu obrotowego.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Motor {
    /// Prędkość docelowa [rad/s] (bryła B względem A).
    pub speed_rad_s: f32,
    /// Maksymalny moment [N·m].
    pub max_torque: f32,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum JointKind {
    Revolute {
        motor: Option<Motor>,
        /// Moment tarcia łożyska [N·m].
        friction_torque: f32,
    },
    Prismatic {
        /// Oś ruchu: w układzie bryły A (albo w świecie, gdy A = świat),
        /// znormalizowana.
        axis: (f32, f32),
        /// Limity przesunięcia B wzdłuż osi względem położenia przy
        /// tworzeniu [m].
        limits: Option<(f32, f32)>,
        /// Siła tarcia wzdłuż osi [N].
        friction_force: f32,
        /// Kąt B względem A przy tworzeniu [rad] (obrót zablokowany).
        reference_angle: f32,
    },
    Distance {
        length_m: f32,
    },
    Weld {
        /// Kąt B względem A przy tworzeniu [rad].
        reference_angle: f32,
    },
    /// Przekładnia: ω_B = ratio·ω_A. Zębatki zazębione: ratio = −r_A/r_B
    /// (przeciwne kierunki), pasek/łańcuch: +r_A/r_B (ten sam kierunek).
    /// Pozycyjnie θ_B − ratio·θ_A = reference (bez dryfu).
    Gear {
        ratio: f32,
        reference: f32,
        /// Sprzęgło: rozłączona przekładnia nie przenosi momentu.
        engaged: bool,
    },
    /// Zębatka i listwa: A = koło (obrót), B = listwa (ruch wzdłuż osi
    /// świata): (v_B − v_A)·oś = radius·ω_A; radius ze znakiem (strona styku).
    RackPinion {
        axis: (f32, f32),
        radius_m: f32,
        reference: f32,
        engaged: bool,
    },
    /// Sprężyna z tłumieniem między kotwicami (siła, nie więz sztywny).
    Spring {
        rest_m: f32,
        /// Sztywność [N/m].
        stiffness: f32,
        /// Tłumienie [N·s/m].
        damping: f32,
    },
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Joint {
    /// Bryła A (None = nieruchomy świat).
    pub body_a: Option<usize>,
    pub body_b: usize,
    /// Kotwica w A: lokalnie [m od środka masy A] albo w świecie [m], gdy A = świat.
    pub anchor_a: (f32, f32),
    /// Kotwica w B: lokalnie [m od środka masy B].
    pub anchor_b: (f32, f32),
    pub kind: JointKind,
    /// Akumulowane impulsy (warm starting): punkt (2), kąt/oś (1), limit/silnik (1), tarcie (1).
    pub(crate) impulse: [f32; 5],
}

impl Joint {
    pub fn new(body_a: Option<usize>, body_b: usize, anchor_a: (f32, f32), anchor_b: (f32, f32), kind: JointKind) -> Self {
        Self { body_a, body_b, anchor_a, anchor_b, kind, impulse: [0.0; 5] }
    }
}
