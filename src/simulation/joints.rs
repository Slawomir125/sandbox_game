//! Jointy (Faza 3 z TODO planu obiektów grawitacyjnych) — "most do
//! prawdziwych mechanizmów". Krok fizyki (`Grid::step_joints`) żyje w
//! `world::grid` z tego samego powodu co `FallingBody`/`RotatingBody`.
//!
//! ## Zakres tego przejścia (świadomie węższy niż pełny ogólny solver)
//!
//! TODO opisuje trzy typy jointów jako ogólne klocki (dowolny pivot,
//! dowolny slider, dowolny sztywny pręt między dwiema bryłami) plus
//! jeden konkretny test akceptacyjny: napędzana korba + korbowód + tłok.
//! Pełny ogólny solver więzów (iteracyjny, à la sequential-impulse jak w
//! Box2D) to osobny, duży i ryzykowny kawałek fizyki — zamiast tego te
//! trzy typy są tu rozwiązywane GEOMETRYCZNIE/POZYCYJNIE, zamkniętymi
//! wzorami, co jest znacznie stabilniejsze numerycznie kosztem
//! ogólności:
//!
//! - **`PivotJoint`** obsługuje TYLKO napędzany (kinematyczny) obrót —
//!   kąt narasta ze stałą prędkością kątową, pozycja ciała jest
//!   WYLICZONA wprost z ograniczenia "punkt lokalny = kotwica". Swobodne,
//!   nienapędzane wahadło (obrót pod wpływem samej grawitacji wokół
//!   pivotu innego niż środek masy) NIE jest zaimplementowane — wymagałoby
//!   liczenia momentu siły względem pivotu, nie środka masy, co jest
//!   osobnym kawałkiem pracy.
//! - **`SliderJoint`** rzutuje pozycję ciała na oś i blokuje jego obrót
//!   (typowy tłok — nie wiruje).
//! - **`RodJoint`** łączy punkt na ciele napędzanym pivotem z punktem na
//!   ciele ograniczonym sliderem, rozwiązywany jako przecięcie
//!   okrąg-prosta (promień = długość pręta, prosta = oś slidera) —
//!   dokładne, zamknięte rozwiązanie, zero iteracji. NIE obsługuje pręta
//!   między dwiema w pełni swobodnymi bryłami (obydwa końce muszą być
//!   już gdzieś "zakotwiczone" przez pivot/slider) — to jest dokładnie
//!   przypadek "korba+korbowód+tłok" z TODO, nie więcej.
//!
//! Ciało z aktywnym jointem jest CAŁKOWICIE wyłączone ze zwykłej,
//! swobodnej fizyki w `step_rotating_bodies` (grawitacja/kolizja/sen) —
//! jego pozycja/kąt są w 100% wyznaczone przez joint co tick.

/// Napędza `RotatingBody` ze stałą prędkością kątową wokół
/// świato-stałego punktu — "korba". `local_point_m`: punkt zaczepienia w
/// lokalnym układzie ciała (metry, względem jego WŁASNEGO środka masy
/// przy kącie=0) — dla samej korby zwykle (0,0), czyli pivot = środek
/// masy; dla ramienia korby, w którym doczepiony jest korbowód gdzieś
/// indziej niż środek obrotu, patrz `RodJoint::local_point_a_m`.
pub struct PivotJoint {
    pub body: usize,
    pub local_point_m: (f32, f32),
    pub anchor_cells: (f32, f32),
    pub angular_velocity_rad_s: f32,
}

/// Ogranicza `RotatingBody` do ruchu po jednej osi (prostej), blokuje
/// obrót — "tłok w cylindrze".
pub struct SliderJoint {
    pub body: usize,
    pub axis_point_cells: (f32, f32),
    /// Musi być znormalizowany (długość 1) — brak walidacji w tym przejściu.
    pub axis_dir: (f32, f32),
}

/// Sztywny pręt o stałej długości łączący punkt na ciele napędzanym
/// pivotem (`body_a`, MUSI mieć odpowiadający `PivotJoint`) z punktem na
/// ciele ograniczonym sliderem (`body_b`, MUSI mieć odpowiadający
/// `SliderJoint`) — "korbowód".
pub struct RodJoint {
    pub body_a: usize,
    pub local_point_a_m: (f32, f32),
    pub body_b: usize,
    pub local_point_b_m: (f32, f32),
    pub length_m: f32,
}
