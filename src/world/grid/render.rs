//! Renderowanie stanu siatki do bufora RGBA.

use super::*;

impl Grid {
    /// Kolor pojedynczej komórki do wyświetlenia — wydzielone z render_rgba,
    /// żeby dzielić logikę z render_rgba_viewport (krok "duże płótno + kamera")
    /// bez duplikacji.
    pub(super) fn cell_color(&self, i: usize, visual_smoke_scale: f32) -> [u8; 4] {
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
                crate::materials::database::tint_with_smoke(base, self.gas[i][Species::CO2 as usize] + self.gas[i][Species::Soot as usize], visual_smoke_scale)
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
