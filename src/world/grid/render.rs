//! Renderowanie stanu siatki do bufora RGBA.

use super::*;

impl Grid {
    /// Kolor pojedynczej komórki do wyświetlenia — wydzielone z render_rgba,
    /// żeby dzielić logikę z render_rgba_viewport (krok "duże płótno + kamera")
    /// bez duplikacji.
    pub(super) fn cell_color(&self, i: usize, visual_smoke_scale: f32) -> [u8; 4] {
        match self.material[i] {
            Material::Water => {
                let base = composition::weighted_liquid_color(&self.composition[i]);
                crate::materials::tint_with_heat(base, self.temperature[i])
            }
            Material::ValveOpen => {
                // Otwarty zawór: kolor gazu przemieszany z kolorem zaworu.
                let g = self.gas_color(i, visual_smoke_scale);
                let v = properties(Material::ValveOpen).base_color;
                [((g[0] as u16 + v[0] as u16) / 2) as u8, ((g[1] as u16 + v[1] as u16) / 2) as u8, ((g[2] as u16 + v[2] as u16) / 2) as u8, 255]
            }
            m if properties(m).is_gas => self.gas_color(i, visual_smoke_scale),
            _ => crate::materials::color_for(self.material[i], self.temperature[i]),
        }
    }

    /// Kolor komórki gazu: tło powietrza, dym (CO₂/H₂O szare, sadza
    /// czarna), mgła (biała), świecenie gorącego gazu i płomienia.
    fn gas_color(&self, i: usize, visual_smoke_scale: f32) -> [u8; 4] {
        let g = &self.gas[i];
        let t = self.temperature[i];
        let base = crate::materials::color_for(Material::Empty, AMBIENT_TEMPERATURE);
        let mut c = [base[0] as f32, base[1] as f32, base[2] as f32];
        // Dym: produkty spalania rozjaśniają na szaro, sadza przyciemnia.
        let products = g[Species::CO2 as usize] + g[Species::H2O as usize];
        let smoke = (products / visual_smoke_scale).min(1.0) * 0.5;
        for ch in c.iter_mut() {
            *ch += (120.0 - *ch) * smoke;
        }
        let soot = (g[Species::Soot as usize] * 2000.0).min(0.9);
        for ch in c.iter_mut() {
            *ch *= 1.0 - soot;
        }
        // Mgła (krople): biała.
        let mist = g[Species::WaterMist as usize]
            + g[Species::EthanolMist as usize]
            + g[Species::GasolineMist as usize]
            + g[Species::DieselMist as usize];
        let fog = (mist * 20.0).min(0.85);
        for ch in c.iter_mut() {
            *ch += (235.0 - *ch) * fog;
        }
        // Świecenie: gorący gaz od ~800 K, płomień (duża moc spalania) jaśniej.
        if t > 800.0 {
            let glow_t = crate::materials::tint_with_heat([0, 0, 0, 255], t);
            let flame = (self.heat_release[i] / 2.0e7).min(1.0);
            let k = (((t - 800.0) / 1400.0).min(1.0) * 0.6 + flame * 0.4).min(1.0);
            for (ch, &gl) in c.iter_mut().zip(glow_t.iter()) {
                *ch += (gl as f32 - *ch) * k;
            }
        }
        [c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8, 255]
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
