//! Pompy, CA gazów i ręczne wstrzykiwanie ciśnienia.

use super::*;

impl Grid {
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
}
