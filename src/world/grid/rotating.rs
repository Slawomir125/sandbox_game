//! RotatingBody — bryły ze swobodną rotacją.

use super::*;

impl Grid {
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

    pub(super) fn rotating_angle_bucket(angle: f32) -> usize {
        let two_pi = std::f32::consts::TAU;
        let a = angle.rem_euclid(two_pi);
        ((a / (two_pi / ORIENTATION_BUCKETS as f32)).round() as usize) % ORIENTATION_BUCKETS
    }

    /// Broad-phase: czy prostokąt [x0..=x1]×[y0..=y1] (współrzędne KOMÓRKOWE,
    /// mogą wychodzić poza siatkę) zawiera COKOLWIEK poza Empty/cieczą? Poza
    /// siatką liczy się jak "tak" (odpowiednik Wall na granicy).
    pub(super) fn aabb_has_solid_or_oob(&self, x0: isize, y0: isize, x1: isize, y1: isize) -> bool {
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
    pub(super) fn rotating_body_collisions(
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
    pub(super) fn rotating_body_occupancy(&self, bodies: &[RotatingBody]) -> std::collections::HashMap<(isize, isize), usize> {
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
}
