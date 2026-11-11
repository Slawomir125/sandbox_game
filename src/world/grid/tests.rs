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
