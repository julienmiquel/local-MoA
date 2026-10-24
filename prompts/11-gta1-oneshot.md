Build a complete, 60 FPS retro 1997 **Grand Theft Auto 1 (Top-Down 2.5D Open-World Crime Sandbox)** playable in the browser inside `<TARGET_FOLDER>/11-gta1` in one shot.

### 1. Top-Down 2.5D Engine, Speed-Zoom Camera & Zero-External-Asset Pipeline
- Render a hardware-accelerated 60 FPS top-down urban sandbox on an HTML5 `<canvas>` (or 2D/WebGL hybrid) with clamped fixed-timestep physics (`const dt = Math.min((now - lastTime) / 1000, 0.05)`).
- **Signature 1997 DMA Design 2.5D Perspective**: Render flat top-down streets and sidewalks while giving every city block **perspective-extruded 3D building walls and rooftops** that shift dynamically relative to the camera center and cast crisp drop shadows onto the asphalt below.
- **Speed-Reactive Camera Zoom**: Smoothly zoom in close (`1.35×`) when the player is walking on foot, and pull the camera high above the street (`0.65×` zoom with velocity look-ahead) as vehicle speed increases so the player can read upcoming intersections at high speed.
- **Strict Asset Rule**: Do NOT reference external `.png` sprite sheets, `.gltf` models, or `.mp3` audio files that could fail or 404. Procedurally generate all top-down vehicles (with separate dent/damage overlays, headlights, brake lights, and open-door animations), 8-directional pedestrian flipbooks, asphalt/sidewalk/water tiles, oil slicks, tire skid marks, and audio in code.

### 2. Living 1997 Liberty City District Map (`32 × 32` City Blocks, 4 Boroughs)
Construct a seamless, drivable city grid divided into 4 named districts that trigger classic retro district banners on entry:
1. **Park — Downtown Financial Core**: Multi-lane avenues, working traffic lights cycling `GREEN -> AMBER -> RED`, zebra crosswalks, glass office towers, and the **Central Payphone Plaza** (`4 ringing payphones`).
2. **Brix — Industrial Docks & Warehouses**: Shipping container yards, oil tanks, dockside water canals crossed by steel bridges (falling into deep water drowns the player/sinks the car), and hidden weapon crates.
3. **Estoria — Neon Strip & Commercial Row**: High pedestrian density, neon-lit storefronts, park plazas with smashable fire hydrants (erupting in water geysers when run over!), and the **Pay 'n' Spray** + **Bomb Shop** garages.
4. **Kings — Bayside Perimeter Highway**: High-speed outer ring road with stunt ramps over canal gaps allowing airborne jumps across city blocks (`"INSANE STUNT BONUS! +$5,000"`).

### 3. Seamless On-Foot & Carjacking Vehicle Physics (6 Iconic 1997 Vehicles)
- **Instant Carjacking (`Enter` / `F`)**: Walk up to any parked car or halt traffic in the street, press `Enter` or `F` to swing the door open, yank the driver onto the pavement, and accelerate away; press `Enter`/`F` again to bail out on foot (rolling across the asphalt if jumping out at high speed).
- **2D Arcade Drift & Handbrake Physics**:
  - `W`/`Up` accelerate, `S`/`Down` brake/reverse, `A`/`D` or `Left`/`Right` steer, `Space` **Handbrake Powerslide** (locks rear wheels, cuts traction for J-turns and 90-degree alley drifts, and paints persistent black twin tire-skid ribbons + tire smoke onto the road canvas), `H` **Horn / Police Siren**.
- **6 Distinct Vehicle Archetypes**:
  1. **Beast GTS (Viper Muscle)**: Blue with twin white racing stripes; blistering top speed and tail-happy rear-wheel drift.
  2. **Mundano (Everyday Sedan)**: Balanced civilian commuter car found throughout traffic.
  3. **Cabbie (Yellow Checker Taxi)**: High low-end torque and nimble cornering.
  4. **Squad Car (LCPD Cruiser)**: Black-and-white police cruiser with flashing red/blue roof lightbar; toggling the siren (`H`) causes civilian traffic ahead to pull over to the curb!
  5. **Jugular Rig (Heavy Truck)**: Massive mass and momentum that plows smaller cars out of its lane.
  6. **Cossie / Banshee Roadster**: Rare open-top sports car parked in hidden courtyards.
- **Progressive Vehicle Damage & Chain-Reaction Explosions**: Collisions and gunfire crumple fenders and progress through `White Steam -> Thick Black Smoke -> Engine Fire (3.5s countdown) -> Massive Fireball Explosion` that leaves a blackened chassis wreck and detonates adjacent cars in a chain reaction.

### 4. Weapons, Crates, "GOURANGA!" & 4-Head Police Wanted System
- **On-Foot & Drive-By Arsenal** (Keys `1`–`5` or Mouse Wheel; Left-Click / `Ctrl` to fire toward mouse cursor or facing direction):
  1. **`1` — Fist**: Close-quarters punch that knocks down pedestrians (`+$100`).
  2. **`2` — Pistol**: 9mm semi-automatic sidearm.
  3. **`3` — Machine Gun (Uzi)**: Rapid-fire automatic spray (also usable for **drive-by shooting** while inside a vehicle).
  4. **`4` — Rocket Launcher**: Fires high-velocity rockets leaving smoke trails that obliterate vehicles and police roadblocks on impact.
  5. **`5` — Flamethrower**: Projects a cone of drifting fireballs that ignites vehicles and sets off chaos multipliers.
- **Classic 1997 Score Multiplier & "GOURANGA!" Easter Egg**:
  - Every crime spawns floating cash pop-ups (`+$100`, `+$500`, `+$2,000`) multiplied by your active **Multiplier (`×1` up to `×9`)** earned from missions and Kill Frenzies.
  - **Hare Krishna Sidewalk Line**: Spawn a single-file line of 7 orange-robed chanting joggers along Park Avenue; splattering all 7 in one continuous vehicle pass triggers the giant flashing **"GOURANGA!"** banner and a `+$25,000` bonus!
- **Wanted Level (`0` to `4` Flashing Police Heads)**:
  - `1 Head`: Single LCPD patrol cruiser pursues and attempts to box you in.
  - `2 Heads`: Dual cruisers pursue aggressively with sirens blazing.
  - `3 Heads`: Police roadblocks with armed officers firing pistols at intersections.
  - `4 Heads`: SWAT vans and heavy barricades swarming from every direction; being pulled from a stopped car or knocked down at close range triggers **"BUSTED!"** (confiscates weapons and respawns at the Police Precinct).
  - **Pay 'n' Spray Garage**: Drive inside the garage bay (`$5,000`) to watch the shutter close, respray your car a brand-new color, restore `100%` vehicle health, and clear all Wanted Heads (`"NO MORE COPS!"`).

### 5. Ringing Payphone Missions, Kill Frenzies & Procedural 1997 Radio
- **4 Playable Payphone Missions + Kill Frenzy Rampages** (guided by a live HUD directional arrow pointing to the active objective):
  1. **Payphone #1 — *"Hot Wheels Heist"***: Steal the Boss's gold Beast GTS from the guarded Downtown lot and deliver it undamaged to the Docks crane within 90 seconds (`+$50,000` & `+1×` Multiplier).
  2. **Payphone #2 — *"Taxi Cab Wars"***: Hunt down and destroy 3 rival Cabbie taxis across Estoria using any weapon or vehicle ramming (`+$75,000` & `+1×` Multiplier).
  3. **Payphone #3 — *"Midtown Bank Getaway"***: Pick up the getaway car outside Downtown Bank at an instant `3-Head Wanted Level`, lose the cops at the Pay 'n' Spray, and reach the safehouse (`+$100,000` & `+1×` Multiplier).
  4. **Payphone #4 — *"Tanker Bomb Run"***: Rig the industrial fuel rig at the Bomb Shop (`$5,000`), park it inside the rival syndicate depot, arm the detonator (`Ctrl`), and sprint clear before it blows (`+$150,000`).
  5. **Hidden Skull Pickups — *"KILL FRENZY!"***: Collect glowing skull icons in back alleys for a 45-second unlimited-ammo Flamethrower/Rocket rampage requiring `$25,000` of destruction!
- **Procedural Web Audio API Radio & Sound Engine** (zero external audio files):
  - **3 Switchable In-Car Radio Stations (`R` key)** that automatically start playing with a brief FM static tuning sweep whenever you enter a vehicle:
    - *Head Radio 98.3 FM* (upbeat 90s synth-rock groove), *Brooklyn Underground FM* (90s jungle / drum & bass breakbeat), and *Fergus Buckner FM* (retro country twang arpeggio).
  - **SFX & Voice Callouts**: Pitched engine RPM synth per vehicle class, tire screech noise, crunching sheet-metal impacts, glass shatter, wailing police sirens, ringing payphones, and retro announcer stingers (*"GOURANGA!"*, *"KILL FRENZY!"*, *"WASTED!"*, *"BUSTED!"*, *"MISSION COMPLETE!"*).

### 6. Authentic 1997 Top-Bar HUD, Persistence & Self-Verification
- **Classic 1997 HUD**: Big yellow 8-digit **Cash Score (`$00245,800`)** toward the `$1,000,000` Chapter Target, **Multiplier Badge (`×4`)**, **Lives (`×3`)**, **Armor (`100%`)**, **Active Weapon Icon + Ammo**, **4 Flashing Police Heads**, and the **Objective Compass Arrow**, plus a toggleable `M` **Full-City Map Overlay**, `TITLE_SCREEN`, `PAUSED` (`P`/`Esc`), and `WASTED` / `BUSTED` / `CHAPTER_COMPLETE` states.
- Persist high scores, highest cash, and unlocked missions in `localStorage` (`gta1_liberty_save_v1`) and provide a **"Reset City / Jump to Mission"** toolbar button for instant testing.
- Serve the game locally, open it in a browser, verify 0 console errors, and test walking on foot, answering a ringing payphone, carjacking a vehicle (`Enter`/`F`), powersliding (`Space`), switching radio stations (`R`), triggering a Wanted level, and using the Pay 'n' Spray.
