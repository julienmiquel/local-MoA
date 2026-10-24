Build a complete, 60 FPS 3D **Grand Theft Auto V — Los Santos Open-World Sandbox** playable in the browser inside `<TARGET_FOLDER>/12-gta5` in one shot.

### 1. 3D WebGL / Three.js Open-World Engine & Zero-External-Asset Pipeline
- Build a hardware-accelerated 3D third-person open-world action and driving sandbox using **Three.js / WebGL** with clamped fixed-timestep physics (`const dt = Math.min((now - lastTime) / 1000, 0.05)`), dynamic directional sun/moon shadows, and a live **24-Hour Day/Night & Weather Cycle** (Golden Hour sunset over the pier, neon-lit Downtown night, crisp California midday sun, and rain reflections).
- **Strict Asset Rule**: Do NOT load external `.gltf`, `.obj`, `.png`, or `.mp3` files that could fail or 404. Generate all Los Santos architecture, palm trees, streetlamps, stunt ramps, articulated 3D humanoid rigs, and multi-part 3D vehicles (chassis, rotating wheels, steering front axles, glowing headlights/taillights, destructible doors/hoods, and police lightbars) using **procedural Three.js geometry and HTML5 `<canvas>` PBR/bump textures**.

### 2. Playable 3D Los Santos Slice (4 Signature Districts + Living AI Traffic)
Construct a seamless, drivable 3D Los Santos island divided into 4 interconnected districts with on-screen Rockstar-style district & street name pop-ups in the bottom-right corner:
1. **Pillbox Hill & Maze Bank Downtown**: Towering glass skyscrapers, multi-lane boulevards with working traffic signals, highway overpasses, and rooftop helipads.
2. **Vespucci Beach & Del Perro Pier**: Coastal highway, sandy beach, animated ocean shader waves, palm-lined promenade, illuminated Ferris wheel on the boardwalk pier, and beach stunt ramps.
3. **Strawberry & Davis**: Neighborhood blocks, an interactive **Ammu-Nation** weapon marker, a **24/7 Convenience Store** (can be held up for fast cash!), and the **Los Santos Customs** mod garage.
4. **Los Santos International Airport (LSIA) & Port Docks**: Wide tarmac runway with **Monster Stunt Jumps** (launching off a ramp triggers the cinematic slow-motion stunt camera + landing distance/flip telemetry!) and a pilotable **Buzzard Attack Helicopter** waiting on the helipad.
- **Autonomous AI Traffic & Pedestrians**: Populate roads with AI vehicles following lane splines (braking at red lights, honking, and swerving in panic during shootouts) and articulated 3D pedestrians walking sidewalks who flee, cower, or fight back when provoked.

### 3. The GTA V Trinity: 3-Protagonist Sky-Cam Switch (`1`/`2`/`3` or `Alt` Wheel)
Implement all three playable protagonists, each stationed in their own part of Los Santos with distinct 3D models, personal vehicles, stat bars, and a `CapsLock` / `G` **Special Ability** meter:
1. **Michael De Santa (Downtown / Rockford Hills — Black Tailgater Sedan)**:
   - *Special Ability — Bullet Time*: Slows world simulation to `35%` while on foot with a cool blue screen vignette and `2.5×` critical weapon damage.
2. **Franklin Clinton (Vespucci / Strawberry — White Buffalo S Muscle Car)**:
   - *Special Ability — Driving Focus*: Slows world time to `40%` while behind the wheel with gold screen grading, `3×` cornering grip, and razor-sharp weaving through high-speed traffic.
3. **Trevor Philips (Port Docks / LSIA — Red Bodhi Off-Road Truck)**:
   - *Special Ability — Red Mist Rampage*: Bathes the screen in a fiery orange filter, reduces incoming damage by `80%`, and triples all weapon, explosive, and melee damage.
- **Iconic Satellite Sky-Cam Transition**: Switching between Michael (`1`), Franklin (`2`), and Trevor (`3`) (or holding `Alt` to open the bottom-right **3-Way Character Wheel**) launches the camera **3 steps straight up into the stratosphere** with satellite cloud passes and thudding bass stingers, pans across the 3D city map, and **dives 3 steps down** onto the selected character already walking or driving!

### 4. Third-Person Combat, Slow-Mo Radial Weapon Wheel (`Tab`) & 6 Vehicle Classes
- **On-Foot & Combat Controls**: `WASD` move, `Shift` sprint, `Space` jump/climb, `F` hijack/enter/exit vehicle, Right-Click over-the-shoulder precision aim, Left-Click fire, `Q` snap to cover.
- **GTA V Slow-Motion Radial Weapon Wheel (`Hold Tab` or Keys `4`–`9`)**:
  - Holding `Tab` slows time to `25%`, applies a subtle blur vignette, and opens the octagonal radial wheel displaying weapon stats (Damage, Fire Rate, Accuracy, Range) and ammo across 6 slots:
    1. **Unarmed / Melee Fist**
    2. **Combat Pistol** (crisp semi-auto sidearm)
    3. **Micro SMG** (high-rate automatic; also usable for **one-handed drive-by shooting** from any vehicle!)
    4. **Carbine Rifle** (long-range tactical assault rifle with tracer rounds)
    5. **Pump Shotgun** (heavy close-range pellet spread with ragdoll knockback)
    6. **RPG & Sticky Bombs** (fires smoke-trailing rockets that send cars flipping through the air in fiery 3D shockwave explosions)
- **6 Drivable & Flyable 3D Vehicle Classes with Suspension & Drift Physics**:
  1. **Pegassi Zentorno (Supercar)**: Extreme acceleration, mid-engine roar, and scissor-door entry.
  2. **Bravado Gauntlet (Muscle)**: Heavy V8 torque and smoky `Space` handbrake burnouts/drifts.
  3. **Vapid LSPD Interceptor (Police Cruiser)**: Working siren & lightbar (`E` key) that parts traffic.
  4. **Pegassi Bati 801 (Sport Motorcycle)**: Lean-into-corners bike physics and `Ctrl` wheelies.
  5. **Karin Kuruma (Armored Heist Sedan)**: Bullet-resistant windows and high ramming durability.
  6. **Nagasaki Buzzard (Attack Helicopter)**: Full 3D flight controls (`W`/`S` collective climb/descend, `A`/`D` yaw, Arrow keys pitch/roll) armed with twin miniguns and dual-salvo rockets!

### 5. 5-Star LSPD Wanted System, Los Santos Customs & iFruit Smartphone (`Up` / `M`)
- **5-Star Wanted Escalation & Line-of-Sight Evasion**:
  - Top-right flashing **1 to 5 Wanted Stars** with red/blue flashing radar cones on the mini-map:
    - `★`: LSPD foot patrol pursues.
    - `★★`: LSPD cruisers engage with sirens and pit maneuvers.
    - `★★★`: **Police Maverick Helicopter** tracks you from above with a sweeping volumetric searchlight + spike-strip roadblocks.
    - `★★★★`–`★★★★★`: **NOOSE Tactical SUVs** and armored swat teams converge from all avenues; breaking line-of-sight in alleys or parking garages turns the radar cones grey until the stars blink out!
- **Los Santos Customs Mod Garage**:
  - Drive into the Strawberry garage to open the interactive customization menu: **Repair Vehicle (`$500`)**, **Respray (Metallic, Matte, Chrome, Pearlescent)**, **Neon Underglow Kits**, **EMS Engine Upgrade Tier 4**, and **Turbo Tuning**.
- **Interactive On-Screen iFruit Smartphone (`Up Arrow` or `M`)**:
  - Slides up in the bottom-right corner with 6 working apps:
    1. **Heists & Contracts** (Launch *"Fleeca Armored Van Intercept"*, *"Simeon Exotic Repo"*, or *"Trevor's Airport Rampage"* with live GPS waypoints).
    2. **Legendary Motorsport / Pegasus** (Instant delivery of a Zentorno Supercar or Buzzard Helicopter right to your street).
    3. **Lester ("Remove Wanted Level")** (Clears active LSPD stars for `$1,000`).
    4. **Director Weather & Time Control** (Switch instantly between `Midday Sun`, `Golden Hour Sunset`, `Night Neon`, and `Thunderstorm`).
    5. **Maze Bank Account** (Displays live transaction log and individual balances for Michael, Franklin, and Trevor).
    6. **Quick Save / Reset World** (Resets or reloads demo state).

### 6. Authentic GTA V Rectangular Radar HUD, Radio Wheel (`R`) & Web Audio Synth
- **Authentic Bottom-Left Rectangular 3D GPS Radar**:
  - Rotates with player camera heading, renders the Los Santos street grid, player arrow, vehicle icons, police vision cones, and a **purple GPS route line** dynamically calculated to your active mission or custom map waypoint, underlined by the signature **3-segment bar**: **Green Health (`50%`)**, **Blue Armor (`25%`)**, and **Yellow Special Ability (`25%`)**.
- **Cinematic Overlays**: Slow-motion desaturation smash-cut for **"WASTED"** / **"BUSTED"** and the gold **"MISSION PASSED — RESPECT +"** summary card with cash breakdown.
- **Procedural Web Audio API Sound & Radio Wheel (`Hold R`)**:
  - Circular **Los Santos Radio Wheel** with 4 procedural stations (*Non-Stop-Pop FM*, *Radio Mirror Park Synthwave*, *Los Santos Rock Radio*, *West Coast Classics Beat*), plus RPM-modulated V8/V12 engine synthesis, turbo flutter, tire screech, helicopter rotor blades, gunshots, explosions, and police dispatch radio chatter.
- Persist each protagonist's cash, weapon loadout, customized garage vehicles, and completed missions in `localStorage` (`gta5_lossantos_save_v1`) with a one-click **"Reset / Load Heist Demo"** action.

### 7. Self-Verification
- Serve the game locally, open it in a browser, verify 0 console errors, and test switching between Michael, Franklin, and Trevor (`1`/`2`/`3` Sky-Cam), opening the Weapon Wheel (`Tab`), hijacking and drifting a car, entering Los Santos Customs, opening the iFruit phone (`Up`/`M`), flying the Buzzard helicopter, and triggering a Wanted chase.
