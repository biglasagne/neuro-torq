# TORQ — Complete Illustrated Operator Manual

Welcome to **TORQ** — a precision, browser-based **acute ischemic stroke mechanical thrombectomy simulator** modeled on modern hospital biplane neuro-angiography suites (Siemens *ARTIS icono* / Philips *Azurion*).

> **Live Web Simulator:** [https://biglasagne.github.io/neuro-torq/](https://biglasagne.github.io/neuro-torq/)
> **Interactive Illustrated Web Manual (Vulcanite & Glacier + Silver-Chrome toggle, search & click-to-zoom):** [https://biglasagne.github.io/neuro-torq/docs/](https://biglasagne.github.io/neuro-torq/docs/)

---

## Suite Modules

| Module | Role |
| :--- | :--- |
| **Torq Cases** | Pre-operative case library with real **TopCoW 2024** CTA & 3T TOF-MRA scans, plain-language **Briefing**, synchronized 3-plane MPR **Scan & clot setup**, and drag-and-drop DICOM/NIfTI import. |
| **Torq Exam** | Fellowship Blind Exam mode — pure biplane X-rays with the 3D view, Guidance bar, checklist, steering cues, and demo locked off until scored **Results**. |
| **Torq Bench** | Native Chrome/Edge WebSerial (`115200 baud`) bridge for low-cost USB-C desktop catheter training rigs streaming push/pull, torque, syringe contrast, and foot-pedal inputs. |
| **Torq Kiosk** | One-click autonomous first-pass `mTICI 3` clinical demonstration (**Watch demo** / `P`) — touch any movement control to take over seamlessly. |

---

## Table of Contents

1. [60-Second Quick Start](#60-second-quick-start)
2. [Torq Cases & Real Patient Scans](#1-torq-cases--real-patient-scans)
3. [Procedure Screen & 3-Card Dock](#2-procedure-screen--3-card-dock)
4. [Fluoroscopy, Polychromatic DSA & Angle-Tracking 3D Roadmap](#3-fluoroscopy-polychromatic-dsa--angle-tracking-3d-roadmap)
5. [The More Drawer (View · Imaging · Training · Settings)](#4-the-more-drawer-view--imaging--training--settings)
6. [Workflow A: Solumbra Stent Retriever & Firm Grip (Push-and-Fluff)](#5-workflow-a-solumbra-stent-retriever--firm-grip-push-and-fluff)
7. [Workflow B: ADAPT Direct Aspiration, 35° Bevel & Pulsed 2 Hz](#6-workflow-b-adapt-direct-aspiration-35-bevel--pulsed-2-hz)
8. [Complications, 3D Spin (3DRA) & Table-Side CT Check (*syngo DynaCT*)](#7-complications-3d-spin-3dra--table-side-ct-check-syngo-dynact)
9. [Final Angiogram, Replay Bar & Colour Flow Map (*syngo iFlow*)](#8-final-angiogram-replay-bar--colour-flow-map-syngo-iflow)
10. [Torq Exam, Results Debrief & ALARA Skin Dose](#9-torq-exam-results-debrief--alara-skin-dose)
11. [Settings, In-App Themes, Shortcuts & Torq Bench USB-C Rig](#10-settings-in-app-themes-shortcuts--torq-bench-usb-c-rig)
12. [Clinical Safety Tips & Troubleshooting](#11-clinical-safety-tips--troubleshooting)

---

## 60-Second Quick Start

1. **Open Torq Cases & Press Start case:** TORQ opens with a real patient 3T TOF-MRA (`TopCoW MR #008`, Left M1 occlusion) pre-loaded on the **Briefing** tab. Keep **Guided** selected and click **Start case** — or click **Watch demo** to launch **Torq Kiosk** autonomous playback immediately.
2. **Follow the Guidance Bar (`Step 1 of 8` → `Step 8 of 8`):** The single calm **Guidance bar** beneath the monitors displays your current step, one-click primary actions, and pulsing highlights on the dock below. Press **`P`** anytime to start or stop the live demo; press any movement key to take manual control.
3. **Core 5 Controls:**
   - **`1`–`5`** — Pick device (`1` Balloon guide · `2` Aspiration · `3` Microcatheter · `4` Wire · `5` Stent retriever)
   - **`W` / `S`** — Advance / retract (hold **`Shift`** for fine precision)
   - **`A` / `D`** — Rotate wire J-tip (`4`) or 6F 35° aspiration bevel (`2`) (tap = ±15°, hold = continuous)
   - **`X`** — Run timed DSA **Angiogram**
   - **`R`** — Lock live angle-tracking **`3D ROADMAP`**

---

## 1. Torq Cases & Real Patient Scans

![Torq Cases workstation on the Scan and clot setup tab showing the TopCoW 2024 case list, 3-plane MPR, 3D Vascular Twin, Clot setup, and TORQ header](../public/docs/screenshots/01-case-prep-mpr.png)

- **Top Bar:** Features the **TORQ** octagonal mark, wide-tracked wordmark, and tagline on the left; **Manual**, **Help (`?`)**, and a quiet **Settings** gear menu (2-option Theme toggle: **Vulcanite & Glacier** / **Wetzlar Red**) on the right.
- **Case Library (Left — `Torq Cases`):** Includes **3 real anonymized patient scans** from the *TopCoW 2024* dataset (Right M1 CTA, Basilar tip CTA, Left M1 3T TOF-MRA), **4 training anatomy scenarios** (Type I/III aortic arches, Left M2 division, Right carotid terminus), and **Your scans** for local imports via **Import a scan…** or drag-and-drop (`.dcm` DICOM series, `.nii` / `.nii.gz` NIfTI, or `.png`/`.jpg`/`.webp` angiograms).
- **Briefing Tab (Default):** Shows the interactive **3D Vascular Twin** alongside three plain-language cards: **The problem**, **The plan** (recommended technique — Solumbra, SAVE, or ADAPT — with anatomy-aware guidance), and **Anatomy at a glance** (Aortic arch Type I–III, Carotid/Vertebral bends Grade I–IV, Artery width at the clot, Clot length & type, and tooltip readouts for optimal Plane A working angle and clot-to-bifurcation distance).
- **Scan & clot setup Tab:** Displays synchronized **Axial**, **Coronal**, and **Sagittal** MPR planes over the 3D Vascular Twin. Click any artery in any view to move the clot, adjust **Clot Length (`8–24 mm`)** and **Firmness (`Soft`, `Mixed`, `Firm`)**, switch **Scan display** presets (**Arteries**, **Brain**, **Bone**, **MR**), toggle **Thick slab** (MIP) or **Show vessels**, or expand **Vessel detection (advanced)** to tune HU/MR thresholding, skull stripping, and re-segmentation.
- **Launch Controls:** Toggle **Guided** vs **Exam** (*Torq Exam*), click **Watch demo**, or press **Start case**.

---

## 2. Procedure Screen & 3-Card Dock

![TORQ Procedure screen in Two X-rays plus 3D layout showing Plane A Frontal, Plane B Lateral, 3D Vascular Twin, Guidance bar, and 3-card Devices Move Actions dock](../public/docs/screenshots/02-native-fluoroscopy.png)

- **Smooth Fresnel Glass 3D Vascular Twin:** Seamless 16-sided translucent glass arteries with optional blood-flow animation and live endoluminal wire tracking (the `0.014″` J-tip elastically deflects along the inner lumen wall, inducing realistic focal arterial wall tenting and lateral vessel shift without ever escaping the lumen).

![Close-up of smooth Fresnel glass 3D Vascular Twin and endoluminal wire biomechanics curving through the carotid siphon into the MCA](../public/docs/screenshots/18-smooth-3d-twin-wire-biomechanics.png)

- **Spotless Top Header Bar:** **← Cases**, compact `TORQ` mark, case name & patient info, mode badge (`Guided` / `Exam` / `Demo`), 5-phase progress track (`1 Angiogram → 2 Roadmap → 3 Navigate → 4 Retrieve → 5 Confirm`), live `Time · X-ray · Contrast` counters, active **Bleeding · ICP** alarm chip if perforation occurs, sound mute, **Help (`?`)**, **More (`M`)**, and **Finish**.
- **Guidance Bar:** Calm single-row coach beneath the monitors showing `Step 1 of 8`–`Step 8 of 8`, plain-language instruction with keycaps, and at most one primary action button (or `Highlighted below` pointing at a dock hold control).
- **3-Card Control Dock (`Devices · Move · Actions`):**
  1. **Devices (`1`–`5`):** Select active instrument (`1 Balloon guide` [8F BGC] · `2 Aspiration` [6F] · `3 Microcatheter` [0.021″] · `4 Wire` [0.014″] · `5 Stent retriever`) with identity color dots, live tip location, and active state labels (`Inflated`, `Suction on`, `Deployed`).
  2. **Move:** **Retract (`S`)** / **Advance (`W`)** hold buttons, interactive rotary **Steering dial** with **Steer left (`A`)** / **Steer right (`D`)** (J-tip on Wire; 35° angled bevel on Aspiration), live **Force (N)** meter, and guided fork alignment / suction distance readout. Enable **Precision controls** in **More → Settings** to reveal a spring-return **Speed lever**, `±2.5 mm` **Small-step buttons**, and manual **X-ray (`Space`)** button.
  3. **Actions:** 2×3 grid — **Angiogram (`X`)**, **Roadmap (`R`)**, **Contrast puff (`C`)**, **Balloon (`B`)**, **Suction (`V`)**, and **Deploy stent / Resheath stent (`U`)** with live grip progress bar. The card header provides **Replay** plus contextual pills (**Pulsed `Shift+V`** and **Firm grip `Shift+U`**) strictly while active.

---

## 3. Fluoroscopy, Polychromatic DSA & Angle-Tracking 3D Roadmap

### WebGL2 Polychromatic Baseline DSA

TORQ renders X-ray images via a **3-pass WebGL2 GPU pipeline** simulating a 6-bin NIST polychromatic spectrum (`31–80 keV`) with true **33.17 keV iodine K-edge** and **78.39 keV platinum K-edge** attenuation, bone beam-hardening, CsI quantum grain, and logarithmic subtraction bone-edge ghosts.

Press **`X`** (or click **Angiogram** / **Run angiogram**) to identify the abrupt arterial occlusion meniscus:

![WebGL2 Polychromatic Baseline DSA showing blunt Right M1 occlusion cutoff and bone subtraction ghosts](../public/docs/screenshots/03-polychromatic-baseline-dsa.png)

### Live Angle-Tracking `3D ROADMAP`

Press **`R`** (or click **Roadmap** / **Capture roadmap**) once arterial opacification peaks. TORQ engages **`3D ROADMAP`**: a luminous silver-white arterial tree overlaid onto live fluoroscopy.

Drag either detector canvas to rotate the C-arm into any oblique working angle, pan (`Shift`+drag), or zoom (scroll wheel). The 3D arterial mask dynamically re-projects pixel-locked onto the rotated skull and coaxial stack **without injecting additional contrast**:

![Live angle-tracking 3D Roadmap with microwire and microcatheter advancing through the carotid siphon](../public/docs/screenshots/04-3d-roadmap-angle-tracking.png)

---

## 4. The `More` Drawer (View · Imaging · Training · Settings)

Click **More** in the top bar (or press **`M`**) to open the right-hand drawer organizing every secondary tool into four tabs:

![More drawer open on the View tab showing monitor layouts, X-ray angle presets, tilt sliders, zoom, collimation shutters, and overlays](../public/docs/screenshots/05-carm-dsa-tools.png)

- **View:** **Screens** layout picker (**X-ray + 3D**, **Two X-rays**, **Two X-rays + 3D**), **Frontal / Lateral** arm selector, **Best view for this case** + 6 presets (*AP Townes*, *Lateral 90°*, *Aortic arch*, *Right M1*, *Left M2*, *Basilar tip*), **Left / right tilt** (LAO/RAO) & **Head / foot tilt** (CRAN/CAUD), **Zoom** (`Wide 32` → `Closest 11 cm`), **Narrow the beam** collimation shutters, **Reset angles**, and **Overlays** (*Detailed read-outs on the X-ray*, *Show arteries on the X-ray*, *Artery names*, *Blood-flow animation in 3D*, *X-ray beams in 3D*).
- **Imaging:** **Replay last angiogram**, **Contrast** (**Injection speed** `3 / 5 / 8 mL/s` and **Inject through** lumen selector), **Clean up the angiogram** (**Align automatically** / manual pixel shift + **Bone landmarks %**), **3D spin — find the best angle** (200° 3DRA), **CT check for bleeding** (table-side *DynaCT*), and live **Highest dose on the skin** (`PSD mGy`) bar.
- **Training:** **Guidance** (`Guided` / `Exam`), **Watch demo (`P`)**, 8-step **Checklist**, **Practice an emergency** (**Artery spasm** / **Artery puncture** drills), and 2-click **Restart case** guard.
- **Settings:** 2-option **TORQ theme** picker (**Vulcanite & Glacier** / **Wetzlar Red**), **Sound** & **Precision controls**, **Controls and shortcuts (`?`)**, **User manual**, **Torq Bench (USB rig)** pairing, and live WASM/WebGL2 acceleration status.

---

## 5. Workflow A: Solumbra Stent Retriever & Firm Grip (Push-and-Fluff)

1. Run **Angiogram (`X`)** and lock **`3D ROADMAP` (`R`)**.
2. Select **`4 Wire`** (`4`), steer across bifurcations using **`A`/`D`** until the dock reads **Aligned**, and cross the thrombus (`W`; hold `Shift` in firm clots).
3. Track **`3 Microcatheter`** (`3`) distal to the clot, then advance **`2 Aspiration`** (`2`) up to the proximal clot face (`2–6 mm`).
4. Press **`U` (Deploy stent)** to unsheathe the Solitaire X stent retriever across the thrombus.
5. *(Optional)* Press **`Shift+U`** or click the inline **`Firm grip`** pill in the Actions header to activate **Active Push-and-Fluff (`+35%` radial flare)** for faster clot integration and stronger retention around tight siphon curves.
6. Once the button reads **`Gripped — pull back`**, inflate **Balloon (`B`)**, turn **Suction (`V`)** ON, select **`5 Stent retriever`** (`5`), and retract gently (**`Shift+S`**, keep `< 10 mm/s`).

![Stent retriever deployed across the M1 clot with Firm grip Push-and-Fluff active](../public/docs/screenshots/06-stentriever-push-fluff.png)

---

## 6. Workflow B: ADAPT Direct Aspiration, 35° Bevel & Pulsed 2 Hz

For direct aspiration (**ADAPT**), TORQ runs a **local 3D clot-face micro-CFD wake solver** (`512` velocity tracers) coupled to a **compressible porous viscoelastic clot plug** in Rust/WASM:

![ADAPT Pulsed 2 Hz aspiration engaged at the clot with aligned 35 degree bevel and 3D micro-CFD wake](../public/docs/screenshots/07-cyclic-aspiration-3d-micro-cfd.png)

1. **Close the Gap to `≤ 2.0 mm`:** Select **`2 Aspiration`** (`2`) and advance to the proximal clot face. The Move card reveals **`X.X mm from the clot · suction XX%`** — closing from `5 mm` to `≤ 2 mm` raises 3D sink capture from `<25%` to `>85%`.
2. **Align the 35° Angled Bevel:** With `2 Aspiration` active, the steering dial transforms into the **35° beveled catheter tip**, and the 3D Twin renders the obliquely cut cuff surrounded by glowing 3D wake tracers. Rotate with **`A`/`D`** until the dial highlights and shows **Aligned** (`≥ 80%`).
3. **Engage Suction & Switch to Pulsed 2 Hz on Firm Clots:** Press **`V`** to turn **Suction** ON; the inline **`Pulsed`** pill (`Shift+V`) appears in the Actions header. Soft/mixed clots cork under static `-28.6 inHg`, while **Firm** clots stall at the rim (`Clot stuck`). Click **Switch to pulsed suction** (or press **`Shift+V`**) to oscillate `-18 ↔ -28.6 inHg` at `2 Hz`, expelling pore fluid to clear rim-lock, achieve **`Clot captured`**, and gain `+35%` withdrawal retention.

---

## 7. Complications, 3D Spin (3DRA) & Table-Side CT Check (*syngo DynaCT*)

TORQ models three realistic intra-procedural complications — triggered naturally by aggressive high-force driving or launched on demand via **More → Training → Practice an emergency** (**Artery spasm** and **Artery puncture**):

- **Ophthalmic Artery Ledge & Artery Spasm + IA Verapamil:** Advancing an unbridged 6F catheter around the carotid siphon can snag on the ophthalmic ledge (clear by tracking `3 Microcatheter` ahead, aligning the 35° bevel, or stent anchoring). Aggressive tracking provokes focal **mechanical vasospasm** (narrowing vessel caliber on WebGL2 DSA, 3D Roadmap & 3D Twin); click **Give verapamil** on the Guidance bar to restore caliber and flow smoothly.

![Artery spasm complication in Right MCA M1 with 1-click Give verapamil rescue on the Guidance bar](../public/docs/screenshots/14-vasospasm-verapamil.png)

- **Artery Puncture, SAH Extravasation & Emergency Balloon Tamponade:** Sustained excessive wall stress ruptures the artery, producing a live **pulsatile SAH contrast extravasation cloud**, a flashing **`Bleeding · ICP`** alarm chip in the top header, and **Cushing reflex vitals**. Immediately press **`B`** (or click **Inflate balloon**) and hold continuous flow arrest until tamponade seals the rent.

![Artery puncture crisis showing SAH contrast extravasation, Bleeding ICP header alarm, and Urgent Inflate balloon rescue](../public/docs/screenshots/15-perforation-sah-tamponade.png)

- **3D Spin (`3DRA`) & Table-Side CT Check for Bleeding (*syngo DynaCT*):** Under **More → Imaging → 3D and CT**, click **3D spin — find the best angle** to sweep Plane A through 200° and snap to the optimal non-foreshortened working angle. Click **CT check for bleeding** (also in **Results → Export**) to reconstruct Axial & Coronal brain-window (`W 90 / L 40 HU`) cone-beam CT slices confirming hemorrhage-free parenchyma or revealing bright hyperdense Sylvian SAH (`+150..+430 HU`):

![Table-side CT check for bleeding DynaCT modal showing Axial and Coronal brain window slices with hyperdense right Sylvian SAH](../public/docs/screenshots/16-table-side-dynact-sah.png)

---

## 8. Final Angiogram, Replay Bar & Colour Flow Map (*syngo iFlow*)

After clot extraction and balloon deflation (`B`), press **`X`** to take a **Final angiogram (Control DSA)** confirming `mTICI 3` antegrade filling across all distal cortical branches:

![Control DSA confirming First-Pass mTICI 3 complete arterial reperfusion](../public/docs/screenshots/08-control-dsa-mtici3.png)

Click **Replay** in the Actions card header (or **More → Imaging → Replay last angiogram**) to dock the **Replay bar** beneath the monitors and scrub frame-by-frame through **before contrast → arterial → capillary → venous** phases (including staggered dural venous sinus drainage):

![Docked Replay bar inspecting late venous sinus drainage](../public/docs/screenshots/09-control-dsa-venous-cine.png)

Inside the Replay bar, click **Colour flow map** to compute a real-time **Siemens *syngo iFlow* color-coded Time-to-Peak (TTP)** map. Click the frontal X-ray to move **Point 1** (proximal) and **Point 2** (distal) and inspect the floating **Contrast arrival** dual-ROI Time-Density Curve card and **Delay / Slow** Cerebral Circulation Time (`CCT`) chip:

![Colour flow map syngo iFlow perfusion spectrum and Contrast arrival dual-ROI curve card](../public/docs/screenshots/10-iflow-parametric-perfusion.png)

---

## 9. Torq Exam, Results Debrief & ALARA Skin Dose

Select **Exam** in **Torq Cases** or switch **More → Training → Guidance → Exam** to enter **Torq Exam** (Fellowship Blind Exam Mode): full-width pure biplane fluoroscopy with the 3D Twin, phase progress track, Guidance bar, checklist, demo, and steering cues locked hidden until **Results**:

![Torq Exam Blind Exam mode in pure biplane fluoroscopy with Exam chip in top header and all aids hidden](../public/docs/screenshots/11-blind-exam-mode.png)

Click **Finish** in the top bar (or **See results** on the Guidance bar) to open **Results**. Inspect your `mTICI` outcome, `0–100` score ring, 5 headline cards, **Benchmarks** (7 clinical criteria), **What happened** event log, and **Force trace** (plotting Tip Force vs the **Expert range `1.2–6.2 N`** plus Artery stretch), or open the **Export** menu (**Copy summary**, **Save as PDF**, **Download data (JSON)** DICOM-SR, **CT check for bleeding**):

![Results debrief modal showing mTICI 3 scorecard, score ring, Force trace against Expert range, and Export menu](../public/docs/screenshots/12-case-debrief-force-ghost.png)

Select the **Skin dose** tab inside **Results** to inspect the `18×9` cranial entrance **Peak Skin Dose (PSD)** ALARA heatmap separating Plane A and Plane B beam footprints relative to the `2,000 mGy` deterministic limit:

![Results Skin dose tab showing 18x9 ALARA cranial entrance radiation heatmap](../public/docs/screenshots/17-alara-skin-dose-debrief.png)

---

## 10. Settings, In-App Themes, Shortcuts & Torq Bench USB-C Rig

Open **More (`M`) → Settings** (or the **Settings** popover in the **Torq Cases** top bar) to switch between the two calibrated **TORQ** themes live without resetting your case, toggle **Sound** and **Precision controls**, inspect WASM/WebGL2 status, or pair a **Torq Bench** low-cost USB-C catheter rig (`115200 baud`, Chrome/Edge WebSerial). Press **`?`** or **`H`** anywhere for the 3-tab **Controls** dialog (**Essentials · All shortcuts · Glossary**):

![More Settings panel showing Vulcanite and Glacier vs Wetzlar Red themes, Preferences, Help shortcuts, and Torq Bench USB rig](../public/docs/screenshots/13-controls-hardware-rig.png)

### Torq Bench Hardware Design (Low-Cost Opaque Matte Vulcanite Enclosure)

The companion **Torq Bench** desktop rig (`~$75–$85` off-the-shelf BOM; full build & Blender scripts in [`hardware/torq-bench/README.md`](../hardware/torq-bench/README.md)) uses a **solid opaque matte Vulcanite (`#121316`) 3D-printed two-piece enclosure**—eliminating fragile acrylic windows while shielding the dual `PMW3360` optical sensors from ambient room light. It combines dual-stage coaxial optical tracking, an `MG90S` active haptic friction brake (`0–2.4 N`), a `10 mL` slide-pot contrast syringe, and a triple USB foot pedal (`FLUORO / ROADMAP / ANGIO`) over a single `115200 baud` USB-C WebSerial link:

| Closed Matte Vulcanite Unit | Exploded 3D-Printed Assembly |
| :---: | :---: |
| ![Torq Bench opaque matte Vulcanite enclosure hero render](../public/docs/hardware/01-torq-bench-hero.jpg) | ![Torq Bench exploded assembly showing solid cover and internal sensors](../public/docs/hardware/02-torq-bench-exploded.jpg) |

| Dual Optical Tracking & Haptic Brake Macro | In-Practice Left M1 MRA Workstation |
| :---: | :---: |
| ![Torq Bench internal coaxial optics and active MG90S haptic brake macro](../public/docs/hardware/03-torq-bench-macro.jpg) | ![Torq Bench in-practice clinical workstation running TORQ Left M1 case](../public/docs/hardware/04-torq-bench-workstation.jpg) |

### In-App Themes (Settings)

| Theme | Palette | Typography |
| :--- | :--- | :--- |
| **Vulcanite & Glacier** *(default)* | Vulcanite `#121316` · Ice Highlight `#eef3f6` · Glacier Blue `#5bb6df` | Barlow + IBM Plex Mono |
| **Wetzlar Red** | Vulcanite `#121316` · Aluminum White `#f5f6f7` · Wetzlar Red `#c81e1e` | Barlow + IBM Plex Mono |

### Complete Keyboard & Mouse Reference

| Input | Action |
| :--- | :--- |
| **`1` – `5`** | Pick device (`1` Balloon guide · `2` Aspiration · `3` Microcatheter · `4` Wire · `5` Stent retriever) |
| **`W` / `S`** or **`↑` / `↓`** | Advance / retract active device (hold **`Shift`** for fine control) |
| **`A` / `D`** or **`←` / `→`** | Tap ±15° or hold to steer wire J-tip (`4`) or 6F 35° aspiration bevel (`2`) |
| **`Space` (hold)** | Manual live X-ray pedal (also engages automatically when moving; release for Last Image Hold) |
| **`C` (hold)** | Inject a contrast puff through active catheter lumen |
| **`X` · `R`** | **`X`**: Timed DSA **Angiogram** · **`R`**: Angle-tracking **`3D ROADMAP`** |
| **`B`** | Inflate / deflate 8F Balloon Guide Catheter (flow arrest) |
| **`V` · `Shift+V`** | **`V`**: **Suction** ON/OFF · **`Shift+V`**: Static vs **Pulsed 2 Hz** |
| **`U` · `Shift+U`** | **`U`**: Deploy / resheath stent · **`Shift+U`**: **Firm grip** (Push-and-Fluff `+35%`) |
| **`P`** | Start / stop **Torq Kiosk** live clinical demo |
| **`M`** | Open / close **More** drawer (`View · Imaging · Training · Settings`) |
| **`?` / `H` · `Esc`** | **`?` / `H`**: Open **Controls** dialog · **`Esc`**: Close active dialog, drawer, or replay |
| **Mouse on X-Ray** | Drag: tilt C-arm · `Shift`+Drag: move table (pan) · Scroll: zoom FOV · Double-click: recentre |
| **Mouse on 3D View** | Drag: orbit 3D Vascular Twin · Scroll: zoom |

---

## 11. Clinical Safety Tips & Troubleshooting

- **M1 Perforator Stretch:** Hold **`Shift+S`** during clot retrieval to keep withdrawal speed **`< 10 mm/s`** and **Artery stretch `< 4.0 mm`**.
- **Sharp-Bend Shear-Off:** Dock your 6F aspiration catheter near the thrombus (SAVE) or enable **Firm grip (`Shift+U`)** before pulling a stent retriever around the carotid siphon.
- **Firm Clot Rim-Lock:** If a firm clot stalls at ~42% ingestion (`Clot stuck`), align the **35° bevel** (`Aligned`, `≥ 80%`) and engage **Pulsed 2 Hz (`Shift+V`)**.
- **Hardware Acceleration:** Use desktop Chrome, Edge, Firefox, or Safari with hardware WebGL2 enabled — confirm *Physics engine: accelerated* and *X-ray engine: graphics card* at the bottom of **More → Settings**.
- **Disclaimer:** TORQ is an educational, research, and surgical-training simulator and is not a certified clinical device. Real anonymized scans are derived from the **TopCoW 2024 Benchmark** (University Hospital Zurich, CC-BY-NC-SA 4.0).
