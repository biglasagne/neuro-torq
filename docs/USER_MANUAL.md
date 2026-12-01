# NeuroVIST — Complete Illustrated User Manual

Welcome to **NeuroVIST**, a medical-grade browser simulator for **acute ischemic stroke mechanical thrombectomy**, modeled on modern biplane neuro-angiography suites (Siemens *ARTIS icono* / Philips *Azurion*).

> **Live Simulator:** [https://biglasagne.github.io/neurovist-thrombectomy-sim/](https://biglasagne.github.io/neurovist-thrombectomy-sim/)
> **Interactive Web Manual (with search, dark/light toggle & click-to-zoom):** [https://biglasagne.github.io/neurovist-thrombectomy-sim/docs/](https://biglasagne.github.io/neurovist-thrombectomy-sim/docs/)

---

## Table of Contents

1. [60-Second Quick Start](#60-second-quick-start)
2. [Case Prep & Real Patient Scans](#1-case-prep--real-patient-scans)
3. [Biplane Angio Suite Layout](#2-biplane-angio-suite-layout)
4. [Fluoroscopy, Polychromatic DSA & Angle-Tracking 3D Roadmap](#3-fluoroscopy-polychromatic-dsa--angle-tracking-3d-roadmap)
5. [C-Arm & DSA Tools Drawer](#4-c-arm--dsa-tools-drawer)
6. [Workflow A: Solumbra Stentriever & Active Push-and-Fluff](#5-workflow-a-solumbra-stentriever--active-push-and-fluff)
7. [Workflow B: ADAPT Direct Aspiration, 35° Bevel & Cyclic 2 Hz](#6-workflow-b-adapt-direct-aspiration-35-bevel--cyclic-2-hz)
8. [Real-World Complications, 3DRA & Table-Side *syngo DynaCT*](#7-real-world-complications-3dra--table-side-syngo-dynact)
9. [Control DSA, Cine Replay & *syngo iFlow* Perfusion](#8-control-dsa-cine-replay--syngo-iflow-perfusion)
10. [Fellowship Blind Exam Mode, Case Debrief & ALARA Skin Dose](#9-fellowship-blind-exam-mode-case-debrief--alara-skin-dose)
11. [Complete Keyboard, Mouse & DIY USB Rig Reference](#10-complete-keyboard-mouse--diy-usb-rig-reference)
12. [Clinical Safety Tips & Troubleshooting](#11-clinical-safety-tips--troubleshooting)

---

## 60-Second Quick Start

1. **Launch Case Prep:** NeuroVIST opens with a real patient head CTA (`TopCoW CTA #004`, proximal Right M1 occlusion) pre-loaded. Keep **Practice** selected and click **Open in Angio Suite →**.
2. **Follow the Live Guidance Strip — or click Auto Demo (`P`):** The single-line top strip guides you through `Step 1/8 → Step 8/8` with 1-click contextual actions. Press **`P`** anytime to watch a complete first-pass `mTICI 3` procedure; press any key to take manual control immediately.
3. **Core 5 Keys:**
   - **`1`–`5`** — Select device (`1` BGC · `2` 6F Asp · `3` Micro · `4` Wire · `5` Stent)
   - **`W` / `S`** — Advance / retract (hold **`Shift`** for fine precision)
   - **`A` / `D`** — Rotate wire J-tip or 6F 35° aspiration bevel (tap = ±15°, hold = continuous)
   - **`X`** — Run timed DSA angiogram
   - **`R`** — Lock live angle-tracking **`3D ROADMAP`**

---

## 1. Case Prep & Real Patient Scans

![Case Prep Workstation with TopCoW 2024 CTA/MRA worklist, 3-plane MPR, 3D Vascular Twin, and Practice/Exam switch](../public/docs/screenshots/01-case-prep-mpr.png)

- **Patient Worklist (Left):** Includes **3 real anonymized patient scans** from the *TopCoW 2024* dataset (Right M1 CTA, Basilar Tip CTA, Left M1 3T TOF-MRA) plus **4 structured training scenarios** (Type I/III aortic arches, M2 superior division, Carotid-T).
- **Synchronized 3-Plane MPR (Top):** Scroll slices on **Axial (Z)**, **Coronal (Y)**, and **Sagittal (X)** planes. Switch clinical window presets (**CTA**, **Brain**, **Bone**, **MRA**, **MIP**), toggle vessel segmentation overlay, or click **Center Clot**.
- **Interactive Clot Placement & Scan Import:** Click any artery on the MPR or 3D Vascular Twin to move the occlusion. Import local `.nii.gz`, multi-slice `.dcm` DICOM series, or 2D angiography images via **Import hospital scan**.
- **Pre-Op Anatomy Intelligence Strip:** Automatically computes **Arch Type**, **ICA Siphon Tortuosity Grade (I–IV)**, **Target Caliber (mm)**, **Clot-to-Bifurcation Distance**, **Optimal Non-Foreshortened Plane A Working Angle**, and recommended strategy for both built-in TopCoW scans and custom hospital imports.
- **Advanced Thrombus Setup & Mode:** Expand **Advanced segmentation & thrombus setup** to tune clot length (`6–24 mm`) and histology (**Soft**, **Mixed**, or **Firm / calcified**). Choose **Practice** or **Exam** (Fellowship Blind Exam) before clicking **Open in Angio Suite →**.

---

## 2. Biplane Angio Suite Layout

![Biplane Angio Suite showing Plane A Frontal, Plane B Lateral, 3D Vascular Twin, top vitals bar, and 4-zone Bedside Console](../public/docs/screenshots/02-native-fluoroscopy.png)

- **Smooth Fresnel Glass 3D Vascular Twin (`FLOW` toggle):** Seamless 16-sided translucent glass arteries with live endoluminal wire tracking (the `0.014″` J-tip elastically deflects along the inner wall, inducing realistic focal arterial wall tenting and whole-segment shift without ever escaping the lumen).

![Macro close-up of smooth Fresnel glass 3D Vascular Twin and endoluminal J-tip microwire](../public/docs/screenshots/18-smooth-3d-twin-wire-biomechanics.png)

- **Top Header Bar:** Active patient/modality badge, live ECG & blood pressure, fluoroscopy time, radiation DAP (`mGy·cm²`), iodine contrast volume (`mL`), live `mTICI`, cath-lab audio toggle, **Controls**, and **End Case**.
- **Procedure & Layout Toolbar:** 5-step clinical progress strip (`1 Baseline DSA → 5 Control DSA`), viewport layout toggle (**Biplane**, **Biplane + 3D**, **Plane A + 3D**), **Replay DSA**, **Auto Demo**, **Proctor**, **Exam**, and `?`.
- **4-Zone Bedside Console (Bottom):**
  1. **Coaxial Stack (`1–5`):** Select active catheter/wire and see its live anatomical location.
  2. **Drive & Torque:** Advance/Retract, proportional push/pull slider, live **Tip Force (N)** & **Vessel Shift (mm)**, and the rotary **J-Tip / Bevel 35°** torque dial.
  3. **X-Ray & Angio:** **Fluoro (`Space`)**, **Inject (`C`)**, **DSA (`X`)**, **Roadmap (`R`)**, and **C-Arm & DSA Tools** drawer.
  4. **Thrombectomy:** **BGC Balloon (`B`)**, **Aspiration (`V`)**, and **Deploy Stent (`U`)** — contextual pills (`Cyclic 2Hz`, `Fluff +35%`) appear strictly while active so the console stays uncluttered at rest.

---

## 3. Fluoroscopy, Polychromatic DSA & Angle-Tracking 3D Roadmap

### WebGL2 Polychromatic Baseline DSA

NeuroVIST renders X-ray images via a **3-pass WebGL2 GPU pipeline** simulating a 6-bin NIST polychromatic spectrum (`31–80 keV`) with true **33.17 keV iodine K-edge** and **78.39 keV platinum K-edge** absorption, bone beam-hardening, CsI quantum grain, and logarithmic subtraction bone-edge ghosts.

Press **`X`** (or click **Run Baseline DSA**) to identify the abrupt arterial occlusion meniscus:

![WebGL2 Polychromatic Baseline DSA showing blunt Right M1 occlusion cutoff and bone subtraction ghosts](../public/docs/screenshots/03-polychromatic-baseline-dsa.png)

### Live Angle-Tracking `3D ROADMAP`

Press **`R`** (or click **Capture Roadmap**) once arterial opacification peaks. NeuroVIST engages **`3D ROADMAP`**: a translucent silver-white arterial tree overlaid onto live fluoroscopy.

Drag either detector canvas to rotate the C-arm to any oblique working angle (e.g., `LAO 37° CRAN 23°`), pan (`Shift`+drag), or zoom (wheel). The 3D arterial mask dynamically re-projects pixel-locked onto the rotated skull and coaxial devices **without injecting additional contrast**:

![Angle-tracking 3D Roadmap dynamically re-projected and locked at LAO 37 CRAN 23](../public/docs/screenshots/04-3d-roadmap-angle-tracking.png)

---

## 4. C-Arm & DSA Tools Drawer

Click **C-Arm & DSA Tools** in Zone 3 to open the compact drawer for projections, collimation, post-processing, and optional teaching overlays:

![C-Arm and DSA Tools drawer showing Working Views, FOV magnification, collimation shutters, Auto Pixel Shift, Landmarking, and Teaching Overlays](../public/docs/screenshots/05-carm-dsa-tools.png)

- **Working Views:** Instant presets (*AP Townes*, *Lateral*, *R-M1 Working*, *L-M2 Working*, *Basilar Tip*, *Arch LAO 35°*).
- **FOV & Collimation:** Magnify `32 → 22 → 16 → 11 cm` and tighten X/Y shutters to cut DAP dose and sharpen contrast.
- **DSA Image Tools:** **Auto Pixel Shift** / manual `ΔX, ΔY` to remove motion bone ghosts, plus **Landmarking (%)** bone reference mix.
- **Contrast Injection:** Rate (`3 / 5 / 8 mL/s`) and injection lumen selector.
- **Teaching Overlays & Safe Reset:** Optional *3D Vessel Overlay*, *C-Arm Beams in 3D*, *Vessel Labels*, and a 2-click **Confirm Reset?** guard.

---

## 5. Workflow A: Solumbra Stentriever & Active Push-and-Fluff

1. Run **Baseline DSA (`X`)** and lock **`3D ROADMAP` (`R`)**.
2. Select **`4 0.014″ Wire`** (`4`), steer across bifurcations using **`A`/`D`** J-tip torque and advance (`W`) past the thrombus.
3. Track **`3 Micro`** (`3`) distal to the clot, then advance **`2 6F Asp`** (`2`) up to the proximal clot face (`2–6 mm`).
4. Press **`U` (Deploy Stent)** to unsheathe the Solitaire X stentriever across the thrombus.
5. *(Optional)* Press **`Shift+U`** or click the inline **`Fluff`** pill to activate **Active Push-and-Fluff (`+35%` radial flare)** for faster clot integration and stronger retention around sharp siphon curves.
6. Once integration reaches `≥ 65–100%`, inflate **BGC Balloon (`B`)**, turn **Aspiration (`V`)** ON, select **`5 Stent`** (`5`), and retract gently (`S`, keep `< 10 mm/s`).

![Solitaire X Stentriever deployed across M1 clot with Active Push-and-Fluff (+35%) engaged](../public/docs/screenshots/06-stentriever-push-fluff.png)

---

## 6. Workflow B: ADAPT Direct Aspiration, 35° Bevel & Cyclic 2 Hz

For direct aspiration (**ADAPT**), NeuroVIST runs a **local 3D clot-face micro-CFD wake solver** (`512` velocity tracers) coupled to a **compressible porous viscoelastic clot plug** in Rust/WASM:

![ADAPT Cyclic 2 Hz unlocking and corking a firm clot with emerald Bevel 35 degree dial, Gap 1.8 mm Suction 85%, and 3D micro-CFD wake](../public/docs/screenshots/07-cyclic-aspiration-3d-micro-cfd.png)

1. **Close the Gap to `≤ 2.0 mm`:** Select **`2 6F Asp`** (`2`) and advance to the proximal clot face. Zone 2 automatically reveals plain-English **`Gap X.X mm · Suction XX%`** — closing from `5 mm` to `≤ 2 mm` increases 3D sink capture from `<25%` to `>85%`.
2. **Align the 35° Angled Bevel:** When `6F Asp` is selected, Zone 2's torque dial transforms into **`BEVEL 35°`**, and the 3D Twin renders a rotating 35° beveled platinum cuff surrounded by glowing 3D wake tracers. Rotate with **`A`/`D`** until the dial turns **emerald** (`Suction ≥ 80%`).
3. **Engage Vacuum & Switch to Cyclic 2 Hz on Firm Clots:** Press **`V`** to turn Aspiration ON; the inline **`Static → 2Hz`** pill appears beside it. Soft/mixed clots cork under static `-28.6 inHg`, while **Firm / calcified clots** stall at the rim (`Rim lock`). Click **Switch to Cyclic 2Hz** (or **`Shift+V`**) to oscillate `-18 ↔ -28.6 inHg` at `2 Hz`, expelling pore fluid to clear rim lock, cork the clot (`100%`), and gain `+35%` withdrawal retention.

---

## 7. Real-World Complications, 3DRA & Table-Side *syngo DynaCT*

NeuroVIST models three realistic intra-procedural complications — triggered naturally by aggressive high-force driving or launched on demand via **Spasm Drill** and **Perf. Drill** inside **C-Arm & DSA Tools**:

- **Ophthalmic Artery Ledge & Mechanical Vasospasm + IA Verapamil:** Advancing an unbridged 6F catheter around the siphon can snag on the ophthalmic ledge (clear by advancing Microcatheter `3` ahead, aligning the 35° bevel, or stentriever anchoring). Aggressive tracking induces focal **mechanical vasospasm** (narrowing vessel caliber on WebGL2 DSA, 3D Roadmap & 3D Twin); click **Infuse IA Verapamil** on the Guidance Strip to smoothly restore caliber and flow.

![Intracranial R-MCA M1 mechanical vasospasm with 1-click Infuse IA Verapamil rescue banner](../public/docs/screenshots/14-vasospasm-verapamil.png)

- **Vessel Perforation, SAH Extravasation & Emergency BGC Tamponade:** Excessive sustained wall stress ruptures the artery, producing a live **pulsatile SAH contrast extravasation cloud**, rising **ICP**, and **Cushing reflex vitals** (bradycardia + hypertension + solemn ECG tone). Immediately inflate **BGC Balloon (`B`)** and hold continuous flow arrest until tamponade seals the rent.

![Intracranial M1 vessel perforation showing SAH contrast extravasation cloud, Cushing reflex vitals, ICP 26, and Inflate BGC tamponade CTA](../public/docs/screenshots/15-perforation-sah-tamponade.png)

- **200° `3DRA` Working-Angle Spin & Table-Side *syngo DynaCT*:** Click **3DRA Angle Spin** inside *C-Arm & DSA Tools* to sweep Plane A through 200° and auto-snap to the non-foreshortened Optimal Working Angle. Click **Table-Side DynaCT** (or **DynaCT Check** in Debrief) to reconstruct Axial & Coronal brain-window (`W:90 L:40 HU`) cone-beam CT slices confirming hemorrhage-free parenchyma or revealing bright hyperdense Sylvian SAH/extravasation (`+150..+430 HU`):

![Table-Side syngo DynaCT Hemorrhage Check showing Axial and Coronal brain window CT slices with +430 HU right Sylvian SAH](../public/docs/screenshots/16-table-side-dynact-sah.png)

---

## 8. Control DSA, Cine Replay & *syngo iFlow* Perfusion

After clot extraction, press **`X`** to run a **Control DSA** confirming `mTICI 3` antegrade filling of all distal cortical branches:

![Control DSA confirming First-Pass mTICI 3 complete arterial reperfusion](../public/docs/screenshots/08-control-dsa-mtici3.png)

Click **Replay DSA** in the toolbar to scrub frame-by-frame through **Mask → Arterial → Capillary → Venous** phases (including staggered dural venous sinus filling):

![DSA Cine Replay scrubber inspecting late venous sinus drainage](../public/docs/screenshots/09-control-dsa-venous-cine.png)

Inside the docked DSA Cine Bar, click **`iFlow`** to compute a real-time **Siemens *syngo iFlow* color-coded Time-to-Peak (TTP)** map. Click Plane A to move **ROI 1 (Proximal)** and **ROI 2 (Distal)** and read the live **Time-Density Curves** and **Cerebral Circulation Time (CCT)**:

![syngo iFlow color-coded TTP perfusion map and dual-ROI Time-Density Curve showing CCT 4.6 seconds](../public/docs/screenshots/10-iflow-parametric-perfusion.png)

---

## 9. Fellowship Blind Exam Mode, Case Debrief & ALARA Skin Dose

Toggle **Exam** in Case Prep or the Angio toolbar to enter **Fellowship Blind Exam Mode**: full-width pure biplane fluoroscopy with the 3D Twin, Guidance Strip, Proctor, Auto Demo, steering cues, and live `mTICI` completely hidden until Case Debrief:

![Fellowship Blind Exam Mode in pure biplane fluoroscopy with all aids hidden](../public/docs/screenshots/11-blind-exam-mode.png)

Click **View Case Debrief** / **End Case** to inspect all 7 clinical benchmarks, compare your tip force and vessel shift against the green **Attending Band (`1.2–6.2 N`)** in the **Force & Ghost** tab, and export an illustrated **PDF** report, **DICOM-SR JSON** log, or clipboard summary:

![Case Debrief modal showing mTICI 3 scorecard, Force and Ghost chart against Attending Band, and Export PDF/JSON tools](../public/docs/screenshots/12-case-debrief-force-ghost.png)

Select the **Skin Dose** tab inside Case Debrief to inspect the `18×9` cranial entrance **Peak Skin Dose (PSD)** ALARA heatmap separating Plane A and Plane B beam footprints, or click **DynaCT Check** directly from the footer:

![Case Debrief Skin Dose tab showing 18x9 ALARA cranial radiation heatmap and DynaCT Check button](../public/docs/screenshots/17-alara-skin-dose-debrief.png)

---

## 10. Complete Keyboard, Mouse & DIY USB Rig Reference

Press **`?`** (or click **Controls**) anytime to inspect the zero-scroll shortcut card, live **WASM (1D + 3D Micro-CFD)** / **GPU (WebGL2 Polychromatic)** status, or connect a low-cost **WebSerial DIY USB catheter rig** (`115200 baud`, Chrome/Edge):

![Controls and Clinical Workflow Guide showing keyboard/mouse reference, WASM/GPU engine badges, and Connect USB Rig](../public/docs/screenshots/13-controls-hardware-rig.png)

| Input | Action |
| :--- | :--- |
| **`1` – `5`** | Select device (`1` BGC · `2` 6F Asp · `3` Micro · `4` 0.014″ Wire · `5` Stent) |
| **`W` / `S`** or **`↑` / `↓`** | Advance / retract active device (hold **`Shift`** for fine precision) |
| **`A` / `D`** or **`←` / `→`** | Tap ±15° or hold to rotate wire J-tip (`4`) or 6F 35° bevel (`2`) |
| **`Space` (hold)** | Live Fluoroscopy foot pedal (release for Last Image Hold) |
| **`C` (hold)** | Inject iodine contrast through active catheter lumen |
| **`X` · `R`** | **`X`**: Timed DSA Cine · **`R`**: Angle-tracking `3D ROADMAP` |
| **`B`** | Inflate / deflate 8F Balloon Guide Catheter (flow arrest) |
| **`V` · `Shift+V`** | **`V`**: Vacuum ON/OFF · **`Shift+V`**: Static vs **Cyclic 2 Hz** |
| **`U` · `Shift+U`** | **`U`**: Deploy / resheathe Stent · **`Shift+U`**: **Push-and-Fluff (+35%)** |
| **`P`** | Start / pause live clinical Auto Demo |
| **Mouse on Fluoro** | Drag: C-arm angle · `Shift`+Drag: pan · Wheel: FOV zoom · Double-click: reset |
| **`?` / `H`** | Toggle Controls & Clinical Workflow Guide |

---

## 11. Clinical Safety Tips & Troubleshooting

- **M1 Perforator Stretch:** Keep **Vessel Shift `< 4.0 mm`** and withdrawal speed **`< 10 mm/s`** during clot retrieval.
- **Sharp-Bend Shear-Off:** Dock your 6F aspiration catheter near the thrombus (SAVE) or enable **Push-and-Fluff** before pulling a stentriever around the carotid siphon.
- **Firm Clot Rim-Lock:** If a firm/calcified thrombus stalls at ~42% ingestion under static suction, align the **35° bevel** (`≥ 80%` emerald) and engage **Cyclic 2 Hz (`Shift+V`)**.
- **Smooth GPU Rendering:** Use desktop Chrome, Edge, Firefox, or Safari with hardware WebGL2 enabled (verify `GPU (WebGL2 Polychromatic)` in Controls `?`).
- **Disclaimer:** NeuroVIST is an educational and research simulator, not a certified clinical device. Real anonymized scans are from the **TopCoW 2024 Benchmark** (University Hospital Zurich, CC-BY-NC-SA 4.0).
