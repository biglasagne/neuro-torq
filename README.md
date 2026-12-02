# TORQ — Neurointerventional Thrombectomy Simulator

Precision, browser-based **acute ischemic stroke mechanical thrombectomy simulator** powered by **WebGL2 multi-pass polychromatic X-ray rendering** and a compiled **Rust/WebAssembly** deformable vascular, porous thrombus, and local 3D micro-CFD physics engine.

![TORQ Biplane Procedure Screen with WebGL2 Polychromatic Baseline DSA and 3D Vascular Twin](public/docs/screenshots/03-polychromatic-baseline-dsa.png)

---

## Live App & Public Operator Manual

- **Live Web Simulator:** [**https://biglasagne.github.io/neuro-torq/**](https://biglasagne.github.io/neuro-torq/)
- **Interactive Illustrated User Manual (Web):** [**https://biglasagne.github.io/neuro-torq/docs/**](https://biglasagne.github.io/neuro-torq/docs/)
- **In-Repo Operator Manual (Markdown):** [**`docs/USER_MANUAL.md`**](docs/USER_MANUAL.md) — step-by-step illustrated guide covering **Torq Cases**, Polychromatic DSA, Angle-Tracking 3D Roadmap, Solumbra Firm Grip (Push-and-Fluff), ADAPT Pulsed 2 Hz + 35° Bevel + 3D Micro-CFD, Complications (Artery Spasm / Artery Puncture), 3D Spin & Table-Side *syngo DynaCT*, Colour Flow Map (*syngo iFlow*), **Torq Exam**, ALARA Peak Skin-Dose Heatmap, Results PDF/DICOM-SR export, in-app themes, and **Torq Bench** USB-C rig pairing.

---

## Suite Modules & In-App Themes

- **Torq Cases** — Pre-operative workstation with real anonymized **TopCoW 2024** head CTA (`#004`, `#003`) & 3T TOF-MRA (`#008`) scans, 4 training anatomy scenarios, plain-language **Briefing**, synchronized 3-plane MPR **Scan & clot setup**, click-to-move occlusion, and drag-and-drop `.dcm` / `.nii.gz` / 2D angiogram import.
- **Torq Exam** — Fellowship Blind Exam mode with pure full-width biplane fluoroscopy and all training aids (3D Twin, Guidance bar, checklist, steering cues, demo) locked off until scored **Results**.
- **Torq Bench** — Native Chrome/Edge **WebSerial** (`115200 baud`) bridge for low-cost USB-C desktop catheter training rigs streaming push/pull, torque, contrast puffs, and foot-pedal inputs.
- **Torq Kiosk** — One-click autonomous first-pass `mTICI 3` clinical demo (**Watch demo** / `P`) with seamless manual takeover on any control input.
- **Two Calibrated Console Themes (under Settings):**
  - **Vulcanite & Glacier** *(default)* — `#121316` Vulcanite chassis · `#eef3f6` Ice Highlight ink · `#5bb6df` Glacier Blue dot (Barlow + IBM Plex Mono)
  - **Wetzlar Red** — `#121316` Vulcanite chassis · `#f5f6f7` Aluminum White ink · `#c81e1e` Wetzlar Red dot (Barlow + IBM Plex Mono)

---

## Key Capabilities

| Pillar | Capabilities |
| :--- | :--- |
| **Torq Cases & Pre-Op Intelligence** | Real anonymized **TopCoW 2024** head CTA (`#004`, `#003`) & 3T TOF-MRA (`#008`) scans + 4 training scenarios; **Briefing** (Arch Type I–III, Carotid/Vertebral Siphon Grade I–IV, Caliber, Optimal Plane A Working Angle, Strategy) & **Scan & clot setup** (3-plane MPR, click-to-place clot, length `8–24 mm`, Soft/Mixed/Firm histology, `.nii.gz` & `.dcm` DICOM importer) |
| **WebGL2 Polychromatic X-Ray, `3D ROADMAP` & `DynaCT`** | 3-pass GPU pipeline: cached 3D skull raymarch + instanced `GL_FUNC_ADD` optical-depth FBO + 6-bin NIST spectral Beer-Lambert compositor (`33.17 keV` I / `78.39 keV` Pt K-edges, bone beam-hardening, dipole DSA ghosts, CsI grain, live vasospasm constriction & SAH extravasation) + angle-tracking **`3D ROADMAP`**, **200° 3D Spin (`3DRA`)**, and **CT check for bleeding** (table-side *syngo DynaCT*) |
| **Rust/WASM Physics, Wire Biomechanics & 3D Micro-CFD** | Compiled `neurovist_physics` WASM (`148 kB`): XPBD deformable arteries, **endoluminal wire & elastic J-tip deflection (zero wall escape)** with directional wall tenting & lateral vessel shift, smooth **16-sided Fresnel glass 3D Vascular Twin**, Ford 2005 pulsatility, **Solumbra Firm Grip / Push-and-Fluff (`+35%`)**, **ADAPT Pulsed `2 Hz`** porous clot ingestion, **512-tracer 3D micro-CFD wake** with **35° bevel**, ophthalmic ledge, artery spasm + IA Verapamil, and artery puncture + SAH balloon tamponade |
| **Perfusion, ALARA Dose & Assessment** | Docked **Replay** bar scrubber; **Colour flow map** (*syngo iFlow* color-coded TTP + clickable dual-ROI **Contrast arrival** curves & CCT); **ALARA `18×9` Cranial Peak Skin-Dose (`PSD`) Heatmap**; procedural WebAudio cath-lab & Cushing crisis soundscape; **Torq Exam** blind mode; **Results** debrief (**Benchmarks**, **What happened**, **Force trace** vs Expert range `1.2–6.2 N`, **Save as PDF** & **Download data JSON** DICOM-SR) |
| **Calm Precision Console & Torq Bench** | Wetzlar Vulcanite & Glacier console with strict progressive disclosure: spotless procedure header, `Step 1 of 8` **Guidance bar**, 3-card dock (`Devices · Move · Actions`), 4-tab **More** drawer (`View · Imaging · Training · Settings`), `?` **Controls** dialog (`Essentials · All shortcuts · Glossary`), and **Torq Bench** WebSerial USB-C rig integration |

---

## TORQ Bench — Low-Cost USB-C Hardware Rig (`~$75–$85`)

**TORQ Bench** pairs with **TORQ** over native Chrome/Edge **WebSerial (`115200 baud`)** using a **solid opaque matte Vulcanite 3D-printed enclosure** (light-tight optical bay with zero acrylic glass cost), dual `PMW3360` coaxial optical tracking, an `MG90S` active haptic friction brake (`0–2.4 N`), a `10 mL` slide-pot contrast syringe, and a triple USB foot pedal (`FLUORO / ROADMAP / ANGIO`). See [**`hardware/torq-bench/README.md`**](hardware/torq-bench/README.md) for the full BOM, WebSerial JSON schema, and reproducible Blender CAD/render scripts.

| Closed Matte Vulcanite Enclosure | In-Practice Workstation (Left M1 MRA) |
| :---: | :---: |
| ![TORQ Bench closed opaque matte Vulcanite hardware rig](public/docs/hardware/01-torq-bench-hero.jpg) | ![TORQ Bench in-practice clinical workstation running TORQ](public/docs/hardware/04-torq-bench-workstation.jpg) |

---

## Quick Local Development

### Prerequisites
- **Node.js 20+** and **npm**
- *(Optional, only if modifying Rust physics)* **Rust + `wasm-pack`**

### Run Locally
```bash
npm install
npm run dev
```
- Live simulator: `http://127.0.0.1:5173/`
- Interactive User Manual: `http://127.0.0.1:5173/docs/`

### Test & Production Build
```bash
# TypeScript, Coach & Physics/Imaging Unit Tests (Vitest)
npm test

# TypeScript Type Check
npm run typecheck

# Rust Physics Unit Tests
cd crates/neurovist-physics && cargo test && cd ../..

# Production build (outputs dist/ + dist/docs/)
npm run build
```

### Rebuilding the Rust/WASM Physics Kernel
```bash
cd crates/neurovist-physics
wasm-pack build --target web --release --out-dir ../../src/wasm/neurovist_physics
```

---

## Project Layout

```text
├── crates/neurovist-physics/     # Rust/WASM XPBD vessels, porous cyclic clot & 3D micro-CFD
├── docs/
│   ├── USER_MANUAL.md            # Complete GitHub-native illustrated TORQ Operator Manual
│   ├── RESEARCH_IMAGING_UX.md    # Radiographic physics & hospital UI research notes
│   └── RESEARCH_PHYSICS_FLUIDS.md# Hemodynamics, clot mechanics & micro-CFD research notes
├── hardware/torq-bench/          # Low-cost (~$75–$85) TORQ Bench BOM, WebSerial spec & Blender CAD scripts
├── public/
│   ├── docs/                     # Hosted interactive HTML Manual, 18 app screenshots & 4 TORQ Bench renders
│   └── real-cases/               # Processed TopCoW 2024 real CTA & 3T TOF-MRA datasets
├── src/
│   ├── components/               # CaseStudio, AngioSuite, CoachBar, VistControlDeck, MorePanel, MetricsModal, HelpDialog, DynaCtModal
│   ├── engine/                   # WebGL2 DRR & Polychromatic Angio, WASM bridge, Coach, iFlow, Audio, WebSerial
│   ├── state/                    # TORQ brand/theme store & user preferences
│   └── wasm/neurovist_physics/   # Pre-built release WebAssembly physics kernel
└── .github/workflows/            # Automated GitHub Pages CI/CD deployment
```

---

## Attribution & Educational Notice

- Real anonymized CTA and 3T TOF-MRA datasets are derived from the **TopCoW 2024 Benchmark** (*University Hospital Zurich*, licensed under [CC-BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)). See [`public/real-cases/ATTRIBUTION.txt`](public/real-cases/ATTRIBUTION.txt).
- **Disclaimer:** TORQ is an educational, research, and surgical-training simulator and is not a certified medical device.
