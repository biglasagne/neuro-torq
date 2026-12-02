# NeuroVIST — Vascular Twin & Mechanical Thrombectomy Simulator

Medical-grade, browser-based **acute ischemic stroke mechanical thrombectomy simulator** powered by **WebGL2 multi-pass polychromatic X-ray rendering** and a compiled **Rust/WebAssembly** deformable vascular, porous thrombus, and local 3D micro-CFD physics engine.

![NeuroVIST procedure screen: X-ray with roadmap, 3D view, guidance bar and control dock](public/docs/screenshots/05-roadmap.png)

---

## Live App & Public User Manual

- **Live Web Simulator:** [**https://biglasagne.github.io/neurovist-thrombectomy-sim/**](https://biglasagne.github.io/neurovist-thrombectomy-sim/)
- **Interactive Illustrated User Manual (Web):** [**https://biglasagne.github.io/neurovist-thrombectomy-sim/docs/**](https://biglasagne.github.io/neurovist-thrombectomy-sim/docs/)
- **In-Repo User Manual (Markdown):** [**`docs/USER_MANUAL.md`**](docs/USER_MANUAL.md) — step-by-step illustrated guide covering Case Prep, Polychromatic DSA, Angle-Tracking 3D Roadmap, Solumbra Push-and-Fluff, ADAPT Cyclic 2 Hz + 35° Bevel + 3D Micro-CFD, Real-World Complications (Vasospasm/Perforation), 3DRA & Table-Side *syngo DynaCT*, *syngo iFlow*, Blind Exam Mode, ALARA Peak Skin-Dose Heatmap, Case Debrief PDF/DICOM-SR export, and DIY USB Rig pairing.

---

## Key Capabilities

| Pillar | Capabilities |
| :--- | :--- |
| **Real Patient Data & Pre-Op Planner** | Real anonymized **TopCoW 2024** head CTA (`#004`, `#003`) & 3T TOF-MRA (`#008`) scans + 4 synthetic cases; synchronized 3-plane MPR; automatic **Pre-Op Anatomy Intelligence** (Arch Type, Siphon Grade, Caliber, Optimal Plane A Working Angle); click-to-place clot; live `.nii.gz` & `.dcm` DICOM importer |
| **WebGL2 Polychromatic X-Ray, `3D ROADMAP` & `DynaCT`** | 3-pass GPU pipeline: cached 3D skull raymarch + instanced `GL_FUNC_ADD` optical-depth FBO + 6-bin NIST spectral Beer-Lambert compositor (`33.17 keV` I / `78.39 keV` Pt K-edges, bone beam-hardening, dipole DSA ghosts, CsI grain, live vasospasm constriction & SAH extravasation) + angle-tracking **`3D ROADMAP`**, **200° `3DRA` Spin**, and **Table-Side *syngo DynaCT*** brain-window hemorrhage check |
| **Rust/WASM Physics, Wire Biomechanics & 3D Micro-CFD** | Compiled `neurovist_physics` WASM (`150.9 kB`): XPBD deformable arteries, **endoluminal wire & elastic J-tip knuckle deflection (zero wall escape)** with **Holzapfel directional wall tenting/bulging & lateral vessel shift**, smooth **16-sided Fresnel glass 3D Vascular Twin (`FLOW` toggle)**, Ford 2005 pulsatility, **Solumbra Active Push-and-Fluff (`+35%`)**, **Cyclic `2 Hz`** porous clot ingestion, **512-tracer 3D micro-CFD wake** with **35° bevel**, ophthalmic ledge, vasospasm + IA Verapamil, and perforation + SAH tamponade |
| **Perfusion, ALARA Dose & Assessment** | Docked **DSA Cine Replay** scrubber; Siemens ***syngo iFlow*** color-coded TTP + clickable dual-ROI TDC/CCT; **ALARA `18×9` Cranial Peak Skin-Dose (`PSD`) Heatmap**; procedural WebAudio cath-lab & Cushing crisis soundscape; **Fellowship Blind Exam Mode**; **Case Debrief** (`Force & Ghost` attending band, **Export PDF** & **DICOM-SR JSON**) |
| **Hospital Console & DIY USB Rig** | Minimal "Graphite & Mint" interface: one guidance bar that always shows the next step, a three-group control dock, and a single **More** panel for everything advanced (fits `1440×900` and `1280×800`) + Chrome/Edge **WebSerial** bridge for low-cost DIY USB catheter training rigs |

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
# TypeScript unit tests
npm test

# Rust Physics Unit Tests (10 tests)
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
│   ├── USER_MANUAL.md            # Complete GitHub-native illustrated User Manual
│   ├── RESEARCH_IMAGING_UX.md    # Radiographic physics & hospital UI research notes
│   └── RESEARCH_PHYSICS_FLUIDS.md# Hemodynamics, clot mechanics & micro-CFD research notes
├── public/
│   ├── docs/                     # Hosted interactive HTML User Manual & screenshots
│   └── real-cases/               # Processed TopCoW 2024 real CTA & 3T TOF-MRA datasets
├── src/
│   ├── components/               # CaseStudio, AngioSuite, CoachBar, VistControlDeck, MorePanel, FluoroscopyViewport, VascularTwin3D, ui
│   ├── engine/                   # WebGL2 DRR & Polychromatic Angio, WASM bridge, iFlow, Audio, WebSerial
│   └── wasm/neurovist_physics/   # Pre-built release WebAssembly physics kernel
└── .github/workflows/            # Automated GitHub Pages CI/CD deployment
```

---

## Attribution & Educational Notice

- Real anonymized CTA and 3T TOF-MRA datasets are derived from the **TopCoW 2024 Benchmark** (*University Hospital Zurich*, licensed under [CC-BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)). See [`public/real-cases/ATTRIBUTION.txt`](public/real-cases/ATTRIBUTION.txt).
- **Disclaimer:** NeuroVIST is an educational, research, and surgical-training simulator and is not a certified medical device.
