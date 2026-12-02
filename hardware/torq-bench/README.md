# TORQ Bench — Low-Cost USB-C Coaxial Endovascular Training Rig

Companion desktop hardware design for **TORQ** (`WebSerial @ 115200 baud`).

**TORQ Bench** is an open, low-cost (`~$75–$85` off-the-shelf BOM) coaxial catheter and guidewire training rig designed to look and feel like a clinical benchtop instrument. Rather than a fragile laser-cut clear acrylic window, the enclosure uses a **solid opaque matte Vulcanite (`#121316`) 3D-printed shell** with underside light baffles—cutting BOM cost, eliminating dust and glare, and creating a light-tight optical chamber that improves dual-`PMW3360` tracking reliability.

![TORQ Bench closed matte Vulcanite opaque enclosure hero render](../../public/docs/hardware/01-torq-bench-hero.jpg)

---

## Industrial & Mechanical Overview

| View | Highlights |
| :--- | :--- |
| ![TORQ Bench exploded 3D-printed assembly](../../public/docs/hardware/02-torq-bench-exploded.jpg) | **Modular 2-Piece Enclosure:** Matte Vulcanite CF-PETG lower tray (`220 × 110 × 46.5 mm`), brushed Silver-Chrome parting reveal collar & bulkhead plates, flush stainless M3 corner fasteners, and solid opaque top cover with datum markings (`01 CATHETER · COAXIAL BAY · 02 GUIDEWIRE · 03 HAPTIC BRAKE`). |
| ![TORQ Bench internal optics and active MG90S haptic brake macro](../../public/docs/hardware/03-torq-bench-macro.jpg) | **Dual-Stage Optical Tracking + Haptics:** Stage 1 (`PMW3360` + `LM19`) reads outer microcatheter linear push/pull and axial twist; the telescopic coaxial bay stops the outer catheter so Stage 2 independently tracks the inner `0.014″` guidewire; an `MG90S` metal-gear servo cam clamps a Wetzlar Crimson silicone brake pad (`0–2.4 N`) on vessel-wall contact. |
| ![TORQ Bench in-practice clinical workstation running TORQ Left M1 case](../../public/docs/hardware/04-torq-bench-workstation.jpg) | **Full Desktop Workstation:** Single USB-C WebSerial connection (`115200 baud`) streams coaxial movement, `10 mL` contrast syringe slide-pot injection, and `FLUORO / ROADMAP / ANGIO` triple foot-pedal inputs directly into **TORQ** (shown running the default **Left M1 3T TOF-MRA · TopCoW MR #008** case). |

---

## Estimated Off-the-Shelf BOM (~$75–$85)

| Subsystem | Part | Qty | Est. Cost |
| :--- | :--- | :---: | :---: |
| **Enclosure** | 3D-printed matte black CF-PETG / PLA-CF lower tray + solid opaque top cover + internal Silver-Chrome sensor bridges (~180 g filament; zero acrylic/glass cost) | 1 set | ~$8 |
| **MCU** | ESP32-S3 DevKitC (native USB-C Serial `115200 baud`) | 1 | ~$8 |
| **Optical Tracking** | PMW3360DM-T2QU breakout + LM19-LSI optical lens (`2.4 mm` focal gap) | 2 | ~$24 |
| **Haptic Brake** | MG90S metal-gear micro-servo + silicone friction pad + status LED | 1 | ~$5 |
| **Contrast Syringe** | `10 mL` Luer-Lock syringe + `60 mm` linear slide potentiometer + flush tubing | 1 | ~$7 |
| **Introducer & Instruments** | `8F` Tuohy-Borst hemostasis valve + 3-way stopcock + braided training microcatheter + `0.014″` guidewire & pin-vise torquer | 1 set | ~$15 |
| **Foot Pedal** | USB triple foot switch (`FLUORO · ROADMAP · ANGIO`) | 1 | ~$12 |
| **Fasteners** | M3 heat-set brass inserts, standoffs, flush M3 socket screws, coil springs, PTFE guide pads | 1 pack | ~$6 |

---

## WebSerial Protocol (`115200 baud`, Newline-Delimited JSON)

Matches [`src/engine/webSerialRig.ts`](../../src/engine/webSerialRig.ts) directly:

- **Rig → TORQ (100 Hz RX):**
  ```json
  {"wire_mm":0.42,"deg":3.5,"mc_mm":0.0,"syr_ml":0.0,"fluoro":true,"dsa":false,"bgc":false,"asp":false,"stent":false}
  ```
- **TORQ → Rig (≤ 30 Hz TX haptic feedback):**
  ```json
  {"brake_force_n":2.4,"wall_buzz":false}
  ```

---

## Regenerating the Blender Scene, 2K Stills & 1080p Demo Video

Binary outputs (`.blend`, 2K lossless PNGs, and `.mp4` renders) are excluded from git to keep the repository lean. You can regenerate every asset locally with **Python 3 + Pillow** and **Blender 4.5 LTS** (Cycles GPU OptiX):

```bash
cd hardware/torq-bench

# 1. Generate brand textures (Barlow + IBM Plex Mono) & 540 synchronized TORQ screen frames
python3 generate_textures.py

# 2. Build the full parametric Blender scene (torq_bench.blend)
blender -b --python build_scene.py

# 3. Render all 4 still shots (preview: 720p/32spp | final: 2560x1440/160spp)
blender -b --python render_stills.py -- final

# 4. Render, caption, and encode the 1080p demo video (renders/torq_bench_demo.mp4)
blender -b --python render_video.py -- render 16
python3 caption_video.py
blender -b --python render_video.py -- encode
```
