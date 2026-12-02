"""Shared frame-accurate motion and simulation state for TORQ Bench (TORQ Hardware Rig).

Imported by both `generate_textures.py` (laptop TORQ biplane + 3D Twin display) and
`build_scene.py` (Blender 3D kinematics) so physical hardware movement and virtual
Left M1 mechanical thrombectomy simulation (TopCoW MR #008) are 100% synchronized.
"""

import math

TOTAL_FRAMES = 540
FPS = 30


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def smoothstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def seg(frame, f0, f1):
    if f1 <= f0:
        return 1.0 if frame >= f1 else 0.0
    return smootherstep((frame - f0) / float(f1 - f0))


def get_sim_state(frame: int) -> dict:
    """Return physical + virtual simulator state for any frame (1..540).

    Canonical still-frame poses inside the 1..540 timeline:
      - Frame 10:   Full exploded assembly (solid opaque Vulcanite cover lifted)
      - Frame 145:  Assembled 3/4 hero beauty pose (closed matte Vulcanite TORQ Bench)
      - Frame 272:  Internal optics & active haptic brake macro cutaway
      - Frame 468:  In-practice clinical workstation running TORQ Left M1 case
    """
    f = float(frame)

    # --- Exploded assembly factor (1.0 = fully exploded, 0.0 = assembled) ---
    exp_chassis = 1.0 - seg(f, 18, 48)
    exp_electronics = 1.0 - seg(f, 36, 72)
    exp_optics = 1.0 - seg(f, 52, 90)
    exp_mechanics = 1.0 - seg(f, 68, 106)
    exp_peripherals = 1.0 - seg(f, 84, 120)
    exp_lid = 1.0 - seg(f, 102, 134)

    # During Act 2 macro (frames 155..325), lift opaque top cover cleanly out of macro view
    lid_open_macro = seg(f, 152, 174) * (1.0 - seg(f, 308, 328))

    # --- Catheter & Guidewire Kinematics ---
    # Physical stroke inside enclosure:
    #   catheter_mm:  0.0 .. 26.0 mm (microcatheter tracked in Stage 1 & coaxial bay)
    #   wire_mm:      0.0 .. 44.0 mm (0.014" guidewire tracked in Stage 2 + haptic brake)
    #   catheter_deg: axial twist angle of outer catheter
    #   wire_deg:     axial torque angle of inner guidewire J-tip
    catheter_mm = 4.0
    wire_mm = 6.0
    catheter_deg = 0.0
    wire_deg = 0.0
    brake_force = 0.0       # 0.0 .. 1.0 (maps to 0 .. 2.4 N and servo horn 0..22 deg)
    syringe_depress = 0.0   # 0.0 .. 1.0 (plunger travel 0..38 mm)
    fluoro_on = False
    roadmap_on = False
    cine_on = False

    if f <= 155:
        catheter_mm = 4.0
        wire_mm = 6.0
        catheter_deg = 0.0
        wire_deg = 0.0
        brake_force = 0.0
        syringe_depress = 0.0
    elif f <= 330:
        # Act 2: Macro internal optical tracking & active haptic brake demo
        fluoro_on = True
        roadmap_on = True
        p_cath = seg(f, 172, 232)
        p_wire1 = seg(f, 182, 248)
        catheter_mm = 4.0 + 21.0 * p_cath
        catheter_deg = 135.0 * p_cath
        wire_mm = 6.0 + 24.0 * p_wire1
        wire_deg = 240.0 * p_wire1

        # 248..292: guidewire hits virtual carotid siphon wall -> HAPTIC BRAKE ENGAGES!
        p_brake_in = seg(f, 248, 264)
        p_brake_out = seg(f, 286, 302)
        brake_force = clamp(p_brake_in * (1.0 - p_brake_out), 0.0, 1.0)

        p_torque_clear = seg(f, 272, 304)
        p_wire2 = seg(f, 294, 322)
        wire_deg += 160.0 * p_torque_clear
        wire_mm += 1.5 * math.sin(clamp((f - 252) / 30.0) * math.pi) + 12.0 * p_wire2
    else:
        # Act 3 & 4 (frames 331..540): Full TORQ clinical workstation demo
        fluoro_on = f >= 338
        roadmap_on = f >= 344
        cine_on = 438 <= f <= 505

        p1 = seg(f, 336, 386)
        p2 = seg(f, 386, 438)
        catheter_mm = 3.0 + 11.0 * p1 + 11.0 * seg(f, 405, 442)
        catheter_deg = 60.0 * p1 + 50.0 * seg(f, 405, 442)

        wire_mm = 4.0 + 22.0 * p1 + 16.0 * p2
        wire_deg = 120.0 * p1 + 290.0 * seg(f, 376, 424)

        # Brief haptic wall-contact pulse navigating the tight L-ICA carotid siphon bend (382..408)
        brake_force = 0.78 * seg(f, 380, 392) * (1.0 - seg(f, 398, 412))

        # 438..495: Right hand depresses contrast syringe plunger -> polychromatic DSA bolus!
        syringe_depress = seg(f, 438, 492)

    cath_progress = clamp((catheter_mm - 3.0) / 23.0)
    wire_progress = clamp((wire_mm - 4.0) / 38.0)

    # Virtual progress along Left ICA -> Carotid Siphon -> Left M1 occlusion -> distal M2
    virtual_wire_t = clamp(0.14 + 0.78 * wire_progress, 0.0, 0.96)
    virtual_cath_t = clamp(0.08 + 0.64 * cath_progress, 0.0, max(0.08, virtual_wire_t - 0.07))
    contrast_t = syringe_depress

    return {
        "frame": frame,
        "exp_chassis": exp_chassis,
        "exp_electronics": exp_electronics,
        "exp_optics": exp_optics,
        "exp_mechanics": exp_mechanics,
        "exp_peripherals": exp_peripherals,
        "exp_lid": exp_lid,
        "lid_open_macro": lid_open_macro,
        "catheter_mm": catheter_mm,
        "wire_mm": wire_mm,
        "catheter_deg": catheter_deg,
        "wire_deg": wire_deg,
        "brake_force": brake_force,
        "brake_newtons": round(brake_force * 2.4, 2),
        "syringe_depress": syringe_depress,
        "contrast_ml": round(syringe_depress * 8.0, 1),
        "fluoro_on": fluoro_on,
        "roadmap_on": roadmap_on,
        "cine_on": cine_on,
        "virtual_cath_t": virtual_cath_t,
        "virtual_wire_t": virtual_wire_t,
        "contrast_t": contrast_t,
    }
