"""Build the CAD-grade TORQ Bench (TORQ) endovascular rig scene in Blender 4.5 LTS.

Creates `/home/lorenz/.gemini/antigravity/scratch/diy-neuro-sim/torq_bench_m1.blend`
aligned with https://github.com/biglasagne/neuro-torq branding:
  - Solid opaque matte Vulcanite (#121316) 3D-printed enclosure (ZERO glass/acrylic lid!)
    — lower BOM cost, light-tight optical chamber for PMW3360 sensors, refined Wetzlar
    chamfers, Silver-Chrome perimeter reveal & end-plates, flush M3 counterbores,
    and Glacier Blue (#5bb6df) precision calibration mark + recessed side status light-pipe.
  - Synchronized live TORQ Biplane + 3D Vascular Twin laptop display running the
    Left M1 3T TOF-MRA (TopCoW MR #008) default case.
  - 4 studio still cameras and a 540-frame multi-act cinema animation.
"""

import math
import os
import sys
import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(BASE_DIR, "textures")
DSA_DIR = os.path.join(BASE_DIR, "dsa_frames")
BLEND_OUT = os.path.join(BASE_DIR, "torq_bench.blend")

sys.path.insert(0, BASE_DIR)
from sim_motion import FPS, TOTAL_FRAMES, clamp, get_sim_state, seg, smootherstep

MM = 0.001  # 1 mm in meters


# ============================================================================
# Scene Reset & Cycles OptiX Setup
# ============================================================================

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")

    scene.cycles.samples = 96
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_indirect = 6.0

    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = TOTAL_FRAMES

    # Filmic AgX Color Management
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.26

    return scene


# ============================================================================
# Material Library (Wetzlar Vulcanite, Silver-Chrome & Glacier Blue PBR)
# ============================================================================

def make_principled(
    name,
    color=(0.5, 0.5, 0.5, 1.0),
    metallic=0.0,
    roughness=0.4,
    coat=0.0,
    coat_rough=0.1,
    transmission=0.0,
    ior=1.45,
    emission=(0.0, 0.0, 0.0, 1.0),
    emission_strength=0.0,
    subsurface=0.0,
    noise_bump=0.0,
    noise_scale=250.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = coat_rough
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if "Subsurface Weight" in bsdf.inputs and subsurface > 0.0:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.004

    if noise_bump > 0.0:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.62
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = noise_bump
        bump.inputs["Distance"].default_value = 0.00022
        nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_textured_mat(
    name,
    image_path,
    roughness=0.38,
    metallic=0.0,
    coat=0.0,
    coat_rough=0.25,
    emission_strength=0.0,
    repeat=(1.0, 1.0),
    bump_strength=0.0,
    noise_bump=0.0,
    noise_scale=1100.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = coat_rough

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (repeat[0], repeat[1], 1.0)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(image_path, check_existing=True)

    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if emission_strength > 0.0:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    if bump_strength > 0.0:
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.00018
        nt.links.new(tex.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    elif noise_bump > 0.0:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.62
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = noise_bump
        bump.inputs["Distance"].default_value = 0.00018
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_syringe_barrel_mat(name, scale_png_path):
    """Translucent medical polypropylene barrel with printed graduation scale oriented front-up."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")

    clear = nt.nodes.new("ShaderNodeBsdfPrincipled")
    clear.inputs["Base Color"].default_value = (0.96, 0.98, 1.0, 1.0)
    clear.inputs["Roughness"].default_value = 0.09
    clear.inputs["IOR"].default_value = 1.46
    clear.inputs["Transmission Weight"].default_value = 0.85
    clear.inputs["Coat Weight"].default_value = 0.22

    ink = nt.nodes.new("ShaderNodeBsdfPrincipled")
    ink.inputs["Roughness"].default_value = 0.34

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (0.34, 0.0, 0.0)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(scale_png_path, check_existing=True)

    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], ink.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(clear.outputs["BSDF"], mix.inputs[1])
    nt.links.new(ink.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_dsa_screen_mat():
    """Animated live TORQ Biplane Procedure screen material driven by dsa_frames sequence."""
    mat = bpy.data.materials.new(name="MAT_DSA_Screen")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.008, 0.009, 0.012, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.28  # anti-glare matte clinical display
    bsdf.inputs["Specular IOR Level"].default_value = 0.15
    bsdf.inputs["Coat Weight"].default_value = 0.02
    bsdf.inputs["Emission Strength"].default_value = 1.55

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(os.path.join(DSA_DIR, "dsa_0001.png"), check_existing=False)
    img.source = "SEQUENCE"
    tex.image = img
    tex.image_user.frame_duration = TOTAL_FRAMES
    tex.image_user.frame_start = 1
    tex.image_user.frame_offset = 0
    tex.image_user.use_auto_refresh = True

    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    return mat


def make_optical_beam_mat(name):
    """Translucent glowing crimson/IR optical sensor beam cone."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = (1.0, 0.07, 0.10, 1.0)
    emis.inputs["Strength"].default_value = 14.0
    mix.inputs["Fac"].default_value = 0.36
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat, emis


def create_materials():
    m = {}
    # 1. Primary 3D-printed Matte Vulcanite CF-PETG Enclosure (#121316 Wetzlar precision matte!)
    m["chassis"] = make_principled(
        "MAT_VulcaniteChassis",
        (0.014, 0.016, 0.020, 1.0),
        metallic=0.02,
        roughness=0.58,
        coat=0.0,
        noise_bump=0.055,
        noise_scale=1100.0,
    )
    # 2. Recessed Vulcanite Secondary Surface (#1b1d22 subtle tonal step for lid rim / vents / base)
    m["print_dark"] = make_principled(
        "MAT_VulcaniteRecess",
        (0.026, 0.030, 0.038, 1.0),
        metallic=0.02,
        roughness=0.55,
        noise_bump=0.045,
        noise_scale=950.0,
    )
    # 3. Satin Silver-Chrome Internal 3D-Printed Mechanical Blocks (distinct contrast against Silver-Chrome sweep!)
    m["print_light"] = make_principled(
        "MAT_SilverChromePrint",
        (0.58, 0.61, 0.66, 1.0),
        metallic=0.0,
        roughness=0.44,
        noise_bump=0.032,
        noise_scale=900.0,
    )
    # 4. Precision Glacier Blue (#5bb6df) Satin Anodized & PETG Accents (TORQ signature single accent!)
    m["glacier_metal"] = make_principled(
        "MAT_GlacierMetal",
        (0.055, 0.34, 0.58, 1.0),
        metallic=0.76,
        roughness=0.28,
        coat=0.14,
        coat_rough=0.22,
    )
    m["glacier_plastic"] = make_principled(
        "MAT_GlacierPlastic",
        (0.058, 0.35, 0.60, 1.0),
        metallic=0.0,
        roughness=0.34,
        coat=0.14,
        coat_rough=0.26,
    )
    # 5. Bead-Blasted Silver-Chrome Aluminum (front/rear end-plates, perimeter reveal trim, servo top, laptop)
    m["aluminum"] = make_principled("MAT_SilverChromeAlum", (0.76, 0.79, 0.83, 1.0), metallic=0.92, roughness=0.25)
    m["space_gray"] = make_principled("MAT_VulcaniteAlum", (0.14, 0.155, 0.18, 1.0), metallic=0.88, roughness=0.29)
    # 6. Stainless Steel fasteners, springs & counterbored socket screws
    m["steel"] = make_principled("MAT_Steel", (0.80, 0.82, 0.85, 1.0), metallic=0.96, roughness=0.19)
    # 7. Knurled Brass standoffs, heat-set inserts, coaxial stop collar
    m["brass"] = make_principled("MAT_Brass", (0.78, 0.54, 0.16, 1.0), metallic=0.94, roughness=0.24)
    m["gold"] = make_principled("MAT_Gold", (0.90, 0.66, 0.18, 1.0), metallic=0.98, roughness=0.16)
    # 8. Matte black elastomer rubber feet, gaskets, idler tires
    m["rubber"] = make_principled("MAT_Rubber", (0.015, 0.017, 0.020, 1.0), metallic=0.0, roughness=0.74)
    # 9. Wetzlar Crimson (#c81e1e) High-Grip Silicone Haptic Brake Pad & Slide-Pot Yoke Accent!
    m["crimson_silicone"] = make_principled(
        "MAT_WetzlarCrimson",
        (0.44, 0.016, 0.018, 1.0),
        metallic=0.0,
        roughness=0.42,
        subsurface=0.06,
    )
    # 10. Low-friction Clinical PTFE White
    m["ptfe"] = make_principled("MAT_PTFE", (0.87, 0.89, 0.91, 1.0), metallic=0.0, roughness=0.28, subsurface=0.10)
    # 11. Translucent Frosted Medical Polycarbonate (sheath hub, syringe flange, runoff tube)
    m["frosted_pc"] = make_principled("MAT_FrostedPC", (0.86, 0.90, 0.94, 1.0), roughness=0.24, transmission=0.62, ior=1.50, coat=0.22)
    # 12. Internal Clear Pneumatic Sleeve / LM19 Optical Lens (internal components only — ZERO outer glass case!)
    m["clear_glass"] = make_principled("MAT_ClearOptics", (0.97, 0.99, 1.0, 1.0), roughness=0.03, transmission=0.95, ior=1.49, coat=0.30)
    m["pvc_tube"] = make_principled("MAT_PVCTube", (0.92, 0.95, 0.99, 1.0), roughness=0.09, transmission=0.86, ior=1.46)
    # 13. Iodinated Contrast Fluid inside syringe (subtle warm clinical amber-gold)
    m["contrast_fluid"] = make_principled("MAT_ContrastFluid", (0.90, 0.72, 0.26, 1.0), roughness=0.05, transmission=0.76, ior=1.36)
    # 14. Off-the-shelf MG90S Servo translucent smoked glacier-cobalt housing
    m["servo_blue"] = make_principled("MAT_ServoHousing", (0.04, 0.18, 0.42, 1.0), roughness=0.16, transmission=0.58, ior=1.49, coat=0.40)
    # 15. IC black plastic
    m["ic_black"] = make_principled("MAT_ICBlack", (0.018, 0.020, 0.024, 1.0), roughness=0.36)
    # 16. Sterile Surgical Nitrile Glove (refined clinical slate-cobalt nitrile) & Scrub Sleeve
    m["nitrile_glove"] = make_principled(
        "MAT_NitrileGlove",
        (0.035, 0.175, 0.34, 1.0),
        roughness=0.42,
        coat=0.05,
        coat_rough=0.38,
        subsurface=0.10,
        noise_bump=0.024,
        noise_scale=1200.0,
    )
    m["scrub_sleeve"] = make_principled(
        "MAT_ScrubSleeve",
        (0.016, 0.034, 0.062, 1.0),
        roughness=0.86,
        noise_bump=0.04,
        noise_scale=650.0,
    )
    # 17. Silver-Chrome Editorial Studio Cyclorama Sweep (calibrated #e2e5e9 tone, zero highlight clip!)
    m["studio_sweep"] = make_principled("MAT_StudioSweep", (0.37, 0.39, 0.43, 1.0), roughness=0.52)
    m["esd_mat"] = make_principled("MAT_ESDMat", (0.042, 0.048, 0.058, 1.0), roughness=0.68, noise_bump=0.028, noise_scale=1100.0)

    # 18. Clean Engineered Internal Wiring Harness (Vulcanite, Silver, Glacier, White, Amber, Crimson)
    wire_cols = {
        "wire_blk": (0.025, 0.028, 0.034, 1.0),
        "wire_slv": (0.48, 0.51, 0.56, 1.0),
        "wire_glc": (0.105, 0.46, 0.72, 1.0),
        "wire_wht": (0.82, 0.85, 0.88, 1.0),
        "wire_amb": (0.84, 0.54, 0.08, 1.0),
        "wire_red": (0.62, 0.06, 0.07, 1.0),
    }
    for k, c in wire_cols.items():
        m[k] = make_principled(f"MAT_{k}", c, roughness=0.40)

    # 19. Dynamic Semantic LEDs (Glacier Blue nominal -> Wetzlar Crimson on haptic brake!)
    m["led_haptic"] = make_principled(
        "MAT_LED_Haptic",
        (0.11, 0.47, 0.74, 1.0),
        roughness=0.18,
        emission=(0.11, 0.47, 0.74, 1.0),
        emission_strength=5.5,
    )
    m["led_esp"] = make_principled(
        "MAT_LED_ESP",
        (0.11, 0.47, 0.74, 1.0),
        roughness=0.15,
        emission=(0.11, 0.47, 0.74, 1.0),
        emission_strength=6.5,
    )
    m["led_fluoro"] = make_principled(
        "MAT_LED_Fluoro",
        (0.86, 0.46, 0.06, 1.0),
        roughness=0.18,
        emission=(0.86, 0.46, 0.06, 1.0),
        emission_strength=0.2,
    )
    m["led_roadmap"] = make_principled(
        "MAT_LED_Roadmap",
        (0.11, 0.47, 0.74, 1.0),
        roughness=0.18,
        emission=(0.11, 0.47, 0.74, 1.0),
        emission_strength=0.2,
    )
    m["led_cine"] = make_principled(
        "MAT_LED_Cine",
        (0.78, 0.12, 0.11, 1.0),
        roughness=0.18,
        emission=(0.78, 0.12, 0.11, 1.0),
        emission_strength=0.2,
    )

    m["beam1"], m["beam1_emis"] = make_optical_beam_mat("MAT_OptBeam1")
    m["beam2"], m["beam2_emis"] = make_optical_beam_mat("MAT_OptBeam2")

    # 20. Image-Textured PBR Materials (true bead-blasted matte top panel — ZERO specular glare washout!)
    m["lid_top_panel"] = make_textured_mat(
        "MAT_LidTopPanel",
        os.path.join(TEX_DIR, "lid_top_panel.png"),
        roughness=0.72,
        metallic=0.0,
        coat=0.0,
        noise_bump=0.028,
        noise_scale=1200.0,
    )
    bsdf_lid = m["lid_top_panel"].node_tree.nodes.get("Principled BSDF")
    if "Specular IOR Level" in bsdf_lid.inputs:
        bsdf_lid.inputs["Specular IOR Level"].default_value = 0.14
    m["pmw_pcb"] = make_textured_mat("MAT_PMW_PCB", os.path.join(TEX_DIR, "pmw3360_pcb.png"), roughness=0.36, coat=0.15)
    m["esp_pcb"] = make_textured_mat("MAT_ESP_PCB", os.path.join(TEX_DIR, "esp32_pcb.png"), roughness=0.36, coat=0.15)
    m["syringe_barrel"] = make_syringe_barrel_mat("MAT_SyringeBarrel", os.path.join(TEX_DIR, "syringe_scale.png"))
    m["catheter_braid"] = make_textured_mat(
        "MAT_CatheterBraid",
        os.path.join(TEX_DIR, "catheter_braid.png"),
        roughness=0.36,
        coat=0.20,
        repeat=(1.0, 26.0),
        bump_strength=0.11,
    )
    m["wire_braid"] = make_textured_mat(
        "MAT_WireBraid",
        os.path.join(TEX_DIR, "wire_braid.png"),
        roughness=0.26,
        metallic=0.68,
        repeat=(1.0, 46.0),
        bump_strength=0.08,
    )
    m["pedal_top"] = make_textured_mat("MAT_PedalTop", os.path.join(TEX_DIR, "pedal_labels.png"), roughness=0.46)
    m["dsa_screen"] = make_dsa_screen_mat()

    return m


# ============================================================================
# Clean BMesh Geometry Builders
# ============================================================================

def link_obj(obj, parent=None, col=None):
    target_col = col or bpy.context.scene.collection
    if obj.name not in target_col.objects:
        target_col.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def make_empty(name, loc=(0, 0, 0), parent=None):
    e = bpy.data.objects.new(name, None)
    e.location = loc
    link_obj(e, parent)
    return e


def apply_smooth_and_bevel(obj, bevel_width=0.0, segments=3):
    if obj.type != "MESH":
        return obj
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    if bevel_width > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_width
        mod.segments = segments
        mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(32.0)
        mod.use_clamp_overlap = True
    es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
    es.split_angle = math.radians(38.0)
    return obj


def add_box(name, size_mm, center_mm, mat, parent=None, bevel_mm=0.6, rot_deg=(0, 0, 0)):
    sx, sy, sz = [s * MM for s in size_mm]
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            if abs(f.normal.z) > 0.5:
                u = (co.x / sx) + 0.5
                v = (co.y / sy) + 0.5
            elif abs(f.normal.y) > 0.5:
                u = (co.x / sx) + 0.5
                v = (co.z / sz) + 0.5
            else:
                u = (co.y / sy) + 0.5
                v = (co.z / sz) + 0.5
            loop[uv_layer].uv = (u, v)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = tuple(c * MM for c in center_mm)
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    obj.data.materials.append(mat)
    apply_smooth_and_bevel(obj, bevel_mm * MM, segments=3)
    link_obj(obj, parent)
    return obj


def add_cyl(name, r_mm, h_mm, center_mm, mat, parent=None, axis="Z", segs=36, bevel_mm=0.25, r2_mm=None):
    r1 = r_mm * MM
    r2 = (r2_mm * MM) if r2_mm is not None else r1
    h = h_mm * MM
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=h)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            ang = math.atan2(co.y, co.x)
            u = (ang + math.pi) / (2.0 * math.pi)
            v = (co.z / h) + 0.5
            loop[uv_layer].uv = (u, v)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = tuple(c * MM for c in center_mm)
    if axis == "X":
        obj.rotation_euler = (0.0, math.pi / 2.0, 0.0)
    elif axis == "Y":
        obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    obj.data.materials.append(mat)
    apply_smooth_and_bevel(obj, bevel_mm * MM, segments=2)
    link_obj(obj, parent)
    return obj


def add_hollow_tube(name, r_outer_mm, r_inner_mm, length_mm, center_mm, mat, parent=None, axis="X", segs=40):
    ro = r_outer_mm * MM
    ri = r_inner_mm * MM
    L = length_mm * MM
    bm = bmesh.new()
    z0, z1 = -L / 2.0, L / 2.0
    o0, o1, i0, i1 = [], [], [], []
    for k in range(segs):
        a = 2.0 * math.pi * k / segs
        ca, sa = math.cos(a), math.sin(a)
        o0.append(bm.verts.new((ro * ca, ro * sa, z0)))
        o1.append(bm.verts.new((ro * ca, ro * sa, z1)))
        i0.append(bm.verts.new((ri * ca, ri * sa, z0)))
        i1.append(bm.verts.new((ri * ca, ri * sa, z1)))
    bm.verts.ensure_lookup_table()
    for k in range(segs):
        kn = (k + 1) % segs
        bm.faces.new((o0[k], o0[kn], o1[kn], o1[k]))
        bm.faces.new((i0[kn], i0[k], i1[k], i1[kn]))
        bm.faces.new((o1[k], o1[kn], i1[kn], i1[k]))
        bm.faces.new((i0[k], i0[kn], o0[kn], o0[k]))

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            u = (math.atan2(co.y, co.x) + math.pi) / (2.0 * math.pi)
            v = (co.z / L) + 0.5
            loop[uv_layer].uv = (u, v)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = tuple(c * MM for c in center_mm)
    if axis == "X":
        obj.rotation_euler = (0.0, math.pi / 2.0, 0.0)
    elif axis == "Y":
        obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    obj.data.materials.append(mat)
    apply_smooth_and_bevel(obj, 0.0)
    link_obj(obj, parent)
    return obj


def add_curve_tube(name, pts_mm, radius_mm, mat, parent=None, resolution=16, bevel_res=10):
    curve = bpy.data.curves.new(name=name, type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = resolution
    curve.bevel_depth = radius_mm * MM
    curve.bevel_resolution = bevel_res
    curve.use_fill_caps = True

    spline = curve.splines.new("POLY" if len(pts_mm) == 2 else "NURBS")
    spline.points.add(len(pts_mm) - 1)
    for i, p in enumerate(pts_mm):
        spline.points[i].co = (p[0] * MM, p[1] * MM, p[2] * MM, 1.0)
    if len(pts_mm) > 2:
        spline.use_endpoint_u = True
        spline.order_u = min(4, len(pts_mm))

    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    link_obj(obj, parent)
    return obj


def add_coil_spring(name, center_mm, r_coil_mm, r_wire_mm, height_mm, turns, mat, parent=None, axis="Z"):
    pts = []
    steps = turns * 18
    for i in range(steps + 1):
        t = i / float(steps)
        ang = t * turns * 2.0 * math.pi
        lx = r_coil_mm * math.cos(ang)
        ly = r_coil_mm * math.sin(ang)
        lz = (t - 0.5) * height_mm
        if axis == "Z":
            pts.append((center_mm[0] + lx, center_mm[1] + ly, center_mm[2] + lz))
        elif axis == "Y":
            pts.append((center_mm[0] + lx, center_mm[1] + lz, center_mm[2] + ly))
        else:
            pts.append((center_mm[0] + lz, center_mm[1] + lx, center_mm[2] + ly))
    return add_curve_tube(name, pts, r_wire_mm, mat, parent=parent, resolution=8, bevel_res=6)


def add_flush_m3_screw(name, pos_mm, mat_steel, mat_dark, parent=None):
    """Low-profile countersunk stainless M3 socket fastener seated cleanly flush in lid."""
    g = make_empty(name, tuple(p * MM for p in pos_mm), parent)
    # Subtle dark counterbore bezel ring + flush stainless flat-socket head + hex recess
    add_cyl(f"{name}_ring", 3.4, 0.5, (0, 0, 0.15), mat_dark, g, segs=24, bevel_mm=0.1)
    add_cyl(f"{name}_head", 2.6, 0.7, (0, 0, 0.32), mat_steel, g, segs=24, bevel_mm=0.15)
    add_cyl(f"{name}_hex", 1.15, 0.45, (0, 0, 0.58), mat_dark, g, segs=6, bevel_mm=0.05)
    add_cyl(f"{name}_shank", 1.5, 5.0, (0, 0, -2.5), mat_steel, g, segs=16, bevel_mm=0.08)
    return g


# ============================================================================
# Sculpted Sterile Nitrile Gloved Hands
# ============================================================================

def add_gloved_hand(name, side, mat_glove, mat_cuff, parent=None, pose="catheter"):
    mball = bpy.data.metaballs.new(f"{name}_MB")
    mball.resolution = 0.0022
    mball.render_resolution = 0.0016
    mball.threshold = 0.58

    def add_seg(p0_mm, p1_mm, r0_mm, r1_mm, steps=6):
        v0 = Vector(p0_mm)
        v1 = Vector(p1_mm)
        for i in range(steps + 1):
            t = i / float(steps)
            p = v0.lerp(v1, t)
            r = r0_mm * (1.0 - t) + r1_mm * t
            el = mball.elements.new(type="BALL")
            el.co = (p.x * MM, p.y * MM, p.z * MM)
            el.radius = r * MM

    s = 1.0 if side == "R" else -1.0

    if pose == "catheter":
        add_seg((0, -1 * s, 5.5), (-12, -6 * s, 14), 6.4, 7.6, 5)
        add_seg((-12, -6 * s, 14), (-30, -15 * s, 21), 7.6, 8.8, 6)
        add_seg((-30, -15 * s, 21), (-52, -22 * s, 21), 8.8, 10.2, 6)
        add_seg((2, 1 * s, -5.5), (-14, -7 * s, -9), 7.4, 8.8, 5)
        add_seg((-14, -7 * s, -9), (-36, -24 * s, -3), 9.0, 12.0, 6)
        add_seg((-36, -24 * s, -3), (-62, -32 * s, 8), 12.5, 14.5, 6)
        for ox, oy, oz, rad in [
            (-6, -18 * s, 8, 7.2),
            (-16, -30 * s, 2, 6.7),
            (-26, -40 * s, -4, 5.9),
        ]:
            add_seg((ox, oy, oz), (ox - 16, oy - 8 * s, oz + 10), rad * 0.85, rad, 5)
            add_seg((ox - 16, oy - 8 * s, oz + 10), (ox - 36, oy - 12 * s, oz + 15), rad, rad * 1.15, 5)
            add_seg((ox - 36, oy - 12 * s, oz + 15), (ox - 54, oy - 14 * s, oz + 13), rad * 1.15, rad * 1.25, 5)
        add_seg((-48, -22 * s, 16), (-86, -46 * s, 14), 14.5, 16.5, 7)
        add_seg((-58, -36 * s, 9), (-92, -56 * s, 10), 15.0, 16.0, 7)
        add_seg((-70, -48 * s, 4), (-102, -62 * s, 8), 14.5, 16.0, 6)
        add_seg((-94, -56 * s, 11), (-168, -98 * s, 18), 21.5, 25.5, 10)
    else:
        add_seg((0, 0, 6.5), (-14, -7 * s, 16), 6.2, 7.4, 5)
        add_seg((-14, -7 * s, 16), (-32, -16 * s, 23), 7.4, 8.6, 6)
        add_seg((-32, -16 * s, 23), (-54, -24 * s, 22), 8.6, 10.2, 6)
        add_seg((0, 1 * s, -6.5), (-15, -6 * s, -9), 7.2, 8.6, 5)
        add_seg((-15, -6 * s, -9), (-36, -22 * s, -2), 9.0, 11.8, 6)
        add_seg((-36, -22 * s, -2), (-62, -32 * s, 8), 12.2, 14.4, 6)
        for ox, oy, oz, rad in [
            (-10, -18 * s, 4, 7.0),
            (-20, -29 * s, -2, 6.5),
            (-30, -39 * s, -8, 5.8),
        ]:
            add_seg((ox, oy, oz), (ox - 14, oy - 7 * s, oz + 9), rad * 0.85, rad, 5)
            add_seg((ox - 14, oy - 7 * s, oz + 9), (ox - 34, oy - 11 * s, oz + 14), rad, rad * 1.12, 5)
            add_seg((ox - 34, oy - 11 * s, oz + 14), (ox - 52, oy - 13 * s, oz + 12), rad * 1.12, rad * 1.24, 5)
        add_seg((-50, -22 * s, 16), (-86, -44 * s, 14), 14.5, 16.5, 7)
        add_seg((-58, -36 * s, 9), (-92, -54 * s, 10), 15.0, 16.0, 7)
        add_seg((-70, -48 * s, 4), (-102, -60 * s, 8), 14.5, 16.0, 6)
        add_seg((-94, -54 * s, 11), (-168, -96 * s, 18), 21.5, 25.5, 10)

    mb_obj = bpy.data.objects.new(f"{name}_MB", mball)
    bpy.context.scene.collection.objects.link(mb_obj)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mb_obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(eval_obj)
    mesh.name = f"{name}_Mesh"
    bpy.data.objects.remove(mb_obj, do_unlink=True)
    bpy.data.metaballs.remove(mball)

    hand_root = make_empty(name, (0, 0, 0), parent)
    obj = bpy.data.objects.new(f"{name}_Glove", mesh)
    obj.data.materials.append(mat_glove)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    sm = obj.modifiers.new("Smooth", "SMOOTH")
    sm.factor = 0.5
    sm.iterations = 6
    link_obj(obj, hand_root)

    cuff_pos = (-158, -90 * s, 17)
    ang_z = math.atan2(-96 * s, -168)
    cuff = add_cyl(f"{name}_Cuff", 26.5, 6.0, cuff_pos, mat_glove, hand_root, axis="X", segs=32, bevel_mm=1.8)
    cuff.rotation_euler = (0.0, math.pi / 2.0, ang_z)
    sleeve = add_cyl(f"{name}_Sleeve", 28.5, 90.0, (-200, -114 * s, 21), mat_cuff, hand_root, axis="X", segs=32, bevel_mm=1.2)
    sleeve.rotation_euler = (0.0, math.pi / 2.0, ang_z)

    return hand_root


# ============================================================================
# Build Full TORQ Bench Low-Cost Professional Opaque Hardware Assembly
# ============================================================================

def build_device(m):
    root = make_empty("TORQ_BENCH_ROOT", (0, 0, 0))
    groups = {}

    # Catheter axis coordinates
    AY = -12.0   # mm
    AZ = 27.0    # mm

    # --- 1. Low-Profile Elastomer Feet ---
    g_feet = make_empty("GRP_Feet", (0, 0, 0), root)
    groups["feet"] = g_feet
    for fx in (-92.0, 92.0):
        for fy in (-40.0, 40.0):
            add_cyl(f"Foot_{int(fx)}_{int(fy)}", 7.5, 3.0, (fx, fy, 1.5), m["rubber"], g_feet, segs=28, bevel_mm=0.6)

    # --- 2. Lower 3D-Printed Matte Vulcanite Tray + Silver-Chrome Reveal Trim ---
    g_ch = make_empty("GRP_Chassis", (0, 0, 0), root)
    groups["chassis"] = g_ch

    # Stepped chamfered Vulcanite base plinth (subtle 1.5 mm shadow undercut at bottom edge!)
    add_box("Chassis_BasePlinth", (216.0, 106.0, 2.2), (0, 0, 4.1), m["print_dark"], g_ch, bevel_mm=0.6)
    # Main lower floor slab (Z = 4.5..7.5 mm)
    add_box("Chassis_Floor", (220.0, 110.0, 3.2), (0, 0, 6.0), m["chassis"], g_ch, bevel_mm=1.0)
    # Long matte Vulcanite side walls (Z = 7..41.2 mm)
    add_box("Chassis_Wall_FrontY", (220.0, 4.4, 34.4), (0, -52.8, 24.2), m["chassis"], g_ch, bevel_mm=1.0)
    add_box("Chassis_Wall_BackY", (220.0, 4.4, 34.4), (0, 52.8, 24.2), m["chassis"], g_ch, bevel_mm=1.0)

    # Front end wall (X = -107.8) cleanly framing the 8Fr coaxial port
    add_box("Chassis_FrontX_Bot", (4.4, 102.0, 11.0), (-107.8, 0, 12.5), m["chassis"], g_ch, bevel_mm=0.6)
    add_box("Chassis_FrontX_Top", (4.4, 102.0, 5.5), (-107.8, 0, 38.6), m["chassis"], g_ch, bevel_mm=0.5)
    add_box("Chassis_FrontX_NegY", (4.4, 31.0, 18.0), (-107.8, -35.5, 27.0), m["chassis"], g_ch, bevel_mm=0.5)
    add_box("Chassis_FrontX_PosY", (4.4, 55.0, 18.0), (-107.8, 23.5, 27.0), m["chassis"], g_ch, bevel_mm=0.5)

    # Rear end wall (X = +107.8) cleanly framing runoff port + USB-C port
    add_box("Chassis_RearX_Bot", (4.4, 102.0, 11.0), (107.8, 0, 12.5), m["chassis"], g_ch, bevel_mm=0.6)
    add_box("Chassis_RearX_Top", (4.4, 102.0, 5.5), (107.8, 0, 38.6), m["chassis"], g_ch, bevel_mm=0.5)
    add_box("Chassis_RearX_NegY", (4.4, 32.0, 18.0), (107.8, -35.0, 27.0), m["chassis"], g_ch, bevel_mm=0.5)
    add_box("Chassis_RearX_Mid", (4.4, 26.0, 18.0), (107.8, 10.0, 27.0), m["chassis"], g_ch, bevel_mm=0.5)
    add_box("Chassis_RearX_PosY", (4.4, 11.0, 18.0), (107.8, 45.5, 27.0), m["chassis"], g_ch, bevel_mm=0.5)

    # Signature Wetzlar Silver-Chrome Precision Reveal Collar along parting seam (Z = 41.3..42.7 mm)
    # Gives crisp Leica/Braun two-piece instrument definition at negligible BOM cost!
    add_box("SeamTrim_FrontY", (218.2, 2.2, 1.5), (0, -53.8, 41.8), m["aluminum"], g_ch, bevel_mm=0.25)
    add_box("SeamTrim_BackY", (218.2, 2.2, 1.5), (0, 53.8, 41.8), m["aluminum"], g_ch, bevel_mm=0.25)
    add_box("SeamTrim_LeftX", (2.2, 108.2, 1.5), (-108.8, 0, 41.8), m["aluminum"], g_ch, bevel_mm=0.25)
    add_box("SeamTrim_RightX", (2.2, 108.2, 1.5), (108.8, 0, 41.8), m["aluminum"], g_ch, bevel_mm=0.25)

    # Flush External Front-Side Haptic / Power Status Light-Pipe Window (visible while solid case is closed!)
    add_box("Front_StatusBezel", (20.0, 1.6, 5.2), (74.0, -54.8, 34.0), m["print_dark"], g_ch, bevel_mm=0.3)
    add_box("Front_StatusLED", (16.0, 1.4, 2.4), (74.0, -55.1, 34.0), m["led_haptic"], g_ch, bevel_mm=0.25)

    # Bead-Blasted Silver-Chrome Front & Rear Bulkhead Plates (pure clinical instrument polish!)
    add_box("Front_Alum_Flange", (3.2, 34.0, 24.0), (-111.2, AY, AZ), m["aluminum"], g_ch, bevel_mm=0.65)
    add_cyl("Front_Alum_Collar", 6.8, 4.2, (-113.0, AY, AZ), m["aluminum"], g_ch, axis="X", segs=32, bevel_mm=0.4)
    for dy in (-12.0, 12.0):
        for dz in (-8.0, 8.0):
            add_cyl(f"FlangeScrew_{int(dy)}_{int(dz)}", 1.6, 2.2, (-113.0, AY + dy, AZ + dz), m["steel"], g_ch, axis="X", segs=16, bevel_mm=0.2)

    add_box("Rear_Alum_Flange", (3.0, 24.0, 20.0), (111.0, AY, AZ), m["aluminum"], g_ch, bevel_mm=0.55)
    add_box("Rear_USBC_Bezel", (3.0, 20.0, 14.0), (111.0, 33.0, 16.5), m["aluminum"], g_ch, bevel_mm=0.45)

    # Internal light-baffle partition separating Optical Track (Y < +14) from ESP32 MCU Bay (Y > +17)
    add_box("Partition_Rib_1", (56.0, 3.0, 22.0), (-68.0, 15.5, 18.0), m["print_dark"], g_ch, bevel_mm=0.4)
    add_box("Partition_Rib_2", (54.0, 3.0, 22.0), (16.0, 15.5, 18.0), m["print_dark"], g_ch, bevel_mm=0.4)

    # 4 internal corner screw bosses with knurled brass M3 heat-set inserts
    for cx in (-101.0, 101.0):
        for cy in (-46.0, 46.0):
            add_cyl(f"CornerBoss_{int(cx)}_{int(cy)}", 5.0, 34.0, (cx, cy, 24.0), m["chassis"], g_ch, segs=24, bevel_mm=0.4)
            add_cyl(f"BrassInsert_{int(cx)}_{int(cy)}", 2.6, 6.0, (cx, cy, 38.8), m["brass"], g_ch, segs=20, bevel_mm=0.2)

    # Subtle recessed rear cooling louvers on +Y wall
    for k in range(7):
        vx = -52.0 + k * 17.0
        add_box(f"VentFin_{k}", (10.0, 1.0, 15.0), (vx, 55.2, 23.5), m["print_dark"], g_ch, bevel_mm=0.2)

    # --- 3. Brass Standoffs ---
    g_stand = make_empty("GRP_Standoffs", (0, 0, 0), root)
    groups["standoffs"] = g_stand
    for dx in (-9.8, 9.8):
        for dy in (-12.5, 12.5):
            add_cyl(f"Standoff_S1_{int(dx)}_{int(dy)}", 2.0, 10.2, (-58.0 + dx, AY + dy, 12.1), m["brass"], g_stand, segs=6, bevel_mm=0.15)
    for dx in (-9.8, 9.8):
        for dy in (-12.5, 12.5):
            add_cyl(f"Standoff_S2_{int(dx)}_{int(dy)}", 2.0, 11.0, (36.0 + dx, AY + dy, 12.5), m["brass"], g_stand, segs=6, bevel_mm=0.15)
    for dx in (-24.0, 24.0):
        for dy in (-10.0, 10.0):
            add_cyl(f"Standoff_ESP_{int(dx)}_{int(dy)}", 2.2, 6.0, (10.0 + dx, 33.0 + dy, 10.0), m["brass"], g_stand, segs=6, bevel_mm=0.15)

    # --- 4. Electronics (2× PMW3360 PCBs + LM19 Lenses + ESP32-S3 + Clean Ribbon Harness) ---
    g_elec = make_empty("GRP_Electronics", (0, 0, 0), root)
    groups["electronics"] = g_elec

    def build_pmw3360(tag, cx, cy, z_bot, beam_mat):
        sub = make_empty(f"PMW3360_{tag}", (cx * MM, cy * MM, z_bot * MM), g_elec)
        add_box(f"{tag}_PCB", (24.0, 30.0, 1.6), (0, 0, 0.8), m["pmw_pcb"], sub, bevel_mm=0.15)
        for dx in (-9.8, 9.8):
            for dy in (-12.5, 12.5):
                add_cyl(f"{tag}_M2_{int(dx)}_{int(dy)}", 1.5, 1.2, (dx, dy, 2.2), m["steel"], sub, segs=16, bevel_mm=0.15)
        add_box(f"{tag}_IC", (10.2, 11.8, 2.6), (0, 0.5, 2.9), m["ic_black"], sub, bevel_mm=0.2)
        for sx, sy in [(-7.5, -3.5), (-7.5, 0.5), (-7.5, 4.5), (7.5, -3.5), (7.5, 0.5), (7.5, 4.5)]:
            add_box(f"{tag}_SMD_{sx}_{sy}", (1.8, 1.0, 0.7), (sx, sy, 1.95), m["ic_black"], sub, bevel_mm=0.05)
        add_box(f"{tag}_HdrBlk", (17.0, 2.6, 2.5), (0, 12.2, 2.85), m["ic_black"], sub, bevel_mm=0.1)
        for p in range(8):
            px = -7.0 + p * 2.0
            add_box(f"{tag}_Pin_{p}", (0.55, 5.2, 0.55), (px, 14.4, 2.85), m["gold"], sub, bevel_mm=0.05)

        add_box(f"{tag}_LM19_Base", (14.5, 17.5, 2.4), (0, 0.0, 4.2), m["clear_glass"], sub, bevel_mm=0.3)
        add_cyl(f"{tag}_LM19_Dome", 3.6, 1.4, (0, 0.0, 5.5), m["clear_glass"], sub, segs=28, bevel_mm=0.35)
        add_cyl(f"{tag}_OptBeam", 1.1, 2.45, (0, 0.0, 7.3), beam_mat, sub, segs=24, bevel_mm=0.0, r2_mm=2.2)
        return sub

    build_pmw3360("Stage1", -58.0, AY, 17.2, m["beam1"])
    build_pmw3360("Stage2", 36.0, AY, 18.0, m["beam2"])

    esp = make_empty("ESP32_S3_MCU", (10.0 * MM, 33.0 * MM, 13.0 * MM), g_elec)
    add_box("ESP_PCB", (56.0, 26.0, 1.6), (0, 0, 0.8), m["esp_pcb"], esp, bevel_mm=0.2)
    add_box("ESP_RF_Shield", (18.0, 15.8, 3.2), (-14.0, 0, 3.2), m["aluminum"], esp, bevel_mm=0.35)
    add_box("ESP_USBC", (9.0, 8.9, 3.2), (24.5, 0, 3.2), m["steel"], esp, bevel_mm=0.35)
    for by in (-4.5, 4.5):
        add_box(f"ESP_BtnBase_{by}", (3.5, 2.6, 1.4), (16.5, by, 2.3), m["steel"], esp, bevel_mm=0.1)
        add_cyl(f"ESP_BtnCap_{by}", 0.9, 1.0, (16.5, by, 3.2), m["ic_black"], esp, segs=16, bevel_mm=0.1)
    for row_y in (-10.5, 10.5):
        add_box(f"ESP_Hdr_{row_y}", (44.0, 2.5, 2.4), (0, row_y, 2.8), m["ic_black"], esp, bevel_mm=0.1)
        for k in range(16):
            add_box(f"ESP_Pin_{row_y}_{k}", (0.55, 0.55, 5.2), (-20.0 + k * 2.65, row_y, 4.6), m["gold"], esp, bevel_mm=0.05)
    add_box("ESP_LED", (2.8, 2.8, 1.2), (8.0, 0, 2.2), m["led_esp"], esp, bevel_mm=0.2)

    # Clean Engineered Wiring Harness (coordinated Vulcanite/Silver/Glacier/White/Amber/Crimson)
    wire_mats = [m["wire_red"], m["wire_blk"], m["wire_glc"], m["wire_slv"], m["wire_wht"], m["wire_amb"]]
    for idx, wm in enumerate(wire_mats):
        off = (idx - 2.5) * 1.35
        pts = [
            (-58.0 + off, AY + 14.5, 20.1),
            (-50.0 + off, 7.5, 11.0),
            (-26.0 + off * 0.8, 12.0, 10.5),
            (-22.0 + off * 0.8, 21.0, 11.5),
            (-6.0 + idx * 2.2, 22.5, 15.8),
        ]
        add_curve_tube(f"Wire_S1_{idx}", pts, 0.52, wm, g_elec, resolution=12, bevel_res=6)
    for idx, wm in enumerate(wire_mats):
        off = (idx - 2.5) * 1.35
        pts = [
            (36.0 + off, AY + 14.5, 20.9),
            (46.0 + off * 0.7, 9.5, 11.5),
            (48.0 + off * 0.7, 19.5, 12.0),
            (10.0 + idx * 2.2, 22.5, 15.8),
        ]
        add_curve_tube(f"Wire_S2_{idx}", pts, 0.52, wm, g_elec, resolution=12, bevel_res=6)
    for idx, wm in enumerate([m["wire_amb"], m["wire_red"], m["wire_blk"]]):
        pts = [
            (76.0 + idx * 1.4, 15.5, 16.0),
            (70.0 + idx * 1.4, 24.0, 12.5),
            (25.0 + idx * 2.0, 22.5, 15.8),
        ]
        add_curve_tube(f"Wire_Servo_{idx}", pts, 0.50, wm, g_elec, resolution=10, bevel_res=6)
    add_curve_tube("USB_Internal_Link", [(35.0, 33.0, 16.2), (72.0, 33.0, 16.2), (108.0, 33.0, 16.5)], 2.2, m["rubber"], g_elec, resolution=10, bevel_res=8)

    # --- 5. Optics & Mechanical Assemblies (V-Grooves, Rollers, Coaxial Bay, MG90S Servo Brake) ---
    g_opt = make_empty("GRP_Optics", (0, 0, 0), root)
    groups["optics"] = g_opt
    g_mech = make_empty("GRP_Mechanics", (0, 0, 0), root)
    groups["mechanics"] = g_mech

    def build_stage_vgroove_and_roller(tag, cx, cy, z_axis, r_inst):
        for sx in (-10.5, 10.5):
            add_box(f"{tag}_Bridge_{int(sx)}", (7.0, 22.0, 17.0), (cx + sx, cy, 15.5), m["print_light"], g_opt, bevel_mm=0.5)
            add_box(f"{tag}_PTFE_V_{int(sx)}", (6.0, 5.5, 2.2), (cx + sx, cy, z_axis - r_inst - 1.1), m["ptfe"], g_opt, bevel_mm=0.25)
        add_box(f"{tag}_Spine", (28.0, 4.5, 17.0), (cx, cy + 9.0, 15.5), m["print_light"], g_opt, bevel_mm=0.45)

        r_roller = 4.8
        roller_z = z_axis + r_inst + r_roller
        add_box(f"{tag}_RollerArm", (6.5, 19.0, 4.2), (cx, cy + 2.5, roller_z + 1.5), m["glacier_metal"], g_mech, bevel_mm=0.5)
        add_cyl(f"{tag}_PivotPin", 1.4, 9.0, (cx, cy + 9.5, roller_z + 1.5), m["steel"], g_mech, axis="X", segs=18, bevel_mm=0.1)
        add_coil_spring(f"{tag}_Spring", (cx, cy - 6.5, roller_z - 5.5), 2.1, 0.35, 9.0, 6, m["steel"], g_mech, axis="Z")
        add_cyl(f"{tag}_Thumbscrew", 3.2, 2.6, (cx, cy - 6.5, roller_z + 4.8), m["brass"], g_mech, segs=24, bevel_mm=0.3)

        roller_root = make_empty(f"{tag}_Roller_Rot", (cx * MM, cy * MM, roller_z * MM), g_mech)
        add_cyl(f"{tag}_RollerTire", r_roller, 4.6, (0, 0, 0), m["rubber"], roller_root, axis="Y", segs=32, bevel_mm=0.4)
        add_cyl(f"{tag}_RollerHub", 2.4, 5.2, (0, 0, 0), m["aluminum"], roller_root, axis="Y", segs=24, bevel_mm=0.2)
        add_box(f"{tag}_RollerTick", (4.0, 0.6, 0.8), (0, -2.7, 0), m["crimson_silicone"], roller_root, bevel_mm=0.05)
        return roller_root

    roller1 = build_stage_vgroove_and_roller("Stage1", -58.0, AY, AZ, 1.3)
    roller2 = build_stage_vgroove_and_roller("Stage2", 36.0, AY, AZ, 0.5)

    # Middle Telescopic Coaxial Bay (low-cost clear internal guide sleeve + Glacier clamps + brass stop collar)
    add_hollow_tube("Coaxial_Guide_Sleeve", 3.2, 2.0, 42.0, (-11.0, AY, AZ), m["clear_glass"], g_opt, axis="X", segs=40)
    for clamp_x in (-28.0, 6.0):
        add_box(f"Coax_Pedestal_{int(clamp_x)}", (7.0, 12.0, 18.0), (clamp_x, AY, 16.0), m["print_light"], g_opt, bevel_mm=0.45)
        add_cyl(f"Coax_ClampRing_{int(clamp_x)}", 5.0, 6.5, (clamp_x, AY, AZ), m["glacier_metal"], g_opt, axis="X", segs=28, bevel_mm=0.35)
    add_cyl("Coax_Brass_StopCollar", 4.4, 5.5, (11.5, AY, AZ), m["brass"], g_opt, axis="X", segs=32, bevel_mm=0.35)

    # Active Haptic Friction Brake Assembly (X = +76 mm)
    add_box("Brake_Anvil_Base", (18.0, 14.0, 17.2), (76.0, AY, 15.6), m["print_light"], g_opt, bevel_mm=0.5)
    add_box("Brake_Anvil_PTFE", (14.0, 7.0, 2.2), (76.0, AY, AZ - 0.5 - 1.1), m["ptfe"], g_opt, bevel_mm=0.25)

    servo_x, servo_y, servo_z = 76.0, 6.5, 21.0
    add_box("Servo_Cradle", (28.0, 15.0, 14.0), (servo_x, servo_y + 1.0, 14.0), m["print_dark"], g_mech, bevel_mm=0.5)
    add_box("MG90S_Housing", (22.8, 12.4, 17.5), (servo_x, servo_y, servo_z - 1.0), m["servo_blue"], g_mech, bevel_mm=0.6)
    add_cyl("MG90S_MotorCore", 4.6, 12.0, (servo_x - 4.0, servo_y, servo_z - 2.0), m["aluminum"], g_mech, axis="Z", segs=20, bevel_mm=0.2)
    add_box("MG90S_Ears", (32.4, 12.4, 2.4), (servo_x, servo_y, servo_z + 3.2), m["servo_blue"], g_mech, bevel_mm=0.3)
    for ex in (-14.0, 14.0):
        add_cyl(f"MG90S_Screw_{int(ex)}", 1.2, 2.0, (servo_x + ex, servo_y, servo_z + 4.8), m["steel"], g_mech, segs=16, bevel_mm=0.1)
    add_box("MG90S_MetalTop", (22.8, 12.4, 6.2), (servo_x, servo_y, servo_z + 10.6), m["aluminum"], g_mech, bevel_mm=0.45)
    add_cyl("MG90S_Boss", 5.2, 4.0, (servo_x + 5.0, servo_y - 7.5, 32.5), m["aluminum"], g_mech, axis="Y", segs=24, bevel_mm=0.3)
    add_cyl("MG90S_BrassSpline", 2.4, 3.2, (servo_x + 5.0, servo_y - 10.2, 32.5), m["brass"], g_mech, axis="Y", segs=20, bevel_mm=0.15)

    servo_horn_piv = make_empty("Haptic_Servo_Horn_Pivot", ((servo_x + 5.0) * MM, (servo_y - 11.2) * MM, 32.5 * MM), g_mech)
    add_cyl("Horn_Hub", 3.6, 2.4, (0, 0, 0), m["aluminum"], servo_horn_piv, axis="Y", segs=24, bevel_mm=0.25)
    add_cyl("Horn_CenterScrew", 1.3, 3.0, (0, -0.8, 0), m["steel"], servo_horn_piv, axis="Y", segs=16, bevel_mm=0.1)
    add_box("Horn_Arm", (13.0, 3.0, 3.6), (-5.5, -1.2, 0.0), m["aluminum"], servo_horn_piv, bevel_mm=0.45)
    add_cyl("Horn_CamRoller", 2.1, 8.2, (-10.0, -4.8, 0.0), m["brass"], servo_horn_piv, axis="Y", segs=20, bevel_mm=0.2)

    brake_plunger = make_empty("Haptic_Brake_Plunger", (71.0 * MM, AY * MM, (AZ + 3.2) * MM), g_mech)
    add_box("Brake_Plunger_Carrier", (9.0, 7.6, 3.4), (0, 0, 0.5), m["print_light"], brake_plunger, bevel_mm=0.4)
    add_box("Brake_Silicone_Pad", (8.4, 5.8, 2.2), (0, 0, -2.0), m["crimson_silicone"], brake_plunger, bevel_mm=0.35)
    add_coil_spring("Brake_ReturnSpring", (71.0, AY + 5.5, AZ + 0.5), 1.6, 0.3, 6.0, 5, m["steel"], g_mech, axis="Z")
    add_box("Haptic_LED_Housing", (14.0, 3.6, 4.2), (76.0, AY - 11.5, 22.0), m["print_dark"], g_opt, bevel_mm=0.3)
    add_box("Haptic_LED_Bar", (11.6, 1.8, 2.4), (76.0, AY - 12.8, 22.0), m["led_haptic"], g_opt, bevel_mm=0.2)

    # --- 6. SOLID OPAQUE MATTE VULCANITE TOP COVER (ZERO GLASS / ZERO ACRYLIC!) ---
    g_lid = make_empty("GRP_Lid", (0, 0, 0), root)
    groups["lid"] = g_lid

    # Solid 3D-printed matte Vulcanite upper shell (220 x 110 x 4.2 mm, Z = 42.3..46.5 mm)
    # Crisp 1.3 mm architectural chamfer around top & bottom perimeter edges!
    add_box("Lid_Solid_Vulcanite", (220.0, 110.0, 4.2), (0, 0, 44.4), m["chassis"], g_lid, bevel_mm=1.25)

    # Subtle internal underside light-baffle alignment lip (keeps optical bay 100% light-tight!)
    add_box("Lid_Baffle_Front", (206.0, 2.4, 2.0), (0, -49.2, 41.3), m["print_dark"], g_lid, bevel_mm=0.2)
    add_box("Lid_Baffle_Back", (206.0, 2.4, 2.0), (0, 49.2, 41.3), m["print_dark"], g_lid, bevel_mm=0.2)

    # Flush Top Brand & Datum Graphic Deck (214 x 104 mm at Z = 46.56 mm — zero glass, zero double-image!)
    bm_top = bmesh.new()
    tw_m, th_m = 214.0 * MM, 104.0 * MM
    tz = 46.56 * MM
    tv0 = bm_top.verts.new((-tw_m / 2, -th_m / 2, tz))
    tv1 = bm_top.verts.new((tw_m / 2, -th_m / 2, tz))
    tv2 = bm_top.verts.new((tw_m / 2, th_m / 2, tz))
    tv3 = bm_top.verts.new((-tw_m / 2, th_m / 2, tz))
    tface = bm_top.faces.new((tv0, tv1, tv2, tv3))
    tuv = bm_top.loops.layers.uv.new("UVMap")
    for loop, uv in zip(tface.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        loop[tuv].uv = uv
    tmesh = bpy.data.meshes.new("Lid_Top_Graphic_Mesh")
    bm_top.to_mesh(tmesh)
    bm_top.free()
    tobj = bpy.data.objects.new("Lid_Top_Graphic", tmesh)
    tobj.data.materials.append(m["lid_top_panel"])
    link_obj(tobj, g_lid)

    # Subtle physical inlaid Glacier Blue calibration dot pin at exact center of TORQ octagonal emblem!
    add_cyl("Lid_GlacierDot_Pin", 1.35, 0.35, (-79.0, 23.2, 46.62), m["glacier_plastic"], g_lid, segs=28, bevel_mm=0.14)

    # 4 Flush-Recessed Stainless M3 Countersunk Socket Fasteners in corners
    for sx in (-101.0, 101.0):
        for sy in (-46.0, 46.0):
            add_flush_m3_screw(f"Lid_M3_{int(sx)}_{int(sy)}", (sx, sy, 46.4), m["steel"], m["print_dark"], g_lid)

    # --- 7. Front 8Fr Hemostasis Introducer Sheath + Side Flush Stopcock ---
    g_sheath = make_empty("GRP_FrontSheath", (0, 0, 0), root)
    groups["sheath"] = g_sheath
    add_cyl("Sheath_Body", 5.8, 22.0, (-124.0, AY, AZ), m["frosted_pc"], g_sheath, axis="X", segs=32, bevel_mm=0.5, r2_mm=5.0)
    # Refined Vulcanite & Glacier Blue Tuohy-Borst compression valve cap
    add_cyl("Tuohy_Cap", 6.8, 12.0, (-140.0, AY, AZ), m["print_dark"], g_sheath, axis="X", segs=32, bevel_mm=0.6, r2_mm=6.2)
    add_cyl("Tuohy_GlacierRing", 6.95, 2.4, (-135.4, AY, AZ), m["glacier_metal"], g_sheath, axis="X", segs=32, bevel_mm=0.25)
    for k in range(12):
        ang = k * (2.0 * math.pi / 12.0)
        ry = AY + 6.7 * math.cos(ang)
        rz = AZ + 6.7 * math.sin(ang)
        add_box(f"Tuohy_Rib_{k}", (8.6, 0.85, 0.85), (-140.5, ry, rz), m["print_dark"], g_sheath, bevel_mm=0.15, rot_deg=(math.degrees(ang), 0, 0))
    add_cyl("Tuohy_Gasket", 3.8, 2.2, (-146.2, AY, AZ), m["rubber"], g_sheath, axis="X", segs=24, bevel_mm=0.2)
    add_cyl("Sheath_SideStem", 2.4, 16.0, (-126.0, AY - 11.0, AZ), m["frosted_pc"], g_sheath, axis="Y", segs=20, bevel_mm=0.2)
    add_cyl("Stopcock_Body", 4.0, 9.0, (-126.0, AY - 21.0, AZ), m["glacier_plastic"], g_sheath, axis="Z", segs=24, bevel_mm=0.3)
    add_box("Stopcock_Lever", (11.0, 2.4, 2.6), (-126.0, AY - 21.0, AZ + 5.6), m["glacier_plastic"], g_sheath, bevel_mm=0.35)

    # --- 8. Side-Mounted 10 mL Contrast Syringe + 60 mm Linear Slide Potentiometer Dock ---
    g_syr = make_empty("GRP_SyringeDock", (0, 0, 0), root)
    groups["syringe"] = g_syr
    SY = -74.0  # mm
    SZ = 26.0   # mm

    add_box("Syringe_Dock_Base", (108.0, 28.0, 9.0), (5.0, SY + 4.0, 7.5), m["chassis"], g_syr, bevel_mm=1.0)
    for cx in (-22.0, 34.0):
        add_box(f"Syr_Cradle_{int(cx)}", (9.0, 22.0, 14.0), (cx, SY, 16.5), m["print_light"], g_syr, bevel_mm=0.55)
        add_cyl(f"Syr_ClipRing_{int(cx)}", 10.6, 8.2, (cx, SY, SZ), m["print_dark"], g_syr, axis="X", segs=32, bevel_mm=0.35)
        add_cyl(f"Syr_GlacierAccent_{int(cx)}", 10.8, 1.8, (cx, SY, SZ), m["glacier_metal"], g_syr, axis="X", segs=32, bevel_mm=0.15)

    add_box("SlidePot_Body", (76.0, 11.5, 6.2), (-20.0, SY + 12.5, 14.2), m["aluminum"], g_syr, bevel_mm=0.35)
    add_box("SlidePot_Slot", (62.0, 2.0, 1.4), (-20.0, SY + 12.5, 17.2), m["rubber"], g_syr, bevel_mm=0.1)
    add_curve_tube("SlidePot_Cable", [(18.0, SY + 12.5, 14.2), (24.0, -56.0, 14.2), (24.0, -48.0, 14.2)], 1.2, m["rubber"], g_syr, resolution=8, bevel_res=6)

    add_hollow_tube("Syringe_Barrel", 9.0, 7.7, 76.0, (6.0, SY, SZ), m["syringe_barrel"], g_syr, axis="X", segs=40)
    add_box("Syringe_Flange", (2.6, 30.0, 16.0), (-32.5, SY, SZ), m["frosted_pc"], g_syr, bevel_mm=0.7)
    add_cyl("Syringe_Cone", 8.4, 5.0, (46.0, SY, SZ), m["frosted_pc"], g_syr, axis="X", segs=28, bevel_mm=0.3, r2_mm=3.2)
    add_cyl("Syringe_Luer", 3.6, 8.0, (51.5, SY, SZ), m["glacier_plastic"], g_syr, axis="X", segs=24, bevel_mm=0.25)

    flush_pts = [
        (55.0, SY, SZ),
        (72.0, SY - 4.0, SZ - 4.0),
        (68.0, SY - 14.0, 11.0),
        (-30.0, SY - 16.0, 9.0),
        (-112.0, SY - 10.0, 14.0),
        (-126.0, AY - 24.0, AZ),
    ]
    add_curve_tube("Contrast_Flush_Tube", flush_pts, 1.9, m["pvc_tube"], g_syr, resolution=20, bevel_res=10)

    fluid_piv = make_empty("Syringe_Fluid_Pivot", (43.5 * MM, SY * MM, SZ * MM), g_syr)
    add_cyl("Syringe_ContrastFluid", 7.3, 56.0, (-28.0, 0, 0), m["contrast_fluid"], fluid_piv, axis="X", segs=32, bevel_mm=0.2)

    plunger_grp = make_empty("Syringe_Plunger_Move", (0, 0, 0), g_syr)
    add_cyl("Plunger_RubberTip", 7.55, 8.5, (-14.0, SY, SZ), m["rubber"], plunger_grp, axis="X", segs=32, bevel_mm=0.5)
    add_box("Plunger_Rib_H", (70.0, 12.2, 2.2), (-49.0, SY, SZ), m["frosted_pc"], plunger_grp, bevel_mm=0.25)
    add_box("Plunger_Rib_V", (70.0, 2.2, 12.2), (-49.0, SY, SZ), m["frosted_pc"], plunger_grp, bevel_mm=0.25)
    add_cyl("Plunger_ThumbPad", 11.5, 3.6, (-85.5, SY, SZ), m["glacier_plastic"], plunger_grp, axis="X", segs=32, bevel_mm=0.6)
    add_box("Plunger_Pot_Yoke_V", (6.0, 18.0, 12.0), (-48.0, SY + 6.5, 21.0), m["crimson_silicone"], plunger_grp, bevel_mm=0.5)
    add_box("SlidePot_WiperTab", (4.2, 2.6, 5.0), (-48.0, SY + 12.5, 18.5), m["aluminum"], plunger_grp, bevel_mm=0.2)

    # --- 9. Coaxial Instruments (Braided Microcatheter + Zebra Guidewire + Vulcanite/Glacier Torquer) ---
    g_inst = make_empty("GRP_Instruments", (0, 0, 0), root)
    groups["instruments"] = g_inst

    runoff_pts = [
        (111.0, AY, AZ),
        (148.0, AY, AZ),
        (178.0, AY + 14.0, 18.0),
        (182.0, AY + 48.0, 9.0),
        (145.0, AY + 64.0, 7.0),
        (115.0, AY + 52.0, 7.0),
    ]
    add_curve_tube("Rear_PTFE_RunoffLoop", runoff_pts, 2.2, m["frosted_pc"], g_inst, resolution=20, bevel_res=10)

    catheter_grp = make_empty("Outer_Catheter_Move", (0, AY * MM, AZ * MM), g_inst)
    add_hollow_tube("Outer_Catheter_Shaft", 1.32, 0.72, 200.0, (-126.0, 0, 0), m["catheter_braid"], catheter_grp, axis="X", segs=32)
    add_cyl("Outer_Catheter_TipRing", 1.42, 3.0, (-27.0, 0, 0), m["aluminum"], catheter_grp, axis="X", segs=24, bevel_mm=0.15)
    add_cyl("Catheter_Hub_Body", 3.6, 16.0, (-230.0, 0, 0), m["print_dark"], catheter_grp, axis="X", segs=24, bevel_mm=0.4, r2_mm=2.2)
    add_cyl("Catheter_Hub_Band", 3.75, 2.6, (-225.0, 0, 0), m["glacier_plastic"], catheter_grp, axis="X", segs=24, bevel_mm=0.2)
    add_box("Catheter_Hub_Wings", (9.0, 19.0, 3.2), (-232.0, 0, 0), m["glacier_plastic"], catheter_grp, bevel_mm=0.6)

    wire_grp = make_empty("Inner_Guidewire_Move", (0, AY * MM, AZ * MM), g_inst)
    add_cyl("Inner_Guidewire_Shaft", 0.52, 470.0, (-110.0, 0, 0), m["wire_braid"], wire_grp, axis="X", segs=24, bevel_mm=0.05)
    # Sleek Vulcanite & Glacier Blue Pin-Vise Guidewire Torquer
    add_cyl("Torquer_MainBody", 4.4, 34.0, (-292.0, 0, 0), m["print_dark"], wire_grp, axis="X", segs=28, bevel_mm=0.5, r2_mm=3.6)
    add_cyl("Torquer_ColletNut", 3.9, 10.0, (-272.0, 0, 0), m["aluminum"], wire_grp, axis="X", segs=24, bevel_mm=0.35, r2_mm=2.8)
    add_cyl("Torquer_GlacierRing", 4.6, 3.2, (-280.0, 0, 0), m["glacier_metal"], wire_grp, axis="X", segs=28, bevel_mm=0.25)
    for k in range(8):
        ang = k * (2.0 * math.pi / 8.0)
        add_box(f"Torquer_GripRib_{k}", (25.0, 0.95, 0.95), (-294.0, 4.3 * math.cos(ang), 4.3 * math.sin(ang)), m["print_dark"], wire_grp, bevel_mm=0.15, rot_deg=(math.degrees(ang), 0, 0))
    add_box("Torquer_RefStripe", (25.0, 1.25, 1.25), (-294.0, 0.0, 4.45), m["glacier_plastic"], wire_grp, bevel_mm=0.15)

    return {
        "root": root,
        "groups": groups,
        "roller1": roller1,
        "roller2": roller2,
        "servo_horn_piv": servo_horn_piv,
        "brake_plunger": brake_plunger,
        "fluid_piv": fluid_piv,
        "plunger_grp": plunger_grp,
        "catheter_grp": catheter_grp,
        "wire_grp": wire_grp,
    }


# ============================================================================
# In-Practice Clinical Workstation (TORQ Laptop + USB Foot Pedal + Hands)
# ============================================================================

def build_workstation(m):
    ws = make_empty("GRP_Workstation", (0, 0, 0))

    # Matte Vulcanite ESD clinical workstation mat
    add_box("ESD_DeskMat", (780.0, 440.0, 2.0), (-25.0, 25.0, -0.5), m["esd_mat"], ws, bevel_mm=0.8)

    # --- Vulcanite Aluminum Laptop with Live Synchronized TORQ Biplane Screen ---
    lap = make_empty("Laptop_Workstation", (25.0 * MM, 238.0 * MM, 0.0), ws)
    lap.rotation_euler = (0.0, 0.0, math.radians(-16.0))
    add_box("Laptop_Base", (320.0, 220.0, 10.5), (0, 0, 5.25), m["space_gray"], lap, bevel_mm=2.4)
    add_box("Laptop_KB_Well", (278.0, 108.0, 1.2), (0, 18.0, 10.4), m["rubber"], lap, bevel_mm=0.4)
    for row in range(5):
        for col in range(14):
            kx = -126.0 + col * 19.4
            ky = 60.0 - row * 20.2
            add_box(f"Key_{row}_{col}", (16.5, 16.5, 1.4), (kx, ky, 11.2), m["print_dark"], lap, bevel_mm=0.35)
    add_box("Laptop_Trackpad", (118.0, 72.0, 0.6), (0, -64.0, 10.45), m["aluminum"], lap, bevel_mm=0.3)

    hinge = make_empty("Laptop_Hinge", (0, 104.0 * MM, 10.5 * MM), lap)
    hinge.rotation_euler = (math.radians(-14.0), 0.0, 0.0)
    add_box("Laptop_LidBack", (320.0, 5.5, 210.0), (0, 3.0, 107.0), m["space_gray"], hinge, bevel_mm=2.2)
    add_box("Laptop_Bezel", (312.0, 1.5, 202.0), (0, -0.2, 107.0), m["ic_black"], hinge, bevel_mm=0.5)

    sw, sh = 296.0 * MM, 185.0 * MM
    bm = bmesh.new()
    v0 = bm.verts.new((-sw / 2, -1.2 * MM, 107.0 * MM - sh / 2))
    v1 = bm.verts.new((sw / 2, -1.2 * MM, 107.0 * MM - sh / 2))
    v2 = bm.verts.new((sw / 2, -1.2 * MM, 107.0 * MM + sh / 2))
    v3 = bm.verts.new((-sw / 2, -1.2 * MM, 107.0 * MM + sh / 2))
    face = bm.faces.new((v0, v1, v2, v3))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for loop, uv in zip(face.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        loop[uv_layer].uv = uv
    smesh = bpy.data.meshes.new("Laptop_DSA_Screen_Mesh")
    bm.to_mesh(smesh)
    bm.free()
    scr_obj = bpy.data.objects.new("Laptop_DSA_Screen", smesh)
    scr_obj.data.materials.append(m["dsa_screen"])
    link_obj(scr_obj, hinge)

    usbc_pts = [
        (112.0, 33.0, 16.5),
        (158.0, 38.0, 8.0),
        (195.0, 110.0, 3.5),
        (175.0, 210.0, 4.0),
        (150.0, 225.0, 6.0),
    ]
    add_curve_tube("USB_C_HostCable", usbc_pts, 2.2, m["rubber"], ws, resolution=18, bevel_res=8)

    # --- USB Triple Foot Pedal (FLUORO / ROADMAP / ANGIO) ---
    ped = make_empty("USB_Triple_FootPedal", (245.0 * MM, 95.0 * MM, 0.0), ws)
    ped.rotation_euler = (0.0, 0.0, math.radians(-26.0))
    add_box("Pedal_Base", (188.0, 88.0, 12.0), (0, 0, 6.0), m["chassis"], ped, bevel_mm=1.6)
    add_box("Pedal_LabelStrip", (176.0, 28.0, 2.0), (0, 28.0, 16.5), m["pedal_top"], ped, bevel_mm=0.35, rot_deg=(28.0, 0, 0))
    ped_leds = [m["led_fluoro"], m["led_roadmap"], m["led_cine"]]
    for idx, lmat in enumerate(ped_leds):
        px = -58.0 + idx * 58.0
        add_box(f"Pedal_Switch_{idx}", (50.0, 48.0, 10.0), (px, -12.0, 16.5), m["print_dark"], ped, bevel_mm=1.4, rot_deg=(11.0, 0, 0))
        for r in range(4):
            add_box(f"Pedal_Tread_{idx}_{r}", (38.0, 3.2, 1.2), (px, -24.0 + r * 8.0, 21.8 - r * 1.5), m["rubber"], ped, bevel_mm=0.25, rot_deg=(11.0, 0, 0))
        add_box(f"Pedal_LED_Top_{idx}", (42.0, 4.5, 2.4), (px, 12.0, 14.2), lmat, ped, bevel_mm=0.3)
        add_box(f"Pedal_LED_Front_{idx}", (44.0, 3.0, 3.8), (px, -43.5, 6.5), lmat, ped, bevel_mm=0.3)
    ped_cable = [(235.0, 145.0, 4.0), (215.0, 210.0, 3.5), (165.0, 245.0, 5.5)]
    add_curve_tube("Pedal_USBCable", ped_cable, 1.8, m["rubber"], ws, resolution=14, bevel_res=8)

    # --- Sculpted Sterile Nitrile-Gloved Clinician Hands ---
    left_hand = add_gloved_hand("Left_Gloved_Hand", "L", m["nitrile_glove"], m["scrub_sleeve"], ws, pose="catheter")
    right_hand = add_gloved_hand("Right_Gloved_Hand", "R", m["nitrile_glove"], m["scrub_sleeve"], ws, pose="torquer")

    return ws, left_hand, right_hand


# ============================================================================
# Silver-Chrome Editorial Studio Environment, Lighting & Cameras
# ============================================================================

def build_studio_and_lights():
    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.68, 0.71, 0.76, 1.0)
    bg.inputs["Strength"].default_value = 0.22

    # Seamless Silver-Chrome Studio Cyclorama Sweep
    bm = bmesh.new()
    prof = [(-1.2, 0.0), (0.75, 0.0)]
    r_curve = 0.45
    for i in range(1, 13):
        a = (i / 12.0) * (math.pi / 2.0)
        prof.append((0.75 + r_curve * math.sin(a), r_curve * (1.0 - math.cos(a))))
    prof.append((0.75 + r_curve, 1.65))

    width = 6.5
    rings = []
    for py, pz in prof:
        rings.append((bm.verts.new((-width / 2, py, pz)), bm.verts.new((width / 2, py, pz))))
    for i in range(len(rings) - 1):
        bm.faces.new((rings[i][0], rings[i][1], rings[i + 1][1], rings[i + 1][0]))

    smesh = bpy.data.meshes.new("Studio_Cyclorama")
    bm.to_mesh(smesh)
    bm.free()
    cyc = bpy.data.objects.new("Studio_Cyclorama", smesh)
    cyc.data.materials.append(bpy.data.materials["MAT_StudioSweep"])
    smesh.polygons.foreach_set("use_smooth", [True] * len(smesh.polygons))
    link_obj(cyc)

    def add_area_light(name, loc, target, energy, sx, sy, color=(1, 1, 1), glossy=False):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.shape = "RECTANGLE"
        ld.energy = energy
        ld.size = sx
        ld.size_y = sy
        ld.color = color
        ld.spread = math.radians(90.0)
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lo.visible_glossy = glossy
        link_obj(lo)
        return lo

    # Calibrated Wetzlar studio lighting: zero white glare sheet across the matte Vulcanite lid or pedal labels!
    add_area_light("Key_Softbox", (-0.82, -0.34, 0.74), (-0.02, 0.0, 0.03), energy=21.0, sx=0.78, sy=0.46, color=(1.0, 0.99, 0.97), glossy=True)
    add_area_light("Rim_Softbox", (0.86, 0.64, 0.48), (0.0, 0.0, 0.03), energy=22.0, sx=0.82, sy=0.22, color=(0.88, 0.95, 1.0), glossy=False)
    add_area_light("Edge_Accent", (0.65, 0.92, 0.24), (0.0, 0.0, 0.03), energy=14.0, sx=0.55, sy=0.10, color=(0.90, 0.96, 1.0), glossy=False)
    add_area_light("Fill_Softbox", (0.58, -0.78, 0.46), (-0.06, 0.0, 0.03), energy=9.0, sx=0.72, sy=0.42, color=(0.94, 0.97, 1.0), glossy=False)
    add_area_light("Top_StripLight", (0.02, 0.14, 0.78), (0.0, -0.01, 0.02), energy=8.0, sx=0.50, sy=0.16, color=(1.0, 1.0, 1.0), glossy=False)


def make_aimed_camera(name, loc_mm, target_mm, lens_mm=50.0, fstop=8.0, use_dof=True):
    cd = bpy.data.cameras.new(name=name)
    cd.lens = lens_mm
    cd.sensor_width = 36.0
    cd.clip_start = 0.005
    cd.clip_end = 25.0
    cam = bpy.data.objects.new(name, cd)
    cam.location = tuple(c * MM for c in loc_mm)
    tgt = Vector(tuple(c * MM for c in target_mm))
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    if use_dof:
        cd.dof.use_dof = True
        cd.dof.focus_distance = (tgt - cam.location).length
        cd.dof.aperture_fstop = fstop
    link_obj(cam)
    return cam


def build_cameras():
    cams = {}
    # Shot 1: Hero 3/4 Product Beauty Shot (full closed opaque TORQ Bench + syringe + catheter hub + torquer cleanly inside frame!)
    cams["hero"] = make_aimed_camera("CAM_Hero", (-452, -384, 290), (-102, -16, 20), lens_mm=46.0, fstop=16.0)
    # Shot 2: Elevated Isometric Exploded Assembly View (solid opaque Vulcanite lid elevated cleanly above internal layers!)
    cams["exploded"] = make_aimed_camera("CAM_Exploded", (-515, -485, 420), (-52, -22, 52), lens_mm=49.0, fstop=14.0)
    # Shot 3: Internal Optical & Haptic Brake Macro Cutaway (solid cover removed; S1 + Coaxial Bay + S2 + MG90S Servo Brake!)
    cams["macro"] = make_aimed_camera("CAM_Macro", (10, -128, 174), (16, -5, 25), lens_mm=52.0, fstop=9.0)
    # Shot 4: Full Clinical Workstation In-Practice View (TORQ Left M1 screen + foot pedal + gloved hands + closed TORQ Bench!)
    cams["practice"] = make_aimed_camera("CAM_Practice", (-475, -515, 365), (-18, 65, 84), lens_mm=38.0, fstop=16.0)
    # Main animated video camera
    cams["video"] = make_aimed_camera("CAM_Video", (-515, -485, 420), (-52, -22, 52), lens_mm=49.0, fstop=14.0)
    return cams


# ============================================================================
# Frame-Accurate Keyframe Baking
# ============================================================================

def animate_all(dev, ws, left_hand, right_hand, cams, m):
    g = dev["groups"]
    cam_v = cams["video"]
    AY, AZ = -12.0, 27.0

    led_h_bsdf = m["led_haptic"].node_tree.nodes.get("Principled BSDF")
    led_f_bsdf = m["led_fluoro"].node_tree.nodes.get("Principled BSDF")
    led_r_bsdf = m["led_roadmap"].node_tree.nodes.get("Principled BSDF")
    led_c_bsdf = m["led_cine"].node_tree.nodes.get("Principled BSDF")

    key_frames = sorted(set(list(range(1, TOTAL_FRAMES + 1, 2)) + [1, 10, 145, 150, 151, 272, 329, 330, 331, 394, 468, 495, TOTAL_FRAMES]))

    for f in key_frames:
        st = get_sim_state(f)

        # --- Exploded Assembly Offsets ---
        g["feet"].location = (0, 0, -18.0 * st["exp_chassis"] * MM)
        g["chassis"].location = (0, 0, 0)
        g["standoffs"].location = (0, 0, 16.0 * st["exp_electronics"] * MM)
        g["electronics"].location = (0, 0, 34.0 * st["exp_electronics"] * MM)
        g["optics"].location = (0, 0, 56.0 * st["exp_optics"] * MM)
        g["mechanics"].location = (0, 0, 76.0 * st["exp_mechanics"] * MM)
        g["sheath"].location = (-38.0 * st["exp_peripherals"] * MM, 0, 0)
        g["syringe"].location = (0, -34.0 * st["exp_peripherals"] * MM, 0)
        g["instruments"].location = (-28.0 * st["exp_peripherals"] * MM, 0, 0)

        # Solid Opaque Cover: elevated cleanly in Act 1 exploded view, slid away during Act 2 Macro!
        lid_z = 98.0 * st["exp_lid"] + 165.0 * st["lid_open_macro"]
        lid_y = 225.0 * st["lid_open_macro"]
        g["lid"].location = (0, lid_y * MM, lid_z * MM)

        for obj in g.values():
            obj.keyframe_insert("location", frame=f)

        # --- Coaxial Catheter & Guidewire Motion ---
        dev["catheter_grp"].location = (st["catheter_mm"] * MM, AY * MM, AZ * MM)
        dev["catheter_grp"].rotation_euler = (math.radians(st["catheter_deg"]), 0, 0)
        dev["catheter_grp"].keyframe_insert("location", frame=f)
        dev["catheter_grp"].keyframe_insert("rotation_euler", frame=f)

        dev["wire_grp"].location = (st["wire_mm"] * MM, AY * MM, AZ * MM)
        dev["wire_grp"].rotation_euler = (math.radians(st["wire_deg"]), 0, 0)
        dev["wire_grp"].keyframe_insert("location", frame=f)
        dev["wire_grp"].keyframe_insert("rotation_euler", frame=f)

        dev["roller1"].rotation_euler = (0, st["catheter_mm"] / 4.8, 0)
        dev["roller1"].keyframe_insert("rotation_euler", frame=f)
        dev["roller2"].rotation_euler = (0, st["wire_mm"] / 4.8, 0)
        dev["roller2"].keyframe_insert("rotation_euler", frame=f)

        # --- Active Haptic MG90S Servo Brake ---
        bf = st["brake_force"]
        dev["servo_horn_piv"].rotation_euler = (0, -math.radians(22.0 * bf), 0)
        dev["servo_horn_piv"].keyframe_insert("rotation_euler", frame=f)
        dev["brake_plunger"].location = (71.0 * MM, AY * MM, (AZ + 3.2 - 2.1 * bf) * MM)
        dev["brake_plunger"].keyframe_insert("location", frame=f)

        # Semantic Haptic Status LED: Glacier Blue (#5bb6df) nominal -> Wetzlar Crimson (#e05852) on brake clamp!
        r_c = 0.11 * (1.0 - bf) + 0.85 * bf
        g_c = 0.47 * (1.0 - bf) + 0.08 * bf
        b_c = 0.74 * (1.0 - bf) + 0.07 * bf
        led_h_bsdf.inputs["Base Color"].default_value = (r_c, g_c, b_c, 1.0)
        led_h_bsdf.inputs["Emission Color"].default_value = (r_c, g_c, b_c, 1.0)
        led_h_bsdf.inputs["Emission Strength"].default_value = 5.0 + 13.0 * bf
        led_h_bsdf.inputs["Base Color"].keyframe_insert("default_value", frame=f)
        led_h_bsdf.inputs["Emission Color"].keyframe_insert("default_value", frame=f)
        led_h_bsdf.inputs["Emission Strength"].keyframe_insert("default_value", frame=f)

        m["beam1_emis"].inputs["Strength"].default_value = 10.0 + 10.0 * (1.0 if 170 <= f <= 240 or 335 <= f <= 445 else 0.0)
        m["beam1_emis"].inputs["Strength"].keyframe_insert("default_value", frame=f)
        m["beam2_emis"].inputs["Strength"].default_value = 10.0 + 12.0 * (1.0 if 180 <= f <= 325 or 335 <= f <= 445 else 0.0)
        m["beam2_emis"].inputs["Strength"].keyframe_insert("default_value", frame=f)

        # --- Contrast Syringe Plunger & Fluid ---
        sd = st["syringe_depress"]
        dev["plunger_grp"].location = (38.0 * sd * MM, 0, 0)
        dev["plunger_grp"].keyframe_insert("location", frame=f)
        dev["fluid_piv"].scale = (max(0.18, 1.0 - 0.72 * sd), 1.0, 1.0)
        dev["fluid_piv"].keyframe_insert("scale", frame=f)

        # --- Workstation Visibility (Acts 3 & 4) ---
        show_ws = (f >= 331)
        for obj in [ws] + list(ws.children_recursive):
            obj.hide_render = not show_ws
            obj.hide_viewport = not show_ws
            obj.keyframe_insert("hide_render", frame=f)
            obj.keyframe_insert("hide_viewport", frame=f)

        led_f_bsdf.inputs["Emission Strength"].default_value = 11.0 if st["fluoro_on"] else 0.2
        led_r_bsdf.inputs["Emission Strength"].default_value = 11.0 if st["roadmap_on"] else 0.2
        led_c_bsdf.inputs["Emission Strength"].default_value = 13.0 if st["cine_on"] else 0.2
        led_f_bsdf.inputs["Emission Strength"].keyframe_insert("default_value", frame=f)
        led_r_bsdf.inputs["Emission Strength"].keyframe_insert("default_value", frame=f)
        led_c_bsdf.inputs["Emission Strength"].keyframe_insert("default_value", frame=f)

        # --- Sterile-Gloved Hands Choreography ---
        lh_x = -194.0 + st["catheter_mm"]
        left_hand.location = (lh_x * MM, (AY + 2.0) * MM, AZ * MM)
        left_hand.rotation_euler = (math.radians(st["catheter_deg"] * 0.14), 0.0, math.radians(-10.0))
        left_hand.keyframe_insert("location", frame=f)
        left_hand.keyframe_insert("rotation_euler", frame=f)

        to_syr = seg(f, 418, 438) * (1.0 - seg(f, 504, 526))
        torq_pos = Vector(((-292.0 + st["wire_mm"]) * MM, AY * MM, AZ * MM))
        syr_pos = Vector(((-93.0 + 38.0 * sd) * MM, -75.0 * MM, 27.0 * MM))
        rh_pos = torq_pos.lerp(syr_pos, to_syr)
        rh_pos.z += 28.0 * MM * math.sin(to_syr * math.pi)
        right_hand.location = rh_pos
        twist_rock = math.sin(math.radians(st["wire_deg"])) * 16.0 * (1.0 - to_syr)
        right_hand.rotation_euler = (
            math.radians(twist_rock),
            math.radians(-8.0 * to_syr),
            math.radians(12.0 * (1.0 - to_syr) + 36.0 * to_syr),
        )
        right_hand.keyframe_insert("location", frame=f)
        right_hand.keyframe_insert("rotation_euler", frame=f)

        # --- Multi-Act Cinema Video Camera ---
        if f <= 150:
            t_orb = seg(f, 1, 150)
            p_settle = seg(f, 82, 150)
            ang = math.radians(-136.0 + 16.0 * t_orb)
            dist = 690.0 - 180.0 * p_settle
            cz = 420.0 - 145.0 * p_settle
            cx = -52.0 + dist * math.cos(ang)
            cy = -22.0 + dist * math.sin(ang)
            tx = -52.0 - 34.0 * p_settle
            ty = -20.0
            tz = 52.0 - 30.0 * p_settle
            lens = 49.0 - 3.0 * p_settle
        elif f <= 330:
            p_in = seg(f, 151, 180)
            p_pan = seg(f, 185, 265)
            p_out = seg(f, 305, 330)
            start_pos = Vector((-410.0, -355.0, 270.0))
            m1_pos = Vector((-38.0, -128.0, 174.0))
            m2_pos = Vector((44.0, -124.0, 172.0))
            m_pos = m1_pos.lerp(m2_pos, p_pan)
            end_pos = Vector((-230.0, -260.0, 205.0))

            cpos = start_pos.lerp(m_pos, p_in).lerp(end_pos, p_out)
            t1 = Vector((-86.0, -20.0, 22.0))
            tm1 = Vector((-28.0, -6.0, 25.0))
            tm2 = Vector((44.0, -4.0, 25.0))
            tpos = t1.lerp(tm1.lerp(tm2, p_pan), p_in).lerp(Vector((-15.0, -10.0, 24.0)), p_out)
            cx, cy, cz = cpos.x, cpos.y, cpos.z
            tx, ty, tz = tpos.x, tpos.y, tpos.z
            lens = 46.0 + 8.0 * p_in * (1.0 - p_out)
        else:
            p_ws = seg(f, 331, 495)
            p_fin = seg(f, 495, 540)
            c0 = Vector((-490.0, -530.0, 375.0))
            c1 = Vector((-465.0, -505.0, 355.0))
            c2 = Vector((-425.0, -460.0, 315.0))
            cpos = c0.lerp(c1, p_ws).lerp(c2, p_fin)
            t0 = Vector((-26.0, 62.0, 82.0))
            t1 = Vector((-16.0, 66.0, 84.0))
            t2 = Vector((-8.0, 72.0, 82.0))
            tpos = t0.lerp(t1, p_ws).lerp(t2, p_fin)
            cx, cy, cz = cpos.x, cpos.y, cpos.z
            tx, ty, tz = tpos.x, tpos.y, tpos.z
            lens = 38.0 + 3.0 * p_fin

        cam_v.location = (cx * MM, cy * MM, cz * MM)
        tgt_v = Vector((tx * MM, ty * MM, tz * MM))
        cam_v.rotation_euler = (tgt_v - cam_v.location).to_track_quat("-Z", "Y").to_euler()
        cam_v.data.lens = lens
        cam_v.data.dof.focus_distance = (tgt_v - cam_v.location).length
        cam_v.keyframe_insert("location", frame=f)
        cam_v.keyframe_insert("rotation_euler", frame=f)
        cam_v.data.keyframe_insert("lens", frame=f)
        cam_v.data.dof.keyframe_insert("focus_distance", frame=f)

    if cam_v.animation_data and cam_v.animation_data.action:
        for fc in cam_v.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                if int(round(kp.co.x)) == 330:
                    kp.interpolation = "CONSTANT"


def main():
    scene = reset_scene()
    mats = create_materials()
    build_studio_and_lights()
    dev = build_device(mats)
    ws, left_hand, right_hand = build_workstation(mats)
    cams = build_cameras()
    animate_all(dev, ws, left_hand, right_hand, cams, mats)

    scene.camera = cams["video"]
    scene.frame_set(145)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT)
    print(f"Saved complete TORQ Bench Blender scene to {BLEND_OUT}")


if __name__ == "__main__":
    main()
