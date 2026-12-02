"""Render the 4 hero still shots of TORQ Bench (TORQ) in preview or 2K final mode."""

import os
import sys
import bpy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_IN = os.path.join(BASE_DIR, "torq_bench.blend")
OUT_DIR = os.path.join(BASE_DIR, "renders")
os.makedirs(OUT_DIR, exist_ok=True)

SHOTS = [
    ("01_hero_assembled", "CAM_Hero", 145),
    ("02_exploded_assembly", "CAM_Exploded", 10),
    ("03_macro_optics_haptics", "CAM_Macro", 272),
    ("04_in_practice_workstation", "CAM_Practice", 468),
]


def main():
    argv = sys.argv
    mode = "preview"
    if "--" in argv:
        extra = argv[argv.index("--") + 1 :]
        if extra:
            mode = extra[0]

    bpy.ops.wm.open_mainfile(filepath=BLEND_IN)
    scene = bpy.context.scene

    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")

    if mode == "final":
        scene.render.resolution_x = 2560
        scene.render.resolution_y = 1440
        scene.cycles.samples = 160
        suffix = ""
    else:
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
        scene.cycles.samples = 32
        suffix = "_preview"

    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = 15

    for name, cam_name, frame in SHOTS:
        scene.camera = bpy.data.objects[cam_name]
        scene.frame_set(frame)
        for img in bpy.data.images:
            if img.source == "SEQUENCE":
                img.reload()
        out_path = os.path.join(OUT_DIR, f"{name}{suffix}.png")
        scene.render.filepath = out_path
        print(f"Rendering {name} ({cam_name}, frame {frame}) -> {out_path}")
        bpy.ops.render.render(write_still=True)

    print("All 4 TORQ Bench still shots rendered!")


if __name__ == "__main__":
    main()
