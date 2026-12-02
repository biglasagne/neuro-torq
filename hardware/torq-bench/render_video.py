"""Render and encode the Full-HD 1080p Cycles OptiX TORQ Bench (TORQ) demo video.

Uses frame_step=2 across the 540-frame synchronized timeline (270 raytraced 1080p frames)
encoded at 22 fps (~12.3 s) with Cycles OptiX GPU raytracing and OpenImageDenoise.
"""

import os
import sys
import time
import bpy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_IN = os.path.join(BASE_DIR, "torq_bench.blend")
RAW_DIR = os.path.join(BASE_DIR, "video_frames_raw")
CAP_DIR = os.path.join(BASE_DIR, "video_frames_captioned")
OUT_MP4 = os.path.join(BASE_DIR, "renders", "torq_bench_demo.mp4")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CAP_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_MP4), exist_ok=True)

sys.path.insert(0, BASE_DIR)
from sim_motion import TOTAL_FRAMES

VIDEO_STEP = 2
VIDEO_FPS = 22


def render_frames(start_f=1, end_f=TOTAL_FRAMES, step=VIDEO_STEP, samples=22):
    # Clean stale raw frames before rendering
    for fn in os.listdir(RAW_DIR):
        if fn.endswith((".jpg", ".png")):
            os.remove(os.path.join(RAW_DIR, fn))

    bpy.ops.wm.open_mainfile(filepath=BLEND_IN)
    scene = bpy.context.scene

    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.030
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True

    scene.render.use_persistent_data = True
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 96
    scene.render.image_settings.color_mode = "RGB"

    scene.camera = bpy.data.objects["CAM_Video"]
    scene.frame_start = start_f
    scene.frame_end = end_f
    scene.frame_step = step
    scene.render.filepath = os.path.join(RAW_DIR, "frame_####.jpg")

    t0 = time.time()
    n_expected = len(range(start_f, end_f + 1, step))
    print(f"Rendering {n_expected} frames ({start_f}..{end_f} step {step}) @ 1920x1080, {samples} samples...")
    bpy.ops.render.render(animation=True)
    print(f"Rendered {n_expected} frames in {time.time() - t0:.1f}s!")


def encode_mp4(img_dir, out_mp4):
    """Encode captioned image sequence to crisp high-bitrate H.264 MP4 via Blender FFmpeg VSE."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = VIDEO_FPS
    scene.frame_start = 1

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    scene.sequence_editor_create()
    seq = scene.sequence_editor

    files = sorted(f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png")))
    if not files:
        raise RuntimeError(f"No image frames found in {img_dir}")

    strip = seq.sequences.new_image(
        name="TORQ_Bench_Seq",
        filepath=os.path.join(img_dir, files[0]),
        channel=1,
        frame_start=1,
    )
    for fn in files[1:]:
        strip.elements.append(fn)
    scene.frame_end = len(files)

    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.ffmpeg.gopsize = 12
    scene.render.filepath = out_mp4

    print(f"Encoding {len(files)} frames @ {VIDEO_FPS}fps -> {out_mp4}...")
    bpy.ops.render.render(animation=True)
    print(f"Encoded MP4 successfully: {out_mp4}")


def main():
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    cmd = extra[0] if extra else "render"
    if cmd == "render":
        samples = int(extra[1]) if len(extra) > 1 else 22
        render_frames(1, TOTAL_FRAMES, step=VIDEO_STEP, samples=samples)
    elif cmd == "encode":
        src = extra[1] if len(extra) > 1 else CAP_DIR
        encode_mp4(src, OUT_MP4)
    else:
        raise ValueError(f"Unknown cmd: {cmd}")


if __name__ == "__main__":
    main()
