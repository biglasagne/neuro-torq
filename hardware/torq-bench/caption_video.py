"""Overlay Wetzlar Vulcanite & Glacier chapter captions & live TORQ Bench telemetry on video frames."""

from concurrent.futures import ProcessPoolExecutor
import os
import sys
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "video_frames_raw")
CAP_DIR = os.path.join(BASE_DIR, "video_frames_captioned")
FONT_DIR = os.path.join(BASE_DIR, "fonts")

def _find_font(pkg, filename):
    local = os.path.join(FONT_DIR, filename)
    if os.path.exists(local):
        return local
    repo_nm = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "node_modules", "@fontsource", pkg, "files", filename))
    return repo_nm if os.path.exists(repo_nm) else local
os.makedirs(CAP_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from sim_motion import TOTAL_FRAMES, clamp, get_sim_state

F_BARLOW_REG = _find_font("barlow", "barlow-latin-400-normal.woff")
F_BARLOW_MED = _find_font("barlow", "barlow-latin-500-normal.woff")
F_BARLOW_SEMI = _find_font("barlow", "barlow-latin-600-normal.woff")
F_MONO_MED = _find_font("ibm-plex-mono", "ibm-plex-mono-latin-500-normal.woff")
F_MONO_SEMI = _find_font("ibm-plex-mono", "ibm-plex-mono-latin-600-normal.woff")

# Exact TORQ Vulcanite & Glacier tokens
C_SURF1 = (18, 19, 22)
C_SURF2 = (27, 29, 34)
C_LINE = (46, 50, 58)
C_LINE_STRONG = (71, 77, 89)
C_INK1 = (238, 243, 246)
C_INK2 = (185, 193, 202)
C_INK3 = (136, 144, 156)
C_ACCENT = (91, 182, 223)
C_ACCENT_HI = (127, 200, 232)
C_ON_ACCENT = (8, 23, 34)
C_DANGER = (224, 88, 82)

CHAPTERS = [
    (1, 138, "01", "LOW-COST MODULAR 3D-PRINTED ASSEMBLY", "Dual PMW3360 Optical Sensors  ·  MG90S Haptic Brake  ·  ESP32-S3 MCU  ·  10 mL Contrast Syringe"),
    (139, 162, "01", "OPAQUE MATTE VULCANITE ENCLOSURE", "Light-Tight 3D-Printed Shell (Zero Acrylic Cost)  ·  8F Tuohy-Borst Valve  ·  Flush Status Indicator"),
    (163, 246, "02", "DUAL-STAGE COAXIAL OPTICAL TRACKING", "Stage 1 Tracks Microcatheter (Depth + Twist)  ·  Stage 2 Tracks 0.014\" Guidewire Independently"),
    (247, 328, "02", "ACTIVE HAPTIC FRICTION BRAKE", "MG90S Servo Clamps Silicone Brake Pad on Vessel-Wall Contact  ·  Variable 0–2.4 N Tactile Force"),
    (331, 428, "03", "TORQ · LEFT M1 3T TOF-MRA WORKSTATION", "Live Biplane Fluoroscopy & 3D Vascular Twin (TopCoW MR #008)  ·  115200 Baud USB-C WebSerial"),
    (429, 505, "03", "SYNCHRONIZED CONTRAST BOLUS & DSA RUN", "60 mm Linear Slide Potentiometer Drives Real-Time Polychromatic Left MCA Angiogram"),
    (506, 540, "TB", "TORQ BENCH  —  LOW-COST CLINICAL RIG", "Solid Matte 3D-Printed Enclosure  ·  Off-the-Shelf Hardware  ·  Single USB-C Link to TORQ"),
]


def load_font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def draw_torq_mark(img, cx, cy, size, stroke_rgba, dot_rgba):
    ss = 4
    s_px = int(round(size * ss))
    tmp = Image.new("RGBA", (s_px, s_px), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    sc = s_px / 48.0
    pts = [
        (17 * sc, 8 * sc), (31 * sc, 8 * sc), (40 * sc, 17 * sc), (40 * sc, 31 * sc),
        (31 * sc, 40 * sc), (17 * sc, 40 * sc), (8 * sc, 31 * sc), (8 * sc, 17 * sc),
    ]
    sw = max(2, int(round(2.8 * sc)))
    for i in range(len(pts)):
        p0, p1 = pts[i], pts[(i + 1) % len(pts)]
        d.line([p0, p1], fill=stroke_rgba, width=sw)
        r_j = sw * 0.48
        d.ellipse([p0[0] - r_j, p0[1] - r_j, p0[0] + r_j, p0[1] + r_j], fill=stroke_rgba)
    tw = max(2, int(round(2.6 * sc)))
    d.line([(24 * sc, 3 * sc), (24 * sc, 8 * sc)], fill=stroke_rgba, width=tw)
    d.line([(24 * sc, 40 * sc), (24 * sc, 45 * sc)], fill=stroke_rgba, width=tw)
    dr = 4.9 * sc
    d.ellipse([24 * sc - dr, 24 * sc - dr, 24 * sc + dr, 24 * sc + dr], fill=dot_rgba)
    mark = tmp.resize((int(round(size)), int(round(size))), Image.LANCZOS)
    img.alpha_composite(mark, (int(round(cx - size / 2.0)), int(round(cy - size / 2.0))))


def draw_tracked(draw, x, y, text, fnt, fill, tracking_px=4.5):
    cx = float(x)
    for i, ch in enumerate(text):
        draw.text((cx, y), ch, fill=fill, font=fnt)
        cx += draw.textlength(ch, font=fnt) + (tracking_px if i < len(text) - 1 else 0.0)
    return cx - x


def process_one(args):
    seq_idx, frame_idx, src_path = args
    dst_path = os.path.join(CAP_DIR, f"cap_{seq_idx:04d}.jpg")
    if not os.path.exists(src_path):
        return False

    img = Image.open(src_path).convert("RGBA")
    w, h = img.size
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    f_word = load_font(F_BARLOW_MED, 21)
    f_badge = load_font(F_MONO_MED, 13)
    f_sub = load_font(F_MONO_MED, 15)
    f_num = load_font(F_MONO_SEMI, 20)
    f_title = load_font(F_BARLOW_SEMI, 24)
    f_desc = load_font(F_BARLOW_REG, 18)
    f_hud = load_font(F_MONO_MED, 15)

    # Top-left precision TORQ Wetzlar brand badge (pure TORQ per commit 103d51a)
    sub_txt = "TORQ BENCH  ·  USB-C ENDOVASCULAR RIG"
    sw = draw.textlength(sub_txt, font=f_sub)
    word_w = sum(draw.textlength(ch, font=f_word) for ch in "TORQ") + 4.5 * 3
    sep_x = int(84 + word_w + 16)
    sub_x = sep_x + 16
    pill_x1 = int(sub_x + sw + 22)

    draw.rounded_rectangle([38, 28, pill_x1, 74], radius=4, fill=C_SURF1 + (222,), outline=C_LINE_STRONG + (210,), width=1)
    draw_torq_mark(ov, 62, 51, size=26, stroke_rgba=C_INK1 + (255,), dot_rgba=C_ACCENT + (255,))
    draw_tracked(draw, 84, 38, "TORQ", f_word, C_INK1 + (255,), tracking_px=4.5)
    draw.line([(sep_x, 38), (sep_x, 64)], fill=C_LINE_STRONG + (200,), width=1)
    draw.text((sub_x, 41), sub_txt, fill=C_ACCENT_HI + (245,), font=f_sub)

    # Active chapter lower-third card with smooth 8-frame fade in/out
    chap = None
    for c in CHAPTERS:
        if c[0] <= frame_idx <= c[1]:
            chap = c
            break

    if chap:
        f0, f1, num, title, desc = chap
        fade_in = clamp((frame_idx - f0) / 8.0) if f0 > 1 else 1.0
        fade_out = clamp((f1 - frame_idx) / 8.0) if f1 < TOTAL_FRAMES else 1.0
        a = min(fade_in, fade_out)

        bg_a = int(222 * a)
        txt_a = int(255 * a)
        sub_a = int(225 * a)
        acc_a = int(245 * a)

        tw = draw.textlength(title, font=f_title)
        dw = draw.textlength(desc, font=f_desc)
        box_w = int(max(tw, dw) + 114)
        x0, y0 = 38, h - 108
        x1, y1 = min(w - 384, x0 + box_w), h - 30

        draw.rounded_rectangle([x0, y0, x1, y1], radius=4, fill=C_SURF1 + (bg_a,), outline=C_LINE_STRONG + (int(200 * a),), width=1)
        # Sharp Wetzlar Glacier Blue chapter badge
        draw.rounded_rectangle([x0 + 14, y0 + 15, x0 + 60, y0 + 63], radius=3, fill=C_ACCENT + (acc_a,))
        nw = draw.textlength(num, font=f_num)
        draw.text((x0 + 37 - nw / 2, y0 + 26), num, fill=C_ON_ACCENT + (txt_a,), font=f_num)

        draw.text((x0 + 76, y0 + 12), title, fill=C_INK1 + (txt_a,), font=f_title)
        draw.text((x0 + 76, y0 + 44), desc, fill=C_INK2 + (sub_a,), font=f_desc)

    # Bottom-right live Torq Bench WebSerial telemetry card during Acts 2 & 3 (frames 165..515)
    if 165 <= frame_idx <= 515:
        st = get_sim_state(frame_idx)
        t_a = min(clamp((frame_idx - 165) / 10.0), clamp((515 - frame_idx) / 10.0))
        bx0, by0, bx1, by1 = w - 356, h - 108, w - 38, h - 30
        b_col = C_DANGER + (int(245 * t_a),) if st["brake_force"] > 0.15 else C_ACCENT + (int(235 * t_a),)
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=4, fill=C_SURF1 + (int(222 * t_a),), outline=b_col, width=1)
        draw.text((bx0 + 16, by0 + 11), f"CATH: {st['catheter_mm'] * 4.5:5.1f} mm  {st['catheter_deg']:3.0f}°", fill=C_ACCENT_HI + (int(245 * t_a),), font=f_hud)
        draw.text((bx0 + 16, by0 + 32), f"WIRE: {st['wire_mm'] * 4.5:5.1f} mm  {st['wire_deg']:3.0f}°", fill=C_INK1 + (int(245 * t_a),), font=f_hud)
        draw.text((bx0 + 16, by0 + 53), f"BRAKE: {st['brake_newtons']:4.2f} N  DYE: {st['contrast_ml']:3.1f} mL", fill=b_col, font=f_hud)

    # Subtle 3px Glacier Blue progress hairline along bottom edge
    prog_w = int((w - 76) * (frame_idx / float(TOTAL_FRAMES)))
    draw.rectangle([38, h - 14, w - 38, h - 11], fill=C_SURF2 + (150,))
    draw.rectangle([38, h - 14, 38 + prog_w, h - 11], fill=C_ACCENT + (235,))

    out = Image.alpha_composite(img, ov).convert("RGB")
    out.save(dst_path, quality=95, subsampling=0)
    return True


def main():
    for f in os.listdir(CAP_DIR):
        os.remove(os.path.join(CAP_DIR, f))
    raw_files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith((".jpg", ".png")))
    jobs = []
    for seq_idx, fn in enumerate(raw_files, start=1):
        num = int(os.path.splitext(fn)[0].split("_")[-1])
        jobs.append((seq_idx, num, os.path.join(RAW_DIR, fn)))
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        results = list(ex.map(process_one, jobs))
    done = sum(1 for r in results if r)
    print(f"Captioned {done}/{len(jobs)} TORQ Bench frames -> {CAP_DIR}")


if __name__ == "__main__":
    main()
