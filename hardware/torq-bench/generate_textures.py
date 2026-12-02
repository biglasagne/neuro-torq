"""Generate TORQ / TORQ Bench brand textures and 540 synchronized biplane UI frames.

Matches the Wetzlar Vulcanite & Glacier design system from https://github.com/biglasagne/neuro-torq:
  - Palette: Vulcanite (#121316), Ice Highlight (#eef3f6), Glacier Blue (#5bb6df),
             Silver-Chrome (#c9ccd1), Amber X-ray (#ebae3e), Wetzlar Crimson (#e05852)
  - Typography: Barlow + IBM Plex Mono (loaded directly from local @fontsource .woff files)
  - Brand mark: Octagonal Circle-of-Willis + Precision Glacier Blue Center Dot
  - Default case (commit 0a7a746): Left M1 occlusion · 58 F · TopCoW MR #008 (3T TOF-MRA)
"""

from concurrent.futures import ProcessPoolExecutor
import math
import os
import random
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from sim_motion import TOTAL_FRAMES, clamp, get_sim_state

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(OUT_DIR, "textures")
DSA_DIR = os.path.join(OUT_DIR, "dsa_frames")
FONT_DIR = os.path.join(OUT_DIR, "fonts")

def _find_font(pkg, filename):
    local = os.path.join(FONT_DIR, filename)
    if os.path.exists(local):
        return local
    repo_nm = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "node_modules", "@fontsource", pkg, "files", filename))
    return repo_nm if os.path.exists(repo_nm) else local
os.makedirs(TEX_DIR, exist_ok=True)
os.makedirs(DSA_DIR, exist_ok=True)

# Authentic TORQ fonts (Barlow + IBM Plex Mono) with DejaVu fallback
F_BARLOW_REG = _find_font("barlow", "barlow-latin-400-normal.woff")
F_BARLOW_MED = _find_font("barlow", "barlow-latin-500-normal.woff")
F_BARLOW_SEMI = _find_font("barlow", "barlow-latin-600-normal.woff")
F_BARLOW_BOLD = _find_font("barlow", "barlow-latin-700-normal.woff")
F_MONO_REG = _find_font("ibm-plex-mono", "ibm-plex-mono-latin-400-normal.woff")
F_MONO_MED = _find_font("ibm-plex-mono", "ibm-plex-mono-latin-500-normal.woff")
F_MONO_SEMI = _find_font("ibm-plex-mono", "ibm-plex-mono-latin-600-normal.woff")

# Exact TORQ Vulcanite & Glacier Design Tokens
C_CANVAS = (14, 15, 18)        # #0e0f12
C_SURF1 = (18, 19, 22)         # #121316 Vulcanite primary
C_SURF2 = (27, 29, 34)         # #1b1d22 recessed surface
C_SURF3 = (37, 40, 47)         # #25282f elevated surface
C_LINE = (46, 50, 58)          # #2e323a crisp 1px rule
C_LINE_STRONG = (71, 77, 89)   # #474d59
C_INK1 = (238, 243, 246)       # #eef3f6 Ice Highlight
C_INK2 = (185, 193, 202)       # #b9c1ca brushed silver ink
C_INK3 = (136, 144, 156)       # #88909c slate technical labels
C_ACCENT = (91, 182, 223)      # #5bb6df Glacier Blue dot
C_ACCENT_HI = (127, 200, 232)  # #7fc8e8 Vasa Glacier tint
C_ON_ACCENT = (8, 23, 34)      # #081722
C_WARN = (235, 174, 62)        # #ebae3e X-ray on / caution
C_DANGER = (224, 88, 82)       # #e05852 hazard / brake alert

_FONT_CACHE = {}


def font(path, size):
    key = (path, size)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size)
        except Exception:
            fallback = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            try:
                _FONT_CACHE[key] = ImageFont.truetype(fallback, size)
            except Exception:
                _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def draw_torq_mark(img, cx, cy, size, stroke_rgba=(238, 243, 246, 255), dot_rgba=(91, 182, 223, 255)):
    """Draw the exact TORQ Wetzlar Octagonal Circle-of-Willis mark with 4x supersampled AA."""
    ss = 4
    s_px = int(round(size * ss))
    tmp = Image.new("RGBA", (s_px, s_px), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    sc = s_px / 48.0

    pts = [
        (17 * sc, 8 * sc),
        (31 * sc, 8 * sc),
        (40 * sc, 17 * sc),
        (40 * sc, 31 * sc),
        (31 * sc, 40 * sc),
        (17 * sc, 40 * sc),
        (8 * sc, 31 * sc),
        (8 * sc, 17 * sc),
    ]
    sw = max(2, int(round(2.8 * sc)))
    # Draw closed miter-like crisp polygon segments + vertex caps
    for i in range(len(pts)):
        p0 = pts[i]
        p1 = pts[(i + 1) % len(pts)]
        d.line([p0, p1], fill=stroke_rgba, width=sw)
        r_j = sw * 0.48
        d.ellipse([p0[0] - r_j, p0[1] - r_j, p0[0] + r_j, p0[1] + r_j], fill=stroke_rgba)

    tw = max(2, int(round(2.6 * sc)))
    d.line([(24 * sc, 3 * sc), (24 * sc, 8 * sc)], fill=stroke_rgba, width=tw)
    d.line([(24 * sc, 40 * sc), (24 * sc, 45 * sc)], fill=stroke_rgba, width=tw)

    dr = 4.9 * sc
    d.ellipse([24 * sc - dr, 24 * sc - dr, 24 * sc + dr, 24 * sc + dr], fill=dot_rgba)

    mark = tmp.resize((int(round(size)), int(round(size))), Image.LANCZOS)
    x0 = int(round(cx - size / 2.0))
    y0 = int(round(cy - size / 2.0))
    img.alpha_composite(mark, (x0, y0))


def draw_tracked_text(draw, x, y, text, fnt, fill, tracking_px=0.0):
    """Draw text with exact wide letter-spacing (matching TORQ 0.26em tracking)."""
    cur_x = float(x)
    for i, ch in enumerate(text):
        draw.text((cur_x, y), ch, fill=fill, font=fnt)
        cur_x += draw.textlength(ch, font=fnt) + (tracking_px if i < len(text) - 1 else 0.0)
    return cur_x - x


def measure_tracked_text(draw, text, fnt, tracking_px=0.0):
    if not text:
        return 0.0
    return sum(draw.textlength(ch, font=fnt) for ch in text) + tracking_px * max(0, len(text) - 1)


# ============================================================================
# Hardware PBR & Silkscreen Textures
# ============================================================================

def make_lid_top_panel():
    """Generate the solid opaque matte Vulcanite top cover graphics (ZERO glass!).

    Maps cleanly onto the top cover plate (214 x 104 mm -> 2140 x 1040 px, 10 px/mm).
    PIL X = (x_mm + 107) * 10, PIL Y = (52 - y_mm) * 10.
    Catheter axis Y = -12 mm -> PIL Y = 640 px.
    """
    w, h = 2140, 1040
    # Deep matte Wetzlar Vulcanite (#121316) calibrated for AgX with zero specular washout
    base_col = (19, 21, 26, 255)
    img = Image.new("RGBA", (w, h), base_col)

    # Ultra-subtle matte textured PEI / Leica vulcanite grain
    rng = random.Random(101)
    grain = Image.new("RGBA", (w // 2, h // 2), (0, 0, 0, 0))
    gpx = grain.load()
    for yy in range(h // 2):
        for xx in range(w // 2):
            v = rng.randint(-5, 5)
            gpx[xx, yy] = (255, 255, 255, v) if v >= 0 else (0, 0, 0, -v)
    grain = grain.resize((w, h), Image.BILINEAR)
    img.alpha_composite(grain)

    draw = ImageDraw.Draw(img)

    def px(xmm):
        return int(round((xmm + 107.0) * 10.0))

    def py(ymm):
        return int(round((52.0 - ymm) * 10.0))

    # Recessed perimeter technical rule well clear of 4 corner M3 counterbores (+/-101, +/-46)
    draw.rounded_rectangle(
        [px(-92), py(39), px(92), py(-39)],
        radius=18,
        outline=(62, 68, 80, 255),
        width=4,
    )

    # Top-Left: Exact TORQ Wetzlar Brand Lockup
    mark_cx, mark_cy = px(-79.0), py(23.2)
    draw_torq_mark(
        img,
        mark_cx,
        mark_cy,
        size=132,
        stroke_rgba=(242, 246, 250, 255),
        dot_rgba=(91, 182, 223, 255),
    )

    f_word = font(F_BARLOW_SEMI, 92)
    f_badge = font(F_MONO_SEMI, 42)
    f_sub = font(F_MONO_MED, 28)
    f_tag = font(F_BARLOW_MED, 29)
    f_spec = font(F_MONO_MED, 24)
    f_spec_hi = font(F_MONO_SEMI, 26)
    f_idx = font(F_MONO_SEMI, 28)
    f_st = font(F_BARLOW_SEMI, 26)

    wx = px(-68.0)
    wy = py(29.8)
    draw_tracked_text(draw, wx, wy, "TORQ", f_word, (242, 246, 250, 255), tracking_px=22.0)

    # Subtitle (clean functional descriptor — no model badge or tagline per commit 103d51a)
    draw.text((wx + 2, py(15.4)), "TORQ BENCH  ·  DESKTOP ENDOVASCULAR RIG", fill=(176, 186, 200, 255), font=f_sub)

    # Top-Right: Minimalist Wetzlar Technical Instrument Specification Block (right-aligned)
    rx = px(86.5)
    for text, ymm, fnt, col in [
        ("USB-C WEBSERIAL · 115200", 29.2, f_spec_hi, (226, 234, 242, 255)),
        ("DUAL OPTICAL · 0–2.4 N HAPTIC", 23.8, f_spec, (158, 168, 182, 255)),
        ("MODEL TB-01  //  LIGHT-TIGHT BAY", 18.6, f_spec, (124, 134, 148, 255)),
    ]:
        tw = draw.textlength(text, font=fnt)
        draw.text((rx - tw, py(ymm)), text, fill=col, font=fnt)

    # Horizontal divider hairline separating upper brand zone from lower catheter-axis datum track
    draw.line([(px(-86), py(3.5)), (px(86), py(3.5))], fill=(58, 64, 75, 255), width=3)

    # Catheter-Axis Datum Line (exact centerline Y = -12 mm over hidden coaxial optical track!)
    axis_y = py(-12.0)
    draw.line([(px(-86), axis_y), (px(86), axis_y)], fill=(78, 86, 100, 255), width=4)

    # Left entry indicator chevron at -X bulkhead
    ex = px(-86.0)
    draw.polygon([(ex, axis_y), (ex + 22, axis_y - 10), (ex + 22, axis_y + 10)], fill=(91, 182, 223, 255))
    draw.text((ex + 32, axis_y - 42), "8F COAXIAL ENTRY", fill=(116, 198, 234, 255), font=font(F_MONO_SEMI, 23))

    # Minimalist calibrated station ticks directly above hidden internal modules
    stations = [
        (-58.0, "01", "CATHETER"),
        (-11.0, "—", "COAXIAL BAY"),
        (36.0, "02", "GUIDEWIRE"),
        (74.0, "03", "HAPTIC BRAKE"),
    ]
    for xmm, code, lbl in stations:
        cx = px(xmm)
        draw.line([(cx, axis_y - 18), (cx, axis_y + 18)], fill=(91, 182, 223, 255) if code != "—" else (130, 140, 156, 235), width=4)
        if code != "—":
            draw.ellipse([cx - 7, axis_y - 7, cx + 7, axis_y + 7], fill=(91, 182, 223, 255))
        code_w = draw.textlength(code, font=f_idx)
        lbl_w = draw.textlength(lbl, font=f_st)
        draw.text((cx - code_w / 2, axis_y + 28), code, fill=(112, 196, 234, 255) if code != "—" else (150, 160, 174, 235), font=f_idx)
        draw.text((cx - lbl_w / 2, axis_y + 64), lbl, fill=(230, 236, 242, 255) if code != "—" else (168, 178, 190, 235), font=f_st)

    for xmm in range(-80, 85, 10):
        tx = px(xmm)
        draw.line([(tx, axis_y - 7), (tx, axis_y + 7)], fill=(78, 86, 98, 220), width=2)

    img.save(os.path.join(TEX_DIR, "lid_top_panel.png"))


def make_pmw3360_pcb():
    """Generate a dark matte Vulcanite-slate PMW3360 optical tracking breakout PCB."""
    w, h = 1024, 1280
    img = Image.new("RGBA", (w, h), (20, 32, 34, 255))
    draw = ImageDraw.Draw(img)

    draw.rectangle([28, 28, w - 28, h - 28], outline=(34, 56, 62, 255), width=8)

    trace_col = (36, 68, 76, 255)
    for i in range(8):
        px = 212 + i * 86
        draw.line([(px, 1145), (px, 940), (380 + i * 36, 760), (380 + i * 36, 540)], fill=trace_col, width=10)

    for cx, cy in [(96, 96), (w - 96, 96), (96, h - 96), (w - 96, h - 96)]:
        draw.ellipse([cx - 56, cy - 56, cx + 56, cy + 56], fill=(214, 174, 82, 255))
        draw.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], fill=(12, 14, 16, 255))

    draw.rounded_rectangle([240, 290, w - 240, 810], radius=24, outline=(228, 236, 240, 225), width=6)
    draw.ellipse([w // 2 - 90, 460, w // 2 + 90, 640], fill=(10, 12, 14, 255), outline=(214, 174, 82, 255), width=8)

    labels = ["VIN", "GND", "CS", "SCK", "MO", "MI", "MT", "RS"]
    f_pin = font(F_MONO_SEMI, 28)
    for i, lbl in enumerate(labels):
        px = 212 + i * 86
        py = 1145
        draw.ellipse([px - 30, py - 30, px + 30, py + 30], fill=(218, 178, 84, 255))
        draw.ellipse([px - 15, py - 15, px + 15, py + 15], fill=(14, 16, 18, 255))
        tw = draw.textlength(lbl, font=f_pin)
        draw.text((px - tw / 2, py - 78), lbl, fill=(235, 240, 244, 255), font=f_pin)

    draw.text((225, 86), "PMW3360-DM", fill=(238, 243, 246, 255), font=font(F_MONO_SEMI, 62))
    draw.text((228, 164), "TORQ BENCH OPT · 12k CPI", fill=(127, 200, 232, 255), font=font(F_MONO_REG, 32))
    draw.text((250, 842), "Z-FOCAL 2.40 mm · LM19", fill=(224, 232, 238, 255), font=font(F_MONO_MED, 34))

    for rx, ry, txt in [(120, 340, "R1"), (120, 480, "C1"), (120, 620, "U2"), (830, 340, "C2"), (830, 480, "C3"), (830, 620, "1V8")]:
        draw.text((rx, ry), txt, fill=(210, 220, 228, 235), font=font(F_MONO_MED, 30))

    img.save(os.path.join(TEX_DIR, "pmw3360_pcb.png"))


def make_esp32_pcb():
    """Generate a matte Vulcanite ESP32-S3 DevKit PCB branded for TORQ Bench."""
    w, h = 1536, 768
    img = Image.new("RGBA", (w, h), (18, 20, 26, 255))
    draw = ImageDraw.Draw(img)

    draw.rectangle([20, 20, w - 20, h - 20], outline=(46, 52, 64, 255), width=6)

    for i in range(18):
        px = 140 + i * 72
        draw.line([(px, 90), (px, 240)], fill=(34, 40, 52, 255), width=6)
        draw.line([(px, h - 90), (px, h - 240)], fill=(34, 40, 52, 255), width=6)

    f_sm = font(F_MONO_MED, 22)
    top_pins = ["3V3", "3V3", "RST", "IO4", "IO5", "IO6", "IO7", "IO15", "IO16", "IO17", "IO18", "IO8", "IO3", "IO46", "IO9", "IO10", "IO11", "GND"]
    bot_pins = ["GND", "TX", "RX", "CS1", "CS2", "SCK", "MOSI", "MISO", "PWM", "ADC", "PED1", "PED2", "PED3", "SDA", "SCL", "5V", "5V", "GND"]
    for i in range(18):
        px = 140 + i * 72
        for py, lbl, dy in [(72, top_pins[i], 38), (h - 72, bot_pins[i], -68)]:
            draw.ellipse([px - 22, py - 22, px + 22, py + 22], fill=(216, 176, 82, 255))
            draw.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(12, 14, 18, 255))
            draw.text((px - 22, py + dy), lbl, fill=(210, 218, 228, 255), font=f_sm)

    draw_torq_mark(img, 442, 336, size=94, stroke_rgba=(238, 243, 246, 245), dot_rgba=(91, 182, 223, 255))
    draw.text((512, 250), "ESP32-S3-WROOM", fill=(238, 243, 246, 255), font=font(F_MONO_SEMI, 50))
    draw.text((512, 318), "TORQ BENCH · WEBSERIAL 115200", fill=(91, 182, 223, 255), font=font(F_MONO_MED, 31))
    draw.text((512, 372), "DUAL SPI · HAPTIC PWM · 12-BIT ADC", fill=(168, 178, 192, 255), font=font(F_MONO_REG, 26))

    ant_x = 46
    for j in range(5):
        y0 = 180 + j * 80
        draw.rectangle([ant_x, y0, ant_x + 150, y0 + 22], fill=(212, 172, 78, 255))
        if j < 4:
            sx = ant_x + 128 if j % 2 == 0 else ant_x
            draw.rectangle([sx, y0, sx + 22, y0 + 102], fill=(212, 172, 78, 255))

    img.save(os.path.join(TEX_DIR, "esp32_pcb.png"))


def make_syringe_scale():
    """Generate crisp medical 10 mL syringe graduation texture in Barlow + IBM Plex Mono."""
    w, h = 1024, 512
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    f_num = font(F_BARLOW_SEMI, 34)
    f_unit = font(F_BARLOW_BOLD, 38)
    x_line = 310
    draw.line([(x_line, 56), (x_line, h - 56)], fill=(18, 22, 28, 235), width=5)

    for step in range(51):
        y = int(70 + (step / 50.0) * (h - 140))
        if step % 10 == 0:
            draw.line([(x_line, y), (x_line + 78, y)], fill=(18, 22, 28, 245), width=6)
            ml = step // 5
            if ml > 0:
                draw.text((x_line + 94, y - 22), f"{ml}", fill=(18, 22, 28, 245), font=f_num)
        elif step % 5 == 0:
            draw.line([(x_line, y), (x_line + 52, y)], fill=(28, 34, 42, 230), width=4)
        else:
            draw.line([(x_line, y), (x_line + 30, y)], fill=(38, 44, 52, 200), width=3)

    draw.text((x_line + 150, 70), "mL", fill=(36, 138, 188, 245), font=f_unit)
    draw.text((x_line + 146, 122), "CONTRAST", fill=(36, 138, 188, 230), font=font(F_BARLOW_SEMI, 24))
    draw.text((x_line + 146, 154), "TORQ BENCH", fill=(45, 52, 62, 215), font=font(F_MONO_MED, 20))
    img.save(os.path.join(TEX_DIR, "syringe_scale.png"))


def make_braid_textures():
    """Generate cohesive Vulcanite & Glacier braided microcatheter & Zebra guidewire textures."""
    w, h = 512, 512
    # Outer microcatheter: matte dark graphite-slate helical braid + Ice Highlight depth bands + Glacier Blue torque stripe
    img = Image.new("RGBA", (w, h), (30, 36, 44, 255))
    draw = ImageDraw.Draw(img)
    for k in range(-w, w * 2, 24):
        draw.line([(k, 0), (k + h, h)], fill=(48, 58, 70, 255), width=7)
        draw.line([(k, h), (k + h, 0)], fill=(20, 24, 30, 255), width=7)
    for y in (120, 376):
        draw.rectangle([0, y, w, y + 18], fill=(238, 243, 246, 242))
    draw.rectangle([0, 0, 34, h], fill=(91, 182, 223, 250))
    img.save(os.path.join(TEX_DIR, "catheter_braid.png"))

    # Inner guidewire: brushed nitinol silver with crisp dark-graphite/glacier helical Zebra torque stripe
    img2 = Image.new("RGBA", (w, h), (196, 202, 209, 255))
    draw2 = ImageDraw.Draw(img2)
    for k in range(-w, w * 2, 64):
        draw2.line([(k, 0), (k + h, h)], fill=(34, 44, 58, 255), width=22)
    for k in range(-w, w * 2, 16):
        draw2.line([(k, h), (k + h, 0)], fill=(154, 162, 172, 130), width=3)
    img2.save(os.path.join(TEX_DIR, "wire_braid.png"))


def make_pedal_labels():
    """Generate TORQ Vulcanite & Glacier triple foot-pedal labels (FLUORO / ROADMAP / ANGIO)."""
    w, h = 1536, 512
    img = Image.new("RGBA", (w, h), (18, 19, 22, 255))
    draw = ImageDraw.Draw(img)
    f_lbl = font(F_BARLOW_SEMI, 56)
    f_sub = font(F_MONO_MED, 26)

    items = [
        (0, "FLUORO", "LIVE X-RAY · SPACE", (235, 174, 62, 255)),
        (1, "ROADMAP", "3D ROADMAP · R", (91, 182, 223, 255)),
        (2, "ANGIO", "DSA RUN · X", (224, 88, 82, 255)),
    ]
    for idx, title, sub, col in items:
        cx = 256 + idx * 512
        draw.rounded_rectangle([cx - 216, 44, cx + 216, h - 44], radius=12, outline=(46, 50, 58, 255), width=5)
        draw.rectangle([cx - 180, 70, cx + 180, 88], fill=col)
        tw = draw.textlength(title, font=f_lbl)
        sw = draw.textlength(sub, font=f_sub)
        draw.text((cx - tw / 2, 172), title, fill=(238, 243, 246, 255), font=f_lbl)
        draw.text((cx - sw / 2, 264), sub, fill=col, font=f_sub)
    img.save(os.path.join(TEX_DIR, "pedal_labels.png"))


# ============================================================================
# Synchronized TORQ Biplane Procedure Screen (1600x1000, Left M1 MR #008)
# ============================================================================

def catmull_rom(pts, samples_per_seg=18):
    out = []
    n = len(pts)
    padded = [pts[0]] + list(pts) + [pts[-1]]
    for i in range(1, n):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2, t3 = t * t, t * t * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(pts[-1])
    return out


def build_left_m1_geometry():
    """Build synchronized Frontal (AP), Lateral (LAO 90), and 3D Vascular Twin vessel splines
    for TopCoW MR #008 — Left M1 MCA proximal occlusion (+ rare 3rd A2 median callosal artery).

    Viewport boxes inside 1600x1000 screen:
      - Frontal well: x=14..530,  y=54..740  (516x686, inner detector square 448x610 centered at 272,398)
      - Lateral well: x=540..1056, y=54..740  (516x686, inner detector square 448x610 centered at 798,398)
      - 3D Twin well: x=1066..1586, y=54..740 (520x686, centered at 1326,398)
    """
    # --- Plane A: FRONTAL (R on left, L on right => Left ICA rises on RIGHT side of AP!) ---
    ap_main_ctrl = [
        (322, 696),   # Cervical L-ICA entry
        (328, 610),
        (332, 530),   # Petrous L-ICA
        (312, 478),   # Cavernous bend
        (344, 444),   # Anterior genu (siphon curve where haptic brake triggers!)
        (332, 396),   # L-ICA terminus
        (374, 384),   # Proximal Left M1 (clot site ~ t=0.64!)
        (414, 372),   # Distal Left M1 bifurcation
        (444, 326),   # Superior M2 division
        (466, 260),   # Distal cortical MCA
    ]
    ap_main = catmull_rom(ap_main_ctrl, 18)

    ap_prox_branches = [
        # Left ACA ascending medially + rare 3rd A2 (median callosal artery, TopCoW MR #008 signature!)
        (catmull_rom([(332, 396), (298, 386), (274, 354), (272, 286), (282, 214), (274, 158)], 12), 5),
        (catmull_rom([(274, 354), (264, 300), (262, 232), (266, 178)], 10), 3),  # 3rd A2 median callosal!
        (catmull_rom([(272, 286), (296, 246), (312, 206)], 10), 3),
        # Ophthalmic artery off siphon
        (catmull_rom([(344, 444), (368, 434), (392, 430)], 8), 2),
    ]
    ap_distal_branches = [
        # Distal Left MCA M2/M3 cortical fan (occluded prior to recanalization / filled on control run)
        (catmull_rom([(414, 372), (446, 382), (474, 356), (484, 304)], 12), 4),
        (catmull_rom([(444, 326), (424, 274), (414, 218)], 10), 3),
        (catmull_rom([(444, 326), (474, 294), (486, 248)], 10), 3),
        (catmull_rom([(414, 372), (442, 412), (472, 418)], 10), 3),
    ]

    # --- Plane B: LATERAL (A on left, P on right) ---
    lat_main_ctrl = [
        (788, 696),   # Cervical ICA
        (782, 606),
        (776, 526),   # Petrous
        (742, 476),   # Posterior genu
        (722, 442),   # Anterior cavernous siphon (haptic contact!)
        (754, 404),   # Supraclinoid ICA terminus
        (792, 386),   # Left M1 proximal (clot site)
        (834, 354),   # Sylvian M2 trunk
        (886, 314),   # Superior Sylvian branch
        (944, 278),   # Parietal cortical twig
    ]
    lat_main = catmull_rom(lat_main_ctrl, 18)

    lat_prox_branches = [
        # Pericallosal ACA curving anteriorly (left) and arching posteriorly over corpus callosum
        (catmull_rom([(754, 404), (714, 366), (696, 304), (722, 242), (788, 212), (866, 214)], 14), 4),
        (catmull_rom([(714, 366), (682, 336), (664, 296)], 10), 3),
        (catmull_rom([(722, 242), (748, 198), (792, 174)], 10), 3),
        # Ophthalmic artery pointing anterior
        (catmull_rom([(722, 442), (684, 434), (654, 432)], 8), 2),
    ]
    lat_distal_branches = [
        # Sylvian MCA fan sweeping posteriorly-superiorly
        (catmull_rom([(834, 354), (892, 342), (952, 326)], 10), 4),
        (catmull_rom([(834, 354), (878, 376), (938, 384)], 10), 3),
        (catmull_rom([(886, 314), (864, 266), (854, 224)], 10), 3),
        (catmull_rom([(886, 314), (928, 292), (964, 266)], 10), 3),
    ]

    # --- Pane 3: 3D VASCULAR TWIN (Smooth Translucent Glass Vessels) ---
    # Patient Left is on RIGHT of 3D front view (matching TORQ real screenshots!)
    twin_l_main = catmull_rom([
        (1344, 650),  # Aortic arch takeoff
        (1366, 560),  # Left CCA/ICA
        (1372, 456),
        (1354, 392),  # L-ICA siphon
        (1376, 356),  # L-ICA terminus
        (1408, 344),  # Proximal Left M1 (clot)
        (1442, 324),  # Left M2 bifurcation
        (1466, 264),  # Distal Left MCA
    ], 16)
    twin_r_ica = catmull_rom([
        (1292, 646),
        (1272, 558),
        (1268, 454),
        (1284, 392),
        (1264, 356),
        (1224, 340),
        (1192, 304),
        (1176, 246),
    ], 14)
    twin_other_flowing = [
        # Aortic arch base
        (catmull_rom([(1234, 672), (1276, 636), (1326, 630), (1378, 652), (1412, 686)], 12), 16),
        # Bilateral ACAs + 3rd A2 + Right MCA cortical twigs
        (catmull_rom([(1376, 356), (1342, 342), (1328, 290), (1332, 220), (1344, 166)], 12), 5),
        (catmull_rom([(1328, 290), (1320, 224), (1318, 172)], 10), 3),  # 3rd A2
        (catmull_rom([(1264, 356), (1298, 342), (1308, 286), (1302, 218), (1292, 168)], 12), 5),
        (catmull_rom([(1224, 340), (1186, 354), (1162, 326), (1154, 276)], 10), 4),
        (catmull_rom([(1192, 304), (1216, 254), (1224, 206)], 10), 3),
        (catmull_rom([(1324, 520), (1320, 444), (1320, 388)], 10), 5),  # Basilar
        (catmull_rom([(1320, 388), (1288, 376), (1256, 368)], 8), 3),
        (catmull_rom([(1320, 388), (1354, 376), (1384, 368)], 8), 3),
    ]
    twin_blocked = [
        (catmull_rom([(1408, 344), (1442, 324), (1466, 264), (1476, 212)], 12), 5),
        (catmull_rom([(1442, 324), (1478, 342), (1496, 302), (1502, 254)], 10), 4),
        (catmull_rom([(1466, 264), (1438, 222), (1428, 184)], 10), 3),
        (catmull_rom([(1442, 324), (1466, 376), (1494, 374)], 10), 3),
    ]
    return {
        "ap_main": ap_main,
        "ap_prox": ap_prox_branches,
        "ap_dist": ap_distal_branches,
        "lat_main": lat_main,
        "lat_prox": lat_prox_branches,
        "lat_dist": lat_distal_branches,
        "twin_l_main": twin_l_main,
        "twin_r_ica": twin_r_ica,
        "twin_flow": twin_other_flowing,
        "twin_blocked": twin_blocked,
    }


def build_radiograph_panes(w, h):
    """Pre-render realistic polychromatic cranial radiograph & subtracted DSA backgrounds."""
    # 1. Native Fluoroscopy skull radiographs (Frontal AP + Lateral LAO 90)
    fluoro = Image.new("RGB", (w, h), (0, 0, 0))
    dsa = Image.new("RGB", (w, h), (0, 0, 0))

    def paint_detector(target_img, box, mode, kind):
        x0, y0, x1, y1 = box
        dw, dh = x1 - x0, y1 - y0
        det = Image.new("RGBA", (dw, dh), (218, 220, 222, 255) if mode == "fluoro" else (196, 198, 200, 255))
        dd = ImageDraw.Draw(det)

        # Soft vignette at square-detector edges
        for pad, alpha in [(0, 120), (8, 70), (18, 32)]:
            dd.rectangle([pad, pad, dw - pad, dh - pad], outline=(30, 32, 35, alpha), width=10)

        skull = Image.new("RGBA", (dw, dh), (0, 0, 0, 0))
        sd = ImageDraw.Draw(skull)
        if kind == "ap":
            if mode == "fluoro":
                # Cranial vault + inner brain parenchyma + petrous base + orbits
                sd.ellipse([48, 72, dw - 48, dh - 140], fill=(132, 134, 136, 215))
                sd.ellipse([64, 92, dw - 64, dh - 165], fill=(154, 156, 158, 175))
                # Cranial calvarium bone rim (darker attenuation)
                sd.ellipse([48, 72, dw - 48, dh - 140], outline=(68, 70, 73, 210), width=18)
                # Petrous temporal ridges & skull base
                sd.ellipse([78, 316, dw - 78, 455], fill=(88, 90, 93, 185))
                # Bilateral orbital rims
                sd.ellipse([104, 240, 208, 332], outline=(98, 100, 104, 165), width=12)
                sd.ellipse([dw - 208, 240, dw - 104, 332], outline=(98, 100, 104, 165), width=12)
                # Nasal septum & cervical spine shadow
                sd.rectangle([dw // 2 - 28, 390, dw // 2 + 28, dh - 10], fill=(104, 106, 110, 125))
            else:
                # Logarithmic DSA: faint bone-edge dipole subtraction ghosts!
                sd.ellipse([48, 72, dw - 48, dh - 140], outline=(156, 158, 160, 140), width=10)
                sd.ellipse([54, 76, dw - 42, dh - 136], outline=(232, 234, 236, 130), width=8)
                sd.ellipse([86, 330, dw - 86, 445], outline=(165, 167, 170, 115), width=12)
        else:
            # Lateral cranial profile (Anterior on left, Posterior on right)
            if mode == "fluoro":
                sd.ellipse([36, 94, dw - 24, dh - 175], fill=(130, 132, 135, 215))
                sd.ellipse([54, 112, dw - 42, dh - 196], fill=(156, 158, 160, 170))
                sd.ellipse([36, 94, dw - 24, dh - 175], outline=(68, 70, 73, 210), width=18)
                # Facial skeleton / orbital floor anteriorly + mastoid/petrous density centrally
                sd.polygon([(46, 290), (156, 286), (174, 420), (88, 448)], fill=(104, 106, 110, 165))
                sd.ellipse([162, 326, 334, 438], fill=(78, 80, 84, 195))
                sd.rectangle([226, 418, 298, dh - 8], fill=(100, 102, 106, 145))
            else:
                sd.ellipse([36, 94, dw - 24, dh - 175], outline=(156, 158, 160, 140), width=10)
                sd.ellipse([42, 98, dw - 18, dh - 171], outline=(232, 234, 236, 125), width=8)
                sd.ellipse([172, 336, 326, 430], outline=(164, 166, 169, 115), width=12)

        skull = skull.filter(ImageFilter.GaussianBlur(radius=9.5 if mode == "fluoro" else 5.5))
        det.alpha_composite(skull)

        # Authentic CsI quantum mottle grain
        rng = random.Random(42 if kind == "ap" else 77)
        noise = Image.new("RGBA", (dw // 2, dh // 2), (0, 0, 0, 0))
        npx = noise.load()
        amp = 16 if mode == "fluoro" else 12
        for yy in range(dh // 2):
            for xx in range(dw // 2):
                v = rng.randint(-amp, amp)
                npx[xx, yy] = (255, 255, 255, v) if v >= 0 else (0, 0, 0, -v)
        det.alpha_composite(noise.resize((dw, dh), Image.BILINEAR))

        # Clean black collimator rim (eliminates speckled border around detector)
        dd.rectangle([0, 0, dw - 1, dh - 1], outline=(0, 0, 0, 255), width=6)
        target_img.paste(det.convert("RGB"), (x0, y0))

    paint_detector(fluoro, (46, 86, 498, 706), "fluoro", "ap")
    paint_detector(fluoro, (572, 86, 1024, 706), "fluoro", "lat")
    paint_detector(dsa, (46, 86, 498, 706), "dsa", "ap")
    paint_detector(dsa, (572, 86, 1024, 706), "dsa", "lat")
    return fluoro, dsa


def build_torq_ui_chrome(w, h, geom):
    """Build static Vulcanite & Glacier chrome shell + static 3D Vascular Twin base."""
    base = Image.new("RGBA", (w, h), C_CANVAS + (255,))
    draw = ImageDraw.Draw(base)

    # Top header bar background & 1px rule
    draw.rectangle([0, 0, w, 46], fill=C_CANVAS + (255,))
    draw.line([(0, 46), (w, 46)], fill=C_LINE + (255,), width=1)

    # Three image wells (#000000) with crisp 1px border
    for x0, x1 in [(14, 530), (540, 1056), (1066, 1586)]:
        draw.rounded_rectangle([x0, 54, x1, 740], radius=5, fill=(0, 0, 0, 255), outline=C_LINE + (255,), width=1)

    # --- Static 3D Vascular Twin (Right Pane x=1066..1586) ---
    # Subtle glass cranial dome sphere outline
    draw.ellipse([1108, 78, 1544, 514], fill=(10, 12, 16, 255), outline=(34, 38, 46, 255), width=2)
    draw.arc([1108, 254, 1544, 338], start=0, end=180, fill=(38, 42, 52, 220), width=1)

    def draw_glass_vessel(pts, width, core_rgb, rim_rgb):
        # Smooth Fresnel glass artery: translucent body + bright specular edge highlight
        draw.line(pts, fill=rim_rgb + (210,), width=width + 2, joint="curve")
        draw.line(pts, fill=core_rgb + (235,), width=max(2, width), joint="curve")
        hi = [(p[0] - 1, p[1] - 1) for p in pts]
        draw.line(hi, fill=(min(255, rim_rgb[0] + 55), min(255, rim_rgb[1] + 55), min(255, rim_rgb[2] + 55), 145), width=max(1, width // 3), joint="curve")

    for pts, bw in geom["twin_flow"]:
        draw_glass_vessel(pts, bw, (118, 24, 30), (178, 46, 52))
    draw_glass_vessel(geom["twin_r_ica"], 7, (124, 26, 32), (186, 50, 56))
    draw_glass_vessel(geom["twin_l_main"][:70], 7, (124, 26, 32), (186, 50, 56))

    # 3D View top controls & bottom legend
    f_hud = font(F_MONO_MED, 13)
    f_sm = font(F_BARLOW_MED, 14)
    draw.text((1084, 66), "3D VIEW", fill=C_INK2 + (255,), font=f_hud)
    for bx, lbl in [(1416, "Front"), (1470, "Side"), (1520, "Top")]:
        draw.rounded_rectangle([bx, 62, bx + 48, 86], radius=3, fill=C_SURF2 + (255,), outline=C_LINE + (255,), width=1)
        tw = draw.textlength(lbl, font=f_sm)
        draw.text((bx + 24 - tw / 2, 65), lbl, fill=C_INK1 + (255,), font=f_sm)

    # Bottom 3D legend
    lx = 1084
    for col, lbl in [((190, 48, 52), "Flowing"), ((74, 128, 184), "Blocked"), ((235, 68, 62), "Clot"), ((91, 182, 223), "Contrast")]:
        draw.ellipse([lx, 718, lx + 8, 726], fill=col + (255,))
        draw.text((lx + 13, 713), lbl, fill=C_INK2 + (255,), font=f_sm)
        lx += int(draw.textlength(lbl, font=f_sm) + 28)

    # --- Top Bar Static Left & Right Elements ---
    # Vector left arrow + "Cases" (avoids missing Unicode arrow glyph in Latin subset)
    draw.line([(18, 23), (30, 23)], fill=C_INK2 + (255,), width=2)
    draw.line([(18, 23), (23, 18)], fill=C_INK2 + (255,), width=2)
    draw.line([(18, 23), (23, 28)], fill=C_INK2 + (255,), width=2)
    draw.text((38, 14), "Cases", fill=C_INK2 + (255,), font=font(F_BARLOW_MED, 15))
    draw.line([(88, 12), (88, 34)], fill=C_LINE + (255,), width=1)
    draw_torq_mark(base, 110, 23, size=24, stroke_rgba=C_INK1 + (255,), dot_rgba=C_ACCENT + (255,))
    draw_tracked_text(draw, 128, 14, "TORQ", font(F_BARLOW_MED, 16), C_INK1 + (255,), tracking_px=4.0)

    # Case title (Commit 0a7a746 & 103d51a: pure TORQ + Left M1 occlusion · 58 F · TopCoW MR #008)
    draw.text((206, 13), "Left M1 occlusion", fill=C_INK1 + (255,), font=font(F_BARLOW_SEMI, 16))
    draw.text((340, 14), "58 F · MRA", fill=C_INK3 + (255,), font=font(F_BARLOW_REG, 15))
    draw.rounded_rectangle([422, 11, 478, 35], radius=3, fill=C_SURF2 + (255,), outline=C_LINE + (255,), width=1)
    draw.text((431, 15), "Guided", fill=C_INK2 + (255,), font=font(F_BARLOW_MED, 13))

    # Right header controls
    draw.rounded_rectangle([1380, 9, 1442, 37], radius=3, fill=C_SURF2 + (255,), outline=C_LINE + (255,), width=1)
    draw.text((1396, 15), "Help", fill=C_INK2 + (255,), font=font(F_BARLOW_MED, 14))
    draw.rounded_rectangle([1450, 9, 1510, 37], radius=3, fill=C_SURF2 + (255,), outline=C_LINE + (255,), width=1)
    draw.text((1464, 15), "More", fill=C_INK2 + (255,), font=font(F_BARLOW_MED, 14))
    draw.rounded_rectangle([1518, 9, 1586, 37], radius=3, fill=C_SURF3 + (255,), outline=C_LINE_STRONG + (255,), width=1)
    draw.text((1534, 15), "Finish", fill=C_INK1 + (255,), font=font(F_BARLOW_SEMI, 14))

    # Guidance bar container & 3-card bottom dock containers
    draw.rounded_rectangle([14, 748, 1586, 816], radius=4, fill=C_SURF1 + (255,), outline=C_LINE + (255,), width=1)
    # 3-card dock: Devices (14..582), Move (592..1016), Actions (1026..1586)
    draw.rounded_rectangle([14, 824, 582, 986], radius=4, fill=C_SURF1 + (255,), outline=C_LINE + (255,), width=1)
    draw.rounded_rectangle([592, 824, 1016, 986], radius=4, fill=C_SURF1 + (255,), outline=C_LINE + (255,), width=1)
    draw.rounded_rectangle([1026, 824, 1586, 986], radius=4, fill=C_SURF1 + (255,), outline=C_LINE + (255,), width=1)

    return base


# Worker globals for fast parallel frame rendering
_G_BASE = None
_G_FLUORO = None
_G_DSA = None
_G_GEOM = None


def _init_worker(base_img, fluoro_img, dsa_img, geom):
    global _G_BASE, _G_FLUORO, _G_DSA, _G_GEOM
    _G_BASE = base_img
    _G_FLUORO = fluoro_img
    _G_DSA = dsa_img
    _G_GEOM = geom


def render_torq_screen_frame(frame_idx):
    st = get_sim_state(frame_idx)
    img = _G_BASE.copy()
    w, h = img.size
    geom = _G_GEOM

    # Cross-fade radiograph wells between native Fluoro and subtracted Polychromatic DSA!
    ct = st["contrast_t"]
    dsa_blend = clamp(ct * 2.2)
    rad = Image.blend(_G_FLUORO, _G_DSA, dsa_blend) if dsa_blend > 0.01 else _G_FLUORO

    # Paste Frontal & Lateral radiograph squares into wells
    for box in [(46, 86, 498, 706), (572, 86, 1024, 706)]:
        crop = rad.crop(box)
        img.paste(crop, (box[0], box[1]))

    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Progress indices along vessel paths
    ap_main = geom["ap_main"]
    lat_main = geom["lat_main"]
    twin_l = geom["twin_l_main"]
    n_ap = len(ap_main)
    n_lat = len(lat_main)
    n_tw = len(twin_l)

    cath_i_ap = max(2, min(n_ap - 1, int(st["virtual_cath_t"] * (n_ap - 1))))
    wire_i_ap = max(cath_i_ap + 3, min(n_ap - 1, int(st["virtual_wire_t"] * (n_ap - 1))))
    cath_i_lat = max(2, min(n_lat - 1, int(st["virtual_cath_t"] * (n_lat - 1))))
    wire_i_lat = max(cath_i_lat + 3, min(n_lat - 1, int(st["virtual_wire_t"] * (n_lat - 1))))
    cath_i_tw = max(2, min(n_tw - 1, int(st["virtual_cath_t"] * (n_tw - 1))))
    wire_i_tw = max(cath_i_tw + 2, min(n_tw - 1, int(st["virtual_wire_t"] * (n_tw - 1))))

    # Clot position (~index 62% along path -> Proximal Left M1!)
    clot_i_ap = int(0.62 * (n_ap - 1))
    clot_i_lat = int(0.62 * (n_lat - 1))

    # --- 1. Luminous Silver-White 3D ROADMAP overlay (when roadmap_on and not in full DSA) ---
    if st["roadmap_on"] and dsa_blend < 0.85:
        rm_a = int(175 * (1.0 - dsa_blend))
        road = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rd = ImageDraw.Draw(road)
        # Roadmaps highlight proximal patent tree up to Left M1 occlusion cutoff
        rd.line(ap_main[: clot_i_ap + 2], fill=(238, 244, 250, rm_a), width=9, joint="curve")
        for bpts, bw in geom["ap_prox"]:
            rd.line(bpts, fill=(232, 238, 244, int(rm_a * 0.88)), width=bw + 1, joint="curve")
        rd.line(lat_main[: clot_i_lat + 2], fill=(238, 244, 250, rm_a), width=9, joint="curve")
        for bpts, bw in geom["lat_prox"]:
            rd.line(bpts, fill=(232, 238, 244, int(rm_a * 0.88)), width=bw + 1, joint="curve")
        road = road.filter(ImageFilter.GaussianBlur(radius=1.2))
        ov.alpha_composite(road)

    # --- 2. Polychromatic Iodinated Contrast Bolus Wave (driven by physical syringe!) ---
    if ct > 0.01:
        dye = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        yd = ImageDraw.Draw(dye)
        alpha_m = int(225 * clamp(ct * 1.45))

        for path, c_i, prox_b, dist_b in [
            (ap_main, cath_i_ap, geom["ap_prox"], geom["ap_dist"]),
            (lat_main, cath_i_lat, geom["lat_prox"], geom["lat_dist"]),
        ]:
            # Proximal trunk + downstream wave
            start_i = max(0, c_i - 18)
            end_i = min(len(path) - 1, int(start_i + (len(path) - 1 - start_i) * clamp(ct * 1.35)))
            if end_i > start_i:
                for i in range(start_i, end_i):
                    t = i / float(len(path))
                    yd.line([path[i], path[i + 1]], fill=(16, 18, 22, alpha_m), width=max(4, int(12 - 6 * t)), joint="curve")
            if ct > 0.14:
                ba = int(205 * clamp((ct - 0.14) / 0.45))
                for bpts, bw in prox_b:
                    be = max(2, int(len(bpts) * clamp((ct - 0.12) / 0.55)))
                    yd.line(bpts[:be], fill=(22, 24, 28, ba), width=max(2, bw), joint="curve")
            if ct > 0.28:
                da = int(200 * clamp((ct - 0.28) / 0.50))
                for bpts, bw in dist_b:
                    de = max(2, int(len(bpts) * clamp((ct - 0.25) / 0.60)))
                    yd.line(bpts[:de], fill=(20, 22, 26, da), width=max(2, bw), joint="curve")

        dye = dye.filter(ImageFilter.GaussianBlur(radius=1.1))
        ov.alpha_composite(dye)

    # --- 3. Radiopaque Coaxial Microcatheter + Elastic J-Tip Guidewire in Frontal & Lateral ---
    for path, c_i, w_i, siphon_pt in [
        (ap_main, cath_i_ap, wire_i_ap, (344, 444)),
        (lat_main, cath_i_lat, wire_i_lat, (722, 442)),
    ]:
        # Outer 8F BGC lower segment + 0.021" Microcatheter
        d.line(path[: max(2, c_i // 2)], fill=(12, 14, 18, 240), width=7, joint="curve")
        d.line(path[: c_i + 1], fill=(16, 20, 26, 245), width=4, joint="curve")
        cx, cy = path[c_i]
        d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(8, 10, 14, 255), outline=C_ACCENT + (235,), width=2)

        # Inner 0.014" Guidewire + rotating J-tip
        wpts = path[c_i : w_i + 1]
        if len(wpts) >= 2:
            d.line(wpts, fill=(10, 12, 16, 250), width=2, joint="curve")
            wx, wy = wpts[-1]
            px, py = wpts[-2]
            ang = math.atan2(wy - py, wx - px)
            j_side = math.sin(math.radians(st["wire_deg"])) * 0.80
            jx1 = wx + math.cos(ang + 0.35 * j_side) * 11
            jy1 = wy + math.sin(ang + 0.35 * j_side) * 11
            jx2 = jx1 + math.cos(ang + 1.15 * j_side) * 9
            jy2 = jy1 + math.sin(ang + 1.15 * j_side) * 9
            d.line([(wx, wy), (jx1, jy1), (jx2, jy2)], fill=(6, 8, 12, 255), width=2, joint="curve")
            # Subtle amber/gold wire tip reticle (matching TORQ wire dot!)
            d.ellipse([jx2 - 6, jy2 - 6, jx2 + 6, jy2 + 6], outline=C_WARN + (215,), width=2)

        # Siphon wall-contact stress pulse when haptic brake engages!
        if st["brake_force"] > 0.08:
            bx, by = siphon_pt
            br = int(14 + 8 * st["brake_force"])
            ba = int(235 * st["brake_force"])
            d.ellipse([bx - br, by - br, bx + br, by + br], outline=C_DANGER + (ba,), width=3)

    # --- 4. Dynamic 3D Vascular Twin (Blocked/Contrast Distal Left MCA + Live Coaxial Catheter/Wire) ---
    # Distal Left MCA shifts from blocked-blue toward flowing-glacier/contrast on injection!
    dist_col = (
        int(66 + 40 * ct),
        int(116 + 68 * ct),
        int(176 + 48 * ct),
        235,
    )
    for bpts, bw in geom["twin_blocked"]:
        d.line(bpts, fill=dist_col, width=bw, joint="curve")
    # Bright crimson Left M1 thrombus plug at proximal M1
    clot_tw = twin_l[int(0.62 * (n_tw - 1))]
    d.ellipse([clot_tw[0] - 9, clot_tw[1] - 7, clot_tw[0] + 9, clot_tw[1] + 7], fill=(235, 58, 54, 245), outline=(255, 160, 150, 220), width=2)
    # Live coaxial microcatheter (Glacier Blue) + guidewire (Warm Gold-White) inside 3D Twin
    d.line(twin_l[: cath_i_tw + 1], fill=C_ACCENT + (250,), width=5, joint="curve")
    d.line(twin_l[cath_i_tw : wire_i_tw + 1], fill=(246, 212, 108, 255), width=3, joint="curve")
    tx, ty = twin_l[wire_i_tw]
    d.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], fill=(255, 244, 190, 255))

    # --- 5. DICOM HUD Overlays on Frontal & Lateral Wells ---
    f_hud = font(F_MONO_MED, 13)
    f_hud_sm = font(F_MONO_REG, 12)
    mode_lbl = "ANGIOGRAM · ARTERIAL" if dsa_blend > 0.35 else ("ROADMAP" if st["roadmap_on"] else "LIVE X-RAY")

    for x0, x1, plane, ang_lbl, left_m, right_m in [
        (14, 530, "FRONTAL", "AP · CRAN 8°", "R", "L"),
        (540, 1056, "LATERAL", "LAO 90°", "A", "P"),
    ]:
        cx = (x0 + x1) // 2
        d.text((x0 + 14, 64), plane, fill=C_INK1 + (245,), font=f_hud)
        d.text((x0 + 14, 80), mode_lbl, fill=(C_ACCENT if st["roadmap_on"] and dsa_blend <= 0.35 else C_INK2) + (235,), font=f_hud_sm)

        # Top-right X-ray status badge (vector dot, zero tofu glyphs!)
        if st["fluoro_on"] or st["cine_on"]:
            xr_txt = "X-RAY ON"
            tw = d.textlength(xr_txt, font=f_hud)
            dot_x = x1 - 14 - tw - 12
            d.ellipse([dot_x, 68, dot_x + 7, 75], fill=C_WARN + (255,))
            d.text((x1 - 14 - tw, 64), xr_txt, fill=C_WARN + (255,), font=f_hud)
        else:
            p_txt = "PAUSED"
            tw = d.textlength(p_txt, font=f_hud)
            d.text((x1 - 14 - tw, 64), p_txt, fill=C_INK3 + (220,), font=f_hud)
        aw = d.textlength(ang_lbl, font=f_hud_sm)
        d.text((x1 - 14 - aw, 80), ang_lbl, fill=C_INK2 + (220,), font=f_hud_sm)

        # Orientation markers S / I / R-L / A-P
        d.text((cx - 4, 64), "S", fill=C_INK2 + (225,), font=f_hud)
        d.text((cx - 4, 718), "I", fill=C_INK2 + (225,), font=f_hud)
        d.text((x0 + 14, 392), left_m, fill=C_INK2 + (225,), font=f_hud)
        d.text((x1 - 22, 392), right_m, fill=C_INK2 + (225,), font=f_hud)

        # Bottom-left active device indicator + bottom-right 10 mm scale bar
        d.ellipse([x0 + 16, 720, x0 + 23, 727], fill=C_WARN + (255,))
        d.text((x0 + 30, 716), "WIRE · L-MCA M1", fill=C_INK1 + (235,), font=f_hud_sm)
        d.line([(x1 - 52, 716), (x1 - 18, 716)], fill=C_INK2 + (235,), width=2)
        d.line([(x1 - 52, 712), (x1 - 52, 720)], fill=C_INK2 + (235,), width=2)
        d.line([(x1 - 18, 712), (x1 - 18, 720)], fill=C_INK2 + (235,), width=2)
        d.text((x1 - 54, 722), "10 mm", fill=C_INK2 + (225,), font=f_hud_sm)

    # --- 6. Top Header Dynamic Phase Track & Live Telemetry Counters ---
    active_phase = 5 if st["contrast_t"] > 0.65 else (4 if st["contrast_t"] > 0.05 else 3)
    phases = [(1, "Angiogram"), (2, "Roadmap"), (3, "Navigate"), (4, "Retrieve"), (5, "Confirm")]
    px = 524
    f_ph = font(F_BARLOW_MED, 13)
    f_ph_n = font(F_MONO_MED, 11)
    for idx_p, (num, lbl) in enumerate(phases):
        done = num < active_phase
        cur = num == active_phase
        ring_col = C_ACCENT if (done or cur) else C_LINE_STRONG
        txt_col = C_INK1 if cur else (C_INK2 if done else C_INK3)
        d.ellipse([px, 14, px + 18, 32], outline=ring_col + (255,), fill=(C_ACCENT + (40,) if cur else (0, 0, 0, 0)), width=2)
        if done:
            # Crisp vector checkmark inside phase circle
            d.line([(px + 5, 23), (px + 8, 26), (px + 13, 19)], fill=C_ACCENT + (255,), width=2)
        else:
            sym = str(num)
            sw = d.textlength(sym, font=f_ph_n)
            d.text((px + 9 - sw / 2, 16), sym, fill=(C_ACCENT if cur else C_INK3) + (255,), font=f_ph_n)
        d.text((px + 23, 15), lbl, fill=txt_col + (255,), font=f_ph)
        next_x = int(px + 23 + d.textlength(lbl, font=f_ph) + 22)
        if idx_p < len(phases) - 1:
            d.line([(next_x - 16, 23), (next_x - 6, 23)], fill=C_LINE_STRONG + (200,), width=1)
        px = next_x

    # Live counters + Torq Bench USB connected badge
    secs = max(0, int((frame_idx - 331) / 4.0) + 12) if frame_idx >= 331 else 4
    xr_s = max(0, secs - 5)
    f_cnt_l = font(F_BARLOW_REG, 13)
    f_cnt_v = font(F_MONO_MED, 13)
    d.text((1048, 15), "Time", fill=C_INK3 + (255,), font=f_cnt_l)
    d.text((1080, 15), f"00:{secs:02d}", fill=C_INK1 + (255,), font=f_cnt_v)
    d.text((1132, 15), "X-ray", fill=C_INK3 + (255,), font=f_cnt_l)
    d.text((1168, 15), f"00:{xr_s:02d}", fill=C_INK1 + (255,), font=f_cnt_v)
    d.text((1218, 15), "Contrast", fill=C_INK3 + (255,), font=f_cnt_l)
    d.text((1272, 15), f"{st['contrast_ml']:3.1f} mL", fill=C_ACCENT + (255,) if ct > 0.05 else C_INK1 + (255,), font=f_cnt_v)

    # Torq Bench USB-C live pill
    d.rounded_rectangle([1322, 11, 1372, 35], radius=3, fill=(24, 42, 52, 255), outline=C_ACCENT + (180,), width=1)
    d.ellipse([1330, 19, 1337, 26], fill=C_ACCENT + (255,))
    d.text((1341, 16), "USB", fill=C_ACCENT_HI + (255,), font=font(F_MONO_MED, 11))

    # --- 7. Dynamic Guidance Bar (y=748..816) ---
    f_step = font(F_MONO_MED, 13)
    f_g_title = font(F_BARLOW_SEMI, 20)
    f_g_sub = font(F_BARLOW_REG, 15)
    if st["brake_force"] > 0.12:
        step_lbl = "Step 3 of 8"
        g_title = "Carotid siphon contact — Torq Bench haptic brake active"
        g_sub = f"Tactile clamp {st['brake_newtons']:.1f} N engaged · Rotate guidewire J-tip ({st['wire_deg']:.0f}°) to clear vessel wall"
        pill_txt = f"BRAKE {st['brake_newtons']:.1f} N"
        pill_bg = (96, 28, 28, 255)
        pill_fg = (255, 196, 192, 255)
        pill_bd = C_DANGER + (255,)
    elif st["contrast_t"] > 0.02:
        step_lbl = "Step 5 of 8"
        g_title = "Recording angiogram — Left M1 contrast run"
        g_sub = f"Torq Bench syringe {st['contrast_ml']:.1f} mL injected · Polychromatic DSA opacifying Left MCA M1–M2"
        pill_txt = f"DSA {int(ct * 100)}%"
        pill_bg = (235, 174, 62, 42)
        pill_fg = C_WARN + (255,)
        pill_bd = C_WARN + (230,)
    else:
        step_lbl = "Step 3 of 8"
        g_title = "Cross the Left M1 occlusion"
        g_sub = f"Torq Bench coaxial rig · Wire {st['wire_mm']*4.5:.0f} mm · Torque {st['wire_deg']:.0f}° · Microcatheter {st['catheter_mm']*4.5:.0f} mm"
        pill_txt = "Torq Bench 115200"
        pill_bg = (91, 182, 223, 34)
        pill_fg = C_ACCENT_HI + (255,)
        pill_bd = C_ACCENT + (180,)

    d.text((34, 773), step_lbl, fill=C_ACCENT + (255,), font=f_step)
    d.text((146, 758), g_title, fill=C_INK1 + (255,), font=f_g_title)
    d.text((146, 785), g_sub, fill=C_INK2 + (255,), font=f_g_sub)

    pw = int(d.textlength(pill_txt, font=font(F_MONO_MED, 14)) + 34)
    d.rounded_rectangle([1566 - pw, 764, 1566, 800], radius=3, fill=pill_bg, outline=pill_bd, width=2)
    d.text((1566 - pw + 17, 773), pill_txt, fill=pill_fg, font=font(F_MONO_MED, 14))

    # --- 8. Bottom 3-Card Dock: Devices | Move | Actions ---
    f_card = font(F_BARLOW_MED, 14)
    f_dev = font(F_BARLOW_MED, 14)
    f_btn = font(F_BARLOW_SEMI, 15)
    f_kbd = font(F_MONO_MED, 12)

    # Card 1: Devices
    d.text((28, 836), "Devices", fill=C_INK3 + (255,), font=f_card)
    d.text((370, 836), "Wire · L-MCA M1" if st["wire_mm"] > 22 else "Wire · L-ICA Siphon", fill=C_INK2 + (255,), font=f_card)
    devs = [
        ("1", "Balloon\nguide", (102, 160, 232), False),
        ("2", "Aspiration", (176, 138, 240), False),
        ("3", "Micro-\ncatheter", C_ACCENT, False),
        ("4", "Wire", C_WARN, True),
        ("5", "Stent\nretriever", C_INK2, False),
    ]
    for i, (num, name, dot_c, active) in enumerate(devs):
        dx0 = 26 + i * 109
        dx1 = dx0 + 101
        d.rounded_rectangle(
            [dx0, 864, dx1, 972],
            radius=3,
            fill=(C_SURF3 if active else C_SURF2) + (255,),
            outline=(C_ACCENT if active else C_LINE) + (255,),
            width=2 if active else 1,
        )
        d.text((dx0 + 9, 872), num, fill=C_INK3 + (255,), font=f_kbd)
        d.ellipse([dx1 - 17, 874, dx1 - 9, 882], fill=dot_c + (255,))
        d.multiline_text((dx0 + 9, 922 if "\n" in name else 940), name, fill=(C_INK1 if active else C_INK2) + (255,), font=f_dev, spacing=2)

    # Card 2: Move (Retract / Advance + Live Rotating Steering Dial + Force Meter!)
    d.text((608, 836), "Move", fill=C_INK3 + (255,), font=f_card)
    force_val = 0.4 + st["brake_newtons"]
    f_col = C_DANGER if st["brake_force"] > 0.12 else C_INK1
    f_txt = f"Force {force_val:.1f} N"
    fw = d.textlength(f_txt, font=font(F_MONO_MED, 14))
    d.text((1000 - fw, 836), f_txt, fill=f_col + (255,), font=font(F_MONO_MED, 14))

    # Retract / Advance buttons (crisp vector arrows, zero missing Unicode glyphs)
    d.rounded_rectangle([608, 864, 742, 948], radius=3, fill=C_SURF2 + (255,), outline=C_LINE + (255,), width=1)
    d.line([(642, 889), (642, 901)], fill=C_INK2 + (255,), width=2)
    d.line([(638, 897), (642, 901), (646, 897)], fill=C_INK2 + (255,), width=2)
    d.text((654, 886), "Retract", fill=C_INK2 + (255,), font=f_btn)
    d.text((650, 914), "Hold  S", fill=C_INK3 + (255,), font=f_kbd)

    adv_on = (335 <= frame_idx <= 445)
    d.rounded_rectangle([752, 864, 886, 948], radius=3, fill=(C_SURF3 if adv_on else C_SURF2) + (255,), outline=(C_ACCENT if adv_on else C_LINE) + (255,), width=2 if adv_on else 1)
    d.line([(783, 889), (783, 901)], fill=C_INK1 + (255,), width=2)
    d.line([(779, 893), (783, 889), (787, 893)], fill=C_INK1 + (255,), width=2)
    d.text((795, 886), "Advance", fill=C_INK1 + (255,), font=f_btn)
    d.text((792, 914), "Hold  W", fill=C_INK2 + (255,), font=f_kbd)

    # Live Steering Dial (rotates synchronously with wire_deg!)
    dial_cx, dial_cy, dial_r = 950, 906, 30
    d.ellipse([dial_cx - dial_r, dial_cy - dial_r, dial_cx + dial_r, dial_cy + dial_r], fill=C_CANVAS + (255,), outline=C_LINE_STRONG + (255,), width=2)
    rad_a = math.radians(st["wire_deg"] - 90.0)
    nx = dial_cx + math.cos(rad_a) * (dial_r - 7)
    ny = dial_cy + math.sin(rad_a) * (dial_r - 7)
    d.line([(dial_cx, dial_cy), (nx, ny)], fill=C_WARN + (255,), width=3)
    d.ellipse([nx - 4, ny - 4, nx + 4, ny + 4], fill=C_WARN + (255,))
    d.text((902, 898), "A", fill=C_INK3 + (255,), font=f_kbd)
    d.text((988, 898), "D", fill=C_INK3 + (255,), font=f_kbd)

    # Force progress bar under Move buttons
    d.rounded_rectangle([608, 960, 1000, 970], radius=3, fill=C_SURF2 + (255,))
    bar_w = int(392 * clamp(force_val / 3.2))
    d.rounded_rectangle([608, 960, 608 + max(12, bar_w), 970], radius=3, fill=(C_DANGER if st["brake_force"] > 0.12 else C_ACCENT) + (255,))

    # Card 3: Actions (2x3 grid)
    d.text((1042, 836), "Actions", fill=C_INK3 + (255,), font=f_card)
    d.polygon([(1514, 839), (1514, 849), (1522, 844)], outline=C_INK3 + (255,))
    d.text((1528, 836), "Replay", fill=C_INK3 + (255,), font=f_card)
    acts = [
        (0, 0, "Angiogram", "X", "Recording..." if st["cine_on"] else "", "warn" if st["cine_on"] else "off"),
        (1, 0, "Roadmap", "R", "On screen" if st["roadmap_on"] else "", "on" if st["roadmap_on"] else "off"),
        (2, 0, "Contrast puff", "C", "Injecting..." if ct > 0.05 else "", "on" if ct > 0.05 else "off"),
        (0, 1, "Balloon", "B", "", "off"),
        (1, 1, "Suction", "V", "", "off"),
        (2, 1, "Deploy stent", "U", "Ready", "off"),
    ]
    for col_i, row_i, title, key, sub, state in acts:
        ax0 = 1040 + col_i * 180
        ay0 = 864 + row_i * 56
        ax1 = ax0 + 172
        ay1 = ay0 + 48
        if state == "warn":
            bg, bd, tc = (235, 174, 62, 42), C_WARN + (245,), C_WARN + (255,)
        elif state == "on":
            bg, bd, tc = C_SURF3 + (255,), C_ACCENT + (245,), C_INK1 + (255,)
        else:
            bg, bd, tc = C_SURF2 + (255,), C_LINE + (255,), C_INK2 + (255,)
        d.rounded_rectangle([ax0, ay0, ax1, ay1], radius=3, fill=bg, outline=bd, width=2 if state != "off" else 1)
        d.text((ax0 + 12, ay0 + (7 if sub else 14)), title, fill=tc, font=font(F_BARLOW_MED, 14))
        if sub:
            d.text((ax0 + 12, ay0 + 26), sub, fill=(C_WARN if state == "warn" else C_ACCENT_HI) + (225,), font=font(F_BARLOW_REG, 12))
        d.rounded_rectangle([ax1 - 28, ay0 + 13, ax1 - 9, ay0 + 33], radius=2, fill=C_SURF3 + (255,))
        kw = d.textlength(key, font=f_kbd)
        d.text((ax1 - 18.5 - kw / 2, ay0 + 15), key, fill=C_INK1 + (255,), font=f_kbd)

    out = Image.alpha_composite(img, ov).convert("RGB")
    out.save(os.path.join(DSA_DIR, f"dsa_{frame_idx:04d}.png"))
    return True


def main():
    print("Generating TORQ / TORQ Bench brand textures...")
    make_lid_top_panel()
    make_pmw3360_pcb()
    make_esp32_pcb()
    make_syringe_scale()
    make_braid_textures()
    make_pedal_labels()

    # Remove legacy transparent lid texture if present
    old_lid = os.path.join(TEX_DIR, "lid_etched.png")
    if os.path.exists(old_lid):
        os.remove(old_lid)

    print(f"Generating {TOTAL_FRAMES} synchronized TORQ biplane screen frames (1600x1000)...")
    w, h = 1600, 1000
    geom = build_left_m1_geometry()
    fluoro_img, dsa_img = build_radiograph_panes(w, h)
    base_img = build_torq_ui_chrome(w, h, geom)

    with ProcessPoolExecutor(
        max_workers=min(12, os.cpu_count() or 4),
        initializer=_init_worker,
        initargs=(base_img, fluoro_img, dsa_img, geom),
    ) as ex:
        results = list(ex.map(render_torq_screen_frame, range(1, TOTAL_FRAMES + 1)))

    print(f"Generated {sum(results)}/{TOTAL_FRAMES} TORQ screen frames successfully!")


if __name__ == "__main__":
    main()
