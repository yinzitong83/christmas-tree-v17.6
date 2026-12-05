from __future__ import annotations

import argparse
import math
import os
import glob
import random
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PARTICLE_COUNT = 18000
TREE_HEIGHT_DEF = 70
ROT_SPEED_DEF = 0.002
BEAT_SENSE_DEF = 1.0
FOG_DENSITY = 0.004
POINT_SCALE = 300.0
ENTER_HOLD_MS = 1500
EXIT_HOLD_MS = 1200
PINCH_ON = 0.055
PINCH_OFF = 0.09
PINCH_DRAW = 0.085
FOV = 60.0
CAM_POS = (0.0, 30.0, 90.0)
CAM_LOOK = (0.0, 30.0, 0.0)
NEON_COLORS = ['#ff6b6b', '#ffd700', '#69ff47', '#00e5ff', '#ee82ee', '#ff9500', '#ffffff']

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _font_dirs():

    cands = [os.path.join(_BASE_DIR, 'fonts')]
    try:
        for c in glob.glob(os.path.expanduser('~/Doubao/chats/*/*/fonts')):
            cands.append(c)
    except Exception:
        pass
    cands.append(os.path.expanduser('~/Library/Fonts'))
    return cands

def _font_file(name):
    for d in _font_dirs():
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return os.path.join(_BASE_DIR, 'fonts', name)

_LOCAL_FONTS = _BASE_DIR + '/fonts'

FONTS = {
    'script': [_font_file('GreatVibes-Regular.ttf'),
               '/System/Library/Fonts/Supplemental/SnellRoundhand.ttc',
               '/System/Library/Fonts/Supplemental/Brush Script.ttf',
               '/Library/Fonts/GreatVibes-Regular.ttf'],
    'brush': [_font_file('MaShanZheng-Regular.ttf'),
              '/System/Library/Fonts/Supplemental/Brush Script.ttf',
              '/System/Library/Fonts/Supplemental/Hannotate.ttf'],
    'longcang': [_font_file('LongCang-Regular.ttf'),
                 '/System/Library/Fonts/Supplemental/Brush Script.ttf'],
    'cn': ['/System/Library/Fonts/Supplemental/Songti.ttc',
           '/System/Library/Fonts/Hiragino Sans GB.ttc',
           '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'],
    'sans': ['/System/Library/Fonts/Hiragino Sans GB.ttc',
             '/System/Library/Fonts/Supplemental/Songti.ttc',
             '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
             '/System/Library/Fonts/Helvetica.ttc'],
}

BACKGROUNDS = {
    'black':  dict(center=(0.5, 0.5), stops=[(0.0, (0, 0, 0)), (1.0, (0, 0, 0))]),
    'deep':   dict(center=(0.5, 0.5), stops=[(0.0, (0x1a, 0x1a, 0x2e)), (1.0, (0, 0, 0))]),
    'warm':   dict(center=(0.5, 0.5), stops=[(0.0, (0x2e, 0x1a, 0x1a)), (1.0, (0x0f, 0x05, 0x05))]),
    'aurora': dict(center=(0.5, 0.0), stops=[(0.0, (0x0f, 0x20, 0x27)),
                                            (0.5, (0x20, 0x3a, 0x43)),
                                            (1.0, (0x2c, 0x53, 0x64))]),
    'china':  dict(center=(0.5, 0.5), stops=[(0.0, (0x4a, 0x00, 0x00)), (1.0, (0x1a, 0x00, 0x00))]),
}

def perspective(fovy_deg, aspect, near=0.1, far=1000.0) -> np.ndarray:

    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m

def ortho_px(w, h) -> np.ndarray:

    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / w
    m[0, 3] = -1.0
    m[1, 1] = -2.0 / h
    m[1, 3] = 1.0
    return m

def look_at(eye, center=CAM_LOOK, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = center - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -s @ eye
    m[1, 3] = -u @ eye
    m[2, 3] = f @ eye
    return m

def model_matrix(pos=(0, 0, 0), rot_y=0.0, rot_z=0.0, scale=1.0) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    c, s = math.cos(rot_y), math.sin(rot_y)
    m[0, 0] = c * scale
    m[0, 2] = s * scale
    m[2, 0] = -s * scale
    m[2, 2] = c * scale
    m[1, 1] = scale
    m[0, 3], m[1, 3], m[2, 3] = pos
    if rot_z:
        rz = np.eye(4, dtype=np.float32)
        rc, rs = math.cos(rot_z), math.sin(rot_z)
        rz[0, 0], rz[0, 1], rz[1, 0], rz[1, 1] = rc, -rs, rs, rc
        m = m @ rz
    return m

def hex_rgb(v: int) -> tuple:
    return ((v >> 16) & 255) / 255.0, ((v >> 8) & 255) / 255.0, (v & 255) / 255.0

def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)

def ease_out_cubic(t: float) -> float:

    return 1.0 - (1.0 - t) ** 3

def ease_out_back(x: float) -> float:

    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * (x - 1.0) ** 3 + c1 * (x - 1.0) ** 2

def ease_out_back_soft(x: float, k: float = 1.70158) -> float:
    c3 = k + 1.0
    return 1.0 + c3 * (x - 1.0) ** 3 + k * (x - 1.0) ** 2

class OneEuroFilter:

    def __init__(self, freq=30.0, mincutoff=2.5, beta=0.7, dcutoff=1.0):
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x = None
        self.dx = 0.0

    def _alpha(self, c):
        return 1.0 / (1.0 + (1.0 / (2.0 * math.pi * c / self.freq)))

    def filter(self, v):
        if self.x is None:
            self.x = v
            return v
        dx = (v - self.x) * self.freq
        self.dx += self._alpha(self.dcutoff) * (dx - self.dx)
        self.x += self._alpha(self.mincutoff + self.beta * abs(self.dx)) * (v - self.x)
        return self.x

    def reset(self):
        self.x = None
        self.dx = 0.0

def geom_star() -> tuple:

    p = 5
    pts = []
    for i in range(p * 2):
        r = 4.0 if i % 2 == 0 else 2.0
        a = i / p * math.pi
        pts.append((math.cos(a) * r, math.sin(a) * r))
    z = 0.5
    verts, idx = [], []
    n = len(pts)
    for sign in (1, -1):
        base = len(verts)
        verts.append((0.0, 0.0, sign * z))
        for x, y in pts:
            verts.append((x, y, sign * z))
        for i in range(n):
            a = base + 1 + i
            b = base + 1 + (i + 1) % n
            idx += [base, a, b] if sign > 0 else [base, b, a]
    base = len(verts)
    for x, y in pts:
        verts.append((x, y, z))
        verts.append((x, y, -z))
    for i in range(n):
        a, b = base + i * 2, base + i * 2 + 1
        a2, b2 = base + ((i + 1) % n) * 2, base + ((i + 1) % n) * 2 + 1
        idx += [a, b, a2, a2, b, b2]
    return np.array(verts, np.float32), np.array(idx, np.uint32)

def geom_sphere(radius: float, nw: int = 32, nh: int = 32) -> tuple:
    verts, idx = [], []
    for j in range(nh + 1):
        phi = j / nh * math.pi
        for i in range(nw + 1):
            theta = i / nw * math.pi * 2.0
            verts.append((-radius * math.cos(theta) * math.sin(phi),
                          radius * math.cos(phi),
                          radius * math.sin(theta) * math.sin(phi)))
    for j in range(nh):
        for i in range(nw):
            a = j * (nw + 1) + i
            b = a + nw + 1
            idx += [a, b, a + 1, a + 1, b, b + 1]
    return np.array(verts, np.float32), np.array(idx, np.uint32)

def geom_cylinder(r_top: float, r_bottom: float, height: float, seg: int = 32) -> tuple:
    verts, idx = [], []
    half = height / 2.0
    for i in range(seg + 1):
        a = i / seg * math.pi * 2.0
        ca, sa = math.cos(a), math.sin(a)
        verts.append((ca * r_bottom, -half, sa * r_bottom))
        verts.append((ca * r_top, half, sa * r_top))
    for i in range(seg):
        a, b = i * 2, i * 2 + 1
        c, d = (i + 1) * 2, (i + 1) * 2 + 1
        idx += [a, c, b, b, c, d]

    for r, y, flip in ((r_top, half, True), (r_bottom, -half, False)):
        if r <= 0:
            continue
        base = len(verts)
        verts.append((0.0, y, 0.0))
        for i in range(seg):
            a = i / seg * math.pi * 2.0
            verts.append((math.cos(a) * r, y, math.sin(a) * r))
        for i in range(seg):
            a = base + 1 + i
            b = base + 1 + (i + 1) % seg
            idx += [base, b, a] if flip else [base, a, b]
    return np.array(verts, np.float32), np.array(idx, np.uint32)

def geom_ring(inner: float, outer: float, seg: int = 64) -> tuple:
    verts, idx = [], []
    for i in range(seg + 1):
        a = i / seg * math.pi * 2.0
        ca, sa = math.cos(a), math.sin(a)
        verts.append((ca * inner, sa * inner, 0.0))
        verts.append((ca * outer, sa * outer, 0.0))
    for i in range(seg):
        a, b = i * 2, i * 2 + 1
        c, d = (i + 1) * 2, (i + 1) * 2 + 1
        idx += [a, c, b, b, c, d]
    return np.array(verts, np.float32), np.array(idx, np.uint32)

VS_PARTICLE = """
#version 330
in vec3 aPosition;
in float aSize;
in vec3 aColor;
in vec3 aSpherePos;
in float aType;

uniform mat4 uModelView;
uniform mat4 uProjection;
uniform float uTime;
uniform float uExplosion;
uniform float uBeat;

out vec3 vColor;
out float vType;

void main() {
    vType = aType;
    float t = uExplosion;
    float ease = 1.0 - pow(1.0 - t, 3.0);
    vec3 warmColor = vec3(1.0, 0.85, 0.4);
    vColor = mix(aColor, warmColor, ease * 0.25);
    vec3 finalPos = mix(aPosition, aSpherePos, ease);
    float idleBreath = 1.0 + sin(uTime * 0.5 + aPosition.y * 0.08) * 0.04;
    float beatScale = 1.0;
    if (t < 0.2) beatScale += uBeat * 0.15 * (1.0 - t * 3.0);
    if (aType > 0.5) beatScale += uBeat * 0.2;
    vec4 mvPosition = uModelView * vec4(finalPos * beatScale * idleBreath, 1.0);
    float s = aSize * idleBreath;
    if (aType > 0.5) s *= (1.0 + uBeat * 0.5);
    gl_PointSize = s * (300.0 / -mvPosition.z);
    gl_Position = uProjection * mvPosition;
}
"""

FS_PARTICLE = """
#version 330
in vec3 vColor;
in float vType;
uniform float uTime;
uniform float uBeat;
out vec4 fragColor;

void main() {
    vec2 coord = gl_PointCoord - vec2(0.5);
    float dist = length(coord);
    if (dist > 0.5) discard;
    vec3 color = vColor;
    float alpha = 1.0;
    if (vType > 0.5) {
        float flash = 0.5 + 0.5 * sin(uTime * 5.0 + vType * 10.0);
        color += vec3(0.5) * flash * uBeat * 2.0;
        alpha = smoothstep(0.5, 0.0, dist);
    } else {
        alpha = smoothstep(0.5, 0.15, dist) * 0.85;
    }
    fragColor = vec4(color, alpha);
}
"""

VS_POINT = """
#version 330
in vec3 aPosition;
in float aSize;
in vec3 aColor;
uniform mat4 uModelView;
uniform mat4 uProjection;
uniform float uFogDensity;
out vec3 vColor;
out float vFog;

void main() {
    vec4 mv = uModelView * vec4(aPosition, 1.0);
    gl_PointSize = aSize * (300.0 / -mv.z);
    gl_Position = uProjection * mv;
    float d = length(mv.xyz);
    vFog = exp(-pow(uFogDensity * d, 2.0));
    vColor = aColor;
}
"""

FS_POINT = """
#version 330
in vec3 vColor;
in float vFog;
uniform float uOpacity;
out vec4 fragColor;

void main() {
    vec2 coord = gl_PointCoord - vec2(0.5);
    if (length(coord) > 0.5) discard;
    fragColor = vec4(vColor * vFog, uOpacity);
}
"""

VS_SOLID = """
#version 330
in vec3 aPosition;
uniform mat4 uModelView;
uniform mat4 uProjection;
void main() { gl_Position = uProjection * uModelView * vec4(aPosition, 1.0); }
"""

FS_SOLID = """
#version 330
uniform vec4 uColor;
out vec4 fragColor;
void main() { fragColor = uColor; }
"""

VS_TEX3D = """
#version 330
in vec2 aPos;
in vec2 aUV;
uniform mat4 uModelView;
uniform mat4 uProjection;
out vec2 vUV;
void main() {
    gl_Position = uProjection * uModelView * vec4(aPos, 0.0, 1.0);
    vUV = aUV;
}
"""

FS_TEX3D = """
#version 330
in vec2 vUV;
uniform sampler2D uTex;
uniform vec4 uTint;
out vec4 fragColor;
void main() {
    vec4 t = texture(uTex, vUV);
    fragColor = vec4(t.rgb * uTint.rgb, t.a * uTint.a);
}
"""

VS_OVERLAY = """
#version 330
in vec2 aPos;
in vec2 aUV;
uniform mat4 uProj;
uniform vec2 uCenter;
uniform vec2 uSize;
uniform float uRot;
uniform vec4 uUV;
out vec2 vUV;
out vec4 vTint;
out float vAlpha;
uniform vec4 uTint;
uniform float uAlpha;
void main() {
    float c = cos(uRot), s = sin(uRot);
    vec2 p = vec2(aPos.x * uSize.x, aPos.y * uSize.y);
    vec2 rp = vec2(p.x * c - p.y * s, p.x * s + p.y * c);
    gl_Position = uProj * vec4(uCenter + rp, 0.0, 1.0);
    vUV = aUV * uUV.zw + uUV.xy;
    vTint = uTint;
    vAlpha = uAlpha;
}
"""

FS_OVERLAY = """
#version 330
in vec2 vUV;
in vec4 vTint;
in float vAlpha;
uniform sampler2D uTex;
uniform int uUseTex;
out vec4 fragColor;
void main() {
    vec4 t = vec4(1.0);
    if (uUseTex == 1) t = texture(uTex, vUV);
    fragColor = vec4(t.rgb * vTint.rgb, t.a * vAlpha);
}
"""

_font_cache = {}

_EMOJI_RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x2B00, 0x2BFF),
                 (0xFE00, 0xFE0F), (0x1F1E6, 0x1F1FF), (0x2190, 0x21FF))

def strip_emoji(text: str) -> str:

    return ''.join(ch for ch in text
                   if not any(a <= ord(ch) <= b for a, b in _EMOJI_RANGES))

def load_font(kind: str, size: int):
    key = (kind, size)
    if key in _font_cache:
        return _font_cache[key]
    path = None
    for p in FONTS.get(kind, []):
        if os.path.exists(p):
            path = p
            break
    try:
        font = ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)
    except Exception:
        font = ImageFont.load_default()
    _font_cache[key] = font
    return font

def radial_bg(kind: str, w: int, h: int) -> Image.Image:

    cfg = BACKGROUNDS.get(kind, BACKGROUNDS['black'])
    stops = cfg['stops']
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = cfg['center'][0] * w, cfg['center'][1] * h
    dx = (xx - cx) / max(w, h)
    dy = (yy - cy) / max(w, h)
    d = np.sqrt(dx * dx + dy * dy)
    d /= (d.max() + 1e-6)
    rgb = np.zeros((h, w, 3), np.float32)
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        mask = (d >= p0) & (d <= p1)
        if not mask.any():
            continue
        t = ((d - p0) / max(p1 - p0, 1e-6))[mask][:, None]
        rgb[mask] = np.array(c0, np.float32) * (1 - t) + np.array(c1, np.float32) * t
    img = Image.fromarray(rgb.clip(0, 255).astype(np.uint8), 'RGB').convert('RGBA')
    return img

def make_text_image(text: str, font_kind: str, px: int, grad_top, grad_bottom,
                    glow=None, pad: int = 40) -> Image.Image:

    text = strip_emoji(text)
    font = load_font(font_kind, px)
    if not text:
        return Image.new('RGBA', (2, 2), (0, 0, 0, 0))
    bbox = font.getbbox(text)
    tw, th = max(2, bbox[2] - bbox[0]), max(2, bbox[3] - bbox[1])
    img = Image.new('RGBA', (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    mask = Image.new('L', img.size, 0)
    ImageDraw.Draw(mask).text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=255)

    grad = Image.new('RGBA', img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(img.size[1]):
        t = y / max(1, img.size[1] - 1)
        c = tuple(int(grad_top[i] * (1 - t) + grad_bottom[i] * t) for i in range(3)) + (255,)
        gd.line([(0, y), (img.size[0], y)], fill=c)
    grad.putalpha(mask)

    if glow:
        blur = mask.filter(ImageFilter.GaussianBlur(px * 0.18))
        glow_layer = Image.new('RGBA', img.size, glow + (0,))
        glow_layer.putalpha(blur.point(lambda v: int(v * 0.55)))
        img = Image.alpha_composite(glow_layer, grad)
    else:
        img = grad
    return img

def square_cover(img: Image.Image, size: int) -> Image.Image:

    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    return img.resize((size, size), Image.LANCZOS)

def crop_to_aspect(img: Image.Image, aspect: float) -> Image.Image:
    w, h = img.size
    if w / h > aspect:
        nw = int(h * aspect)
        return img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    nh = int(w / aspect)
    return img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))

def circle_photo(img: Image.Image, size: int = 256, ring=(255, 255, 255)) -> Image.Image:

    out = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    ss = size * 4
    cover = crop_to_aspect(img.convert('RGB'), 1.0).resize((ss, ss), Image.LANCZOS)
    mask = Image.new('L', (ss, ss), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, ss - 1, ss - 1), fill=255)
    cover_s = cover.resize((size, size), Image.LANCZOS).convert('RGBA')
    mask_s = mask.resize((size, size), Image.LANCZOS)
    out.paste(cover_s, (0, 0), mask_s)
    d = ImageDraw.Draw(out)
    d.ellipse((2, 2, size - 3, size - 3), outline=ring + (255,), width=max(2, int(size / 26)))
    return out

def make_polaroid(img: Image.Image, max_w: int, max_h: int, pad: int = 22) -> Image.Image:

    avail_w = max(64, max_w - pad * 2)
    avail_h = max(64, max_h - pad * 2)
    side = min(avail_w, avail_h)
    photo = crop_to_aspect(img.convert('RGB'), 1.0).resize((side, side), Image.LANCZOS)
    w = side + pad * 2
    h = side + pad * 2 + int(pad * 0.6)
    card = Image.new('RGBA', (w, h), (0xfe, 0xfc, 0xf7, 255))
    card.paste(photo, (pad, pad))

    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for y in range(h):
        a = int(64 * (1 - y / h))
        od.line([(0, y), (w, y)], fill=(255, 250, 235, a))
    warm = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    warm_d = ImageDraw.Draw(warm)
    for x in range(w):
        a = int(30 * (1 - x / w))
        warm_d.line([(x, 0), (x, h)], fill=(220, 200, 170, a))
    card = Image.alpha_composite(card, overlay)
    card = Image.alpha_composite(card, warm)
    return card

class AudioEngine:

    def __init__(self):
        self.enabled = False
        self.playing = False
        self.volume = 0.6
        self._samples = None
        self._sr = 44100
        self._pos = 0
        self._ring = np.zeros(4096, np.float32)
        self._ring_pos = 0
        self._lock = threading.Lock()
        self._stream = None
        self._window = np.blackman(256).astype(np.float32)

    def load(self, path: str) -> bool:
        try:
            import soundfile as sf
            import sounddevice as sd
        except Exception as e:
            print(f'[audio] 缺少 soundfile/sounddevice，音乐律动关闭（{e}）')
            return False
        try:
            data, sr = sf.read(path, dtype='float32', always_2d=True)
        except Exception as e:
            print(f'[audio] 解码失败：{e}')
            return False
        mono = data.mean(axis=1).astype(np.float32)
        if mono.size < 512:
            return False
        self._samples, self._sr = mono, sr
        try:
            self._stream = sd.OutputStream(samplerate=sr, channels=1, blocksize=1024,
                                           callback=self._callback)
            self._stream.start()
        except Exception as e:
            print(f'[audio] 播放设备打开失败：{e}')
            return False
        self.enabled = True
        self.playing = True
        return True

    def _callback(self, outdata, frames, t, status):
        if not self.playing or self._samples is None:
            outdata[:] = 0
            return
        n = self._samples.size
        idx = (self._pos + np.arange(frames)) % n
        chunk = self._samples[idx] * self.volume
        outdata[:, 0] = chunk
        self._pos = int((self._pos + frames) % n)
        with self._lock:
            for v in chunk[: min(frames, 1024)]:
                self._ring[self._ring_pos] = v
                self._ring_pos = (self._ring_pos + 1) % self._ring.size

    def spectrum(self, sense: float) -> float:

        if not self.enabled:
            return 0.0
        with self._lock:
            rp = self._ring_pos
            tail = np.concatenate([self._ring[rp:], self._ring[:rp]])[-256:]
        spec = np.abs(np.fft.rfft(tail * self._window, 256)) / 128.0
        db = 20.0 * np.log10(spec + 1e-9)
        byte = np.clip((db + 100.0) / 70.0 * 255.0, 0, 255)
        return float(np.mean(byte[:15]) / 255.0) * sense

    def toggle(self):
        if not self.enabled:
            return
        self.playing = not self.playing

    def set_volume(self, v):
        self.volume = clamp(v, 0.0, 1.0)

    def stop(self):
        try:
            if self._stream:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass

class HandTracker:
    MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/gesture_recognizer/'
                 'gesture_recognizer/float16/1/gesture_recognizer.task')

    def __init__(self, model_path: str, cam_w=480, cam_h=360):
        self.model_path = model_path
        self.cam_w, self.cam_h = cam_w, cam_h
        self.ok = False
        self.preview = None
        self._last_ts = 0
        self._recognizer = None
        self._cap = None

    def _download_model(self) -> bool:
        if os.path.exists(self.model_path):
            return True
        os.makedirs(os.path.dirname(os.path.abspath(self.model_path)), exist_ok=True)
        try:
            import urllib.request
            print('[hand] 下载手势模型 gesture_recognizer.task ...')
            urllib.request.urlretrieve(self.MODEL_URL, self.model_path)
            return os.path.exists(self.model_path)
        except Exception as e:
            print(f'[hand] 模型下载失败：{e}')
            return False

    def start(self) -> bool:

        os.environ.setdefault('GLOG_minloglevel', '2')
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except Exception as e:
            print(f'[hand] 未安装 mediapipe/opencv，改用键盘鼠标兜底：{e}')
            return False
        if not self._download_model():
            return False
        try:
            opts = vision.GestureRecognizerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._recognizer = vision.GestureRecognizer.create_from_options(opts)
            self._mp = mp
        except Exception as e:
            print(f'[hand] 识别器初始化失败：{e}')
            return False
        self._cap = cv2.VideoCapture(0)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam_w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_h)
        if not self._cap.isOpened():
            print('[hand] 摄像头打不开，改用键盘鼠标兜底')
            return False
        self.ok = True
        return True

    def step(self):

        if not self.ok:
            return []
        import cv2
        ok, frame = self._cap.read()
        if not ok:
            return []
        frame = cv2.resize(frame, (self.cam_w, self.cam_h))
        self.preview = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        try:
            res = self._recognizer.recognize_for_video(mp_image, ts)
        except Exception:
            return []
        hands = []
        lms = res.hand_landmarks or []
        for i in range(len(lms)):
            side = ''
            gesture, score = 'None', 0.0
            if i < len(res.handedness) and res.handedness[i]:
                side = res.handedness[i][0].category_name or ''
            if i < len(res.gestures) and res.gestures[i]:
                gesture = res.gestures[i][0].category_name or 'None'
                score = float(res.gestures[i][0].score or 0.0)
            lm = np.array([[p.x, p.y, p.z] for p in lms[i]], dtype=np.float32)
            hands.append({'side': side, 'gesture': gesture, 'score': score, 'lm': lm})
        return hands

    def release(self):
        try:
            if self._cap:
                self._cap.release()
        except Exception:
            pass

class Recorder:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.writer = None
        self.path = None
        self.active = False
        self._frames = 0

    def start(self, w, h, fps, fourcc='mp4v'):
        try:
            import cv2
        except Exception as e:
            print(f'[record] 缺少 opencv：{e}')
            return False
        os.makedirs(self.out_dir, exist_ok=True)
        ts = time.strftime('%Y%m%d_%H%M%S')
        self.path = os.path.join(self.out_dir, f'photo_tree_{ts}.mp4')
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if not self.writer.isOpened():
            print('[record] VideoWriter 打开失败')
            return False
        self.active = True
        self._frames = 0
        return True

    def push(self, rgb_bottom_up: np.ndarray):
        if not self.active or self.writer is None:
            return
        import cv2
        frame = np.flipud(rgb_bottom_up)[:, :, ::-1]
        self.writer.write(np.ascontiguousarray(frame))
        self._frames += 1

    def stop(self):
        if self.writer:
            self.writer.release()
        self.writer = None
        self.active = False
        return self.path

class MagicCanvas:

    SCALE = 0.5

    def __init__(self, app):
        self.app = app
        self.active = False
        self.visible = False
        self.alpha = 0.0
        self.drawing = False
        self.enter_hold_start = 0.0
        self.enter_miss = 0
        self.exit_hold_start = 0.0
        self.exit_miss = 0
        self.current_stroke = []
        self.strokes = []
        self.pen_x = -1.0
        self.pen_y = -1.0
        self.color_idx = 0
        self.stroke_color = NEON_COLORS[0]
        self.particles = []
        self.pen_lost_frames = 0
        self.fx = OneEuroFilter()
        self.fy = OneEuroFilter()
        self.img = None
        self.tex = None
        self.dirty = False
        self.fx_active = False
        self.hint_text = '✋ 左手张开 1.2s 退出 | 🤏 捏合写字 ☝️ 食指向上抬笔'
        self.hint_show = False

    def _ensure(self):
        import moderngl
        w = max(64, int(self.app.fb_w * self.SCALE))
        h = max(64, int(self.app.fb_h * self.SCALE))
        if self.img is None or self.img.size != (w, h):
            self.img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
            if self.tex is not None:
                self.tex.release()
            self.tex = self.app.ctx.texture((w, h), 4, self.img.tobytes())
            self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.dirty = True

    def _clear(self):
        self._ensure()
        self.img = Image.new('RGBA', self.img.size, (0, 0, 0, 0))
        self.dirty = True

    def upload(self):
        if self.img is not None and self.tex is not None and self.dirty:
            self.tex.write(self.img.tobytes())
            self.dirty = False

    def enter(self):
        self.active = True
        self.visible = True
        self.alpha = 0.0
        self.drawing = False
        self.current_stroke = []
        self.strokes = []
        self.particles = []
        self.color_idx = 0
        self.stroke_color = NEON_COLORS[0]
        self.enter_hold_start = 0.0
        self.exit_hold_start = 0.0
        self.exit_miss = 0
        self.pen_lost_frames = 0
        self.fx.reset()
        self.fy.reset()
        self._clear()
        self.hint_text = '✋ 左手张开 1.2s 退出 | 🤏 捏合写字 ☝️ 食指向上抬笔'
        self.app.toast('🎨 魔法画布已开启')

    def exit(self, with_fx: bool):
        if not self.active:
            return
        self.active = False
        self.drawing = False
        self.exit_hold_start = 0.0
        if len(self.current_stroke) > 1:
            self.strokes.append({'points': list(self.current_stroke), 'color': self.stroke_color})
        self.current_stroke = []
        self.hint_show = False
        if with_fx and self.strokes:
            self._spawn_particles()
            self.fx_active = True
            self.alpha = 1.0
        self.app.toast('✨ 退出画布')

    def pen_to(self, x, y):
        self.pen_x = self.fx.filter(x)
        self.pen_y = self.fy.filter(y)
        return self.pen_x, self.pen_y

    def start_stroke(self):
        if self.drawing:
            return
        self.drawing = True
        self.color_idx = (self.color_idx + 1) % len(NEON_COLORS)
        self.stroke_color = NEON_COLORS[self.color_idx]
        self.current_stroke = []

    def add_point(self, x, y):
        last = self.current_stroke[-1] if self.current_stroke else None
        dx = (x - last['x']) if last else 999.0
        dy = (y - last['y']) if last else 999.0
        if dx * dx + dy * dy > 4.0:
            speed = math.sqrt(dx * dx + dy * dy)
            w = max(2.0, 9.0 - speed * 0.25)
            self.current_stroke.append({'x': x, 'y': y, 'w': w})
            self._draw_tail()

    def end_stroke(self):
        if not self.drawing:
            return
        self.drawing = False
        if len(self.current_stroke) > 1:
            self.strokes.append({'points': list(self.current_stroke), 'color': self.stroke_color})
        self.current_stroke = []

    def _draw_tail(self):

        pts = self.current_stroke
        if len(pts) < 2:
            return
        self._ensure()
        s = self.SCALE
        if len(pts) >= 3:
            p0, p1, p2 = pts[-3], pts[-2], pts[-1]
            mid0 = ((p0['x'] + p1['x']) / 2, (p0['y'] + p1['y']) / 2)
            mid1 = ((p1['x'] + p2['x']) / 2, (p1['y'] + p2['y']) / 2)
            self._stamp_quad(mid0, (p1['x'], p1['y']), mid1, s, p1['w'] * s)
        else:
            self._stamp_line((pts[-2]['x'] * s, pts[-2]['y'] * s),
                             (pts[-1]['x'] * s, pts[-1]['y'] * s),
                             pts[-1]['w'] * s)
        self.dirty = True

    def _stamp_quad(self, a, b, c, s, w):

        prev = (a[0] * s, a[1] * s)
        for i in range(1, 7):
            t = i / 6.0
            x = (1 - t) ** 2 * a[0] + 2 * (1 - t) * t * b[0] + t * t * c[0]
            y = (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * b[1] + t * t * c[1]
            cur = (x * s, y * s)
            self._stamp_line(prev, cur, w)
            prev = cur

    def _stamp_line(self, p0, p1, w):
        color = _hex_to_rgb255(self.stroke_color)
        pad = max(6, int(w * 3))
        x0 = int(min(p0[0], p1[0]) - pad)
        y0 = int(min(p0[1], p1[1]) - pad)
        x1 = int(max(p0[0], p1[0]) + pad)
        y1 = int(max(p0[1], p1[1]) + pad)
        W, H = self.img.size
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1 + 1), min(H, y1 + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        pw, ph = x1 - x0, y1 - y0
        a = (p0[0] - x0, p0[1] - y0)
        b = (p1[0] - x0, p1[1] - y0)
        glow = Image.new('RGBA', (pw, ph), (0, 0, 0, 0))
        ImageDraw.Draw(glow, 'RGBA').line([a, b], fill=color + (70,), width=max(1, int(w * 1.8)))
        glow = glow.filter(ImageFilter.GaussianBlur(max(1.0, w * 0.55)))
        core = Image.new('RGBA', (pw, ph), (0, 0, 0, 0))
        ImageDraw.Draw(core, 'RGBA').line([a, b], fill=color + (255,), width=max(1, int(w)))
        patch = Image.alpha_composite(glow, core)
        region = self.img.crop((x0, y0, x1, y1))
        self.img.paste(Image.alpha_composite(region, patch), (x0, y0))

    def _spawn_particles(self):
        self.particles = []
        for s in self.strokes:
            step = max(1, len(s['points']) // 18)
            for i, pt in enumerate(s['points']):
                if i % step != 0:
                    continue
                self.particles.append({
                    'x': pt['x'], 'y': pt['y'],
                    'vx': (random.random() - 0.5) * 10,
                    'vy': (random.random() - 0.5) * 10 - 4,
                    'color': s['color'],
                    'life': 1.0,
                    'decay': 0.012 + random.random() * 0.018,
                    'size': 3 + random.random() * 4,
                })

    def _update_firework(self):
        if not self.fx_active:
            return
        self._ensure()
        draw = ImageDraw.Draw(self.img, 'RGBA')
        s = self.SCALE
        alive = 0
        for p in self.particles:
            if p['life'] <= 0:
                continue
            p['x'] += p['vx']
            p['y'] += p['vy']
            p['vy'] += 0.18
            p['vx'] *= 0.99
            p['vy'] *= 0.99
            p['life'] -= p['decay']
            alive += 1
            color = _hex_to_rgb255(p['color'])
            r = max(0.5, p['size'] * p['life'] * s)
            x, y = p['x'] * s, p['y'] * s
            a = int(max(0, p['life']) * 255)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color + (a,))
            draw.ellipse((x - r * 2, y - r * 2, x + r * 2, y + r * 2), fill=color + (int(a * 0.15),))
        self.dirty = True
        if alive == 0:
            self.fx_active = False
            self.visible = False
            self._clear()

    def update(self):

        if self.visible:
            target = 1.0 if self.active else (1.0 if self.fx_active else 0.0)
            self.alpha += (target - self.alpha) * 0.12
            if not self.active and not self.fx_active and self.alpha < 0.02:
                self.visible = False
                self.alpha = 0.0
                self._clear()
        if self.fx_active:
            self._update_firework()

def _hex_to_rgb255(h: str) -> tuple:
    h = h.lstrip('#')
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

class PhotoWall:

    def __init__(self, app):
        self.app = app
        self.active = False
        self.closing = False
        self.items = []
        self.t0 = 0.0
        self.t_close = 0.0

    @staticmethod
    def grid(count: int) -> tuple:
        if count == 1:
            return 1, 1
        if count == 2:
            return 2, 1
        if count == 3:
            return 3, 1
        if count <= 6:
            return 3, 2
        if count <= 8:
            return 4, 2
        if count <= 12:
            return 4, 3
        if count <= 15:
            return 5, 3
        if count <= 20:
            return 5, 4
        if count <= 24:
            return 6, 4
        if count <= 30:
            return 6, 5
        c = min(math.ceil(math.sqrt(count * 1.3)), 7)
        return c, math.ceil(count / c)

    def build(self, images):
        for it in self.items:
            if it.get('tex'):
                it['tex'].release()
        self.items = []
        if not images:
            return
        W, H = self.app.fb_w, self.app.fb_h
        cols, rows = self.grid(len(images))
        gap, pad = 8.0, 8.0
        cw = (W - gap * (cols - 1) - pad * 2) / cols
        ch = (H - gap * (rows - 1) - pad * 2) / rows
        ccol, crow = (cols - 1) / 2.0, (rows - 1) / 2.0
        max_dist = math.sqrt(ccol ** 2 + crow ** 2) or 1.0
        for i, img in enumerate(images):
            row, col = divmod(i, cols)
            cx = pad + col * (cw + gap) + cw / 2.0
            cy = pad + row * (ch + gap) + ch / 2.0
            dist = math.sqrt((col - ccol) ** 2 + (row - crow) ** 2)
            delay = (dist / max_dist) * 220.0
            pix = crop_to_aspect(img.convert('RGB'), cw / ch)
            tw = int(min(cw, 900))
            th = int(tw * ch / cw)
            pix = pix.resize((max(2, tw), max(2, th)), Image.LANCZOS).convert('RGBA')
            self.items.append({'tex': self.app.make_texture(pix), 'cx': cx, 'cy': cy,
                               'w': cw, 'h': ch, 'delay': delay})

    def activate(self, now):
        if self.active or not self.items:
            return
        self.active = True
        self.closing = False
        self.t0 = now

    def deactivate(self, now):
        if not self.active:
            return
        self.closing = True
        self.t_close = now

    def draw(self, now):
        if not self.active:
            return
        for it in self.items:
            if self.closing:
                p = clamp((now - self.t_close) / 0.40, 0, 1)
                scale = 1.0 + (0.2 - 1.0) * p
                rot = -12.0 * p
                alpha = clamp(1.0 - (now - self.t_close) / 0.35, 0, 1)
            else:
                p = clamp((now - self.t0 - it['delay'] / 1000.0) / 0.60, 0, 1)
                scale = 0.3 + 0.7 * ease_out_back(p)
                rot = 8.0 * (1.0 - p)
                alpha = clamp((now - self.t0 - it['delay'] / 1000.0) / 0.50, 0, 1)
            if alpha <= 0.01:
                continue
            self.app.draw_quad(it['tex'], it['cx'], it['cy'], it['w'] * scale, it['h'] * scale,
                               rot=rot, alpha=alpha)
        if self.closing and now - self.t_close > 0.5:
            self.active = False
            self.closing = False

class PhotoPopup:

    def __init__(self, app):
        self.app = app
        self.tex = None
        self.t0 = 0.0
        self.showing = False
        self.hiding = False
        self.t_hide = 0.0
        self.w = 0
        self.h = 0

    def show(self, img):
        if self.showing:
            return
        if self.tex:
            self.tex.release()
        W, H = self.app.fb_w, self.app.fb_h
        max_w = min(460 * self.app.ui_scale, W * 0.86)
        max_h = H * 0.86
        card = make_polaroid(img, int(max_w), int(max_h), pad=int(22 * self.app.ui_scale))
        self.w, self.h = card.size
        self.tex = self.app.make_texture(card)
        self.showing = True
        self.hiding = False
        self.t0 = self.app.now()

    def hide(self):
        if not self.showing or self.hiding:
            return
        self.hiding = True
        self.t_hide = self.app.now()

    def draw(self):
        if not self.showing:
            return
        now = self.app.now()
        if self.hiding:
            p = clamp((now - self.t_hide) / 0.40, 0, 1)
            scale = 1.0 + (0.82 - 1.0) * p
            alpha = 1.0 - p
            if p >= 1.0:
                self.showing = False
                self.hiding = False
                return
        else:
            p = clamp((now - self.t0) / 0.45, 0, 1)
            scale = 0.82 + 0.18 * ease_out_back(p)
            alpha = clamp((now - self.t0) / 0.40, 0, 1)
        self.app.draw_quad(self.tex, self.app.fb_w / 2, self.app.fb_h / 2,
                           self.w * scale, self.h * scale, rot=-1.8, alpha=alpha)

PANEL_W = 300.0
PANEL_PAD = 20.0
PANEL_CW = PANEL_W - PANEL_PAD * 2
PANEL_TOP = 80.0
PANEL_RIGHT = 20.0
TOGGLE_SIZE = 40.0
TOGGLE_TOP = 20.0
TOGGLE_RIGHT = 20.0

FONT_OPTIONS = [
    ("Great Vibes (英/手写)", "script"),
    ("马善政 (中/毛笔)", "brush"),
    ("龙苍 (中/草书)", "longcang"),
    ("思源黑体 (中/粗体)", "cn"),
    ("系统默认 (简洁)", "sans"),
]
BG_OPTIONS = [("纯黑 (Black)", "black"), ("深邃 (Deep Blue)", "deep"),
              ("暖冬 (Warm)", "warm"), ("极光 (Aurora)", "aurora"),
              ("中国红 (China Red)", "china")]
QUALITY_OPTIONS = [("标准 30fps", 30), ("高清 60fps", 60)]

def _mix(c0, c1, t):
    return tuple(int(c0[i] * (1 - t) + c1[i] * t) for i in range(len(c0)))

def _hgrad(size, c0, c1, horizontal=True):

    w, h = size
    img = Image.new('RGBA', size, c0 + (255,))
    d = ImageDraw.Draw(img)
    n = w if horizontal else h
    for i in range(n):
        t = i / max(1, n - 1)
        d.line([(i, 0), (i, h)] if horizontal else [(0, i), (w, i)],
               fill=_mix(c0, c1, t) + (255,))
    return img

class StartScreen:

    def __init__(self, app):
        self.app = app
        self.active = True
        self.tex = None
        self.key = None
        self.btn = (0, 0, 0, 0)

    def _build(self):
        a = self.app
        s = a.ui_scale
        w, h = a.fb_w, a.fb_h
        img = Image.new('RGBA', (w, h), (0, 0, 0, 255))
        d = ImageDraw.Draw(img)
        cx = w / 2

        f_title = load_font('script', int(64 * s))
        title = 'Winter Magic'
        bbox = d.textbbox((0, 0), title, font=f_title)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ty = h / 2 - 150 * s
        d.text((cx, ty), title, font=f_title, fill=(255, 215, 0, 255), anchor='mm')

        f_info = load_font('sans', int(16 * s))
        lines = ['右手张开：控制爆炸  |  捏合：弹出照片',
                 '双手张开：回忆铺满',
                 '左手张开 1.5s：进入魔法画布 | 捏合写字 食指向上抬笔',
                 '按 D 演示模式 | 按 R 录屏']
        ly = ty + th / 2 + 30 * s
        for line in lines:
            d.text((cx, ly), line, font=f_info, fill=(170, 170, 170, 255), anchor='mm')
            ly += 29 * s

        f_btn = load_font('sans', int(20 * s))
        label = '开始体验'
        bb = d.textbbox((0, 0), label, font=f_btn)
        tw2, th2 = bb[2] - bb[0], bb[3] - bb[1]
        bw = tw2 + 100 * s
        bh = 50 * s
        by = ly + 30 * s
        grad = _hgrad((int(bw), int(bh)), (255, 215, 0), (255, 170, 0), horizontal=True)
        mask = Image.new('L', (int(bw), int(bh)), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, int(bw) - 1, int(bh) - 1),
                                               radius=int(bh / 2), fill=255)

        glow = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.rounded_rectangle((cx - bw / 2, by - bh / 2, cx + bw / 2, by + bh / 2),
                             radius=bh / 2, fill=(255, 215, 0, 70))
        glow = glow.filter(ImageFilter.GaussianBlur(18 * s))
        img = Image.alpha_composite(img, glow)
        d = ImageDraw.Draw(img)
        img.paste(grad, (int(cx - bw / 2), int(by - bh / 2)), mask)
        d.text((cx, by), label, font=f_btn, fill=(0, 0, 0, 255), anchor='mm')

        self.btn = (cx - bw / 2, by - bh / 2, bw, bh)
        return img

    def draw(self):
        a = self.app
        key = (a.fb_w, a.fb_h, round(a.ui_scale, 2))
        if key != self.key:
            self.key = key
            img = self._build()
            if self.tex is not None:
                self.tex.release()
            self.tex = a.make_texture(img)
        a.draw_quad(self.tex, a.fb_w / 2, a.fb_h / 2, a.fb_w, a.fb_h)

    def hit(self, mx, my):
        a = self.app
        s = a.ui_scale
        x, y, w, h = self.btn
        cx, cy = mx, my
        return (x <= cx <= x + w) and (y <= cy <= y + h)

class UiPanel:

    def __init__(self, app):
        self.app = app
        self.hidden = False
        self.scroll = 0.0
        self.content_h = 0.0
        self.items = []
        self.tex = None
        self.key = None
        self.hover = None
        self.drag = None
        self.text_focus = False
        self.text_buf = ''
        self._last_click = 0.0

    def _values(self):
        a = self.app
        st = a.state
        return dict(
            fs=st['font_size'], title=st['title'], font_idx=self._font_idx(),
            style=st['style'], bg=st['bg'], rot=a.rotation_speed,
            height=a.tree_height, beat=a.beat_sense,
            playing=a.audio.playing and a.audio.enabled,
            volume=a.audio.volume, cam=a.cam_preview_on,
            recording=st['is_recording'],
            quality=getattr(a.cfg, 'record_fps', 60),
            bitrate=getattr(a, 'record_bitrate', 20),
            photos=len(a.photos),
        )

    def _font_idx(self):

        if 'font_select' in self.app.state:
            return int(self.app.state['font_select'])
        fam = self.app.state.get('font_family', 'script')
        for i, (_, kind) in enumerate(FONT_OPTIONS):
            if kind == fam:
                return i
        return 0

    def _bg_idx(self):
        bg = self.app.state['bg']
        for i, (_, v) in enumerate(BG_OPTIONS):
            if v == bg:
                return i
        return 0

    def _layout(self):
        v = self._values()
        items = []
        y = PANEL_PAD
        X = PANEL_PAD
        CW = PANEL_CW

        def btn(id_, text, h=30, bg=None, fg=(255, 255, 255, 255), x=X, w=CW, radius=6):
            nonlocal y
            items.append(dict(id=id_, kind='btn', x=x, y=y, w=w, h=h,
                              text=text, bg=bg, fg=fg, radius=radius))
            y += h + 10

        def h3(text):
            nonlocal y
            items.append(dict(id=None, kind='h3', x=X, y=y, w=CW, h=18, text=text))
            y += 26

        def label(text, value=''):
            nonlocal y
            items.append(dict(id=None, kind='label', x=X, y=y, w=CW, h=15,
                              text=text, value=value))
            y += 21

        def text_input(id_, value):
            nonlocal y
            items.append(dict(id=id_, kind='text', x=X, y=y, w=CW, h=32, text=value))
            y += 42

        def range_(id_, value, lo, hi):
            nonlocal y
            items.append(dict(id=id_, kind='range', x=X, y=y, w=CW, h=18,
                              value=value, lo=lo, hi=hi))
            y += 30

        def select(id_, opts, idx):
            nonlocal y
            items.append(dict(id=id_, kind='select', x=X, y=y, w=CW, h=30,
                              opts=opts, idx=idx))
            y += 40

        def section_end():
            nonlocal y
            y += 4
            items.append(dict(id=None, kind='sep', x=X, y=y, w=CW, h=1))
            y += 17

        btn('fullscreen', '⛶ 全屏模式')
        btn('demo', '🎬 演示模式 (D)')

        h3('📝 文字自定义')
        label('标题内容')
        text_input('custom-text', v['title'])
        label('字体大小', f'{v["fs"]:.1f}rem')
        range_('font-size', v['fs'], 2.0, 10.0)
        label('选择字体')
        select('font-family', FONT_OPTIONS, self._font_idx())
        section_end()

        h3('🎨 风格与场景')
        bw = (CW - 10) / 2
        items.append(dict(id='theme-xmas', kind='btn', x=X, y=y, w=bw, h=30,
                          text='🎄 圣诞', bg=None, fg=(255, 255, 255, 255),
                          active=(v['style'] == 'xmas'), radius=6))
        items.append(dict(id='theme-cny', kind='btn', x=X + bw + 10, y=y, w=bw, h=30,
                          text='🧧 新春', bg=None, fg=(255, 255, 255, 255),
                          active=(v['style'] == 'cny'), radius=6))
        y += 40
        label('背景颜色')
        select('bg-select', BG_OPTIONS, self._bg_idx())
        section_end()

        h3('🎵 媒体控制')
        label('背景音乐')
        btn('music-input', '📁 上传 MP3')

        items.append(dict(id='btn-play-pause', kind='btn', x=X, y=y, w=40, h=30,
                          text='⏸' if v['playing'] else '▶', bg=None,
                          fg=(255, 255, 255, 255), radius=6))
        items.append(dict(id='volume-slider', kind='range', x=X + 50, y=y + 6,
                          w=CW - 50, h=18, value=v['volume'], lo=0.0, hi=1.0,
                          thin=True))
        y += 40
        label('照片管理')
        btn('folder-input', '📷 导入照片 (多选)', bg=((0, 184, 148), (0, 206, 201)),
            fg=(0, 0, 0, 255))
        label('辅助显示')
        btn('btn-toggle-cam', '📹 显示/隐藏 摄像头')
        section_end()

        h3('🎬 视频录制')
        btn('btn-record', '⏹ 停止录制 (R)' if v['recording'] else '🔴 开始录制 (R)',
            bg=((46, 204, 113), (39, 174, 96)) if v['recording'] else ((231, 76, 60), (192, 57, 43)),
            fg=(255, 255, 255, 255))
        label('录制质量')
        select('record-quality', QUALITY_OPTIONS,
               0 if v['quality'] == 30 else 1)
        label('码率', f'{int(v["bitrate"])} Mbps')
        range_('bitrate-slider', v['bitrate'], 5, 50)
        section_end()

        h3('🎛️ 参数调节')
        label('旋转速度', f'{v["rot"]:.3f}')
        range_('rot-speed', v['rot'], 0.0, 0.02)
        label('树的高度')
        range_('tree-height', v['height'], 40.0, 100.0)
        label('音乐律动')
        range_('beat-sense', v['beat'], 0.1, 3.0)

        y += 4
        self.content_h = y
        self.items = items

    def _build(self, visible_h):
        a = self.app
        s = a.ui_scale
        self._layout()
        w = int(PANEL_W * s)
        full_h = int(self.content_h * s)
        img = Image.new('RGBA', (w, full_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        d.rounded_rectangle((0, 0, w - 1, full_h - 1), radius=int(12 * s),
                            fill=(15, 15, 20, 217), outline=(255, 255, 255, 38))
        shadow = Image.new('RGBA', (w + int(20 * s), full_h + int(12 * s)), (0, 0, 0, 0))
        ImageDraw.Draw(shadow).rounded_rectangle(
            (int(4 * s), int(6 * s), w + int(4 * s) - 1, full_h + int(6 * s) - 1),
            radius=int(12 * s), fill=(0, 0, 0, 90))
        shadow = shadow.filter(ImageFilter.GaussianBlur(int(8 * s)))

        self._shadow = shadow

        f_h3 = load_font('sans', int(14 * s))
        f_label = load_font('sans', int(12 * s))
        f_btn = load_font('sans', int(12 * s))
        f_input = load_font('sans', int(14 * s))
        f_val = load_font('sans', int(12 * s))

        for it in self.items:
            x, y, iw, ih = it['x'] * s, it['y'] * s, it['w'] * s, it['h'] * s
            kind = it['kind']
            if kind == 'h3':
                head = strip_emoji(it['text']).strip()
                d.text((x, y), head, font=f_h3, fill=(255, 215, 0, 255),
                       stroke_width=max(1, int(s)), stroke_fill=(255, 215, 0, 255))
            elif kind == 'sep':
                yy = int(y)
                x0, x1 = int(x), int(x + iw)
                for dx in range(x0, x1, int(6 * s)):
                    d.line([(dx, yy), (min(dx + int(3 * s), x1), yy)],
                           fill=(255, 255, 255, 38))
            elif kind == 'label':
                d.text((x, y), strip_emoji(it['text']).strip(), font=f_label,
                       fill=(204, 204, 204, 255))
                if it['value']:
                    d.text((x + iw, y), it['value'], font=f_val,
                           fill=(204, 204, 204, 255), anchor='ra')
            elif kind == 'btn':
                if it.get('active'):
                    grad = _hgrad((int(iw), int(ih)), (255, 118, 117), (214, 48, 49))
                    mask = Image.new('L', (int(iw), int(ih)), 0)
                    ImageDraw.Draw(mask).rounded_rectangle(
                        (0, 0, int(iw) - 1, int(ih) - 1), radius=int(it['radius'] * s), fill=255)
                    img.paste(grad, (int(x), int(y)), mask)
                elif it['bg']:
                    grad = _hgrad((int(iw), int(ih)), it['bg'][0], it['bg'][1])
                    mask = Image.new('L', (int(iw), int(ih)), 0)
                    ImageDraw.Draw(mask).rounded_rectangle(
                        (0, 0, int(iw) - 1, int(ih) - 1), radius=int(it['radius'] * s), fill=255)
                    img.paste(grad, (int(x), int(y)), mask)
                else:
                    hovered = it['id'] == self.hover
                    d.rounded_rectangle((x, y, x + iw - 1, y + ih - 1),
                                        radius=int(it['radius'] * s),
                                        fill=(255, 255, 255, 51) if hovered else (255, 255, 255, 26),
                                        outline=(255, 255, 255, 51))
                if it['id'] == 'btn-play-pause':
                    cx, cy = x + iw / 2, y + ih / 2
                    if it['text'] == '⏸':
                        d.rectangle((cx - 5 * s, cy - 7 * s, cx - 2 * s, cy + 7 * s),
                                    fill=it['fg'])
                        d.rectangle((cx + 2 * s, cy - 7 * s, cx + 5 * s, cy + 7 * s),
                                    fill=it['fg'])
                    else:
                        d.polygon([(cx - 5 * s, cy - 7 * s), (cx + 7 * s, cy),
                                   (cx - 5 * s, cy + 7 * s)], fill=it['fg'])
                else:
                    text = strip_emoji(it['text']).strip()
                    d.text((x + iw / 2, y + ih / 2), text, font=f_btn,
                           fill=it['fg'], anchor='mm')
            elif kind == 'text':
                focus = self.text_focus and it['id'] == 'custom-text'
                d.rounded_rectangle((x, y, x + iw - 1, y + ih - 1), radius=int(4 * s),
                                    fill=(0, 0, 0, 77),
                                    outline=(255, 215, 0, 140) if focus else (68, 68, 68, 255))
                shown = self.text_buf if focus else it['text']
                d.text((x + 8 * s, y + ih / 2), shown, font=f_input,
                       fill=(255, 215, 0, 255), anchor='lm')
            elif kind == 'select':
                d.rounded_rectangle((x, y, x + iw - 1, y + ih - 1), radius=int(4 * s),
                                    fill=(34, 34, 34, 255), outline=(68, 68, 68, 255))
                label = it['opts'][it['idx']][0]
                d.text((x + 8 * s, y + ih / 2), strip_emoji(label).strip(), font=f_val,
                       fill=(255, 255, 255, 255), anchor='lm')
                d.text((x + iw - 14 * s, y + ih / 2), 'v', font=f_val,
                       fill=(170, 170, 170, 255), anchor='mm')
            elif kind == 'range':
                frac = (it['value'] - it['lo']) / max(1e-6, it['hi'] - it['lo'])
                frac = max(0.0, min(1.0, frac))
                cy = y + ih / 2
                th = (3 if it.get('thin') else 4) * s
                x0, x1 = x + 4 * s, x + iw - 4 * s
                kx = x0 + (x1 - x0) * frac
                d.rounded_rectangle((x0, cy - th / 2, x1, cy + th / 2),
                                    radius=int(th / 2), fill=(74, 74, 74, 255))
                d.rounded_rectangle((x0, cy - th / 2, kx, cy + th / 2),
                                    radius=int(th / 2), fill=(255, 215, 0, 255))
                r = 7 * s
                d.ellipse((kx - r, cy - r, kx + r, cy + r), fill=(255, 215, 0, 255),
                          outline=(255, 255, 255, 70))

        if self.content_h > visible_h + 1:
            bar_h = max(30 * s, (visible_h / self.content_h) * visible_h * s)
            bar_y = int((self.scroll / max(1e-6, self.content_h - visible_h)) * (visible_h * s - bar_h))
            d.rounded_rectangle((w - int(7 * s), bar_y + int(4 * s),
                                 w - int(2 * s), bar_y + bar_h - int(4 * s)),
                                radius=int(2.5 * s), fill=(68, 68, 68, 255))

        top = int(self.scroll * s)
        if top > 0:
            img = img.crop((0, top, w, min(full_h, top + int(visible_h * s))))
        else:
            img = img.crop((0, 0, w, min(full_h, int(visible_h * s))))
        return img

    def visible_height(self):
        a = self.app
        return min(self.content_h, (a.fb_h / a.ui_scale) * 0.85 - 2 * PANEL_PAD)

    def draw(self):
        a = self.app
        s = a.ui_scale
        self._layout()
        vis_h = self.visible_height()
        key = (tuple(sorted((k, str(v)) for k, v in self._values().items())),
               round(self.scroll, 1), self.hover, self.text_focus,
               self.text_buf if self.text_focus else '',
               a.fb_w, a.fb_h, round(s, 2))
        if key != self.key:
            self.key = key
            img = self._build(vis_h)
            if self.tex is not None:
                self.tex.release()
            self.tex = a.make_texture(img)
            if getattr(self, '_shadow_tex', None) is not None:
                self._shadow_tex.release()
            self._shadow_tex = a.make_texture(self._shadow)
        if self.tex is None:
            return
        w, h = self.tex.size
        x = a.fb_w - PANEL_RIGHT * s - w / 2
        y = PANEL_TOP * s + h / 2
        sw, sh = self._shadow_tex.size
        a.draw_quad(self._shadow_tex, x + sw / 2 - w / 2 + 4 * s,
                    y + sh / 2 - h / 2 + 6 * s, sw, sh, alpha=0.55)
        a.draw_quad(self.tex, x, y, w, h)
        self._draw_toggle()

    def _draw_toggle(self):

        a = self.app
        s = a.ui_scale
        r = TOGGLE_SIZE * s / 2
        cx = a.fb_w - TOGGLE_RIGHT * s - r
        cy = TOGGLE_TOP * s + r
        if getattr(self, '_tog_tex', None) is None:
            size = int(TOGGLE_SIZE * s)
            img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.ellipse((0, 0, size - 1, size - 1), fill=(255, 255, 255, 26),
                      outline=(255, 255, 255, 51))
            g = size * 0.5
            for i in range(8):
                ang = i * math.pi / 4
                x0 = g + math.cos(ang) * size * 0.16
                y0 = g + math.sin(ang) * size * 0.16
                x1 = g + math.cos(ang) * size * 0.30
                y1 = g + math.sin(ang) * size * 0.30
                d.line([(x0, y0), (x1, y1)], fill=(255, 255, 255, 235), width=int(3 * s))
            d.ellipse((g - size * 0.19, g - size * 0.19, g + size * 0.19, g + size * 0.19),
                      outline=(255, 255, 255, 235), width=int(3 * s))
            self._tog_tex = a.make_texture(img)
        a.draw_quad(self._tog_tex, cx, cy, TOGGLE_SIZE * s, TOGGLE_SIZE * s)

    def panel_rect(self):
        a = self.app
        s = a.ui_scale
        vis_h = self.visible_height()
        x0 = (a.fb_w - PANEL_RIGHT * s) - PANEL_W * s
        y0 = PANEL_TOP * s
        return x0, y0, x0 + PANEL_W * s, y0 + vis_h * s

    def toggle_rect(self):
        a = self.app
        s = a.ui_scale
        x0 = a.fb_w - TOGGLE_RIGHT * s - TOGGLE_SIZE * s
        y0 = TOGGLE_TOP * s
        return x0, y0, x0 + TOGGLE_SIZE * s, y0 + TOGGLE_SIZE * s

    def hit_item(self, mx, my):
        a = self.app
        s = a.ui_scale
        px0, py0, px1, py1 = self.panel_rect()
        if not (px0 <= mx <= px1 and py0 <= my <= py1):
            return None
        css_x = (mx - px0) / s
        css_y = (my - py0) / s + self.scroll
        for it in self.items:
            if (it['x'] <= css_x <= it['x'] + it['w']
                    and it['y'] <= css_y <= it['y'] + it['h']):
                return it

            if it['kind'] == 'range' and (it['x'] <= css_x <= it['x'] + it['w']
                                          and it['y'] - 6 <= css_y <= it['y'] + it['h'] + 6):
                return it
        return None

    def on_press(self, mx, my):
        it = self.hit_item(mx, my)
        if it is None:
            if self.text_focus:
                self.text_focus = False
                self.key = None
            return False
        self.hover = it['id']
        if it['kind'] == 'range':
            self.drag = it['id']
            self._apply_range(it, mx)
        elif it['kind'] == 'select':
            it['idx'] = (it['idx'] + 1) % len(it['opts'])
            self._apply_select(it['id'], it['idx'])
        elif it['kind'] == 'text':
            self.text_focus = True
            self.text_buf = self.app.state['title']
            self.key = None
        elif it['kind'] == 'btn':
            self._apply_btn(it['id'])
        return True

    def on_release(self):
        self.drag = None

    def on_move(self, mx, my):
        if self.drag is not None:
            it = next((i for i in self.items if i['id'] == self.drag), None)
            if it:
                self._apply_range(it, mx)
            return
        it = self.hit_item(mx, my)
        new_hover = it['id'] if it else None
        if new_hover != self.hover:
            self.hover = new_hover
            self.key = None

    def on_scroll(self, dy, mx, my):
        px0, py0, px1, py1 = self.panel_rect()
        if not (px0 <= mx <= px1 and py0 <= my <= py1):
            return
        max_scroll = max(0.0, self.content_h - self.visible_height())
        self.scroll = min(max_scroll, max(0.0, self.scroll - dy * 30))
        self.key = None

    def _apply_range(self, it, mx):
        a = self.app
        s = a.ui_scale
        px0, _, _, _ = self.panel_rect()
        frac = ((mx - px0) / s - it['x']) / max(1e-6, it['w'])
        frac = max(0.0, min(1.0, frac))
        val = it['lo'] + frac * (it['hi'] - it['lo'])
        rid = it['id']
        if rid == 'volume-slider':
            a.audio.set_volume(val)
        elif rid == 'rot-speed':
            a.rotation_speed = val
        elif rid == 'tree-height':
            a.set_tree_height(round(val / 5) * 5)
        elif rid == 'beat-sense':
            a.beat_sense = max(0.1, val)
        elif rid == 'font-size':
            a.state['font_size'] = round(val * 2) / 2
            a.title_key = None
        elif rid == 'bitrate-slider':
            a.record_bitrate = int(round(val / 5) * 5)
        self.key = None

    def _apply_select(self, sid, idx):
        a = self.app
        if sid == 'bg-select':
            a.set_bg(BG_OPTIONS[idx][1])
        elif sid == 'font-family':
            a.state['font_family'] = FONT_OPTIONS[idx][1]
            a.state['font_label'] = FONT_OPTIONS[idx][0]
            a.state['font_select'] = idx
            a.title_key = None
        elif sid == 'record-quality':
            a.cfg.record_fps = QUALITY_OPTIONS[idx][1]
            a.toast(f'🎬 录制质量 {QUALITY_OPTIONS[idx][1]}fps')
        self.key = None

    def _apply_btn(self, bid):
        a = self.app
        if bid == 'fullscreen':
            a.toggle_fullscreen()
        elif bid == 'demo':
            a.toggle_demo_mode()
        elif bid == 'theme-xmas':
            a.switch_theme('xmas')
        elif bid == 'theme-cny':
            a.switch_theme('cny')
        elif bid == 'btn-play-pause':
            a.audio.toggle()
            a.toast('▶ 播放' if a.audio.playing else '⏸ 暂停')
        elif bid == 'music-input':
            if a.cfg.music and not a.audio.enabled:
                a.audio.load(a.cfg.music)
                a.toast('🎵 音乐已载入')
            else:
                a.toast('用 --music 参数指定 MP3 后点此播放')
        elif bid == 'folder-input':
            folder = a.cfg.photos_dir
            if folder and os.path.isdir(folder):
                a.load_photos(folder)
            else:
                a.toast('用 --photos 参数指定照片目录')
        elif bid == 'btn-toggle-cam':
            a.cam_preview_on = not a.cam_preview_on
        elif bid == 'btn-record':
            a.toggle_record()
        self.key = None

    def on_char(self, ch):
        if not self.text_focus:
            return False
        if ch == '\b':
            self.text_buf = self.text_buf[:-1]
        elif ch.isprintable():
            self.text_buf += ch
        self.app.state['title'] = self.text_buf
        self.app.title_key = None
        self.key = None
        return True

    def on_key(self, key):
        import glfw
        if not self.text_focus:
            return False
        if key == glfw.KEY_BACKSPACE:
            self.text_buf = self.text_buf[:-1]
        elif key == glfw.KEY_ENTER or key == glfw.KEY_ESCAPE:
            self.text_focus = False
        else:
            return True
        self.app.state['title'] = self.text_buf
        self.app.title_key = None
        self.key = None
        return True

class App:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state = dict(
            explosion=0.0, target_explosion=0.0, photo_active=False,
            tree_height=cfg.tree_height, rotation_speed=cfg.rot_speed, style=cfg.theme,
            active_photo=None, demo_mode=False, primary_photo=None,
            shake_intensity=0.0, prev_target_explosion=0.0, flash_decay=0.0,
            photo_wall_active=False, left_hand_openness=0.0, left_hand_detected=False,
            both_open_start=0.0, both_open_miss=0, is_recording=False,
            bg=cfg.bg, title=cfg.title, font_size=cfg.font_size,
        )
        self.photos = []
        self.photo3d = []
        self.base_colors = None
        self.positions = None
        self.tree_rot_y = 0.0
        self.top_rot_y = 0.0
        self.top_y = float(cfg.tree_height)
        self.title_tex = None
        self.hud_tex = None
        self.hint_tex = None
        self.toast_tex = None
        self.cam_tex = None
        self.bg_tex = None
        self.ground_tex = None
        self.hint_key = None
        self.toast_key = None
        self.shot_done = False
        self.tree_height = cfg.tree_height
        self.rotation_speed = cfg.rot_speed
        self.beat_sense = BEAT_SENSE_DEF
        self.ui_visible = True
        self.cam_preview_on = True
        self.cam_pos = np.array(CAM_POS, np.float32)
        self.view = np.eye(4, dtype=np.float32)
        self.proj = np.eye(4, dtype=np.float32)
        self.fullscreen = False

        self._t0 = time.perf_counter()
        self.last_frame_t = 0.0
        self.frame_no = 0
        self.quit = False
        self.wall_by_hold = False
        self.hint_text = ''
        self.hint_show = False
        self.toast_text = ''
        self.toast_until = 0.0
        self.hud_key = None
        self.title_key = None

        self.magic = MagicCanvas(self)
        self.wall = PhotoWall(self)
        self.popup = PhotoPopup(self)
        self.panel = UiPanel(self)
        self.start = StartScreen(self)
        self.record_bitrate = 20

        self.state['font_family'] = 'sans'
        self.state['font_select'] = 0
        self.show_start = getattr(cfg, 'keep_start', False) or not (cfg.screenshot or cfg.selftest)
        self.audio = AudioEngine()
        self.recorder = Recorder(cfg.out_dir)
        self.hand = None
        self.hand_ok = False
        self.pressed_keys = []

    def now(self) -> float:
        return time.perf_counter() - self._t0

    def toast(self, msg: str, sec=2.5):
        self.toast_text = msg
        self.toast_until = self.now() + sec

    def mat4(self, prog, name, m):

        prog[name].value = tuple(np.asarray(m, np.float32).T.flatten().tolist())

    def vec4(self, prog, name, v):
        prog[name].value = tuple(float(x) for x in v)

    def make_texture(self, img: Image.Image):
        import moderngl
        img = img.convert('RGBA')
        tex = self.ctx.texture(img.size, 4, img.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return tex

    def init_window(self):
        import glfw
        if not glfw.init():
            raise RuntimeError('glfw 初始化失败')
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(self.cfg.width, self.cfg.height,
                                         '圣诞树 2.0', None, None)
        if not self.window:
            raise RuntimeError('创建窗口失败')
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        glfw.set_key_callback(self.window, self.on_key)
        glfw.set_mouse_button_callback(self.window, self.on_mouse_button)
        glfw.set_framebuffer_size_callback(self.window, self.on_resize)
        glfw.set_char_callback(self.window, self.on_char)
        glfw.set_scroll_callback(self.window, self.on_scroll)
        self.fb_w, self.fb_h = glfw.get_framebuffer_size(self.window)
        self.win_w, self.win_h = glfw.get_window_size(self.window)

        self.ui_scale = max(1.0, self.fb_w / max(1, self.win_w))

    def init_gl(self):
        import moderngl
        self.ctx = moderngl.create_context(require=330)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        try:
            self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        except Exception:
            pass
        self.prog_particle = self.ctx.program(vertex_shader=VS_PARTICLE, fragment_shader=FS_PARTICLE)
        self.prog_point = self.ctx.program(vertex_shader=VS_POINT, fragment_shader=FS_POINT)
        self.prog_solid = self.ctx.program(vertex_shader=VS_SOLID, fragment_shader=FS_SOLID)
        self.prog_tex3d = self.ctx.program(vertex_shader=VS_TEX3D, fragment_shader=FS_TEX3D)
        self.prog_overlay = self.ctx.program(vertex_shader=VS_OVERLAY, fragment_shader=FS_OVERLAY)

        quad = np.array([[-0.5, -0.5, 0.0, 0.0], [0.5, -0.5, 1.0, 0.0],
                         [0.5, 0.5, 1.0, 1.0], [-0.5, 0.5, 0.0, 1.0]], np.float32)
        idx = np.array([0, 1, 2, 0, 2, 3], np.uint32)
        self.quad_vbo = self.ctx.buffer(quad.tobytes())
        self.quad_ibo = self.ctx.buffer(idx.tobytes())
        self.vao_quad = self.ctx.vertex_array(self.prog_overlay, [(self.quad_vbo, '2f 2f', 'aPos', 'aUV')],
                                               index_buffer=self.quad_ibo)
        self.vao_quad3 = self.ctx.vertex_array(self.prog_tex3d, [(self.quad_vbo, '2f 2f', 'aPos', 'aUV')],
                                               index_buffer=self.quad_ibo)

        self.proj = perspective(FOV, self.fb_w / self.fb_h)

    def init_scene(self):
        self.view = look_at(self.cam_pos)
        self.mesh_star = self.build_mesh(*geom_star())
        sph = geom_sphere(3.5, 32, 32)
        self.mesh_lantern_sphere = self.build_mesh(*sph)
        self.mesh_lantern_cap = self.build_mesh(*geom_cylinder(2.0, 2.0, 0.5, 32))
        self.mesh_lantern_tassel = self.build_mesh(*geom_cylinder(0.2, 0.2, 8.0, 8))
        ring = geom_ring(0.5, 1.5, 64)
        self.mesh_ring = self.build_mesh(*ring)
        self.create_particles()
        self.create_top_object()
        self.create_snow()
        self.create_ground_glow()
        self.create_shockwave()
        self.create_embers()
        self.build_bg_texture()
        self.build_cursor_texture()
        if self.cfg.photos_dir:
            self.load_photos(self.cfg.photos_dir)
        if self.cfg.music:
            if self.audio.load(self.cfg.music):
                self.toast('🎵 音乐律动已启动')
        if not self.cfg.no_hand:
            self.hand = HandTracker(self.cfg.model_path)
            self.hand_ok = self.hand.start()
            if self.hand_ok:
                self.toast('手势识别已就绪 ✨')
            else:
                self.toast('手势不可用，已切换键盘/鼠标模式')

    def build_mesh(self, verts, idx):
        vbo = self.ctx.buffer(np.asarray(verts, np.float32).tobytes())
        ibo = self.ctx.buffer(np.asarray(idx, np.uint32).tobytes())
        vao = self.ctx.vertex_array(self.prog_solid, [(vbo, '3f', 'aPosition')], index_buffer=ibo)
        return {'vao': vao, 'vbo': vbo, 'ibo': ibo, 'count': len(idx)}

    def create_particles(self):
        for k in ('vao_particle', 'vbo_pos', 'vbo_sphere', 'vbo_color', 'vbo_size', 'vbo_type'):
            obj = getattr(self, k, None)
            if obj is not None:
                obj.release()
        count = PARTICLE_COUNT
        h = self.tree_height
        style = self.state['style']
        positions = np.zeros((count, 3), np.float32)
        sphere = np.zeros((count, 3), np.float32)
        colors = np.zeros((count, 3), np.float32)
        sizes = np.zeros((count, 1), np.float32)
        types = np.zeros((count, 1), np.float32)

        for i in range(count):
            y = (i / count) * h
            r_base = (1 - y / h) * (h * 0.4)
            angle = i * 0.2
            r = r_base * math.sqrt(random.random())
            positions[i] = (math.cos(angle) * r, y - 10.0, math.sin(angle) * r)

            spiral_angle = angle + (y / h) * 3.0 + random.random() * 0.8
            spiral_r = 30 + random.random() * 45 + (y / h) * 15
            spiral_y = (random.random() - 0.3) * 50 + y * 0.3
            sphere[i] = (math.cos(spiral_angle) * spiral_r, spiral_y, math.sin(spiral_angle) * spiral_r)

            rnd = random.random()
            if style == 'cny':
                if rnd > 0.95:
                    t, s, col = 2, 4.0, 0xffd700
                elif rnd > 0.85:
                    t, s, col = 1, 5.0, 0xff0000
                else:
                    t, s, col = 0, 1.5, (0xffcc00 if random.random() > 0.5 else 0xffaa00)
            else:
                if rnd > 0.96:
                    t, s, col = 2, 4.0, 0xffaa00
                elif rnd > 0.92:
                    t, s, col = 1, 3.0, (0xff0000 if random.random() > 0.5 else 0x00aaff)
                else:
                    t, s, col = 0, 1.5, 0x228b22
            colors[i] = hex_rgb(col)
            sizes[i, 0] = s
            types[i, 0] = t

        self.positions = positions
        self.base_colors = colors.copy()
        self.vbo_pos = self.ctx.buffer(positions.tobytes())
        self.vbo_sphere = self.ctx.buffer(sphere.tobytes())
        self.vbo_color = self.ctx.buffer(colors.tobytes())
        self.vbo_size = self.ctx.buffer(sizes.tobytes())
        self.vbo_type = self.ctx.buffer(types.tobytes())
        self.vao_particle = self.ctx.vertex_array(self.prog_particle, [
            (self.vbo_pos, '3f', 'aPosition'),
            (self.vbo_sphere, '3f', 'aSpherePos'),
            (self.vbo_color, '3f', 'aColor'),
            (self.vbo_size, '1f', 'aSize'),
            (self.vbo_type, '1f', 'aType'),
        ])
        self.sphere_attr = sphere
        if self.state['primary_photo'] is not None:
            self.apply_photo_colors_to_particles(self.state['primary_photo'])

    def create_top_object(self):
        self.top_meshes = []
        if self.state['style'] == 'xmas':
            self.top_meshes.append(dict(mesh=self.mesh_star, local=np.eye(4, dtype=np.float32),
                                        color=(1.0, 0.86, 0.0, 1.0), parent='y'))
        else:
            def scl(sx, sy, sz):
                m = np.eye(4, dtype=np.float32)
                m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
                return m

            def trans(x, y, z):
                m = np.eye(4, dtype=np.float32)
                m[0, 3], m[1, 3], m[2, 3] = x, y, z
                return m

            def rotz(a):
                m = np.eye(4, dtype=np.float32)
                c, s = math.cos(a), math.sin(a)
                m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
                return m

            self.top_meshes.append(dict(mesh=self.mesh_lantern_sphere, local=scl(1.0, 0.8, 1.0),
                                        color=(1.0, 0.0, 0.0, 1.0)))
            for y in (2.6, -2.6):
                self.top_meshes.append(dict(mesh=self.mesh_lantern_cap, local=trans(0, y, 0),
                                            color=(1.0, 0.84, 0.0, 1.0)))
            for x, a in ((0, 0.0), (1, 0.2), (-1, -0.2)):
                self.top_meshes.append(dict(mesh=self.mesh_lantern_tassel,
                                            local=trans(x, -6, 0) @ rotz(a),
                                            color=(1.0, 0.2, 0.0, 1.0)))

    def create_snow(self):
        for k in ('snow_vao', 'vbo_snow_pos', 'vbo_snow_col', 'vbo_snow_size'):
            obj = getattr(self, k, None)
            if obj is not None:
                obj.release()
        n = 1000
        pos = np.zeros((n, 3), np.float32)
        pos[:, 0] = (np.random.rand(n) - 0.5) * 200
        pos[:, 1] = np.random.rand(n) * 150
        pos[:, 2] = (np.random.rand(n) - 0.5) * 200
        col = np.tile(np.array([1.0, 1.0, 1.0], np.float32), (n, 1))
        size = np.full((n, 1), 0.6, np.float32)
        self.snow_pos = pos
        self.vbo_snow_pos = self.ctx.buffer(pos.tobytes())
        self.vbo_snow_col = self.ctx.buffer(col.tobytes())
        self.vbo_snow_size = self.ctx.buffer(size.tobytes())
        self.snow_vao = self.ctx.vertex_array(self.prog_point, [
            (self.vbo_snow_pos, '3f', 'aPosition'),
            (self.vbo_snow_col, '3f', 'aColor'),
            (self.vbo_snow_size, '1f', 'aSize'),
        ])

    def create_ground_glow(self):
        old = getattr(self, 'ground_tex', None)
        if old is not None:
            old.release()
        cvs = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
        px = cvs.load()
        cx = cy = 256.0
        if self.state['style'] == 'xmas':
            stops = [(0.0, (255, 215, 0, 0.35)), (0.25, (34, 139, 34, 0.18)),
                     (0.6, (0, 100, 0, 0.06)), (1.0, (0, 0, 0, 0))]
        else:
            stops = [(0.0, (255, 50, 0, 0.35)), (0.25, (255, 215, 0, 0.18)),
                     (0.6, (200, 0, 0, 0.06)), (1.0, (0, 0, 0, 0))]
        arr = np.zeros((512, 512, 4), np.float32)
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / 256.0
        d = np.clip(d, 0, 1)
        for i in range(len(stops) - 1):
            p0, c0 = stops[i]
            p1, c1 = stops[i + 1]
            mask = (d >= p0) & (d <= p1)
            t = ((d - p0) / max(p1 - p0, 1e-6))[mask][:, None]
            arr[mask] = np.array(c0, np.float32) * (1 - t) + np.array(c1, np.float32) * t
        img = Image.fromarray((arr[:, :, :3]).astype(np.uint8), 'RGB')
        alpha = Image.fromarray((arr[:, :, 3] * 255).astype(np.uint8), 'L')
        img = img.convert('RGBA')
        img.putalpha(alpha)
        self.ground_tex = self.make_texture(img)
        self.ground_model = self.mat_translate_rotx(180.0, -11.0)

    def mat_translate_rotx(self, size, y):
        m = np.eye(4, dtype=np.float32)
        c, s = math.cos(-math.pi / 2), math.sin(-math.pi / 2)

        m[0, 0] = size
        m[1, 1] = c * size
        m[1, 2] = -s * size
        m[2, 1] = s * size
        m[2, 2] = c * size
        m[1, 3] = y
        return m

    def create_shockwave(self):
        self.shock_color = (1.0, 0.84, 0.0, 1.0) if self.state['style'] == 'xmas' else (1.0, 0.27, 0.0, 1.0)
        self.shock_model = self.mat_translate_rotx(1.0, -5.0)

    def create_embers(self):
        n = 200
        h = self.tree_height
        pos = np.zeros((n, 3), np.float32)
        vel = np.zeros((n, 3), np.float32)
        for i in range(n):
            y = random.random() * h
            r_max = (1 - y / h) * (h * 0.4)
            a = random.random() * math.pi * 2
            r = random.random() * r_max
            pos[i] = (math.cos(a) * r, y - 10.0, math.sin(a) * r)
            vel[i] = ((random.random() - 0.5) * 0.02,
                      0.03 + random.random() * 0.06,
                      (random.random() - 0.5) * 0.02)
        self.ember_pos, self.ember_vel = pos, vel
        col = np.tile(np.array(hex_rgb(0xffaa00 if self.state['style'] == 'xmas' else 0xff3300), np.float32), (n, 1))
        size = np.full((n, 1), 1.5, np.float32)
        for k in ('ember_vao', 'vbo_ember_pos', 'vbo_ember_col', 'vbo_ember_size'):
            obj = getattr(self, k, None)
            if obj is not None:
                obj.release()
        self.vbo_ember_pos = self.ctx.buffer(pos.tobytes())
        self.vbo_ember_col = self.ctx.buffer(col.tobytes())
        self.vbo_ember_size = self.ctx.buffer(size.tobytes())
        self.ember_vao = self.ctx.vertex_array(self.prog_point, [
            (self.vbo_ember_pos, '3f', 'aPosition'),
            (self.vbo_ember_col, '3f', 'aColor'),
            (self.vbo_ember_size, '1f', 'aSize'),
        ])

    def build_bg_texture(self):
        old = getattr(self, 'bg_tex', None)
        if old is not None:
            old.release()
        img = radial_bg(self.state['bg'], 512, 512)
        self.bg_tex = self.make_texture(img)

    def load_photos(self, folder: str):
        exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.heic')
        files = []
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(exts):
                    files.append(os.path.join(folder, f))
        self.photos = []
        for p in files[:30]:
            try:
                img = Image.open(p).convert('RGB')
                self.photos.append(img)
            except Exception as e:
                print(f'[photo] 跳过 {p}: {e}')
        if not self.photos:
            print(f'[photo] {folder} 里没找到图片')
            return
        self.update_photos()

    def update_photos(self):
        for ph in self.photo3d:
            ph['tex'].release()
        self.photo3d = []
        if not self.photos:
            return
        primary = self.photos[0]
        self.state['primary_photo'] = primary
        self.apply_photo_colors_to_particles(primary)
        ring = (0xff, 0xd7, 0x00) if self.state['style'] == 'cny' else (255, 255, 255)
        h = self.tree_height
        for img in self.photos:
            tex = self.make_texture(circle_photo(img, 256, ring))
            y = random.random() * (h * 0.8)
            r = (1 - y / h) * (h * 0.4) + 2
            a = random.random() * math.pi * 2
            origin = np.array([math.cos(a) * r, y - 10.0, math.sin(a) * r], np.float32)
            d = origin / (np.linalg.norm(origin) + 1e-6) * (40 + random.random() * 30)
            d[1] += 20
            self.photo3d.append({'tex': tex, 'origin': origin, 'explode': d.astype(np.float32),
                                 'roll': random.random() * 6.28})
        self.wall.build(self.photos)
        self.toast(f'已挂载 {len(self.photos)} 张照片，粒子已着色')

    def apply_photo_colors_to_particles(self, img: Image.Image):
        if self.positions is None or img is None:
            return
        thumb = np.asarray(img.convert('RGB').resize((300, 300), Image.LANCZOS), np.float32) / 255.0
        h = float(self.tree_height)
        p = self.positions
        ny = np.clip((p[:, 1] + 10.0) / h, 0, 1)
        py = np.floor(ny * 299).astype(np.int32)
        ang = np.arctan2(p[:, 2], p[:, 0])
        nx = np.clip((ang + math.pi) / (2 * math.pi) * 299, 0, 299).astype(np.int32)
        sampled = thumb[py, nx]
        colors = self.base_colors * 0.55 + sampled * 0.45
        self.vbo_color.write(np.ascontiguousarray(colors, np.float32).tobytes())

    def switch_theme(self, kind: str):
        self.state['style'] = kind
        if self.state['photo_wall_active']:
            self.deactivate_photo_wall()
        if kind == 'xmas':
            self.state['title'] = 'Merry Christmas'
            self.state['bg'] = 'black'
            self.state['font_size'] = 5.0
            self.state['font_family'] = 'script'
            self.state['font_select'] = 0
        else:
            self.state['title'] = '新春快乐 万事如意'
            self.state['bg'] = 'china'
            self.state['font_size'] = 5.0
            self.state['font_family'] = 'brush'
            self.state['font_select'] = 1
        self.state['primary_photo'] = None
        self.create_particles()
        self.create_top_object()
        self.create_ground_glow()
        self.create_shockwave()
        self.create_embers()
        self.build_bg_texture()
        if self.photos:
            self.update_photos()
        self.title_key = None
        self.hud_key = None
        self.toast('🎄 圣诞主题' if kind == 'xmas' else '🧧 新春主题')

    def set_bg(self, name):
        if name not in BACKGROUNDS:
            return
        self.state['bg'] = name
        self.build_bg_texture()
        self.hud_key = None
        self.panel.key = None

    def cycle_bg(self):
        order = ['black', 'deep', 'warm', 'aurora', 'china']
        i = order.index(self.state['bg']) if self.state['bg'] in order else 0
        self.state['bg'] = order[(i + 1) % len(order)]
        self.build_bg_texture()
        self.hud_key = None

    def activate_photo_wall(self, via_hold=False):
        if self.state['photo_wall_active'] or not self.photos:
            return
        self.wall_by_hold = via_hold
        self.state['photo_wall_active'] = True
        if self.state['photo_active']:
            self.hide_photo_3d()
        self.wall.activate(self.now())

    def deactivate_photo_wall(self):
        if not self.state['photo_wall_active']:
            return
        self.state['photo_wall_active'] = False
        self.wall.deactivate(self.now())

    def show_photo_3d(self, img=None):
        if self.state['active_photo'] is not None:
            return
        if not self.photos:
            return
        img = img or random.choice(self.photos)
        self.state['active_photo'] = img
        self.popup.show(img)
        self.state['flash_decay'] = 1.5

    def hide_photo_3d(self):
        if self.state['active_photo'] is None:
            return
        self.state['active_photo'] = None
        self.popup.hide()

    @staticmethod
    def is_user_right_hand(side):
        return side == 'Left'

    @staticmethod
    def is_user_left_hand(side):
        return side == 'Right'

    @staticmethod
    def finger_extended(lm, tip, pip, mcp):
        d_tip = math.hypot(lm[tip][0] - lm[mcp][0], lm[tip][1] - lm[mcp][1])
        d_pip = math.hypot(lm[pip][0] - lm[mcp][0], lm[pip][1] - lm[mcp][1])
        return d_tip > d_pip * 0.85

    @staticmethod
    def is_hand_pinching(lm):
        return math.hypot(lm[4][0] - lm[8][0], lm[4][1] - lm[8][1]) < PINCH_DRAW

    @staticmethod
    def hand_openness(lm):
        return math.hypot(lm[4][0] - lm[20][0], lm[4][1] - lm[20][1])

    def is_hand_open_for_wall(self, h):
        lm = h['lm']
        if self.is_hand_pinching(lm):
            return False
        if h['gesture'] == 'Closed_Fist' and h['score'] >= 0.45:
            return False
        if h['gesture'] == 'Open_Palm' and h['score'] >= 0.5:
            return True
        if self.hand_openness(lm) < 0.22:
            return False
        return (self.finger_extended(lm, 8, 6, 5)
                and self.finger_extended(lm, 12, 10, 9)
                and self.finger_extended(lm, 16, 14, 13))

    @staticmethod
    def is_pen_up(h):
        return h['gesture'] == 'Pointing_Up' and h['score'] >= 0.35

    def handle_normal_mode(self, hands):
        st = self.state
        any_pinching = any(self.is_hand_pinching(h['lm']) for h in hands)
        user_right = next((h for h in hands if self.is_user_right_hand(h['side'])), None)
        user_left = next((h for h in hands if self.is_user_left_hand(h['side'])), None)
        both_open = (not any_pinching and user_right is not None and user_left is not None
                     and self.is_hand_open_for_wall(user_right)
                     and self.is_hand_open_for_wall(user_left))
        now_ms = self.now() * 1000.0

        if both_open:
            st['both_open_miss'] = 0
            if not st['both_open_start']:
                st['both_open_start'] = now_ms
            both_palm = (user_right['gesture'] == 'Open_Palm' and user_left['gesture'] == 'Open_Palm'
                         and user_right['score'] >= 0.5 and user_left['score'] >= 0.5)
            hold = 60.0 if both_palm else 100.0
            if now_ms - st['both_open_start'] >= hold and not st['photo_wall_active'] and self.photos:
                self.activate_photo_wall()
        else:
            st['both_open_miss'] += 1
            if st['both_open_miss'] > 5:
                st['both_open_start'] = 0.0
            if st['photo_wall_active'] and st['both_open_miss'] > 2:
                self.deactivate_photo_wall()

        if user_right is not None:
            open_amt = self.hand_openness(user_right['lm'])
            st['left_hand_detected'] = True
            st['left_hand_openness'] = open_amt
            st['target_explosion'] = clamp((open_amt - 0.15) * 4, 0, 1)
            if (not st['photo_wall_active'] and st['target_explosion'] > 0.3
                    and st['prev_target_explosion'] < 0.1):
                st['shake_intensity'] = 1.0
            st['prev_target_explosion'] = st['target_explosion']
        else:
            st['left_hand_detected'] = False
            st['left_hand_openness'] = 0.0
            st['target_explosion'] = 0.0
            st['prev_target_explosion'] = 0.0

        if not any_pinching and not st['photo_wall_active']:
            if st['photo_active']:
                self.hide_photo_3d()
                st['photo_active'] = False
        elif not st['photo_wall_active']:
            pinching = next((h for h in hands if self.is_hand_pinching(h['lm'])), None)
            if pinching is not None:
                lm = pinching['lm']
                dist = math.hypot(lm[4][0] - lm[8][0], lm[4][1] - lm[8][1])
                if dist < PINCH_ON:
                    if not st['photo_active'] and self.photos:
                        self.show_photo_3d()
                        st['photo_active'] = True
                elif dist > PINCH_OFF:
                    if st['photo_active']:
                        self.hide_photo_3d()
                        st['photo_active'] = False
            elif st['photo_active']:
                self.hide_photo_3d()
                st['photo_active'] = False

        left_only = (user_left is not None and self.is_hand_open_for_wall(user_left) and not both_open)
        if left_only:
            self.magic.enter_miss = 0
            if not self.magic.enter_hold_start:
                self.magic.enter_hold_start = now_ms
            pct = min((now_ms - self.magic.enter_hold_start) / ENTER_HOLD_MS, 1.0)
            self.hint_text = ('🎨 松手进入画布！' if pct >= 0.9
                              else f'🎨 继续保持... {int(round(pct * 100))}%')
            self.hint_show = True
            if pct >= 1.0:
                self.hint_show = False
                self.magic.enter_hold_start = 0.0
                self.enter_canvas()
        else:
            self.magic.enter_miss += 1
            if self.magic.enter_miss > 6:
                self.magic.enter_hold_start = 0.0
                self.hint_show = False

    def enter_canvas(self):
        self.magic.enter()
        if self.state['photo_wall_active']:
            self.deactivate_photo_wall()

    def handle_canvas_mode(self, hands):
        m = self.magic
        now_ms = self.now() * 1000.0
        user_left = next((h for h in hands if self.is_user_left_hand(h['side'])), None)
        user_right = next((h for h in hands if self.is_user_right_hand(h['side'])), None)

        left_open = user_left is not None and self.is_hand_open_for_wall(user_left)
        if left_open:
            m.exit_miss = 0
            if not m.exit_hold_start:
                m.exit_hold_start = now_ms
            pct = min((now_ms - m.exit_hold_start) / EXIT_HOLD_MS, 1.0)
            m.hint_text = ('✋ 松手退出！' if pct >= 0.9
                           else f'✋ 保持... {int(round(pct * 100))}%  | 🤏 捏合写字 ☝️ 抬笔')
            m.hint_show = True
            if pct >= 1.0:
                m.exit(True)
                return
        else:
            m.exit_miss += 1
            if m.exit_miss > 6:
                m.exit_hold_start = 0.0
                m.hint_text = '✋ 左手张开 1.2s 退出 | 🤏 捏合写字 ☝️ 食指向上抬笔'

        draw_hand = user_right if user_right is not None else (user_left if (user_left and not left_open) else None)
        if draw_hand is not None:
            m.pen_lost_frames = 0
            lm = draw_hand['lm']
            x = (1.0 - lm[8][0]) * self.fb_w
            y = lm[8][1] * self.fb_h
            m.pen_to(x, y)
            if self.is_hand_pinching(lm):
                m.start_stroke()
                m.add_point(m.pen_x, m.pen_y)
            elif self.is_pen_up(draw_hand):
                m.end_stroke()
        else:
            m.pen_lost_frames += 1
            if m.pen_lost_frames > 5:
                m.end_stroke()
                m.pen_x = -1.0
                m.pen_y = -1.0

    def process_hand_results(self, hands):
        if self.magic.active:
            self.handle_canvas_mode(hands)
        else:
            self.handle_normal_mode(hands)

    def handle_virtual(self):
        import glfw
        st = self.state
        w = self.window

        if glfw.get_key(w, glfw.KEY_X) == glfw.PRESS:
            st['target_explosion'] = min(1.0, st['target_explosion'] + 0.05)
            if st['target_explosion'] > 0.3 and st['prev_target_explosion'] < 0.1:
                st['shake_intensity'] = 1.0
        else:
            st['target_explosion'] = max(0.0, st['target_explosion'] - 0.06)
        st['prev_target_explosion'] = st['target_explosion']

        if self.magic.active:

            if not glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT):
                self.magic.end_stroke()
            if glfw.get_key(w, glfw.KEY_L) == glfw.PRESS:
                if not self.magic.exit_hold_start:
                    self.magic.exit_hold_start = self.now() * 1000.0
                pct = (self.now() * 1000.0 - self.magic.exit_hold_start) / EXIT_HOLD_MS
                self.magic.hint_text = ('✋ 松手退出！' if pct >= 0.9
                                        else f'✋ 保持... {int(round(min(pct, 1) * 100))}%')
                if pct >= 1.0:
                    self.magic.exit(True)
            else:
                self.magic.exit_hold_start = 0.0
            return

        if glfw.get_key(w, glfw.KEY_N) == glfw.PRESS:
            st['both_open_miss'] = 0
            if not st['both_open_start']:
                st['both_open_start'] = self.now() * 1000.0
            if self.now() * 1000.0 - st['both_open_start'] >= 100 and not st['photo_wall_active']:
                self.activate_photo_wall(via_hold=True)
        else:
            st['both_open_miss'] += 1
            if st['both_open_miss'] > 2 and st['photo_wall_active'] and self.wall_by_hold:
                self.deactivate_photo_wall()
                self.wall_by_hold = False
            if st['both_open_miss'] > 5:
                st['both_open_start'] = 0.0

        if glfw.get_key(w, glfw.KEY_L) == glfw.PRESS:
            if not self.magic.enter_hold_start:
                self.magic.enter_hold_start = self.now() * 1000.0
            pct = min((self.now() * 1000.0 - self.magic.enter_hold_start) / ENTER_HOLD_MS, 1.0)
            self.hint_text = (f'🎨 继续保持... {int(round(pct * 100))}%')
            self.hint_show = True
            if pct >= 1.0:
                self.hint_show = False
                self.magic.enter_hold_start = 0.0
                self.enter_canvas()
        else:
            self.magic.enter_hold_start = 0.0
            self.hint_show = False

    def on_mouse_button(self, window, button, action, mods):
        import glfw
        if button != glfw.MOUSE_BUTTON_LEFT:
            if action == glfw.PRESS and self.magic.active:
                self.magic.end_stroke()
            return
        mx, my = self.mouse_px()

        if self.start.active:
            if action == glfw.PRESS and self.start.hit(mx, my):
                self.start.active = False
                self.show_start = False
                self.title_key = None
            return

        if action == glfw.RELEASE:
            self.panel.on_release()
            if self.magic.active:
                self.magic.end_stroke()
            return

        tx0, ty0, tx1, ty1 = self.panel.toggle_rect()
        if tx0 <= mx <= tx1 and ty0 <= my <= ty1:
            self.panel.hidden = not self.panel.hidden
            self.panel.key = None
            return

        if not self.panel.hidden and not self.state['demo_mode']:
            if self.panel.on_press(mx, my):
                return

        if not self.magic.active:
            return
        self.magic.start_stroke()
        self.magic.pen_to(mx, my)
        self.magic.add_point(self.magic.pen_x, self.magic.pen_y)

    def on_char(self, window, codepoint):
        try:
            ch = chr(codepoint)
        except Exception:
            return
        self.panel.on_char(ch)

    def on_scroll(self, window, dx, dy):
        if self.start.active:
            return
        mx, my = self.mouse_px()
        self.panel.on_scroll(dy, mx, my)

    def mouse_px(self):
        import glfw
        x, y = glfw.get_cursor_pos(self.window)
        sx = self.fb_w / max(1, self.win_w)
        sy = self.fb_h / max(1, self.win_h)
        return x * sx, y * sy

    def on_key(self, window, key, scancode, action, mods):
        import glfw
        if action != glfw.PRESS:
            return
        if self.start.active:
            if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER, glfw.KEY_SPACE):
                self.start.active = False
                self.show_start = False
                self.title_key = None
            return
        if self.panel.on_key(key):
            return
        st = self.state
        if key == glfw.KEY_ESCAPE:
            if self.magic.active:
                self.magic.exit(False)
            elif st['demo_mode']:
                self.toggle_demo_mode()
            else:
                self.quit = True
        elif key == glfw.KEY_D:
            self.toggle_demo_mode()
        elif key == glfw.KEY_P:
            if st['photo_wall_active']:
                self.deactivate_photo_wall()
            elif self.photos:
                self.activate_photo_wall()
        elif key == glfw.KEY_M:
            if self.magic.active:
                self.magic.exit(True)
            else:
                self.enter_canvas()
        elif key == glfw.KEY_C and self.magic.active:
            self.magic._clear()
            self.magic.strokes = []
            self.magic.current_stroke = []
            self.toast('🗑️ 画布已清空')
        elif key == glfw.KEY_R:
            self.toggle_record()
        elif key == glfw.KEY_F:
            self.toggle_fullscreen()
        elif key == glfw.KEY_SPACE:
            self.audio.toggle()
            self.toast('▶ 播放' if self.audio.playing else '⏸ 暂停')
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            self.audio.set_volume(self.audio.volume + 0.1)
            self.toast(f'🔊 音量 {int(self.audio.volume * 100)}%')
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            self.audio.set_volume(self.audio.volume - 0.1)
            self.toast(f'🔊 音量 {int(self.audio.volume * 100)}%')
        elif key == glfw.KEY_K:
            if self.state['active_photo'] is None:
                self.show_photo_3d()
                st['photo_active'] = True
            else:
                self.hide_photo_3d()
                st['photo_active'] = False
        elif key == glfw.KEY_T:
            self.switch_theme('cny' if st['style'] == 'xmas' else 'xmas')
        elif key == glfw.KEY_B:
            self.cycle_bg()
        elif key == glfw.KEY_V:
            self.cam_preview_on = not self.cam_preview_on
        elif key == glfw.KEY_G:
            self.panel.hidden = not self.panel.hidden
            self.panel.key = None
        elif key == glfw.KEY_LEFT_BRACKET:
            self.set_tree_height(self.tree_height - 5)
        elif key == glfw.KEY_RIGHT_BRACKET:
            self.set_tree_height(self.tree_height + 5)
        elif key == glfw.KEY_COMMA:
            self.rotation_speed = max(0.0, self.rotation_speed - 0.001)
            self.hud_key = None
        elif key == glfw.KEY_PERIOD:
            self.rotation_speed = min(0.02, self.rotation_speed + 0.001)
            self.hud_key = None
        elif key == glfw.KEY_UP:
            self.beat_sense = min(3.0, self.beat_sense + 0.1)
            self.hud_key = None
        elif key == glfw.KEY_DOWN:
            self.beat_sense = max(0.1, self.beat_sense - 0.1)
            self.hud_key = None
        elif key == glfw.KEY_I and self.cfg.photos_dir:
            self.load_photos(self.cfg.photos_dir)

    def set_tree_height(self, h):
        h = int(clamp(h, 40, 100))
        if h == self.tree_height:
            return
        self.tree_height = h
        self.state['tree_height'] = h
        self.create_particles()
        self.create_shockwave()
        self.create_embers()
        if self.photos:
            self.update_photos()
        self.hud_key = None
        self.toast(f'🌲 树高 {h}')

    def toggle_demo_mode(self):
        self.state['demo_mode'] = not self.state['demo_mode']
        self.ui_visible = not self.state['demo_mode']
        if self.state['demo_mode']:
            self.panel.hidden = True
        self.panel.key = None
        self.title_key = None

    def toggle_fullscreen(self):
        import glfw
        mon = glfw.get_primary_monitor()
        if not self.fullscreen:
            self.win_x, self.win_y = glfw.get_window_pos(self.window)
            self.win_w, self.win_h = glfw.get_window_size(self.window)
            mode = glfw.get_video_mode(mon)
            glfw.set_window_monitor(self.window, mon, 0, 0, mode.size[0], mode.size[1], mode.refresh_rate)
        else:
            glfw.set_window_monitor(self.window, None, self.win_x, self.win_y, self.win_w, self.win_h, 0)
        self.fullscreen = not self.fullscreen
        self.on_resize(self.window, *glfw.get_framebuffer_size(self.window))

    def on_resize(self, window, w, h):
        import glfw
        self.fb_w, self.fb_h = w, h
        self.win_w, self.win_h = glfw.get_window_size(self.window)

        self.ui_scale = max(1.0, self.fb_w / max(1, self.win_w))
        self.proj = perspective(FOV, self.fb_w / self.fb_h)
        self.ground_model = self.mat_translate_rotx(180.0, -11.0)
        self.shock_model = self.mat_translate_rotx(1.0, -5.0)
        self.magic._ensure()
        if self.photos:
            self.wall.build(self.photos)
        self.title_key = None
        self.hud_key = None

    def toggle_record(self):
        if self.recorder.active:
            path = self.recorder.stop()
            self.state['is_recording'] = False
            self.toast(f'✅ 录制已保存：{os.path.basename(path or "")}', 4.0)
        else:
            fps = getattr(self.cfg, 'record_fps', 60)
            if self.recorder.start(self.fb_w, self.fb_h, fps):
                self.state['is_recording'] = True
                self.toast('🔴 录制开始 — 按 R 停止')
        self.hud_key = None

    def draw_quad(self, tex, cx, cy, w, h, rot=0.0, alpha=1.0, tint=(1, 1, 1),
                  uv=(0, 0, 1, 1), additive=False, use_tex=True):
        import moderngl
        ctx = self.ctx
        prog = self.prog_overlay
        ctx.enable(moderngl.BLEND)
        if additive:
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        else:
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.mat4(prog, 'uProj', ortho_px(self.fb_w, self.fb_h))
        prog['uCenter'].value = (float(cx), float(cy))
        prog['uSize'].value = (float(w), float(h))
        prog['uRot'].value = float(math.radians(rot))
        prog['uUV'].value = tuple(float(x) for x in uv)
        prog['uTint'].value = (float(tint[0]), float(tint[1]), float(tint[2]), 1.0)
        prog['uAlpha'].value = float(alpha)
        prog['uUseTex'].value = 1 if (use_tex and tex is not None) else 0
        if tex is not None:
            tex.use(0)
            prog['uTex'].value = 0
        self.vao_quad.render()

    def draw_textured3d(self, tex, model, alpha=1.0):
        prog = self.prog_tex3d
        self.mat4(prog, 'uModelView', self.view @ model)
        self.mat4(prog, 'uProjection', self.proj)
        prog['uTint'].value = (1.0, 1.0, 1.0, float(alpha))
        tex.use(0)
        prog['uTex'].value = 0
        self.vao_quad3.render()

    def draw_solid(self, mesh, model, color):
        prog = self.prog_solid
        self.mat4(prog, 'uModelView', self.view @ model)
        self.mat4(prog, 'uProjection', self.proj)
        prog['uColor'].value = color
        mesh['vao'].render()

    def draw_points(self, vao, count, opacity=1.0):
        import moderngl
        prog = self.prog_point
        self.mat4(prog, 'uModelView', self.view)
        self.mat4(prog, 'uProjection', self.proj)
        prog['uOpacity'].value = float(opacity)
        prog['uFogDensity'].value = FOG_DENSITY
        vao.render(moderngl.POINTS, vertices=count)

    def frame(self):
        ctx = self.ctx
        st = self.state
        t = self.now()
        dt = min(t - self.last_frame_t, 0.05)
        self.last_frame_t = t

        if self.show_start and self.start.active:
            import moderngl as _m
            ctx.viewport = (0, 0, self.fb_w, self.fb_h)
            ctx.disable(_m.DEPTH_TEST)
            ctx.disable(_m.BLEND)
            self.start.draw()
            if self.recorder.active:
                self.recorder.push(self.read_pixels())
            if self.cfg.screenshot and not self.shot_done and t >= self.cfg.shot_time:
                self.save_screenshot(self.cfg.screenshot)
                self.shot_done = True
                if self.cfg.selftest:
                    self.quit = True
            self.last_frame_t = t
            self.frame_no += 1
            return

        if self.hand_ok:
            self.process_hand_results(self.hand.step())
        else:
            self.handle_virtual()

        beat = self.audio.spectrum(self.beat_sense) if self.audio.enabled else 0.0
        if st['flash_decay'] > 0:
            beat = max(beat, st['flash_decay'])
            st['flash_decay'] *= 0.92
            if st['flash_decay'] < 0.05:
                st['flash_decay'] = 0.0
        diff = st['target_explosion'] - st['explosion']
        speed = 0.12 if diff < -0.1 else 0.05
        st['explosion'] += diff * speed

        if st['demo_mode']:
            r = 90 + math.sin(t * 0.08) * 15
            self.cam_pos = np.array([math.sin(t * 0.12) * r,
                                     30 + math.sin(t * 0.1) * 12,
                                     math.cos(t * 0.12) * r], np.float32)
        else:
            target = np.array(CAM_POS, np.float32)
            self.cam_pos += (target - self.cam_pos) * 0.03
        if st['shake_intensity'] > 0.005:
            self.cam_pos[0] += (random.random() - 0.5) * st['shake_intensity'] * 1.5
            self.cam_pos[1] += (random.random() - 0.5) * st['shake_intensity'] * 0.8
            st['shake_intensity'] *= 0.92
        self.view = look_at(self.cam_pos)

        self.tree_rot_y += self.rotation_speed + st['explosion'] * 0.01
        breath = 1.0 + math.sin(t * 0.3) * 0.004
        tree_model = model_matrix(rot_y=self.tree_rot_y, scale=breath)

        self.magic.update()

        import moderngl
        ctx.viewport = (0, 0, self.fb_w, self.fb_h)
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        ctx.disable(moderngl.DEPTH_TEST)

        ctx.disable(moderngl.BLEND)
        self.draw_quad(self.bg_tex, self.fb_w / 2, self.fb_h / 2, self.fb_w, self.fb_h, alpha=1.0)
        ctx.enable(moderngl.BLEND)

        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        glow_alpha = 0.6 - st['explosion'] * 0.4 + beat * 0.2
        self.draw_textured3d(self.ground_tex, self.ground_model, clamp(glow_alpha, 0, 1) * 0.7)

        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        prog = self.prog_particle
        self.mat4(prog, 'uModelView', self.view @ tree_model)
        self.mat4(prog, 'uProjection', self.proj)
        prog['uTime'].value = t
        prog['uExplosion'].value = st['explosion']
        prog['uBeat'].value = beat
        self.vao_particle.render(moderngl.POINTS, vertices=PARTICLE_COUNT)

        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
        ease = ease_out_cubic(st['explosion'])
        right = self.view[0, :3]
        up = self.view[1, :3]
        for ph in self.photo3d:
            pos = ph['origin'] * (1 - ease) + ph['explode'] * ease
            ph['roll'] += 0.005 * (1 + st['explosion'] * 5)
            c, s = math.cos(ph['roll']), math.sin(ph['roll'])
            r2 = right * c + up * s
            u2 = -right * s + up * c
            m = np.eye(4, dtype=np.float32)
            m[:3, 0] = r2 * 6.0
            m[:3, 1] = u2 * 6.0
            m[:3, 2] = np.cross(r2, u2) * 6.0
            m[:3, 3] = pos
            self.draw_textured3d(ph['tex'], m, 1.0)

        if st['explosion'] > 0.5:
            self.top_y = self.tree_height + (st['explosion'] - 0.5) * 50
        else:
            self.top_y += (self.tree_height - self.top_y) * 0.05
        top_scale = 1.0 + beat * 0.3
        if st['style'] == 'xmas':
            self.top_rot_y -= 0.02
            top_model = model_matrix(pos=(0, self.top_y, 0), rot_y=self.top_rot_y, scale=top_scale)
        else:
            top_model = model_matrix(pos=(0, self.top_y, 0), rot_z=math.sin(t * 2) * 0.1, scale=top_scale)
        for item in self.top_meshes:
            self.draw_solid(item['mesh'], top_model @ item['local'], item['color'])

        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
        self.snow_pos[:, 1] -= 0.3
        below = self.snow_pos[:, 1] < -20
        self.snow_pos[below, 1] = 100.0
        self.vbo_snow_pos.write(self.snow_pos.tobytes())
        self.draw_points(self.snow_vao, 1000, 0.6)

        prog = self.prog_solid
        if st['explosion'] > 0.05:
            sw = st['explosion'] * 60
            m = self.shock_model.copy()
            m[:3, 0] *= sw
            m[:3, 2] *= sw
            self.draw_solid(self.mesh_ring, m, self.shock_color[:3] + (max(0.0, 0.5 * (1 - st['explosion'])),))
        else:
            self.draw_solid(self.mesh_ring, self.shock_model, self.shock_color[:3] + (0.0,))

        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE
        exp_f = st['explosion']
        h = float(self.tree_height)
        p = self.ember_pos
        v = self.ember_vel
        p[:, 0] += v[:, 0] * (1 + exp_f * 5) + np.sin(t * 0.8 + np.arange(p.shape[0])) * 0.015 * (1 + exp_f * 3)
        p[:, 1] += v[:, 1] * (1 + exp_f * 2)
        p[:, 2] += v[:, 2] * (1 + exp_f * 5) + np.cos(t * 0.8 + np.arange(p.shape[0])) * 0.015 * (1 + exp_f * 3)
        if exp_f > 0.1:
            dist = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) + 0.01
            p[:, 0] += (p[:, 0] / dist) * exp_f * 0.3
            p[:, 2] += (p[:, 2] / dist) * exp_f * 0.3
        respawn = p[:, 1] > h + 10
        if respawn.any():
            n = int(respawn.sum())
            ny = np.random.rand(n) * h * 0.3
            nr_max = (1 - ny / h) * (h * 0.4)
            na = np.random.rand(n) * math.pi * 2
            nr = np.random.rand(n) * nr_max
            p[respawn, 0] = np.cos(na) * nr
            p[respawn, 1] = ny - 10
            p[respawn, 2] = np.sin(na) * nr
        self.vbo_ember_pos.write(p.tobytes())
        self.draw_points(self.ember_vao, 200, 0.5 + exp_f * 0.5)

        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        if not st['demo_mode']:
            self.draw_title()
        if (self.cam_preview_on and not st['demo_mode']
                and self.hand_ok and self.hand.preview is not None):
            self.draw_cam_preview()

        if (self.ui_visible and not st['demo_mode'] and not self.panel.hidden
                and not self.magic.active):
            self.panel.on_move(*self.mouse_px())
            self.panel.draw()
        elif not st['demo_mode'] and self.ui_visible and not self.magic.active:
            self.panel._draw_toggle()

        self.wall.draw(t)
        if (self.magic.visible or self.magic.active) and self.magic.tex is not None:

            self.draw_quad(None, self.fb_w / 2, self.fb_h / 2, self.fb_w, self.fb_h,
                           alpha=0.72 * self.magic.alpha, tint=(0, 0, 0), use_tex=False)
            self.draw_magic_canvas()
        self.popup.draw()
        if self.hint_show or self.magic.active:
            self.draw_hint()
        if self.magic.active and self.magic.pen_x >= 0:
            self.draw_pen_cursor()
        self.draw_toast()

        if self.recorder.active:
            self.recorder.push(self.read_pixels())
        if self.cfg.explode and t > 1.0:
            st['target_explosion'] = 1.0
        if self.cfg.screenshot and not self.shot_done and t >= self.cfg.shot_time:
            self.save_screenshot(self.cfg.screenshot)
            self.shot_done = True
            if self.cfg.selftest:
                self.quit = True

        self.frame_no += 1

    def read_pixels(self) -> np.ndarray:

        data = self.ctx.screen.read(components=3, alignment=1)
        _ = self.ctx.error
        return np.frombuffer(data, np.uint8).reshape(self.fb_h, self.fb_w, 3)

    def draw_magic_canvas(self):
        self.magic.upload()
        self.draw_quad(self.magic.tex, self.fb_w / 2, self.fb_h / 2, self.fb_w, self.fb_h,
                       alpha=self.magic.alpha)

    def draw_cam_preview(self):
        try:
            import cv2
            img = cv2.cvtColor(self.hand.preview, cv2.COLOR_BGR2RGB)
            if not hasattr(self, 'cam_tex') or self.cam_tex is None:
                import moderngl
                self.cam_tex = self.ctx.texture((img.shape[1], img.shape[0]), 3, img.tobytes())
                self.cam_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            else:
                self.cam_tex.write(np.ascontiguousarray(img).tobytes())
            pw = 200 * self.ui_scale
            ph = 150 * self.ui_scale
            self.draw_quad(self.cam_tex, 20 * self.ui_scale + pw / 2,
                           self.fb_h - 20 * self.ui_scale - ph / 2, pw, ph, alpha=0.9,
                           uv=(1, 0, -1, 1))
            self.draw_quad(None, 20 * self.ui_scale + pw / 2,
                           self.fb_h - 20 * self.ui_scale - ph / 2, pw, ph,
                           alpha=0.35, tint=(1, 0.84, 0), use_tex=False)
        except Exception:
            pass

    def draw_pen_cursor(self):
        size = 26 * self.ui_scale
        self.draw_quad(self.cursor_tex, self.magic.pen_x, self.magic.pen_y, size, size,
                       additive=True)

    def build_cursor_texture(self):
        s = 64
        img = Image.new('RGBA', (s, s), (0, 0, 0, 0))
        px = img.load()
        c = s / 2
        for y in range(s):
            for x in range(s):
                d = math.hypot(x - c + 0.5, y - c + 0.5) / c
                if d > 1:
                    continue
                a = int(255 * max(0.0, (1 - d) ** 2))
                px[x, y] = (255, 240, 190, a)
        self.cursor_tex = self.make_texture(img)

    def draw_title(self):
        st = self.state
        key = (st['title'], st['style'], round(st['font_size'], 2), int(self.fb_h))
        if key != self.title_key:
            self.title_key = key
            kind = st.get('font_family', 'sans')
            px = int(st['font_size'] * 16 * self.ui_scale)
            if st['style'] == 'xmas':
                img = make_text_image(st['title'], kind, px, (255, 215, 0), (255, 236, 139),
                                      glow=(255, 215, 0))
            else:
                img = make_text_image(st['title'], kind, px, (255, 60, 60), (255, 215, 0),
                                      glow=(255, 0, 0))
            if self.title_tex is not None:
                self.title_tex.release()
            self.title_tex = self.make_texture(img)
        w, h = self.title_tex.size
        self.draw_quad(self.title_tex, self.fb_w / 2, 20 * self.ui_scale + h / 2, w, h,
                       alpha=1.0)

    def draw_hint(self):
        text = strip_emoji(self.magic.hint_text if self.magic.active else (self.hint_text or ''))
        if not text:
            return
        key = ('hint', text)
        if getattr(self, 'hint_key', None) != key:
            self.hint_key = key
            font = load_font('sans', int(15 * self.ui_scale))
            tmp = Image.new('RGBA', (8, 8))
            bbox = font.getbbox(text)
            w = bbox[2] - bbox[0] + int(40 * self.ui_scale)
            h = int(38 * self.ui_scale)
            img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(0, 0, 0, 128))
            d.text((w / 2, h / 2), text, font=font, fill=(255, 215, 0, 255), anchor='mm')
            if getattr(self, 'hint_tex', None):
                self.hint_tex.release()
            self.hint_tex = self.make_texture(img)
        w, h = self.hint_tex.size
        self.draw_quad(self.hint_tex, self.fb_w / 2, self.fb_h - 52 * self.ui_scale, w, h)

    def draw_toast(self):
        if self.now() > self.toast_until or not self.toast_text:
            return
        text = strip_emoji(self.toast_text)
        key = ('toast', text)
        if getattr(self, 'toast_key', None) != key:
            self.toast_key = key
            font = load_font('sans', int(14 * self.ui_scale))
            bbox = font.getbbox(text)
            w = bbox[2] - bbox[0] + int(48 * self.ui_scale)
            h = int(40 * self.ui_scale)
            img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(0, 0, 0, 210))
            d.text((w / 2, h / 2), text, font=font, fill=(255, 215, 0, 255), anchor='mm')
            if getattr(self, 'toast_tex', None):
                self.toast_tex.release()
            self.toast_tex = self.make_texture(img)
        w, h = self.toast_tex.size
        self.draw_quad(self.toast_tex, self.fb_w / 2, self.fb_h - 30 * self.ui_scale, w, h)

    def draw_hud(self):
        st = self.state
        key = (st['style'], st['bg'], self.tree_height, round(self.rotation_speed, 3),
               round(self.beat_sense, 1), len(self.photos), st['is_recording'],
               self.audio.enabled, self.hand_ok)
        if key != self.hud_key:
            self.hud_key = key
            self._build_hud_texture(key)
        if self.hud_tex is None:
            return
        w, h = self.hud_tex.size
        self.draw_quad(self.hud_tex, self.fb_w - 20 * self.ui_scale - w / 2,
                       80 * self.ui_scale + h / 2, w, h)

    def _build_hud_texture(self, key):
        st = self.state
        s = self.ui_scale
        font_h = load_font('sans', int(12 * s))
        font_t = load_font('sans', int(13 * s))
        lines = [
            ('键盘快捷键', 'title'),
            ('F 全屏   D 演示   G 面板   Esc 退出', 'row'),
            ('P 照片墙   M 画布   C 清空   R 录屏', 'row'),
            ('X 右手张开   N 双手张开   K 捏合弹照', 'row'),
            ('L 左手张开1.5s进画布  Space 音乐', 'row'),
            ('[ ] 树高   < > 转速   ↑↓ 律动', 'row'),
            ('T 主题   B 背景   V 摄像头   I 重载照片', 'row'),
            ('', 'row'),
            ('主题：{}   背景：{}'.format('圣诞' if st['style'] == 'xmas' else '新春', st['bg']), 'stat'),
            ('树高 {}   转速 {:.3f}   律动 {:.1f}'.format(self.tree_height, self.rotation_speed, self.beat_sense), 'stat'),
            ('照片 {} 张   音乐 {}   手势 {}'.format(
                len(self.photos),
                '已接入' if self.audio.enabled else '未接入',
                '识别中' if self.hand_ok else '键鼠模式'), 'stat'),
            ('录制：' + ('录制中…' if st['is_recording'] else '未录制'), 'stat'),
        ]
        pad = int(18 * s)
        w = int(300 * s)
        line_h = int(20 * s)
        h = pad * 2 + line_h * len(lines)
        img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=int(12 * s), fill=(15, 15, 20, 216),
                            outline=(255, 255, 255, 38))
        y = pad
        for text, kind in lines:
            if text:
                if kind == 'title':
                    d.text((pad, y), text, font=font_t, fill=(255, 215, 0, 255))
                elif kind == 'row':
                    d.text((pad, y), text, font=font_h, fill=(200, 200, 200, 255))
                else:
                    d.text((pad, y), text, font=font_h, fill=(255, 215, 0, 235))
            y += line_h
        if getattr(self, 'hud_tex', None):
            self.hud_tex.release()
        self.hud_tex = self.make_texture(img)

    def run(self):
        import glfw
        cfg = self.cfg
        start = self.now()
        try:
            while not glfw.window_should_close(self.window) and not self.quit:
                glfw.poll_events()
                self.frame()
                glfw.swap_buffers(self.window)
                el = self.now() - start
                if cfg.selftest and el > 3.5:
                    break
                if cfg.run_seconds and el > cfg.run_seconds:
                    break
        finally:
            if self.recorder.active:
                path = self.recorder.stop()
                print(f'[record] 已保存 {path}')
            self.audio.stop()
            if self.hand:
                self.hand.release()
            if cfg.selftest:
                el = max(1e-6, self.now() - start)
                err = self.ctx.error if self.ctx else ''
                px = np.flipud(self.read_pixels())
                print('─' * 46)
                print(f'[selftest] 运行 {el:.2f}s / {self.frame_no} 帧 → {self.frame_no / el:.1f} fps')
                print(f'[selftest] framebuffer {self.fb_w}x{self.fb_h}   GL error: {err or "none"}')
                print(f'[selftest] 粒子 {PARTICLE_COUNT} 颗   照片 {len(self.photos)} 张   '
                      f'字体: {FONTS["sans"][0].split("/")[-1]}')
                print(f'[selftest] 手势 {getattr(self, "hand_ok", False)}   音频 {self.audio.enabled}   '
                      f'主题 {self.state["style"]} / 背景 {self.state["bg"]}')
                print(f'[selftest] 画面亮度 mean={px.mean():.1f} max={px.max()} '
                      f'({self.state["style"]} 应有非零亮度)')
                print('─' * 46)
            glfw.terminate()

    def save_screenshot(self, path):
        arr = np.flipud(self.read_pixels())
        Image.fromarray(arr).save(path)
        print(f'[screenshot] {path}')

_HTML_PARTS = {'head': 'c$`g-&q~8U5XSF)iggdY#Qd=rrDUrR|6H^Rt%BahWRhLn?1s$HP~XD4h~NYCsT3c>)VAncKIZp*%<!dqr`Os1{^m?*uI*%yu0>dIm6Fdo%%*b95Q@n_^pn=eAaV^YAuD-1KM#-Of6GCQN-hj`jc-|s+&f0sM>|unRs}9hj^XdJFN`y6z=o8AMRgD*yHjk~;^g!7<9qe?_5LD8QIf_RxCvO}o`i0(R8liHG>+r4|3p#cePt0ELs9PQI42q%mrxtKR2MA*2Y2QXX}CpK5X>~V;6bCScJR`>D#+juOg;Nx29APRHts6TCx=NgEDSXkmWn!Pq-fD9NxZa38j-g}egHNwc18', 'css': 'c$~dj-EZT@5r5BLv4C+nD-d=35M@P1fdYAG10+F#YtRBkP^`$Mv^k0-$dzSZU?6Rfwg)6`fjB_XmtG#)>qEaA6vo*_|Chqn-96pE(AgzLE|*JDzNV4CL~(a^cIG#~nOXWZRJ`VF5uy*#6nhV5X}pYl!;8Z>ouEC_G!N0~Yny@7*gt`R3!KhqG(m7LJ|bxl#;XaMQ{N}iVXKrNj+hbP1r1Lo=<a<oiwSz~t-F1c;V3gQlG5N1u@o*SqcKQV1tD`V$`HXBQB@lFWDy&S*e9Tzw@fp>Y7|Gcf%O^FnK2Dvfi2sXKBo&jBTbPTNj@QoUXW$N7uLy2u}^Vm%=ljtv3-xGUPusT$b(Cg_F*!%uuYJ8r!O>u7qU$APEV)83a5(}6~?A#datO0O}G+;3W4dGZo3M2nZ_w@QDSIg$GM#nEKbC#wrL;a8rY_ThYoV{3(s{%!*+GNIgMJhv9a0W;T=pe6q9p>EL`_Wsl?s_)5u_y!Q>CiPx&i}H~7ZWEDo0p5CuD(Alpoi4^c=0CIV|keKwy6(T6nwj2trqhja!aa-|N@LxV;>Ii7%N4q*k#KQ+h^+|4$qjT7uqb|PfUQHH}10?RD|tG1G{BGU(y8L|aK3aWAy4$Ip@p@4?r#=b&)f>T&tqk1;SKIaQCq1ZD@XH&dyyKdjM+`id22Trd(O)y7BAA*0}lq|qDbIOPTOL!tES1C@a8Il(U89NDyalF7;4G0qy(um-+@-vG8H;ly#aB2|v2c{|B5N|xKfvb?{MJKls=)kL#3<4X5aB7A?X8t`GDX7XAPGO>#5)$o-E3*YuXin&C&U6ryH<oi@2{4;q`7}#H3|I<60+{8$4WFjO%M}0^EEiE-<Oj=)(clCi0@#dL1zmw;1N^zjst-4T8U%st*wPMD78$}8su8g7(`W{Ja>1Uih$sm?d5CRu+Z(1&W_1i;%w1NuPn`OsOfmVD!9^@#4~|%*nfg|Rxu<dHAC_6F2v$}8@iuhuILYw=ky0dML-;yhTMlpWK8PVXm;*c8Zp_J?XLA5{Icb724~Jym8knvEMH(eb_TwY!lXwRt=CM#GIq|+Wvw$aHjE^eunfp;Ovt_HZH(r4o2-c;(#4N=R*r4G`+0;XrDxf1~ntky#aFsc#d49NWSUo95-r#l7^aBV7phXUKZdQ$m!b$}*>sa_yYwtl`Y8f8pDPJabJ@w0OWASVT1O`68U0zCaU*s2spN2Iz4IA#115M)!ZZpNHF6Sj}@XHRiIvm^xuF5q~jn!o;RCYU>lBmTR%e$8?zNAKiBNFav?{TZW9kXHL1wJ-54j8*f^Qs^>U{83-;trQ^D&ar2;FB?raz4gS<AmpQ#_c@~m+3wa3ndOpwzXRW^nY}w<@RdMGuxv`Cc0q;5SUWWn39K-r2Bvhu{-_?-dS5Xz~Ip@7bZFqIBj~jh{-y6ink$Vzz~+Bl&R&+$z)SVL0*r;aEdtv7cO_X4R@Plu=#Q^RmzgR;c(c@P`S{msNrY_DbR$849;cbGd8r%o#f+ePTIXxfT5ZqR4<ZK{lnANl_w$27_Zzzzo~@UeU+2>W|Oiltrjy|7R$$nc*=valL17T2}oiq!rNOp=4%M|Jg>1|WxM4YLFPYVCkgo$Kx9VVuRNaDX4vB#V^q<@%MlH+o$5sL>hgVsZferYz#XggPz~}<Nzihb3P{ytt6C~>8!A<pHO$%Km|qJuN=F~-Vk{#ephLA#xrdRuhdtZ2TNSSnl2%g*Fd|Fd%5-fRZkME$D<*myji(h=N2*b6wel17p0b;=!s}4n?x`~e7y|T&baXvc`Ft=sfUL6Tj~vsH%#g>hTo32vaJAUnkq?-VDZ&_;8U(4Z(^T0q$*~x?r8Nl$^qBZno$5$+swhhItZulR)wgHZO*Dzzs_I-dEPR*tP+!xQUboebCbvYHAsw@=2&_qMI}4~PQAgV<<Te~+^LQl}o>tA!-+n+&f)p=EhLUBNsplX3+=PcxLx4QUt=~5X2l5DMv3swh|D1mW-{^aBh|?ItD~S_ecaC#l_08Sa?^QW8na3<P@?jlt*wR2Bt!f=KlwRBFN^SYrR&3S;Rn?E{em%ZzR!7dTZw=fLfOG`!^o5ROH9Y`yBSH6w^G*BdLO=p9IB2UY8$BMccMBgZXtX~ZK|u7;cyzStZ7GaLs&`rs*Q8Rg_Bnr<qO%;Sg`qX>^)+KTA&Z`<K6>bCM~e=B+!(E%gh?!v#tbM3I?urvIJZ|c>OeDUhuc~tySw8+c%=-ElmPodGT03#op|WnR5v0Gx|nS%c*<y;hOzfR37GAjI?fV)JB1y`AP(I_R;M;W95az-%XJ&IYd+AA*|t%@ZsJ^jlV3|#gBm^A@SS)j)534Ly(beKu!h-7*13E4P}_~tC?l->SfMqh)uO<1Tu~M1>I}Ch5<-3pdQjUm`__R7t6p)e-a-3(vtXq#MBn}XJ8yUMJ|AjqM*ZLDUt;Z@>{miymQq-FhLfVgtks*hBzo<k{z@Fw&w1BTj@<%i*<4i(*pm7O$;uGZw#8!mv2#ZxYAWE4qrB~1ykf+yM|_+ddmDNZ+|+H=ekEnc!@uox+{_ydZSzN@x6kgS;|BcbNIe>qyuIB>R%s%$ZX(@EDPhYr0&KUf*6k9zS7i*l>6Dhzwg?M|(7t+VRD9mSIq%>Z_0XF*I>MQbXgqPp@af_kAsG9%1YL`W1GQdw1ztJT?Y)yN_7>cZMn2;kv6S<*70|8wm-p0dfx=pI&}rAs)U{u=Gp!6U+9@Y#`|G0Z6bD;dAH(uj{a-%b<%!`wXo&8=S^u|>deo}VMlJ0_;?b^sw{$oul16@1ukEaF-6VI$0rzZ2zr2_5M>*oSrwap;2d!N^xQUT*?QxoJ`|h?!!1{lR5XU?L817E_ycCW2h4lDeE#ZV@<>4l%!%w7}9zJMqeoCMVocECi?e(I%H7^JgfiJDBUsy<7=zIzZ;QI2DXXk&oetNdP`1|^|pWpoLr!TL5^8+&d&fDnO`Q^>U$1gsAy1xAK<<+Ox7w6X(pS}3WpVyy$d3||#{jV?3dvBqePd<M3)nhqX6il%q(-}XEZn(VUyA1(W7-+OLbzNWl>3sc<FLJfk|NdzG)#c5v&eo4UTc7=Ieg4lESC7|^e}3=zli#n;o;>^G`OB+cJb&`D=T9D8U!2|i_36!DE<pX8U;g^#)uUQ&)AO4OMe*PX)cG$m;w<w', 'body': 'c-qBTTW=Fd7Jlbf)HV+|E82E$FxZZzg&D0z+N?&P-I4ZXRqig^rD=D2yUPh#?L#0JlM8XO1jq$QfItEp5*XMaH{idZRNH<Ue!`x<*lu^6#11fPDN=V;^|@4i=R4<AVhK$iK$3zDqen=j#Ds#SpM?0SQ>PI8VlwSRRPGTnn5rV9Od&#LvB3ruB3{j4Lx}ehT^~S~(mFL548%h4UEC+aU|46OA?bvupa8kQSh^kAqI!g+rZO>!GgKLfpfi8e31;Z8G(n6rQDn~<^q(Yxx^$9>B1uy;J%Uarlk)j+IEpe@Pf<03!cigqBUKsEQ7=wWDHck%d$d{BxayoQM5bjU9pUWNC}QL)6R|>5YD6NIgo>8a7-O#q?dPoJ3RQ`iCN!01k@ny>QIAvB@8i7*6f>Bvsi`<Gyf()sVxh|G-ZI}C{B>`^oLc2KektA<EneS3|3aUZRtnW`%$o&1eWUsftmb>$Jik*MSuKv`V+p-p-KV8H(;j`34fXNG2mHfm`PPoP`>=t8skNGfw@(jBK<&Y91H_a*Eb@^j<rlN&>)XZIUA{F`G2StnkIwTKchSeW`@e1#Q2FtaIhp6vGy7ZP=J<MXefEHAb8@Vz`P-^eWbVxtS9Z*`hkUO98oaA6*H-a&xB06=?T8)lRbLZ1#x&K2V1lWl4MPDO8sw`J`|oa*pHIS3t;IslI_JZN0A?CCSQY-xTfA=N??e&(peb0_sEo2{jcF*WWpi01it&0`_M~V}3O;oDrbVi%ME7AUMl-2{3o|JJ8M@RX2nZ|8o%Da%NJUc9*a02Y)vm+NQdz4x{adZ}pJ?s1;W;^;^<za5wLYRNc%Z>C+1!9GVYLq%2aiXx$3>ZD>I{lG<1QnD0MQw+7CBFi<)nd+gt$crPFPi<$w1}7K?vy<qsL=V)n}rLQcgEC-RG+Z{Y*=xfUzM6z?Ox15bgtgAC-w_FQsZW$Np}=R{@`<vTSL=_MX^t{+-WJF^g5A_#y2|kbppSO%YSNRtNh=VVcY-ikmB{*~vD1@fXBL)*#>=TBvuS5n4`YfJ`!4y=vgc^?FJQeA{-Y{v!=Ah{UL-`b|i8f|6VJk$EQ%2q@*B^Nof5?J-DUoeiS638(C}3QiCuZZ7A`kLLL32;bO_g`Ba2Ywd$aY#<By(MpGc1LK^*w2bHs^kF3jv%Zus92v4Fv>7%57@DuF@|RX#1Z>&nfCXYT84L05U>K4COva%wXwEeqt1066RuhCWRP7Nuf?;^VS9^r^u=Qv#lI;<~!S1T(pzo`ATOJ%UC!RSzAMS=h6aY`nbf;cwAk|*2Wi6alEU&An&LWF2XdmpLXBY)a6R$!RM~%({xSj8t6W)u_l{6gD-_k@)dBvBXt@As>=IjR)*xz~)GB+22#aa~pCrI@cUDpeKKVO=-=}0Zz9NXW1+M?7yTPgYqRt<FJ5(qZn31U;HNg-|y-Zyuq%eymh8jgnI&(_JbsNo7pX$1Y{d!O{;>)qn+Qh9f-w6TH$#f?Gp&9x&W1HSEJZzeCEn0TQ2D?gqxm-qI!rue-bbAIzPiN{lG%hbq1B90^#0+n+LXCv)a$$c1Xy;&<wGH#pUVPk~B4+{cd_Aui29+x&B9Hio-WlHLRpWs(lfqP$?b59PJb$oqt!tgH*O~RI!AKfdB{oGXeL$~I<H5dGDXZLAoauOAHHUZfvaM2oT4bd_oSzF2wGT*)`Umt=j2t(*1%(f<}AL|)Q((DstF5Kax>nQLe47DZ%=X6cSP#4@EwyGub!8JZIh5~=Ehg%aRL79eK6hOT5#dpP>M<{T~8b+6i{C|(n|04eU-#|f5*Z4)M0vB{kulKj74+otaI-XcTnkp$&`U&u$Nx2Mk%fS?3-zmg;yg2Z^95|E78BieGS@%p^&|V#Av$prvHQ3(q{k>(>`$Ojuf#yxvNvgQ{+9MX)97!TsW}!f)TIlzJpKer5CDD^n6Y^XSbT>y;R@rEYf+9F)kUDOuDC?&(OGmmK?)zBSI)<|jsag6o1@>Gt6ez-Vw{EFcEwz%Ry;`z_gXe_bkjk7ZisHt@;`C@ssB(8H0jy-HQ00hq$%1uIh-C`U3S0=wBy|>@4u=!pT<EeNBqCjCt6bICEEjDCpGi%D-D?QYw}@}<@sTHvA1J_A7N9t5YZ<Fv6>vN`h0&}+s;H&VLy{&@`-O7M`w>3=%$$1<J<PEOQ-QSGH(HI~F^8q65;)M&-F>$52N>*jwsadgT0`Z9>C#;w>X~6aRNyOb8gJ^Crp|R#S{*Gvnz8PRKASpy`=b*{(`Dg=KqlwAq)rJQq;Thjjzks6{b|aGd+FHkTrwsAPEk8!zCq6YmE#TyTyAS>8&BGX*;-0(*2?)pQ<aIcBjP`DSfQ-R-lP+nD(F#peiU_vlUbvs)P2rs)NK7kj+g&4XKsz4b4N>QDrKLP|CX;6r}DmzH9?t<8I-IYm3Fl^VHwzBzv_yqC;x7j{JX0SYpq@FIHp_u?AThg3NK!`Zr*-bdO1`Yzy4+JEACE|-mRAhm-x<8-%je*Js~vb;SP5rTi!&FAR1XhWMA?Gp&hmS84i0hD5(1?oNO-76c>g8wBTsVjxe26{s-Z@(p9^@XaI)uU+L<?E+F~)2|m8oI-&`N(;%u*xq`7P7u$zU?+r}tFxrF7VcH9C`{jSrfv4m', 'js': 'c%1EhYnL3wk?42*ielHh-7WR>^kZfu%~<kEqX*oTEM3ij?5m@rt?91rE~~n#T~$3Z4Lj%HwJ`z&f?d1@EEa5I!`jC9wFZMQ=j=~m=^62f{RuZB@?DkH(*x$-`{Bw)s?Lmzd__h^L`Fs)nm_EE_yT_pIgT^A`_udH{M+v9FF4Iw-TBXVoxKlV`1HsBvG>%i$-N)!{>yU+v-gABpT7E&&+grt+<JBL<};Ju-f`xg-RIt%-1_6>&TsJhh3`$iduQ^-ANGFnL;QK?`Mo#Z-+lGR`2EbYd%t{U@@Gund*aQ#r=Fbr<mJ!qJ%xBbdGEQ&bFV>F&U);5wSGDXoV{1R=d7-+&7Zk+(V6`E_T-7TK6&r)`%nJivwOF9-+p8A#`h+7elhvZEBAkV`;+(H-}~T&$**5QR9|EmoWt{n4z;5&Nu94aC!Dh1sW>N2I-RIJ8hBw^>v`$fz{Ahe<A*w!y~4r6XzOBvMX12gi@Q-gaKpA&gPgJiYX|ONh+vyl$E`XW1bxv>`?Y}|mN%;W+ubfh?q)@n^W4O{G)h-T8-5#$r&O@v%&`JPr~`kbRi_1Ic%jvE=K=OH7?gH23e#n$ajagiSK)Uz+FW*)=(Ft(mYr*LC<y-@uV2TsAc}6PM3xp}e}Ywne$3hOJ86H}SvUsSeb4Xp0eNew?(85WjE)yS7zG`uaFNyLZTl%tX|j}|AGZ6K!eyskt1m99lx~-jj?0uYvAab{#|SF)A}DmN^w-_)(#Fz8sp{Zo=V-l7pG(KP-G!s{S+9GG-7bB4-m#|VaoFRF9JWh;O3=F<Ib=!drXC-(BpnCdvQyd~xJe1?PJuKZ<h?ygy@(@#_oHxa=y@G#WxdJzI}D=4$EFfo>c&VqnbcuFN~2Tl)Zc_^x^9qoGWDt(1i74!H;67q9X-iUu6XSz?)YI(OHKOjP46L?hA{EdF|Vx~xJmzv*LFq1MwIq14ZUy;T9;<hF8WErlLD`sp2aEE;i!=SagAtW82bY^9$&`9WhWd30jBoduyg6A)~pTBW#w_a0}n>K?S)<yNzjXd-eWK9c(E5lN)WYgR%yV`$I)n5b%s#4-wwRBaguri$clz%u;(=VD-0W~G?CqdQeo$O5N%aqGyvI_yXjqlQK~xLU<3NX;poRBUI0^m?K(q4UAyQdeJ{~cH~o$moeiq&V+~s74j`NQ>h!!M9mO6_MKAOp^<tR=W1c>OCD#1`($!p}O5<|Hb30@BO=AP20qlEj${%Mv0z}h6fOTO*Q-s9YL?c!Xbw^<vhY3ewi!hZ335-N%#D=fJc?2$i6iR)iTp}zbU?o6eU8np2@SE6!K8Bc*)>3afU5${y5FU`RWZ-T|a=}m1n%n7=OIRJl0TbuO*r;ffmQ@QW&uDPsr2>p`QXOdw^uOr|ysG`qKmMcBgjEgbcJ?32Phb1}r$2dN-?3!F;f^{!Ogj#xx8<C|U&zdPa;+UlNpdOndwvKYB{z)1@gN!{B?SV!6d8URk35yQ83iMvhk9*^(HG^crrVNo+|UiiiAGA@ZhFQ|T?K$8*5dZpfg{MNR&(u#e#+ZR(~Hw6D$ysC_4Cv!pxE-mPPA2{QZ&2UDGn`9-tsnXa+Ew1i|g&i5n3(Nq-w1f5HMJ<{=HK?$Aqgv@77@D0DN<C33IgW0^W!HFg<oEj@@xt6^XrXkG!xwKJACAxWQFqgVeBOYQN}pe3x(GYtblfdu2W+xxzIVnb2#evO=@LGFMd40Vd#wY(Ys}FxN?pJ9ep`ro&`;em?E{aR<5CxYkSkK@SiO=2sha{Bv~U>+zMwgWtIMtuwX3g8Q{@91T*pccOKyq+=WgFbtJi+fCbjzDyq5VZ<+|zded$6jPwn8UZ{Y=LP0fqH{-y*AX<~)QxV!wsm@(dgsJg<D8WF+)y`(^Nx@gQb7=VoHC~Qlmh>J6{G<8_sEe7!5ujvruLeD9ZT?P%a}P2u<%!Nak1hYMxLK|=Yj~j04xc2kGTZ4G_O>tZMwn8!%mbMrP-GK-m8z_f9iLWm*1Lk<v()v$~tu69}c-`8v7d~5DPZFcFXZEN6CtlO<WuHVdu)HuSP)>>&ad04!{GgTawquL*Npdu$RJC#ZYW=6e5v9ZW5%UK{lPuhc{OajY1zKPYyOhX1d~J5~UoH%RzF<C0>o<pmW)aFK<KBBERDdT#!{6Q8`#E4AW?Hh5f>I!EfFZOk!AYpU^7Sa!|B|%m(Nja}Eiz^o62qtzO}1aU{0fctC>z(3pULAf47gFoeGs1gHQR_}gVR{#8}9%BnjI1)7UG@-8gh0H#(HgwLv&R#vE@H`?z6-f840ectpVP6C5M<4xEXAqA1t#`Lp(tit|X(6Jy%ueIHP_n&3qI!$5KKnp7x1gsmH9zp}F<gg<K3O?0HVQCtC=OnhG5JOY;eZd)QLPLFG8_;`TeZeEXw*`tt>~8}w!j$Fs9M&)%*2bZVJut>-h?@dYx&c_wPJljqg7xW$*3Lx(W#0|DM2>(N3+Tkjz!|jaQEhvS9Up2x4{K-+qpr)!^nx4OFbw19TOP4eISvXbFr0soD#N)er_K|jm}TkF0{cP>+_C~OuN{FFfC~eb;~XWGvxC<G844f*FYKlLG8NE>hI08_z<1k?JKFMSi*?5v%P_jZu<vGRcT=BL)<V?=QbI`X!3BbUA2t@wB27O-aoB0pB}w5Q)`%l~^%MTX9OGe0GIBogkJdmKm1GcsdIN(05DF9P0M3E^=5_2i9!TR_n?>=mrF^5QBVeoh7$?6SK~U#nx2LhJg>suQAwpc?WVGMTHM#r#?#u7&yKNbg-+CWZCr%-xOmR7C{lP0|&(>Bkg$ZD!f*F}>n4)FYx>3&nI2ZMRkpq2glh8r~S+67iW#$CX<qUXOoypK6Wp<Tv%d6+k1J+GoupmRlSJ9XNyFUG3`Zb~iO$ntUraw@*nq0-8CJ+)xzgE9qb;Nf=`)*#>i=s*66f1<EvK0Mj=s&0&$t6r1HTrVZ+c<yW3ePD&269sByMgb5DvT07pIPx^7<(W?ZF*?KfK_~Y)a`mP%XD@sD_SMkqs#ub7hFLBvMen^9dFZbdn%{uG%LA+$YRTCD69HN=73jG6(gF|C(s1zL<24(Gwti^E-5P|Pyu=YiK5aXwh?v4HFr3KqN{yB=#(u;*mz21-WX6y(WwnJM+wSlibVIz+yam=XqLDh4KHmVqt+AGxXDfYJ}->{29z)h=!s|19>8mWUIpXRJ&-&Dw|$d~nT+S3K7Zr#sS9V<*UzqTV-dlSVTz3@H$l<ob!NQrhLqoM8*bCf<)er~`ArWYSbn#@SYKrM?kJ98m(|d1)|<@8)vUMNg%<m4FSeEz7;w7}+cm*1xUw}3SJWo#FB`ozvHVG;+~}=pR*j9`{~Wm;i)uM=Z+fSD>!1OSVy_$map)F=tH^Kb%>|`gJ_sq&uDP_pjhr+o<*O(gC~^fhAR!w%f2c6B=T_8Bl+z>)@~LCQRxY*OaMMk=;bAkWk+BlsuddKfX0L?b4{8WWfyG?Vcer+2E;TzPt<s^3W&myGuVK%xqY|Pe)`$>PDHjo6MV$tC16q7&ywFJPl-QJ(D$duOy0Z+!1W>Bv6@AobL!n>&@h}3da~siBs(RX0*rG(b4gNvQFDS$FpqSQUWczKYI$v=?bq>zQ@DC0%s|i>~)e)apq`e5ns>b9D>S;p=0zF*b#C+D$2zF7l>jl7zD=XQohRQmW*_jbJ$W&)t)PCDQB%}dn%KI>wdNbyr5ml$ns0jCG>{!<if;F`ALPyDjB@(Y7N2yciuEOAGV*-?6Zly$QVl4m#F`JgRT?;+0lRP}^FoQC)|43~Y08D*dFdMa+NDlxxDC%lk5t0oo8xO>BuTw(Wdq8CBMjg`i`RW#9uPt`lUhk;YFS9SjX+P@4?y&E-`PPjFO!j~Lg7Im{(t=ya;%G!Ib74vo2Ld<r&U?|oOXG35i91>~2ZTjWyNTZhTJ>U}JJ@SG-Z1U2dr2xx$}Ht-?5Dyc4!bI$GTKz@#-k)14OW4Tc^zeR)dq!j9R|&d%5BUYr4j9!dcmCxJy<xRm<Ha40q+NV44uFITgQ@I14$Aj9GI{vnQXFbNKY`L%4gaMku`sVDc|MU*jfeF;}m&9TNU&hkyiwT(8)?|gG5QFz@+{ysl}D`tpqm?DNx|3*@O$=o;JaSv-xFXcR8#x*e-5VV#7(@uq@<K0Hd_a51~QoSiORbxuUJ!R=tkwr3-)$@;t-#mX%lJdNxln#LAT7j<9fNz*ach(-UE%Vk^ibj2xJx0s~CZFP#j+K#<go-&F_qN;X^Sz)RZ(xeU$@N2*RjCK6^j!QZ6e$V`w-#W(UYaiSt?H+d;h4U_q7c0_6)Hzl%>V_0ZgMTSoRsETnT1Ivz2b0WtR(lLPb5v1HFl}(t9_--BcXfyD28wtk($qW;xj^x{M$^`Y;4T12=6)^*1glfYPFhBxnM@gBGW7VJlj&Vb(^Q{;aV3o=GFRD$3e(VOPc)M8pjyPr6jTR})Ml+Zyx{^bJ0!7OPy|8GYY%J!>eiO&fEH?+Wv=Dv~aWXSki<Oi#kr@H4Ggy!}t19ZyhQkhN4ow_(goq>>#j2-cFlL9WGa4ilz@oBIF!D~=){lE?I~<pkwE{s9I~p;LqZLD-Ypw`%3m{A)`+Lya20e<MK!X&s!!eM!qN6#cqiIMqiy1WadLE4|R$tLOqY9eyLY5a4DFI!(T}R0hKV4VDoUwEm{au==zXm!>e~&k<{cX+EY#aq@cD?Sp-R^-0q`uv39@}U(Reu>-A~#|riJy>5Jc*^?r{o35!dP;<hR4yh9{#n#d8cGw-_A-rrfky?dmk64y~qH52oljlq{Hk2vKSQs;F=G+8cG*f4f`Q-pr5D2*+ID^7!GK81S*de5@|81*h`K!EoDZV1<+{E2Kd4rC{P5UgPT^99ok8rSV0e!BK*wU{yD3VOlN8pw8wnT8W>$n?*Y)&=WRbyCy7f%$k8hLIgt~go5+1$c$G^4Y<K0E8>pQ7VUNv-sWVWLChR=|%2E`!P+#gZMYmqTPY||XV`wz%+=@esfZM|pZZ>h4og96N=tvJ1y|Yu*PKt6lr^$)LNMv}_Nr0AZ2$lr7qZTB{MrP0YE{Ksz<6wAsgR9P_7lVY&fR^ceu<CSUw?}8mJQWWESbH`=@nmi}4Ed=}$43+BX`WuS=rbvB!vq9451qBhgoq8M88gMYyqX1*R>clkfQ$8?4BRO3Vmz3wX_F*AS9A*=sY^K_^^m@|>MlVQrrpvvt-oYFQqr*n-X>0KmOiB(>rOzGyc})juN*4a{K>(~6e*J|VGN~!&Bb8ayeYvZst!rj&_z{Ujs#)#Z(wm?<#p6w7GSe$t{7mhkZFe%rH%-Yq!xhwzaD9_C6_CeJSk*Jwf!lhj_TRjZ6LFb+OmMmxuU&{I{t>Y=>=y)7l^qdjM|j8-uK%#Lyw%q@DPL&k@?~8CZ}1)^wP2rZFL`&pExd)UpgI-33e)Zb5L;|nr&I>yFrj|N0zzC;b>vsT21_~a)7py{IVnT0j#r@;DITfTQum*S{Y7^_A^5S6fj!dc8BLP!o%t~K#3qW3@Q9Xs@2SvzL?>3`;GNcYQKS`ksmhJtSYYn#Hn^e9nqjt)~qe9So+s)n5dhxpl+I|=ZbKfeNXotHy~FWHuwwX<d|9bfWy{mX~TBy8grd>uF-@y@e566bNGE-88EMHSDpCL>&%PCU;+8M%P9>?deId}mgse7oQeUqxg|Q#fgItUT6+|g*GFyRCC@&kUBHAf2Hj>AFgJxP$K7EE4V@@m_k?eo=8#Bd0B0hdr!!FLjl_PM7K51#|I+N=Ru=yy?NEY@+f&T_JvvVB*^S?fC6N77eDXyH#d0?8Qrz2c%gx2bs`#%_DHTB1T8p*<s6Q4KIchJ`EG*Kn!Pf<}X%=U00KKeP9FK99nDInSZjn`7x1EUz&F}E+*iI6Ha_2=&k{u56eO=31(cFG*HZeWhVhhtOVZ%sSr>tIVz|{GUJ`|P>i%Eo>641##XJ%<ELgJJXnUfbanpXX=SO?Tj>X{0V)eeT}+r)JkH9V#w8~I_Hm>V=p%ZSGs`@=uX+=4>DaTG^~%i0p>hvQ7*t=E{Rykil1ooMK`nd5qG$ztVaQgP<YSf>dKap`BklEjpkc#g!htQF0h+)83vc7e&>3Sy<g&v&$GoNF#NG$Z#cC!37b6`u4p7hw|UuR8x%{57LUy$?@p0Pm>+-$VYBhXpn!pj!*oM(cPL{;4&Nac*V7jx@sx)T^*)5qW*dj=Z5D>3<xlAzw~!{bGH_#%o=jt?|t|Yt(@of5>vU30&NExVea4Oz_u%4>-93?U6H=?ZmIpCWcpr@Jywe0kg?g#6X}yHq96q4c>%dh0jDIP*K((#l|jlesYu@5mG0x`ASB@ZqKQ6AJE<?-;_EV4U_92h_Sr!Fc8wL`<rq&QJb88HzmK%8M!OwO&0rZXFyD6H8af~;?ZQ~MRfCAq^*C336$b2?Gbh+!A-uTa<F}5VS!x{+jny~2n}!{_X|w@qIKqt0iQDY!m&usymk#KH}87hihg0qI_G-+^chF>m_(DIJg(c6cc1K1Pgro?mKAPns)00lTqG|TdH$A#rQ^74qV06fQm>e`!>Ikn767bVp37xV<O)yYbn6KW(R68#WEuRsWj%_kFBOY@STu7Y`+rXM(+KAa34c=;HXal?N<W@eDr910v$kO6{W?RhelAn%Y(k~65XFeG>w-WP)9;<|JI<fodu8u;|2%p7d3FH>C}j8b7e0CK>B-&iLvB%7-Jf@w@zfvmwA(!yBQbgh5kU5~*Iz)$gsGfa$i&N0vAgxq!0mb1ViG;*axwc$ce2~&k|-b|c)D+t0k3r+(eOxsLPhQo+QAmx$8hmHL~D8!%vhKPKU+McgA?gxHt)2G{U>H+uQ&wIr)%hh(7IkFb}N75i3+4Wnn`P3*BNDqMd+$|xje=a<igT7{I&SlNnYL!B6Q)wbNuG<<5{l=0R;meHp`DzooxdmB>s+YM+8U48p}<^q0MTyeY0NH*l?TG&NK~Zg;B`wP%T4jB3jyxAR6*tkjJ)s%-E!eA9OE-TpWhm*8s_Nb;AsHn8i$C8ekm(OUNQ&srw*mW)U^5h?*8eJNe_8DO725@iJr(KL$L+LxdzRIR`)RFfL#I#n=R*JqVvjls`87+VFaQcp0cfCAo2%PD<H9qxxzz8I#cD0a>OU`1}}v({qBSH+c7QOI$sG@4j59bX68$PNL(gg?p7%(K)SXg&%%awKVgaH4z)l{$_g$s+x8lSyqL4O;jtdNd7iHt#u%JJTkh<=crMa1D?jwO;6~FR=*h7$YqQL*vVz!1QUgtq8RqsDCP;=>Nj1V)Jb(jR7|8Q#AWS9zOtJSn8iGQ=!YV+T~Hnrnr8|GXLgvHiwD4WTYhj!E#(`4+G-C8k4ODrQ;skz#JwpGd^jozc^wAy#^nbutzTNppvLRTZ8t3&X-VL>y|P#&ZO;$NmOhX}Bjdapel_sKIOJi)zN%!gDFDRcr5Rm+NoFiyV#QiuPH@b)2N!EIc5TEw9g07%N`oB#0BVg68i`N?dGCt@Dm6T;47yo#xc4SQ4%{+ApYR$B_<~o9Dz(8VNPVDEy!PqF<prA;VM|=qQ%Gxc_p-?^<e55kI~tD5tjda(FMJTtKZLiasyB0oADSAcPD~ePN}k3mNNJOKJ8b2s7#O9=yT9AL{ZIEl{Lm?(Frk&?E8z%aOzyod1o_)ckcVPSmM<y(fbm*RkNhCj-77XAp>tVepSg6gT$$~vx(JRmQ^1d+`V~us%~rPJeC&71+)q~M4crHqUDV(Vn+`S;asr5>E&O0ZZ^Aco@Xe|4tsH!-5dNztfISp~H!a}Da^MToz#IA2OZb)zelZ8XI2AtMo~3E<&3ZBZ1snWAF@76-E015oFY10#ZNZT62BO+4l-DyudDv;xS{2~GNA;avpl%D)3IQuN@3bpeo4)B=R*EK@!mb_%bb0D4<r0zm+!lb%@pLUr4NuWEUY=BA*8tWpUH~+u()3OIvHYSUnOdOLtTn8=tgp@vn%c9A%~pfnFp{=vJpf(z2Ezb=S1~#aIoOwCZ-@~*kUwEP$dN$S?Z%bTbQD*xIc9lkp<Z5zD6DPz4liz1>6<*6J&LpeC?n1^JQ4E*rBe8ksm5K>;np10Tawuz|Mq(5YNYWnZM!Agx~4KRhyNfkeMv~2NB1hsGICZat4za)x51bY-M&J2%QQM7SuZzmx6iPP^BVmluEPxF5r*P0{Zm1kOG7W-$(F?iKt))VgarNP5o!niBwUA$pGH4B9$OIFO-goye_k}04wajAZBB?tNG75k_zXwEPyt~K5<VA#tn_QWULZG7%a)hdI9<H&Ed+T4)ek)s)u}jVWUZPiQXAx|6;yYcGRRqe#p#1INbP8yDJx!KcA{e6tq;V4#JFX`V9`)`CC((jJp%RUR0sk+j?=jqmV=1lV+=mP#p5+EAo1=Lj9;lHmrO;iRhSnnD^{1P6&A@>SgOcb(<i6nO`DzvtiwFZJV?ps0E5O2LNw(lgwE1^NrOplARaS^LWB(Cqp@NcDAp}MME=F;I~Rq_oSHm(eToa4W^I^OJDaMiGjk*}6;N|OInjs!CzgU?JI*Z|oAo#kq}HCC;$bu#4d-Y-$nOIt6hIV)jAM1FpoI><!n30~W2|c{`A#L>JlRfZof&&>wm@@lzqtGRAMCyO!Q{Q~&KPuR;PxoKC-%iP!aq_7O)bhJJ9~Mkv(3&y$po{?j$`mDABM@i#sYV;JQk}_gauopG?pZ+j4GO=7k*=zuJ^*%H|5ubC`pN3iNKID&Zi6vDdT*aDI%C8E1`v!Y;Pt!TqGKf#Ajz1quznj8T#ZJ=%jr=sWEdT%n^;!oU}jkT(T_+z`TKxWyM}X8tn?Z3?P0AS7HQ#>UH_o7J*|$LF<-JZ8O#an;e#Cv*o0fG+R)b3#=v4<OU21H*$2%FAE@H`!j#*MPm<bjQk2HO#ofqrGeDOnM|gTp*e~aMi*gt5G|vr@{kS+Iem(OrMs_`Ayn(HD&5hL(zIDj`MIrW7q*!#sV<d?md;hW5nZA|Ety&WBVy4Svw2D1?L=E5Tu%lk%RC*7Ft4$oGBP%5mWaG!J>p%4by(ZRGk5W0%pr{fp$5M=V2sinCFd^@4A@Bs!{`Hgv|sRFbTU!f)&yBuYHXGo=Sq#uQW>kUD!GNb!-5Wnm&nlTx4k-w^}hRh-?7drG#>sFW1wG6z+kDWn%qcSH>Xjw3QHLc5&+N$%G+jPSmm&1ZPpg6HD?ZNwP-Z_fS^p1c3G;vmb7%vf0a0pu)wCYO4Yi-yLxQppz#*h4o5;4U8n+`cZ+eMGm0#(Ja|=a3z4|$Cvjz?n*{6T_D<d*H@o%obiPA5Mt}v`G<%NGNNHX-M=qNzH>_-i*b*Hci_*z;+Bu=`j(XdTy)1*k*wrj~xT9r~jr}r{C-<PKwDT2l!Zz3O2YErslsI#n;&gDf-1>gVqy6%VFhPLecP7kl>EpZ4IFomOzWdZOlY6gE?mg}_66e#$AD=w=zVnaHf4}y|9cTC1JCo;cO}_u~<n13iAHVeKXYbu{KK<!yySJa5JdaKfyHEdW?^iFDv?>baKPHWN;T(`i62&M?k^+n8Gfb%{ZD1HPj!ZM_{`YIoy=4erlXrgyt(`poPDvwrn78tlpZ3pf=NI_?q(3`_7ZA^^t6FdmvSmNUdE>HW@$l1~N>zB}<Y<4VGQ+~lQo|Gxc&0fDqtGkuN6~gQD#KJ1x52SvQ-?7@jA4=%Jiaxt%%Qs#X2OTb%&s4MTTy&dBxkP1bC}Ri`e%`3jBQIJx{vR^#n%F(IdiEcUeM)o4JX%}hIx?T;d%}rm842PjCP_b*%ATti01WdUE;Me?rAK=K3}tUwV?SX7gVY+Z+><f^)3|d2?e{aDNbQXM@Ngc)u`%*MzJ%i^U=n!iX<YLD{C00ru9^iELtV0rU%%)Po2BuJHl7I%yk@4kcK49jOk-s)$%qWv&hG=Q8ysR(;(q{L5CI|el;GrGVr^gHe%pi4XDE(6{yu4O}htV<CqT5eEV$9l3Lw6a)ia#j!wy9(VDk*v$QuwsbD!<y3Q!PL6id3?(6w|5u#22DCse)FSWO@FmE`;cMsUcVF(Fwt`+SVbVF)W4aXeMZ*n9vM7ba2<=W=<3j96hKgKKcH~y;E8pjm$CWY9o*Nz|O5aO4FpsMB&3(cv>pvE6LqRaceAlh()Q#?SbTsi1lOjs&9uznR`Skp8so8nanz?H9KdQMLJQeHwsQan)M7}gRNgqStW>L;W(wQLZat-lSGVYE%#+}VVmWV2Rm^yPe8kh3(`!xofh>5Tk$W{4S!GTPH09Ux|G@^IqCSCGCRgymR9mkKlp@IyWP$sB?%c-^#w2Vj|^m_EHEA<q`YBA4-*7ubKw!9Xjh1t|;$*A`I6opa#p7%7x2X)KdKas4WZ_VUdbqau2W1Oyelv3@R&1{VgiRo1NMYilwMUPlj;)brxA+bPB&>i`N+w|soG1pgYehx%b=XWf^3jjR!%Wt{*oDy8JHmOR!><}hw~L_<5Gp&gO9l8H?^$q<S##<^L-;X4<_bXL&UI~1Vvc)u155F_n#xmlIx&QiWWxPFblo5JX0HHZ?gbK@Kc7$ubJ`n9AD3b}Lg1UW^{gaaFS<FXqJ@)#5X{j{inFev(ZGhe0nouBVxRXj|GN}yg#Hr}&BXPo1O08qNI0ROd^aoJ7AVcSs`rJ<LwTks%^+|^IG9jdw5Wcr*R4oB$?dZ|Voj%yFsRP<MD&{Vn}yX~7GQmKt7<*%<Kc+-rrCG+JQcgyutCv-Rco|{H-ZGbOpoFQW=SznPU&}$o9hN05h+fg6|c04y&X1`I`6Awwr9KPQ|R@ZIAkg>OqO6Vd~;=x>4!|-&01qXqKY0bn;*3M1-Xa=U_-{i54IE^<FGK~!q@~i{>fPGNtKxKyU5+aSJT-^WY<xk%G#qNLHx&P*^$;)qj^4_z%FTS&T`#bWnwa@O|{`AFP@BQed-M4-`xp(K2KfQMUyC3d7_wPb9S8@a0@Q=ra*tF><EOZ7ND}OMIVyIQTSkmr<wQnUI4>mOPG*0Kk;b8vnsQtiKy!q5kZYFaK$=`v*0smi^XFqRjjKU5mgoAG-rj`KPtOtsLtdoJ)&avbxUJ?bH_{2*TKSDX{Sch;Z{9-NJa+5)cFc~e1hN%il<WOMDOG64-wXDhU^g6<+1fzAkNX4=#XgqX#Uac2JJ&*;5WR4ol%eKr>$z-0hs~fR=E6SEc!SWkR^9@U84SQ8mf-<1>fTVC`oWK0A%-9hh@hA+{;(6quGiNX1MWN9EiJLsOIN-n!G3kt#vWE{=qp%B<9kx9l<b?xV#;E2LI4Ykn7E3md$x~eRMe?)0nPt$z`78i;IYBnfXQs@_s7kXZqrK6?I8K?w5X`7)lUWnPg~o|h7_XHtvn33T$-Kz`DIU`kUfX73UxjXWjOW6X4TPOzvM1Jzj7^K4-uF8lw9>c(u?jWj!bHXU?|gr9>z8OL`^|6nKKO<6@!hxNadr$u+)l508-RdIq52rhMHInG-*V%yETsQTBQ@(nuKsz+%YeI0?!2@2;#);bZSurhpMLkP$<z2#TzS^L8#3)x2g7P4krn5s9a8x-Z!mHIwnmQu(n-~0oQ>K9d80ln!<E}FJ{iUgZ?yNIA;8#;L`B&x%2HTcONK22h;0-QE6a7TCYi`N<g0+PET6T@y;v!=qG24t7DY1M6^6Ua>yQ>ReZhfda{t}m-~Z@I+O!^@y!R$38Z-(!hh`l?V>a;-C}LH(+_Ejuwq%^$jEBA$3l=7uzH0%14cz!<BBeVjh-GXSv~tC`705W2BMhd&hWVt6(g@&nP{_RIUuS`gEg9G9*D08>JqzFa@_JD`CJ#Db<&xF&iB{F|gluJ6vRRdxk*nzIXu}nikx2a)tBMKe+#P@@f3Tb%a{v|>xK|`0>2qf;|3Z4TP|I}k5|l)iP-(2hvVq48mAI{v7LlmSJS_j~#LkU;y_pP%+*e3dVhZV@DIRk9dz_t|{<puLEV|Uu73NE!aR`!kl7XqU`sV5WM8?$?&3<aXDsCb&!u+%5oz$Aw?dt8D#l>&OGT6Bp(dfYq$3kO8b(R)%5}}!<Pnu9hsYQKPf01G&tS7QC=y)Af*tD+TeT<HmEsrLYDaECQC0|;++6tu~&^rRNrW(e7P%ZGC*Xku`r8pl;>o<@>@}9Lkcg%y|^M*;Ch6RDw9+@?bW)GMEbY@m@EQxppCfd^Fcg#l3A97?zrWprBZ;D_zKhlTLFeex|^bEaG{V3?rv(U12Uvrl5I((z9^*SUcUt2E$BS!(X+5IvLm!`$VQ(I$2^C7IfYMmLgbrMY+_W7u13l=ssgAv3lt3xVV#+;Hg;?z~wh*7=8jH6~P7#QMc<}GGN-jpU>bM(3%JB!e-OBXxFs(xiLV@T_kHb1eqxt;+*LsLVHsQGNOqrIzEjNpX5?t+=l_kD&6>c&K58BCG4@B!Ji;{4MQa(Ce@t2WtX0juT*Dm<f---1P!A{p7L+4daxYkpq%NId(4y=Q(UJSA$2iSzOI|Jk|!(T^ri{EVFue|GQI?n{5(d*gjfeE;X4-Fr$IRe`Hq3WG7{>iaWpV$3ujVs)wQ0Z;Pj4P%?D2X;=cO$;;>d8Ef?hEHp`(z&7H*i!SHdf1jekLX~@*`FQbJP83ZRjo(Xr;LXRVkRbh9PccXAIR>je}=g*NBui=jhV9dK6rEQgSS8V=+)iZ->KDVbP-VV#zcg8ELz9A8Ku7|8Ff!_T_HMSjcF)ngj_kBM}<=~igioA?v7wA_ss0+Ts=FnC!Hmt8&k%8Y{tgS)Tf=CK;|cxz3|~7og_$E-rR~Q;tVXt8xIfj*8J8Ynpm;|UQQ&}1iUGd%3neR`=SEilr?HHg#$4JV}a)vcg}ZBU)#FhQpK?(9&lxw`1r!+i3eKO=!V9YHFLNT3mVgBUCGlN)^bj22U_b|cgtv%tC+V2ZL5?|gJqG52|9^aVKYn8?pIbYf`4h>y&bXLaYZzCw~z>R;Txt(eJ?v@on#-7r2I8S%FO>?TNBKyj9(wpyv$^%c~PxN)&;(o+G(XI#}6%~=}bl`<N9+&JWfcy#s(;gXI!N=Uoc!TTk;Kni?>%)0=}dZbI%IaA?`F6Fy0fRFL!CUU9y0r(U3|PLs+~cB~97RWd%)X3!l3(>TmZN8HTl4<!a8i<xI*ETo`{NJ#U2tErX!IP1nSAJy&gkAER*5%lMXC3SG0L<-N`&rEhbWbF^uZsfAq3fq0KAM;Z<~)<DMsbZmkW8DrQZ8mA5t6a013S<uIydp8X|Pg;EFE@`e{W$N$<C(`X@Xgax(#p9~8wXEECnpNjGs-jdAe<WS=#1dHbdn9V8H5p!P?{a~flr}S=X(t9|*<!C*otScNv$n!nzu7!B<_Dmd>h>8T`wn1mto$}$GBi@b|Nm%extz_;H8N~=t|1p>0gu$YlckKhpKH}8?|m@&^Dp+E+y6ywiq3&5HQR*L-Do=f5ZBJ^M<N_XIThHR`Bd)&&>P?AMsPN8hl$t06Cz!>?HGa?Mw6n3QPfKIO1x-jN;?L<4(!qM2Yhz$-5q7v%iYc-M>j@#yqshz_`90B&uQ3XG(^lNv6(d{X%Js!jketot&8IUZfIgH!GFvrh@4!=zuen5hzY)H^gdCIo)coD!;^75WHPHk-TCi!iwrZ;(C6u<8k50O`LE(j5e*EYS!*;M@~&kOXwA~-<w@{|S#jAuS)*)Zu3lNO#~w(;e=d#E)zOCEE@z<Co$G8MF5P8ysN(wsUOZ&6iIVbA4X+64qa~^6K2>UhICd6qwr3uHm)Y9u7Ub$$uP<WAga&Mf*+Dw&EXs@U1_gIOTSa{_V^xede3Gea=(mM&&_^gp9+zQ{5?Vy$+I-A-GBNW`{kGh$c>%&qahM3Hz0{+k6ozw}xfIfW%hJLIHL#hp2<F=gqgX}{@LUe};%*gHj0Ib^lH=(mY2wPqZ6zPoOH#NM2Eb{8B7w5ot;T$2OsFRrSyZNWxxg9Titw;{N76nF2SX;`>9pr7R;cM(8|ZsNLHzP_-QuHGr>l@ENS1nih?TB7=D!saT&^tY6Kk7DTO%fATVm+vFQ+5(G*{LdoPR37e0D}_!5ppare=>V0DUyO*qUrKjCd>wA2`|?v?ohVoNB!AJ|_IXlHHFy!^*#yZU59~b1=?J7K@~m#d={+Go+S7J68zL$zsv4<QosH=vEvG#9@0@#qzME3W!^DpIP&mz-G57yi!CC12na*6@EROl3?4zI9UAG2|6efx2<Muk^Q}E*=;lMdamErXzTlQTn5w2@3O_=fbIS!BEqy5QP_F|oCU+BxUxdXr7^?swnt7#G%SJdir7Hh3G;m87$o`PuFj$f->PIPV4-g_m53<0TEV8JVAEExS=d6c0nXY&n&0gqt;t4SgYL-C$}lQbr}L=#NzJG_h5GfQ`1L3@jIlX^SRZtRpLaUgO4cwU?ri7FfGY=;(QD*_5CePC>GL?w**=A~_?7H!>sHkX_1ODi{_$&o*f*+vXbY<!s<`^bFldrX=rX_+lW<O8J1{h5W@t3#ElcK<XJ_{HX=ekD{ka4lP~Krj`$y!=m>g4oFUa<ykHW%^l<T#nyu8mwUf+V6+DWtRQIM%yPkk}V8j`I%8-jY4q=ndgBt+ZmwqU2D|0;G+OGovaUpRD!8L4Hp2m9sPeX;M`WPD;-9Ue%l^!&WD`@`3zOX=<p|G4+c_n0&3{g+?aedaahbSiXf-A`2<3qRt=>BtTK-Ww<7PO9Y0jounQ51?E^nOe?n0169*Ol2RU5Qtm7Rn13KFM0+aBq%DMu+mKA%)4>S04|QEKm5Vuw|73f_sZn?Tf4WOXAYX5-Me+w+c<v#Xmax0GrO<+5I#P=`!Dxj{?p#CUcCR&pV+~)B0xVupVGL)Jpf{_%?{o~bZUK5rN<o=ge~s3gO59^;McM<z-oASK@r&|Q<I)xxJ>6=_T&m_8kZ4`_mgTzo0Zav38-D^oVD^ycesgbGdXA{W-v%Od6I^?oV@WQc~3u8SWL#7x(U>MCfX7ah1WbX@hIOVGzdNBV9+*--^30k>Cxqt+~I3x!AM_5Q3tHAq+HrANn3D{OG;z9tle5vE;XLvNVBk5=t(2llr0}Q*HX?6#cX$2s_gIWV($@C;}(paB!^tO662`XaKy>7ld7>O_CC_e(2lS)oAZ}e>>%D-Sm5*+j~=J^Z8<q$-Tu5&JPMX#Z0oib39<vnD3lEyJMYb(Y`d9(<7G~ot|r=1F88!B!AWA@QL0*&=M>@R$F}y9VtWmI)^eFMTB|?($x9&j-T&_G-Iw>bS(~rUtoMQcmPuJ><7{Z}4*jbcqWv`RgcHNS^}{(z(c?TK=YI$<&2dkMQIbZ3IZV}|y0AsC*pCbhf6sN@fgfnWehXG&0ZGb2_9qH?(^-^Yj4qFx!$mKS$Ifa$_LCHWR}4@inl0g-+s;F=BM0ojIch%u|5fQc8eN=6{0%QDQB1xBn*LY3pco-(w=HOg8YBrh9kUGGyAgH9X7e|Ca~px%zFAVH31JyUj|&HX&<!?nv=H02iIDYl1F$gBSe)dR{<=<oc(aMFPWQ?sR-uX`18qpCJEe;1Is=k0Dbgbw=KUigF<^YbV!zlW=6m8cQrP|1-|W8hv&l!l{Nzv1!<u^XllPyQ{QRGGzjtSUqQC~sKob{TXAL$|=YRD<@t=h%_G^-rKBm_)okGxU!2NP4r0LoygjKi?g)pFfCVd)#<fzF?A%~QYtnr=)d(gVTc*?g`c3UtLfQTioM?-dTSx?m8s#U4l^N}i1JS%8nipmq*d{Sk$(6aYl+<W7FcJXfZJtK{Jy}&!e>7uM}8Io8|2pLMGVACyxM^nKNmP?Adsu_ILbC}DKKR0wkFUU_jyZl%ZfDGl_MjBeeRpkkrPKc4DyMf0%ZnD?D?e(e4mYKbf*Qs>eT%B}3V5V7O+T2X%&@pLjbhnj7Sw*d*KMHS(D|6!ZAlF5lSss4MzS;xY(&;obF3Q6=vppO>=2#=NoAQvTpJ!WDOnI!FhB>FUJAZN}-?_W{_D^smZvD|IUlAG{LTC967Qw)fZami$j~gGacf4NJ`Rk_FZXa#n$5Gc?s^`(T;(Q*l3`e+MkW;rGVu+TMxe*u}iKW5+{o0Fva4;6#o6mgV7JEk*+O0NxwCk<o&5eCpEIl1eKU}()EQeaZEUWwt9y8*cz4AIb22Sq257OlQk6zmS-H#{FzcYCnZwp(VN9YdaB|A{J%3r~N*I3!yw?S0|`WKv>0_QJjPYP~O!LnX*!%t(NjkzR%g%=wo@yLKl`*r<Y!d^hehnzhDAu?(>0QLg*Y39lxy^yV*2rIT|XsUlNkRf<wlM)d>Lt$vUL-cxPAuGx-Vk}ApEZPCP{aYeVGr#3+3|88}BihM{&EawNh6RO<xWX4WES>f7&|4b~F^YrNDI*fllBVH0_JwgVKSOmJS!XximSbQovoWZm1_X$(hGqJyvU|>_{WQ7k#cKc_c9w|}b_#BtTL_bu6(h;X8^68(ho60R?-dkUyxPD^5||e24ecy9R6VFcBiz(=H(fvAk5gd%GLD@`uTi45$G#}mR7D|VPE#xo;{s%GC(Ng_oO^9!BZxNm=$(eovP6jEmeQE%<FA5MF&~#0N&n$17dZ1~LI(UUBVGg4ox<u}GinF(p~ohjA^#;kkFJ~p04|7gu)}<l%%SM13Zu^rV?g4_WjNGDST=nEX;f-Mmw7Uy3u38W!c-HQ)o2AQ-6*Q!!Dxii(G2J>`XL@4%mm9Q(+bNa*jhjK&;<ylL8Nq|tuTmOV(BEG-9V8MTaH5qov873l$V?JcQ{;GMLY1@GHRt+fJv}s0i=c4+l+2%v;fV^$AkFz?h|4az5BaQK6-WX_Dg&TX`R5AvHtU2a<V6is_~Z?8})@_i$|9#Ai16Mw}E3cXo4=D2ElDX1f#SqHzzBh=vE}%;B2@tnqmhnW@CNP_Ev6)if!1$!B8HR5mFZSZ8j*hdpjRL{-U#c`zhxN7eGpx>)p7nZTqV1B{Q7MW~M9}1c;VG?Z|La9*HSGT_^*wmQh1KyLWr{?VnEWzQv}lR;$@!WH2e%)<BE=mFWv&V*%<i!ozH@BE0&O-B&-_`{0GiuU|R9yA{B#hYvqwh?d>tv@TqBfoKxoUqaTWY!u1QZo<Mq`P>7A9>iB%H$aX$%cZSPt|5hqGeUKKAYsG@hp2Hc&U3P;a#m#xG0X`czj~YBzL-4m7Krdn(Gs4h<{_D^5)Fm3;{VYf9UJCD(gltW8mb*2vlNe#snQ9B28(h<iu9a)hk1(9By>DoZ_;dmr_bLwck050)2CMdo(?0(BDAcmO8AtwH^hWS9scJ+!j>BkDB)PWU2j8zJBp*&rKE+X+iIcV1I-4@%Jje(N5;rt=~dqid#Hs989>_sF(#O>{xjKh7OM)f(9JKwsG^PAwax1&Bxek9g`|8yL*AzJtjz1zGmwQ<aW`p#=z(F6qjZk^T&>87#IloPb6?{s$vF(ORW|2LnTO!#92A3^^tEL{CpWv6ITV9Y;<x8mqh=>2CRFk!QCO*K_3MfQxucGcp@7)aIyMO}Uw9=`mc_!Wku)uWGAp-yzP=F%re>6QnGt|3=e-O=u@{=1_sWK0Nje+Zr>QeGQa_;4a3XwpCM5s*M~+1HauXlt)0EKtsZiF-icTj!jX!sz0IE1J{b&L9psG{orB>_4(I7(?#xb3IeoF{rsC{;#P>Wbhg_PHK*AhlsXnPpN594g9`^g~2fUd*E-?F!viH^-(+6Fz2fT_>gJrR6CN|n!)&OBpC`W8N1wW2{FksUcgJvw=U_oc`@D$4Ab^|J-%ZHiH3F@gllj_N4J4m*{gYdfySt~kzD4(Nx-731R<ABX=tlkY#V_u;Q6cYk{SoqyZ=!|S`RK96Amp86M*GoSta{U?6`iY$Aj79_h*KH#y@{_FAElXvdnopyRF_P-u~cK1gg?LG_A-%|{)+&|BpJ$LHi3+w8c=o|d=#tkAgDPrO1p7FXabjo;rn@dL~9?Ro=2cV@4E)|<SZd=HzkS?ZD#eOtlQba-T?4+@yH-M3aeCAR`sIrWwSlOug%`s!rLH9Au-B+`#S+_9jv4hn+`vAVnI%@s!K@%$>3q+`}U<=4`N3-pD8A_m@;fy(ZqC89Ww&Olq3mkb6jjHbK)0RK<TSHYjTM25(pth@nER;U<>ZY_$-=2)4@>%wbX{V9}Gm$+y+i#!OTnYH8yA&3+)4GFTp%R87BaRmKRb`Z3E5w$pS$WFDYV*pch?j<9rm4TsUac*bEkEo;TbBCR3qdv=)piR|UPW<1GA5S^?e)3&{M~d8&3RiKeT#*Az38T~zn$|y1kD=>wp{oEoNSzVqpq^=4ZGUtY7_^Z%U*nWTQ2@BnWXb8)0t1)302Q1?aXL<Aa}WatqxK%%FoPAZ;UoDbCGjjI$AIQ0P4VnXv>RN-Nd+qnYulae)ytdCS$(9AP;pyI?Q0NQ}Z(8AvaTDVKfju^!3XRub0fi<01EHA-0D&B>4K-Z>*oXa`u#&x_0)$+0}KbM><sD;pI(vG{-7dWX6+kvhp3euwx$fO0$p#=Ot}-sBBq9Q%NpRWY*(zo(a38Zt2-7-LX_WEYZ1@)syXO1@GT3TfOG2=m#a`zvT+7S$8gHIqN`XL)E6a%y_Gs_pX^NReV`Gdr8`~T>kI{JQtBKVeP*6#NNNZUn*!#EGO1x@Y4Xh#-vWQogKtxX4grn@~L((TVHz6#90jtwl3bx(vYMd^WoX$&lLqze{9I+wSgfqt=$5-#&piJ-KRtI5pI%bH)30^t%n<IgmjY^`|vss0sE(mBUAHvWRDC?#6xYfo>a5h=x%|tOsutxay|PJvPs3-)=k#dgIE!5Xnckyqg!idDcJ%JQ2~pM2d(51eUbG*AhOQf5n{sp$B9zKW*T4@M>5HH>8K$tiP($~V)r!5*;_GpfQsk-k`-U0igW6ZK*1VdxzxCbM@LnP-L#S~UPw)RZVTq(`sZrQkuRq)RnZvTylHESX~mqQtG;Z0@QN&Jk&feYwx{;_+H>T~YL6So(bi}<btURrr`c4^+GYi;$n}MPwWhU!WWO(~6?3^(;QlvV7==NRqNtSQ@QH)eD_ew7(wX*?l9{OR>Alx?Uw?A`{+mDFeeTV@U%j}m)LfR9qz%w(D0-iKR+hg%+;(j5cOT*=qI{g1LEF;nA;X*(!!1t!rkZ36U}Z#*@sNK*W#7mIk`d|O)XRL%fL8|(c2ywvQ5+}PVhZOZ+euNK7MvaNWHP(o?D5l5GnN_xKuU1{F%y7?DU%f&vB(q{b8C?e(x8}7H*IRsdEtOl`~OrARd6~ZAk&u+h)lI{&MEUyV=^F_%&cTej*WI_N{+RX-&Cg7S;CY}4>>lCRI>rdw4nB#?J5Q~<M)+k4@M>_t<cKCsg1GF45{TNuON!n|MeJJ`$f>QjnR%;QRdCp*<bS|gG;46%XY$i@n&*TCWjJFyDFA(R5jgH5H#yO`~aWr^#`w<J)3b|UGIaeR{K`spwH^luiyXh!`)lYPo91aJ!XFT`0i^z+xzf^y$|kAo_}s~>)qXd{Y}=RRkcpuNaH@8q=+)kLqK!79}4@<xqZ`7NbYT14$QA0R7lXQOGD>WKk^2*XBKHl_Q!y5+(JJ+h4MSUMgTu)sMt?NK$ysW^A}?r`}=3oPX~X<IA<$j^vw6v$Y#g2D9WB{z9k53ap8gn8t*|DW3_kW#WX-LrF=9r_Z^FvcSxMjqeCb3B}}^bP?>R}s2{{q<TdUxDdELRG)`yp2rJq1)=paUQ*V%vv92p_)#vqDar)cghrLB`v#H`t5G54<8>T0|!T'}

def _html_part(key: str) -> str:
    import base64, zlib
    return zlib.decompress(base64.b85decode(_HTML_PARTS[key])).decode('utf-8')

def _build_photo_urls(photos_dir: str, max_side: int = 620) -> list:

    import base64, io
    from PIL import Image
    urls = []
    if not photos_dir or not os.path.isdir(photos_dir):
        return urls
    for name in sorted(os.listdir(photos_dir)):
        if not name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            continue
        try:
            im = Image.open(os.path.join(photos_dir, name)).convert('RGB')
            w, h = im.size
            sc = max_side / max(w, h)
            if sc < 1:
                im = im.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, 'JPEG', quality=80, optimize=True)
            urls.append('data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode())
        except Exception:
            continue
    return urls

def _build_fontface(fonts_dir: str) -> str:

    import base64, tempfile
    chars = ''.join(chr(c) for c in range(32, 127)) + (
        '新春快乐万事如意圣诞福禄寿喜财安康吉祥平安夜钟声雪花开富贵年年有余恭喜发财团圆幸福美好岁岁平地回生')
    faces = []
    for fam, fn, do_sub in (('Great Vibes', 'GreatVibes-Regular.ttf', False),
                            ('Ma Shan Zheng', 'MaShanZheng-Regular.ttf', True),
                            ('Long Cang', 'LongCang-Regular.ttf', True)):
        path = os.path.join(fonts_dir, fn) if fonts_dir else ''
        if not path or not os.path.exists(path):
            continue
        try:
            if do_sub:
                try:
                    from fontTools import subset
                    out = os.path.join(tempfile.gettempdir(), 'sub_' + fn)
                    subset.main([path, '--text=' + chars, '--output-file=' + out,
                                 '--layout-features=*', '--no-hinting'])
                    data = open(out, 'rb').read()
                except Exception:
                    data = open(path, 'rb').read()
            else:
                data = open(path, 'rb').read()
            faces.append("@font-face{font-family:'%s';src:url(data:font/ttf;base64,%s) "
                         "format('truetype');font-display:swap}" % (
                             fam, base64.b64encode(data).decode()))
        except Exception:
            continue
    if not faces:
        return ''
    return ('/* 字体内嵌 */\n        '
            + '\n        '.join(faces) + '\n    ')

def export_html(path: str = '', photos_dir: str = '', fonts_dir: str = '') -> str:

    import json
    if not path:
        path = os.path.expanduser('~/Desktop/圣诞树 2.0.html')
    if not fonts_dir:
        for d in _font_dirs():
            if os.path.exists(os.path.join(d, 'GreatVibes-Regular.ttf')):
                fonts_dir = d
                break
    head = _html_part('head')
    css = _html_part('css')
    body = _html_part('body')
    js = _html_part('js')

    fontface = _build_fontface(fonts_dir)
    if fontface:
        css = css + '\n        ' + fontface
    photos = _build_photo_urls(photos_dir)
    js = js.replace('__PHOTOS__', json.dumps(photos))

    html = (head.rstrip() + '\n    <style>' + css + '        </style>\n</head>\n' + body
            + '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>\n    <script>'
            + js + '</script>\n</body>\n</html>\n')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    return path

def parse_args():
    ap = argparse.ArgumentParser(description='圣诞树 2.0')
    ap.add_argument('--photos', dest='photos_dir', default='', help='照片文件夹')
    ap.add_argument('--music', default='', help='背景音乐文件（wav/mp3/ogg）')
    ap.add_argument('--theme', default='xmas', choices=['xmas', 'cny'])
    ap.add_argument('--bg', default='black', choices=list(BACKGROUNDS.keys()))
    ap.add_argument('--title', default='', help='标题文字，留空用主题默认')
    ap.add_argument('--font-size', dest='font_size', type=float, default=5.0)
    ap.add_argument('--tree-height', dest='tree_height', type=int, default=TREE_HEIGHT_DEF)
    ap.add_argument('--rot-speed', dest='rot_speed', type=float, default=ROT_SPEED_DEF)
    ap.add_argument('--size', default='1280x800', help='窗口尺寸，如 1600x900')
    ap.add_argument('--no-hand', dest='no_hand', action='store_true', help='不启用手势识别')
    ap.add_argument('--run-seconds', dest='run_seconds', type=float, default=0)
    ap.add_argument('--screenshot', default='')
    ap.add_argument('--shot-time', dest='shot_time', type=float, default=0.8)
    ap.add_argument('--explode', action='store_true')
    ap.add_argument('--record-fps', dest='record_fps', type=int, default=60, choices=[30, 60])
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--keep-start', dest='keep_start', action='store_true',
                    help='截图时保留初始屏（默认有 --screenshot 时自动进入）')
    ap.add_argument('--debug-gl', dest='debug_gl', action='store_true')
    ap.add_argument('--out', dest='out_dir', default=os.getcwd(), help='录屏保存目录')
    ap.add_argument('--export-html', dest='export_html', nargs='?', const='DEFAULT',
                    default='', help='不渲染 3D，直接把 1:1 网页版 HTML 导出到桌面')
    ap.add_argument('--model', dest='model_path',
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models',
                                         'gesture_recognizer.task'))
    return ap.parse_args()

def main():
    try:
        import glfw
        import moderngl
    except ImportError as e:
        print('缺少依赖：', e)
        print('先执行：pip install -r requirements.txt')
        return 1
    cfg = parse_args()
    if getattr(cfg, 'export_html', ''):
        out = cfg.export_html
        if out == 'DEFAULT':
            out = os.path.expanduser('~/Desktop/圣诞树 2.0.html')
        path = export_html(out, cfg.photos_dir)
        print('✅ 已生成网页版:', path, '  %.1f MB' % (os.path.getsize(path) / 1e6))
        return 0

    try:
        w, h = cfg.size.lower().split('x')
        cfg.width, cfg.height = int(w), int(h)
    except Exception:
        cfg.width, cfg.height = 1280, 800
    if not cfg.title:
        cfg.title = 'Merry Christmas' if cfg.theme == 'xmas' else '新春快乐 万事如意'
    app = App(cfg)
    app.init_window()
    app.init_gl()
    app.init_scene()
    app.run()
    return 0

if __name__ == '__main__':
    sys.exit(main())
