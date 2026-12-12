from __future__ import annotations
import os
import sys
import time
import threading
import traceback

# Windowed exe has no console: make stdout/stderr safe for libraries that write to them.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")


def report(text):
    """Show the error in a message box and save it to crash_log.txt next to the exe."""
    for folder in (os.path.dirname(os.path.abspath(sys.argv[0])), os.environ.get("TEMP", ".")):
        try:
            with open(os.path.join(folder, "crash_log.txt"), "w", encoding="utf-8") as f:
                f.write(text)
            break
        except Exception:
            pass
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, text[-1800:], "Astro Star Stack Studio - error", 0x10)
    except Exception:
        print(text)


# ===== image IO =====
"""Universal image loading -> RGB uint16 arrays, and uncompressed saving."""
import os
import numpy as np
import cv2

try:
    import rawpy
except Exception:  # pragma: no cover
    rawpy = None

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pillow_heif = None

from PIL import Image, ImageOps

RAW_EXT = {".dng", ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2",
           ".orf", ".rw2", ".raf", ".pef", ".srw", ".3fr", ".iiq", ".erf", ".kdc",
           ".mrw", ".x3f", ".rwl"}
HEIF_EXT = {".heic", ".heif", ".hif", ".avif"}
STD_EXT = {".jpg", ".jpeg", ".jpe", ".png", ".tif", ".tiff", ".bmp", ".webp", ".jp2"}
ALL_EXT = RAW_EXT | HEIF_EXT | STD_EXT


def is_supported(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in ALL_EXT


def natural_key(path: str):
    """Natural order: burst 2 < burst 10 < burst 100 (numbers compared as numbers)."""
    import re
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def sort_paths(paths, mode: str = "name") -> list[str]:
    if mode == "date":
        return sorted(paths, key=lambda p: (os.path.getmtime(p), natural_key(p)))
    return sorted(paths, key=lambda p: (os.path.dirname(p).lower(), natural_key(p)))


def list_images(folder: str) -> list[str]:
    files = [os.path.join(folder, f) for f in os.listdir(folder) if is_supported(f)]
    return sort_paths(files)


def _to_u16(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint16:
        return arr
    if arr.dtype == np.uint8:
        return (arr.astype(np.uint16) << 8) | arr.astype(np.uint16)  # exact 0..65535 scaling
    if arr.dtype in (np.float32, np.float64):
        return np.clip(arr * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    return arr.astype(np.uint16)


def load_image(path: str, half_size: bool = False) -> np.ndarray:
    """Return HxWx3 RGB uint16. half_size speeds RAW decoding for previews."""
    ext = os.path.splitext(path)[1].lower()

    if ext in RAW_EXT:
        if rawpy is None:
            raise RuntimeError("rawpy is not installed (needed for RAW/DNG files)")
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True,
                                  output_bps=16, half_size=half_size,
                                  gamma=(2.222, 4.5))
        return rgb

    if ext in HEIF_EXT:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        # Try for >8-bit data first
        try:
            hf = pillow_heif.open_heif(path, convert_hdr_to_8bit=False)
            if hf.mode.startswith("RGB") and "16" in hf.mode:
                arr = np.asarray(hf)
                arr = arr[..., :3]
                # pillow-heif returns 10/12-bit values left-aligned in 16 bits
                return _to_u16(arr)
        except Exception:
            pass
        im = im.convert("RGB")
        return _to_u16(np.asarray(im))

    # Standard formats via OpenCV (keeps 16-bit PNG/TIFF), Pillow as fallback
    data = np.fromfile(path, dtype=np.uint8)  # works with unicode Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return _to_u16(np.asarray(im))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if ext in (".jpg", ".jpeg", ".jpe"):
        try:  # honour EXIF orientation for JPEG
            o = Image.open(path).getexif().get(274, 1)
            if o != 1:
                img = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        except Exception:
            pass
    return _to_u16(img)


def load_preview(path: str, max_side: int = 1280) -> np.ndarray:
    img = load_image(path, half_size=True)
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def save_uncompressed(path: str, rgb16: np.ndarray, bits: int = 16) -> str:
    """Save as PNG (16/8-bit, stored without compression), uncompressed TIFF, or BMP.
    Works with non-ASCII Windows paths."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        arr = rgb16 if bits == 16 else (rgb16 >> 8).astype(np.uint8)
        params = [cv2.IMWRITE_TIFF_COMPRESSION, 1]
    elif ext == ".png":
        arr = rgb16 if bits == 16 else (rgb16 >> 8).astype(np.uint8)
        params = [cv2.IMWRITE_PNG_COMPRESSION, 0]
    elif ext == ".bmp":
        arr = (rgb16 >> 8).astype(np.uint8)
        params = []
    else:
        raise ValueError("Output must be .png, .tif/.tiff or .bmp")
    ok, buf = cv2.imencode(ext, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise RuntimeError("Could not encode image")
    buf.tofile(path)
    return path
# ===== engine =====
import subprocess
import tempfile
from typing import Callable, Sequence
import math
from dataclasses import dataclass
import imageio_ffmpeg

Progress = Callable[[int, int, str], None]
Cancel = Callable[[], bool]


def _noop(*a): pass
def _never(): return False


def _fit_size(img, size):
    if size is None:
        return img
    w, h = size
    if img.shape[1] == w and img.shape[0] == h:
        return img
    interp = cv2.INTER_AREA if w * h <= img.shape[0] * img.shape[1] else cv2.INTER_LANCZOS4
    return cv2.resize(img, (w, h), interpolation=interp)


# ===== hot-pixel and noise cleanup =====
import warnings


class HotPixelFixer:
    """Repairs known hot pixels by replacing them with the median of their clean neighbours."""

    def __init__(self, mask):
        self.shape = mask.shape
        self.ys, self.xs = np.nonzero(mask)
        r = 3
        offs = np.array([(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if (dy, dx) != (0, 0)])
        h, w = mask.shape
        self.iy = np.clip(self.ys[:, None] + offs[None, :, 0], 0, h - 1)
        self.ix = np.clip(self.xs[:, None] + offs[None, :, 1], 0, w - 1)
        self.valid = ~mask[self.iy, self.ix]

    @property
    def count(self):
        return int(len(self.ys))

    def apply(self, img):
        if img.shape[:2] != self.shape or self.count == 0:
            return img
        out = img.copy()
        step = 50000
        for a in range(0, self.count, step):
            sl = slice(a, a + step)
            vals = img[self.iy[sl], self.ix[sl]].astype(np.float32)      # (N, 48, 3)
            vals[~self.valid[sl]] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                repl = np.nanmedian(vals, axis=1)
            ok = ~np.isnan(repl).any(axis=1)
            if out.dtype == np.uint16:
                out[self.ys[sl][ok], self.xs[sl][ok]] = np.clip(repl[ok], 0, 65535).astype(np.uint16)
            else:
                out[self.ys[sl][ok], self.xs[sl][ok]] = repl[ok]
        return out


def build_hot_pixel_fixer(files, sensitivity=5, samples=12, progress=_noop, cancel=_never):
    """
    Hot pixels stay on the same sensor pixel while stars drift, so a spot that is bright
    compared with its surroundings in most sampled frames (and is tiny) is a hot pixel.
    Returns a HotPixelFixer, or None if there are too few photos to tell.
    """
    if len(files) < 3:
        return None
    idx = np.unique(np.linspace(0, len(files) - 1, min(samples, len(files))).astype(int))
    thr = max(6, 22 - 2 * sensitivity) * 257
    counts = None
    for j, i in enumerate(idx):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(j, len(idx), f"Looking for hot pixels {j+1}/{len(idx)}")
        ch = load_image(files[i]).max(axis=2)
        hot = (ch.astype(np.int32) - cv2.medianBlur(ch, 5).astype(np.int32)) > thr
        if counts is None:
            counts = hot.astype(np.uint16)
        elif hot.shape == counts.shape:
            counts += hot
    need = max(2, int(np.ceil(0.6 * len(idx))))
    mask = (counts >= need).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = np.zeros(num, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] <= 12          # tiny spots only (not lamps)
    mask = cv2.dilate(small[labels].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    fixer = HotPixelFixer(mask)
    return fixer if fixer.count else None


def denoise_frame(img16, level):
    """level 0 off | 1 light (colour noise) | 2 medium | 3 strong (adds edge-preserving brightness denoise).
    Colour noise is smoothed at reduced resolution (fast); brightness detail is kept sharp."""
    if level <= 0:
        return img16
    y, cr, cb = cv2.split(cv2.cvtColor(img16, cv2.COLOR_RGB2YCrCb))
    h, w = y.shape
    k = 4 if max(h, w) >= 1600 else 2
    sig = {1: 1.5, 2: 2.5, 3: 3.5}[level] / k

    def smooth(c):
        small = cv2.resize(c, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sig)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    cr, cb = smooth(cr), smooth(cb)
    if level >= 2:
        strength = {2: 2.0, 3: 5.0}[level] * 257
        search = {2: 11, 3: 15}[level]
        y = cv2.fastNlMeansDenoising(y, [strength], None, 5, search, cv2.NORM_L1)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2RGB)


# ===== stabilization (removes tripod shake, wind jitter and slow drift) =====
class Stabilizer:
    """Per-frame translation (plus a small zoom that hides the borders)."""

    def __init__(self, path_frac, mode="lock", smooth_frames=15):
        path = np.asarray(path_frac, np.float64)               # (N, 2) displacement vs frame 0, fraction of w/h
        if mode == "lock":
            corr = -path
        else:                                                   # smooth: keep slow drift, remove jitter
            k = max(3, int(smooth_frames) | 1)
            pad = k // 2
            sm = np.stack([np.convolve(np.pad(path[:, a], pad, mode="edge"), np.ones(k) / k, mode="valid")
                           for a in (0, 1)], axis=1)
            corr = sm - path
        self.corr = corr
        self.max_shift = float(np.abs(corr).max()) if len(corr) else 0.0
        self.zoom = 1.0 if self.max_shift < 0.0004 else min(1.2, 1.0 + 2.0 * self.max_shift + 0.004)

    def matrix(self, i, w, h):
        s = self.zoom
        return np.array([[s, 0, (1 - s) * w / 2 + self.corr[i, 0] * w],
                         [0, s, (1 - s) * h / 2 + self.corr[i, 1] * h]], np.float32)

    def warp(self, arr, i):
        if self.max_shift < 0.0004:
            return arr
        h, w = arr.shape[:2]
        return cv2.warpAffine(arr, self.matrix(i, w, h), (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT101)

    def point(self, i, x, y, w, h):
        M = self.matrix(i, w, h)
        return (M[0, 0] * x + M[0, 2], M[1, 1] * y + M[1, 2])


def _stab_feature(path, region, est_w=640):
    """Brightness-independent edge map (gradient magnitude) of the ground (bottom half) or whole frame."""
    ext = os.path.splitext(path)[1].lower()
    img = load_image(path, half_size=(ext in RAW_EXT))
    h, w = img.shape[:2]
    sc = min(1.0, est_w / w)
    if sc < 1:
        img = cv2.resize(img, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
    g = np.sqrt(img.astype(np.float32).mean(axis=2) / 65535.0)         # lift dark detail
    eh, ew = g.shape
    y0 = int(eh * 0.5) if region == "ground" else 0
    g = cv2.GaussianBlur(g[y0:], (0, 0), 1.0)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return mag / (float(mag.mean()) + 1e-6), ew, eh


def compute_stabilization(files, mode="lock", region="ground", smooth_frames=15,
                          progress=_noop, cancel=_never):
    """mode: 'lock' (fixed camera) or 'smooth' (keeps slow drift). region: 'ground' or 'all'."""
    n = len(files)
    if n < 2 or mode not in ("lock", "smooth"):
        return None
    path = np.zeros((n, 2))
    ref = prev = win = None
    ew = eh = 1
    for i, f in enumerate(files):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(i, n, f"Analysing camera shake {i+1}/{n}")
        feat, ew, eh = _stab_feature(f, region)
        if ref is None:
            ref = prev = feat
            win = cv2.createHanningWindow((feat.shape[1], feat.shape[0]), cv2.CV_32F)
            continue
        (dx, dy), resp = cv2.phaseCorrelate(ref, feat, win)
        if resp > 0.04 and abs(dx) < 0.3 * ew and abs(dy) < 0.3 * eh:
            path[i] = (dx, dy)
        else:                                                   # weak match: chain from previous frame
            (pdx, pdy), presp = cv2.phaseCorrelate(prev, feat, win)
            path[i] = path[i - 1] + ((pdx, pdy) if presp > 0.02 and abs(pdx) < 0.2 * ew and abs(pdy) < 0.2 * eh else (0, 0))
        prev = feat
    path[:, 0] /= ew
    path[:, 1] /= eh
    return Stabilizer(path, mode, smooth_frames)


@dataclass
class CometParams:
    """Settings for Forward / Reverse Comet trails."""
    length: int = 60              # tail length in frames (10..300 in the UI)
    fade: float = 0.6             # 0..1  0 = gentle dimming, 1 = tail fades out completely
    tail_opacity: float = 1.0     # 0..1  brightness of the whole tail
    head_brightness: float = 1.0  # 0..2  brightness of the newest frame (the comet head)
    smoothness: float = 0.0       # 0..1  fills the gaps between frames so tails look continuous

    def clamped(self):
        return CometParams(length=int(min(max(self.length, 1), 1000)),
                           fade=float(min(max(self.fade, 0.0), 1.0)),
                           tail_opacity=float(min(max(self.tail_opacity, 0.0), 1.0)),
                           head_brightness=float(min(max(self.head_brightness, 0.0), 2.0)),
                           smoothness=float(min(max(self.smoothness, 0.0), 1.0)))


def _comet_decay(p):
    """Per-frame brightness multiplier: after `length` frames the tail is at 25 % (fade 0)
    down to 2 % (fade 1) of its original brightness and keeps dimming beyond that."""
    floor = 0.25 - 0.23 * p.fade
    return floor ** (1.0 / max(p.length, 1))


def _check_space(folder, need):
    """Stop early with a clear message instead of failing half-way when the disk is too small."""
    free = shutil.disk_usage(folder).free
    if free < need * 1.03:
        raise OSError(f"Not enough free disk space: about {need / 1e9:.1f} GB needed, "
                      f"only {free / 1e9:.1f} GB free on that drive.")


TRAIL_BLENDS = ("lighten", "average", "screen", "additive")


class TrailAccumulator:
    """Running star-trail stack.
    still-image blends:  'lighten' (brightest pixel wins) | 'average' | 'screen' | 'additive'
    comets:              'forward' (tail behind the stars) | 'reverse' (tail ahead of the stars)
                         Feed the frames in the order they should be processed - for 'reverse'
                         the caller supplies them newest-first.
                         'comet' is the old name; it behaves like 'forward'.
    """

    def __init__(self, mode="lighten", comet_length=0.5, gap_fill=False, comet=None, star_gain=1.0):
        if mode == "comet":
            mode = "forward"
            if comet is None:
                comet = CometParams(length=int(10 + comet_length * 290))
        if mode not in TRAIL_BLENDS + ("forward", "reverse"):
            raise ValueError(f"Unknown trail mode: {mode}")
        self.mode = mode
        self.comet = mode in ("forward", "reverse")
        self.gap_fill = gap_fill
        self.gain = star_gain
        self.shape = None
        self.acc = None            # lighten result (uint16)
        self.f = None              # float state for average / screen / additive
        self.count = 0
        self.prev = None
        if self.comet:
            p = (comet or CometParams()).clamped()
            self.decay = _comet_decay(p)
            self.sqd = math.sqrt(self.decay)
            self.tail, self.head, self.smooth = p.tail_opacity, p.head_brightness, p.smoothness
            self.S = None          # brightest decayed value seen so far, per pixel
            self.fprev = None
            self.out = None

    def add(self, img, want=True):
        if self.shape is None:
            self.shape = img.shape
        elif img.shape != self.shape:
            img = cv2.resize(img, (self.shape[1], self.shape[0]), interpolation=cv2.INTER_AREA)
        if self.gain != 1.0:
            img = np.clip(img.astype(np.float32) * self.gain, 0, 65535).astype(np.uint16)
        if self.comet:
            self._add_comet(img)
        else:
            self._add_blend(img)
        self.prev = img
        return self.image() if want else None

    def _add_blend(self, img):
        m = self.mode
        if m == "lighten":
            if self.acc is None:
                self.acc = img.copy()
            else:
                self.acc = np.maximum(self.acc, img)
                if self.gap_fill and self.prev is not None:
                    mid = ((self.prev.astype(np.uint32) + img.astype(np.uint32)) >> 1).astype(np.uint16)
                    self.acc = np.maximum(self.acc, mid)
        elif m == "average":
            self.f = img.astype(np.float32) if self.f is None else self.f + img
            self.count += 1
        elif m == "screen":                       # 1 - prod(1 - x): keep the running product
            x = 1.0 - img.astype(np.float32) * (1.0 / 65535.0)
            self.f = x if self.f is None else self.f * x
        else:                                     # additive, clips at pure white
            self.f = img.astype(np.float32) if self.f is None else np.minimum(self.f + img, 65535.0)

    def _add_comet(self, img):
        cur = img.astype(np.float32)
        if self.S is None:
            self.S = np.zeros_like(cur)
        S = self.S
        S *= self.decay                           # every older frame is one step dimmer
        if self.smooth > 0 and self.fprev is not None:
            mid = (self.fprev + cur) * (0.5 * (1.0 + self.smooth))   # ghost between two frames
            np.minimum(mid, 65535, out=mid)
            mid *= self.sqd
            np.maximum(S, mid, out=S)
        out = S * self.tail
        np.maximum(out, cur * self.head, out=out)
        np.minimum(out, 65535, out=out)
        np.maximum(S, cur, out=S)
        self.fprev = cur
        self.out = out.astype(np.uint16)

    def image(self):
        m = self.mode
        if self.comet:
            return self.out
        if m == "lighten":
            return self.acc
        if m == "average":
            return np.clip(self.f / max(self.count, 1) + 0.5, 0, 65535).astype(np.uint16)
        if m == "screen":
            return np.clip((1.0 - self.f) * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        return np.clip(self.f + 0.5, 0, 65535).astype(np.uint16)


# ---------------------------------------------------------------- star trails
def stack_star_trails(files, mode="lighten", comet_length=0.5, gap_fill=False,
                      hot_pixels=False, hot_sensitivity=5, denoise=0,
                      progress=_noop, cancel=_never, comet=None, star_gain=1.0,
                      opacity=1.0, exposure=0.0):
    """Stack all frames into one image. Streams one frame at a time (low memory).
    mode: lighten | average | screen | additive | forward | reverse   (see TrailAccumulator)
    forward comet: the picture ends on the LAST frame (head there, tail fading back in time)
    reverse comet: the picture starts at the FIRST frame (head there, tail fading forward in time)
    star_gain: multiplies every frame before blending (1.0 = unchanged)
    opacity:   0..1 - how strongly the trails are laid over the first frame (blend modes only)
    exposure:  final brightness change in stops (EV)
    """
    if not files:
        raise ValueError("No images selected")
    fixer = build_hot_pixel_fixer(files, hot_sensitivity, progress=progress, cancel=cancel) if hot_pixels else None
    acc = TrailAccumulator(mode, comet_length, gap_fill, comet, star_gain)
    order = list(files)[::-1] if mode == "reverse" else list(files)
    n = len(order)
    ref = None
    for i, f in enumerate(order):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(i, n, f"Stacking {os.path.basename(f)}")
        img = load_image(f)
        if fixer is not None:
            img = fixer.apply(img)
        img = denoise_frame(img, denoise)
        if ref is None and opacity < 1.0 and not acc.comet:
            ref = img.copy()
        acc.add(img, want=False)
    out = acc.image()
    if ref is not None:
        if ref.shape != out.shape:
            ref = cv2.resize(ref, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
        out = (ref.astype(np.float32) * (1.0 - opacity) + out.astype(np.float32) * opacity + 0.5).astype(np.uint16)
    if exposure:
        out = np.clip(out.astype(np.float32) * (2.0 ** exposure), 0, 65535).astype(np.uint16)
    progress(n, n, "Done")
    return out


# ------------------------------------------------------------------ timelapse
def _luma(img16):
    return float(img16[::8, ::8].mean())


def compute_deflicker_gains(files, window=7, progress=_noop, cancel=_never):
    lum = []
    for i, f in enumerate(files):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(i, len(files), f"Measuring brightness {i+1}/{len(files)}")
        lum.append(max(_luma(load_image(f, half_size=True)), 1.0))
    lum = np.array(lum)
    k = max(1, window | 1)
    pad = k // 2
    padded = np.pad(lum, pad, mode="edge")
    smooth = np.convolve(padded, np.ones(k) / k, mode="valid")
    return list(np.clip(smooth / lum, 0.5, 2.0))


_ENC_CACHE = {}


def _has_encoder(ffmpeg, name):
    if name not in _ENC_CACHE:
        try:
            flags = 0x08000000 if os.name == "nt" else 0
            out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True,
                                 text=True, creationflags=flags).stdout
            _ENC_CACHE[name] = name in out
        except Exception:
            _ENC_CACHE[name] = False
    return _ENC_CACHE[name]


def render_timelapse(files, out_path, fps=24.0, size=None, deflicker=False, deflicker_window=7,
                     fmt="mp4", trail_mode=None, comet_length=0.6, gap_fill=False, comet=None,
                     hold_seconds=0.0, meteors=None, meteor_persist=2.0, meteor_mark=False, meteor_boost=1.0,
                     hot_pixels=False, hot_sensitivity=5, denoise=0,
                     stabilize=None, stab_region="ground", blend=1,
                     progress=_noop, cancel=_never):
    """
    fmt: "mp4" (H.264, high quality) | "avi_raw" (uncompressed 8-bit AVI) | "tiff_seq" (16-bit TIFF folder)
    trail_mode: None = normal timelapse
                "lighten" = star trails grow frame by frame
                "forward" = Forward Comet: tail behind the stars (settings in `comet`, a CometParams)
                "reverse" = Reverse Comet: tail ahead of the stars. Computed back-to-front, so the
                            finished frames are parked in a temporary file next to the output
                            (about the size of an uncompressed 8-bit video) and replayed in order.
                "comet"   = old name for "forward"
    hold_seconds: for video, keep the final frame on screen this long.
    """
    if not files:
        raise ValueError("No images selected")
    if trail_mode == "reverse" and meteors:
        raise ValueError("Meteor highlights can't be combined with Reverse Comet trails.")
    gains = None
    if deflicker and trail_mode is None:
        gains = compute_deflicker_gains(files, deflicker_window, progress, cancel)

    fixer = build_hot_pixel_fixer(files, hot_sensitivity, progress=progress, cancel=cancel) if hot_pixels else None
    stab = compute_stabilization(files, stabilize, stab_region, progress=progress, cancel=cancel) if stabilize else None
    first = load_image(files[0])
    if size is None:
        size = (first.shape[1], first.shape[0])
    size = (size[0] // 2 * 2, size[1] // 2 * 2)

    proc = None
    errlog = None
    if fmt in ("mp4", "avi_raw"):
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-an"]
        if fmt == "mp4":
            # BT.709 colour matrix + tags so colours match what players expect (HD/4K standard)
            cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"]
            tags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
            if _has_encoder(ff, "libx264"):
                cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "14"] + tags + ["-movflags", "+faststart"]
            else:
                cmd += ["-c:v", "mpeg4", "-q:v", "2"] + tags
        else:
            cmd += ["-c:v", "rawvideo", "-pix_fmt", "bgr24"]
        cmd.append(out_path)
        errlog = tempfile.TemporaryFile()
        flags = 0x08000000 if os.name == "nt" else 0
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errlog, creationflags=flags)
    elif fmt == "tiff_seq":
        os.makedirs(out_path, exist_ok=True)
    else:
        raise ValueError(f"Unknown format {fmt}")

    def ffmpeg_error():
        try:
            errlog.seek(0)
            return errlog.read().decode(errors="replace")[-600:].strip()
        except Exception:
            return ""

    def write_raw(data):
        try:
            proc.stdin.write(data)
        except (BrokenPipeError, OSError):
            proc.wait()
            raise RuntimeError("Video encoder stopped: " + ffmpeg_error())

    def to_bytes(img16):
        return np.ascontiguousarray(cv2.cvtColor((img16 >> 8).astype(np.uint8), cv2.COLOR_RGB2BGR)).tobytes()

    def write(img16, idx):
        if proc is not None:
            write_raw(to_bytes(img16))
        else:
            save_uncompressed(os.path.join(out_path, f"frame_{idx:06d}.tif"), img16, 16)

    acc = TrailAccumulator(trail_mode, comet_length, gap_fill, comet) if trail_mode else None
    n = len(files)
    last = None
    by_path = meteors["by_path"] if meteors else {}
    det_size = meteors["det_size"] if meteors else None
    glow = None
    buf = []                                      # recent frames for smoothing
    marks = []                                    # (last_frame_index, center, radius)
    decay = 0.03 ** (1.0 / max(1.0, meteor_persist * fps)) if meteor_persist > 0 else 0.0
    buffered = trail_mode == "reverse" and proc is not None   # reverse comet video: park frames on disk
    ptotal = 2 * n if buffered else n
    order = range(n - 1, -1, -1) if trail_mode == "reverse" else range(n)
    out_dir = out_path if fmt == "tiff_seq" else os.path.dirname(os.path.abspath(out_path))
    tmpdir = bf = last_bytes = None
    try:
        if fmt == "avi_raw" or fmt == "tiff_seq":
            _check_space(out_dir, n * size[0] * size[1] * (3 if fmt == "avi_raw" else 6))
        if buffered:
            _check_space(out_dir, n * size[0] * size[1] * 3)
            tmpdir = tempfile.mkdtemp(prefix=".startrail_buffer_", dir=out_dir)
            bf = open(os.path.join(tmpdir, "buffer.raw"), "wb")
        for step, i in enumerate(order):
            f = files[i]
            if cancel():
                raise InterruptedError("Cancelled")
            progress(step, ptotal, f"Rendering frame {step+1}/{n}")
            img = first if i == 0 else load_image(f)
            if fixer is not None:
                img = fixer.apply(img)              # repair hot pixels at full resolution first
            if stab is not None:
                img = stab.warp(img, i)             # remove camera shake at full resolution
            img = _fit_size(img, size)
            img = denoise_frame(img, denoise)
            if gains is not None:
                img = np.clip(img.astype(np.float32) * gains[i], 0, 65535).astype(np.uint16)
            raw = img                               # sharp, unblended frame (used for meteors)
            if blend > 1 and trail_mode is None:
                buf.append(img)
                buf = buf[-blend:]
                tot = buf[0].astype(np.uint32)
                for b_ in buf[1:]:
                    tot += b_
                img = (tot // len(buf)).astype(np.uint16)
            if acc is not None:
                img = acc.add(img)
            if meteors:
                if glow is not None:
                    glow = glow * decay
                evs = by_path.get(f)
                if evs:
                    m = _event_mask(evs, det_size, size)
                    if stab is not None:
                        m = stab.warp(m[..., 0], i)[..., None]        # keep the meteor mask aligned
                    contrib = _boost_meteor(raw, m, meteor_boost)
                    glow = contrib if glow is None else np.maximum(glow, contrib)
                    for e in evs:
                        sx = size[0] / det_size[0]
                        cx_, cy_ = e["center"][0] * sx, e["center"][1] * sx
                        if stab is not None:
                            cx_, cy_ = stab.point(i, cx_, cy_, size[0], size[1])
                        marks.append((i + max(1, int(fps)), (int(cx_), int(cy_)),
                                      int(e["length"] * sx * 0.7) + 25))
                if glow is not None:
                    img = np.maximum(img, np.clip(glow, 0, 65535).astype(np.uint16))
                if meteor_mark:
                    marks = [mk for mk in marks if mk[0] > i]
                    if marks:
                        img = img.copy()
                        for _, ctr, rad in marks:
                            cv2.circle(img, ctr, rad, (65535, 54000, 15000), max(2, size[0] // 600), cv2.LINE_AA)
            if buffered:
                b8 = to_bytes(img)
                bf.write(b8)
                if step == 0:
                    last_bytes = b8                  # the frame that plays last
            else:
                write(img, i + 1)
                last = img
        if buffered:
            bf.close()
            frame_bytes = size[0] * size[1] * 3
            with open(os.path.join(tmpdir, "buffer.raw"), "rb") as rf:
                for step, pos in enumerate(range(n - 1, -1, -1)):       # play oldest frame first
                    if cancel():
                        raise InterruptedError("Cancelled")
                    progress(n + step, ptotal, f"Writing video {step+1}/{n}")
                    rf.seek(pos * frame_bytes)
                    write_raw(rf.read(frame_bytes))
            if hold_seconds > 0 and last_bytes is not None:
                for _ in range(int(round(hold_seconds * fps))):
                    write_raw(last_bytes)
        elif proc is not None and hold_seconds > 0 and last is not None:
            for _ in range(int(round(hold_seconds * fps))):
                write(last, n)
        if proc is not None:
            proc.stdin.close()
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError("Video encoder failed: " + ffmpeg_error())
    except BaseException:
        if proc is not None:
            try: proc.stdin.close()
            except Exception: pass
            try: proc.kill()
            except Exception: pass
            try: proc.wait(timeout=5)
            except Exception: pass
            try: os.remove(out_path)                 # don't leave a broken half-written video
            except OSError: pass
        raise
    finally:
        if bf is not None:
            try: bf.close()
            except Exception: pass
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
        if errlog is not None:
            errlog.close()
    progress(n, n, "Done")
    return out_path


# ===== meteor detection =====
import shutil


def _meteor_gray(path, max_side=1600):
    ext = os.path.splitext(path)[1].lower()
    img = load_image(path, half_size=(ext in RAW_EXT))
    g = cv2.cvtColor((img >> 8).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    sc = max_side / max(h, w)
    if sc < 1:
        g = cv2.resize(g, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def _angle_diff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def detect_meteors(files, sensitivity=5, min_length=30, ignore_satellites=True,
                   ignore_bottom=0.0, progress=_noop, cancel=_never):
    """
    Finds short bright streaks that appear in one or two frames.
    sensitivity 1..10 (higher finds fainter meteors, but more false hits)
    min_length: shortest streak, in pixels at 1600 px image width
    ignore_satellites: drop streaks that continue over 3+ consecutive frames (planes, satellites)
    ignore_bottom: fraction (0..0.8) of the frame height, counted from the bottom, to skip (ground, cars, shake)
    Returns {"events": [...], "rejected": int, "det_size": (w, h), "n": int}
    """
    n = len(files)
    if n < 2:
        raise ValueError("Need at least 2 photos to look for meteors")
    thr = max(8, 46 - 4 * sensitivity)
    k5 = np.ones((5, 5), np.uint8)
    cands = []
    prev_g, cur_g, next_g = None, _meteor_gray(files[0]), _meteor_gray(files[1])
    det_size = (cur_g.shape[1], cur_g.shape[0])
    diag = (det_size[0] ** 2 + det_size[1] ** 2) ** 0.5
    for i in range(n):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(i, n, f"Looking for meteors {i+1}/{n}")
        refs = [g for g in (prev_g, next_g) if g is not None]
        ref = cv2.dilate(refs[0] if len(refs) == 1 else np.maximum(refs[0], refs[1]), k5)
        mask = (cv2.subtract(cur_g, ref) > thr).astype(np.uint8)
        if ignore_bottom > 0:
            mask[int(mask.shape[0] * (1.0 - ignore_bottom)):] = 0
        if 0 < mask.sum() and mask.mean() < 0.04:       # skip global flashes (clouds, headlights)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
            num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for k in range(1, num):
                if stats[k, cv2.CC_STAT_AREA] < 6:
                    continue
                x, y, w, h = [int(v) for v in stats[k, :4]]
                comp = labels[y:y + h, x:x + w] == k
                ys, xs = np.nonzero(comp)
                pts = np.column_stack([xs + x, ys + y]).astype(np.float32)
                (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
                long_, short_ = max(rw, rh), max(min(rw, rh), 1.0)
                if long_ < min_length or long_ / short_ < 3.5:
                    continue
                ang = (ang if rw >= rh else ang + 90) % 180
                cands.append(dict(frame=i, path=files[i], length=float(long_), angle=float(ang),
                                  center=(float(cx), float(cy)), bbox=(x, y, w, h),
                                  patch=comp.astype(np.uint8)))
        prev_g, cur_g = cur_g, next_g
        next_g = _meteor_gray(files[i + 2]) if i + 2 < n else None

    rejected = 0
    if ignore_satellites and cands:
        parent = list(range(len(cands)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        by_frame = {}
        for idx, c in enumerate(cands):
            by_frame.setdefault(c["frame"], []).append(idx)
        for idx, c in enumerate(cands):
            for pj in by_frame.get(c["frame"] - 1, []):
                p = cands[pj]
                d = ((c["center"][0] - p["center"][0]) ** 2 + (c["center"][1] - p["center"][1]) ** 2) ** 0.5
                if _angle_diff(c["angle"], p["angle"]) < 20 and d < 0.35 * diag:
                    parent[find(idx)] = find(pj)
        sizes = {}
        for idx in range(len(cands)):
            sizes[find(idx)] = sizes.get(find(idx), 0) + 1
        kept = [c for idx, c in enumerate(cands) if sizes[find(idx)] < 3]
        rejected = len(cands) - len(kept)
        cands = kept
    progress(n, n, "Done")
    return {"events": cands, "rejected": rejected, "det_size": det_size, "n": n}


def _event_mask(evs, det_size, out_size):
    """Soft 0..1 mask (H, W, 1) of the meteor streaks of one frame at output size."""
    dw, dh = det_size
    ow, oh = out_size
    m = np.zeros((dh, dw), np.uint8)
    for e in evs:
        x, y, w, h = e["bbox"]
        m[y:y + h, x:x + w] |= e["patch"]
    m = cv2.resize(m * 255, (ow, oh), interpolation=cv2.INTER_LINEAR)
    k = max(3, int(round(2.5 * ow / dw)) * 2 + 1)
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, k / 3))
    return (m.astype(np.float32) / 255.0)[..., None]


def _sky_level(img16):
    """Smooth estimate of the sky brightness around every pixel (streaks and stars average away)."""
    h, w = img16.shape[:2]
    f = max(1, w // 800)
    small = cv2.resize(img16, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 6)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _boost_meteor(frame16, mask, boost=1.0):
    """Meteor pixels inside the soft mask, with only the streak's light above the sky multiplied by boost."""
    f = frame16.astype(np.float32)
    if boost <= 1.001:
        return f * mask
    bg = _sky_level(frame16)
    return (bg + np.clip(f - bg, 0, None) * boost) * mask


def _group_by_path(events):
    by = {}
    for e in events:
        by.setdefault(e["path"], []).append(e)
    return by


def make_meteor_composite(files, events, det_size, boost=1.0, progress=_noop, cancel=_never):
    """One sky photo (middle frame) with every detected meteor added on top (full resolution)."""
    if not events:
        raise ValueError("No meteors to combine - run 'Find meteors' first")
    out = load_image(files[len(files) // 2])
    h, w = out.shape[:2]
    by = _group_by_path(events)
    for j, (p, evs) in enumerate(by.items()):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(j, len(by), f"Adding meteor {j+1}/{len(by)}")
        fr = load_image(p)
        if fr.shape[:2] != (h, w):
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
        m = _event_mask(evs, det_size, (w, h))
        out = np.maximum(out, np.clip(_boost_meteor(fr, m, boost), 0, 65535).astype(np.uint16))
    progress(len(by), len(by), "Done")
    return out


def export_meteor_frames(files, events, folder, progress=_noop, cancel=_never):
    """Copy the original photos that contain meteors into a folder and write meteors.csv."""
    os.makedirs(folder, exist_ok=True)
    by = _group_by_path(events)
    rows = ["file,streak_length_px,angle_deg"]
    for j, (p, evs) in enumerate(sorted(by.items(), key=lambda kv: natural_key(kv[0]))):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(j, len(by), f"Copying {os.path.basename(p)}")
        shutil.copy2(p, os.path.join(folder, os.path.basename(p)))
        for e in evs:
            rows.append(f'"{os.path.basename(p)}",{e["length"]:.0f},{e["angle"]:.0f}')
    with open(os.path.join(folder, "meteors.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    progress(len(by), len(by), "Done")
    return folder


# ===== sequator-style sky stacking (align the stars, average, keep the ground sharp) =====
def _sky_gray(img16, max_w=1600):
    g = img16.astype(np.float32).mean(axis=2) / 65535.0
    sc = min(1.0, max_w / g.shape[1])
    if sc < 1:
        g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    return g, sc


def detect_stars(img16, y_limit=1.0, max_stars=180, gray_sc=None, sky=None):
    """Star centres (x, y, flux) in full-resolution pixel coordinates, brightest first.
    gray_sc = (grey image, scale) may be given instead of img16."""
    g, sc = gray_sc if gray_sc is not None else _sky_gray(img16)
    h, w = g.shape
    hp = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 18)
    ylim = max(8, int(h * y_limit))
    if sky is not None and (sky > 0.9).sum() > 200:
        sample = hp[sky > 0.9][::3]
    else:
        sample = hp[:ylim:2, ::2].ravel()
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med))) * 1.4826 + 1e-6
    mask = hp > med + 5.0 * mad
    mask[ylim:] = False
    if sky is not None:
        mask &= sky > 0.9
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros((0, 3), np.float32)
    area = stats[:, cv2.CC_STAT_AREA]
    ok = (area >= 2) & (area <= 120)
    ok[0] = False
    lab = labels.ravel()
    wgt = np.maximum(hp.ravel(), 0).astype(np.float64)
    flux = np.bincount(lab, weights=wgt, minlength=n)
    ys, xs = np.divmod(np.arange(lab.size), w)
    cx = np.bincount(lab, weights=wgt * xs, minlength=n) / np.maximum(flux, 1e-12)
    cy = np.bincount(lab, weights=wgt * ys, minlength=n) / np.maximum(flux, 1e-12)
    idx = np.nonzero(ok)[0]
    order = idx[np.argsort(-flux[idx])][:max_stars]
    out = np.stack([(cx[order] + 0.5) / sc - 0.5, (cy[order] + 0.5) / sc - 0.5, flux[order]], axis=1)
    return out.astype(np.float32)


def _to3(A):
    M = np.eye(3)
    M[:2] = A
    return M


def _apply_m(M, pts):
    return pts @ M[:2, :2].T + M[:2, 2]


def _match_pts(src, dst, radius):
    if len(src) < 3 or len(dst) < 3:
        return np.zeros(0, int), np.zeros(0, int)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    ms = [m for m in bf.match(src.astype(np.float32), dst.astype(np.float32)) if m.distance <= radius]
    return np.array([m.queryIdx for m in ms], int), np.array([m.trainIdx for m in ms], int)


def _icp_similarity(cur_xy, ref_xy, M0, radii=(40, 20, 10, 5)):
    """Refine a similarity transform (current frame -> reference frame) by matching stars at shrinking radii."""
    M = M0.copy()
    for r in radii:
        q, t = _match_pts(_apply_m(M, cur_xy), ref_xy, r)
        if len(q) < 6:
            return None
        A, _ = cv2.estimateAffinePartial2D(cur_xy[q], ref_xy[t], method=cv2.RANSAC,
                                           ransacReprojThreshold=max(1.5, r / 5.0), maxIters=2000, confidence=0.995)
        if A is None:
            return None
        M = _to3(A)
    q, _t = _match_pts(_apply_m(M, cur_xy), ref_xy, 3.0)
    return M, len(q)


def _vote_translation(cur_xy, ref_xy, cell=3.0, span=250):
    a, b = cur_xy[:80], ref_xy[:80]
    d = (b[None, :, :] - a[:, None, :]).reshape(-1, 2)
    d = d[(np.abs(d[:, 0]) < span) & (np.abs(d[:, 1]) < span)]
    if len(d) == 0:
        return None
    bins = int(2 * span / cell)
    H, xe, ye = np.histogram2d(d[:, 0], d[:, 1], bins=bins, range=[[-span, span], [-span, span]])
    i, j = np.unravel_index(np.argmax(H), H.shape)
    return np.array([[1, 0, (xe[i] + xe[i + 1]) / 2], [0, 1, (ye[j] + ye[j + 1]) / 2], [0, 0, 1.0]])


def align_frames(stars_list, ref_idx, progress=_noop, cancel=_never):
    """Transform (3x3, current -> reference) for every frame, or None where the stars could not be matched."""
    n = len(stars_list)
    Ms = [None] * n
    Ms[ref_idx] = np.eye(3)
    ref_xy = stars_list[ref_idx][:, :2]
    for direction in (1, -1):
        m1 = m2 = None
        i = ref_idx + direction
        while 0 <= i < n:
            if cancel():
                raise InterruptedError("Cancelled")
            progress(abs(i - ref_idx), n, f"Aligning stars {abs(i - ref_idx)}/{n - 1}")
            cur_xy = stars_list[i][:, :2]
            result = None
            if len(cur_xy) >= 6 and len(ref_xy) >= 6:
                if m1 is None:
                    pred = np.eye(3)
                elif m2 is None:
                    pred = m1
                else:
                    pred = (m1 @ np.linalg.inv(m2)) @ m1          # keep turning at the same rate
                need = max(8, int(0.25 * min(len(cur_xy), len(ref_xy))))
                for init in (pred, _vote_translation(cur_xy, ref_xy)):
                    if init is None:
                        continue
                    r = _icp_similarity(cur_xy, ref_xy, init)
                    if r is not None and r[1] >= need:
                        result = r[0]
                        break
            Ms[i] = result
            if result is not None:
                m2, m1 = m1, result
            i += direction
    return Ms


# ----- lens-distortion-aware registration (stars stay points in the corners)
def _poly_cols(u, v, order):
    cols, idx = [], []
    for j in range(order + 1):
        for i in range(order + 1 - j):
            cols.append((u ** i) * (v ** j))
            idx.append((j, i))
    return np.stack(cols, axis=1), idx


def _poly_eval(uv, Cx, Cy):
    order = Cx.shape[0] - 1
    A, idx = _poly_cols(uv[:, 0], uv[:, 1], order)
    cx = np.array([Cx[j, i] for j, i in idx])
    cy = np.array([Cy[j, i] for j, i in idx])
    return np.stack([A @ cx, A @ cy], axis=1)


def _fit_residual_poly(uv, d, order, lam=0.02):
    """Robust ridge fit of the small displacement d(u, v) left over after the shift+rotation."""
    keep = np.ones(len(uv), bool)
    for _ in range(4):
        A, idx = _poly_cols(uv[keep, 0], uv[keep, 1], order)
        t = A.shape[1]
        Aa = np.vstack([A, np.sqrt(lam) * np.eye(t)])
        coefs = [np.linalg.lstsq(Aa, np.concatenate([d[keep, k], np.zeros(t)]), rcond=None)[0] for k in range(2)]
        Cx = np.zeros((order + 1, order + 1))
        Cy = np.zeros((order + 1, order + 1))
        for (j, i), a, b in zip(idx, coefs[0], coefs[1]):
            Cx[j, i], Cy[j, i] = a, b
        res = np.linalg.norm(d - _poly_eval(uv, Cx, Cy), axis=1)
        sd = 1.4826 * np.median(res[keep]) + 1e-3
        new = res < max(0.4, 2.5 * sd)
        if new.sum() < max(12, 2 * t) or (new == keep).all():
            break
        keep = new
    return Cx, Cy


class FrameXform:
    """Maps reference pixels -> this frame's pixels: shift + rotation plus a small polynomial correction."""

    def __init__(self, Minv, Cx, Cy, w, h):
        self.Minv, self.Cx, self.Cy = Minv, Cx, Cy
        self.cx, self.cy, self.s = w / 2.0, h / 2.0, max(w, h) / 2.0
        self.order = 0 if Cx is None else Cx.shape[0] - 1

    def maps(self, rows, w):
        xs = np.arange(w, dtype=np.float32)
        ys = np.arange(rows, dtype=np.float32)
        M = self.Minv
        mx = M[0, 0] * xs[None, :] + M[0, 1] * ys[:, None] + M[0, 2]
        my = M[1, 0] * xs[None, :] + M[1, 1] * ys[:, None] + M[1, 2]
        if self.Cx is not None:
            u = (xs - self.cx) / self.s
            v = (ys - self.cy) / self.s
            Xp = np.stack([u ** i for i in range(self.order + 1)]).astype(np.float32)
            Yp = np.stack([v ** j for j in range(self.order + 1)]).astype(np.float32)
            mx += Yp.T @ (self.Cx.astype(np.float32) @ Xp)
            my += Yp.T @ (self.Cy.astype(np.float32) @ Xp)
        return mx.astype(np.float32), my.astype(np.float32)

    def warp(self, x, rows):
        """Resample frame x into reference geometry for the first `rows` rows; also returns a validity mask."""
        h, w = x.shape[:2]
        mx, my = self.maps(rows, w)
        out = cv2.remap(x, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = ((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)).astype(np.float32)
        return out, valid


def refine_alignment(stars_list, Ms, ref_idx, w, h, distortion="auto"):
    """Turn the shift+rotation transforms into FrameXform objects with a lens-distortion correction.
    Returns (xforms, report); frames with poor star agreement are dropped (None)."""
    n = len(stars_list)
    ref_xy = stars_list[ref_idx][:, :2]
    cx, cy, sc = w / 2.0, h / 2.0, max(w, h) / 2.0
    norm = lambda p: np.stack([(p[:, 0] - cx) / sc, (p[:, 1] - cy) / sc], axis=1)
    gu, gv = np.meshgrid(np.linspace(-w / 2, w / 2, 7) / sc, np.linspace(-h / 2, h / 2, 7) / sc)
    grid = np.stack([gu.ravel(), gv.ravel()], axis=1)
    xforms, rms, counts, orders = [None] * n, [np.nan] * n, [0] * n, [0] * n
    for i in range(n):
        M = Ms[i]
        if M is None:
            continue
        cur = stars_list[i][:, :2]
        Minv = np.linalg.inv(M)[:2]
        pred = ref_xy @ Minv[:, :2].T + Minv[:, 2]
        q, t = _match_pts(pred, cur, 4.0)
        Cx = Cy = None
        if distortion != "off" and len(q) >= 45:
            for ord_ in ([3, 2, 1] if len(q) >= 110 else [2, 1]):
                Cx_, Cy_ = _fit_residual_poly(norm(ref_xy[q]), cur[t] - pred[q], ord_)
                if np.abs(_poly_eval(grid, Cx_, Cy_)).max() > 10:      # wild extrapolation: use a simpler model
                    continue
                pred2 = pred + _poly_eval(norm(ref_xy), Cx_, Cy_)
                q2, t2 = _match_pts(pred2, cur, 2.5)                     # re-match with the corrected prediction
                if len(q2) >= max(30, int(0.7 * len(q))):
                    Cx_, Cy_ = _fit_residual_poly(norm(ref_xy[q2]), cur[t2] - pred[q2], ord_)
                    Cx, Cy, orders[i] = Cx_, Cy_, ord_
                    break
        if Cx is not None:
            pf = pred + _poly_eval(norm(ref_xy), Cx, Cy)
            q3, t3 = _match_pts(pf, cur, 2.0)
            res = np.linalg.norm(cur[t3] - pf[q3], axis=1) if len(q3) else np.array([9.0])
        else:
            q3, t3 = _match_pts(pred, cur, 2.0)
            res = np.linalg.norm(cur[t3] - pred[q3], axis=1) if len(q3) else np.array([9.0])
        counts[i], rms[i] = len(q3), float(np.sqrt(np.mean(res ** 2)))
        xforms[i] = FrameXform(Minv, Cx, Cy, w, h)
    ok = [i for i in range(n) if xforms[i] is not None]
    if ok:
        med_n = float(np.median([counts[i] for i in ok]))
        med_r = float(np.median([rms[i] for i in ok]))
        for i in ok:
            if counts[i] < 0.4 * med_n or rms[i] > max(1.2, 3.0 * med_r):    # clouds, shaken frames
                xforms[i] = None
    good = [i for i in range(n) if xforms[i] is not None]
    report = {"rms_median": float(np.median([rms[i] for i in good])) if good else float("nan"),
              "rms_worst": float(max([rms[i] for i in good])) if good else float("nan"),
              "order": int(max(orders)) if orders else 0,
              "dropped_quality": [i for i in ok if xforms[i] is None]}
    return xforms, report


def auto_horizon(files, fixer=None, samples=9):
    """Guess where the ground starts (fraction of the height from the top), or None if the frame is all sky.
    The median of several frames removes the drifting stars, so what stays textured is the ground."""
    idx = np.unique(np.linspace(0, len(files) - 1, min(samples, len(files))).astype(int))
    grays = []
    for i in idx:
        ext = os.path.splitext(files[i])[1].lower()
        img = load_image(files[i], half_size=(ext in RAW_EXT))
        if fixer is not None and fixer.shape == img.shape[:2]:
            img = fixer.apply(img)
        grays.append(_sky_gray(img, 800)[0])
    shape = grays[0].shape
    med = np.median(np.stack([g for g in grays if g.shape == shape]), axis=0)
    med = cv2.GaussianBlur(med, (0, 0), 1.5)
    mag = cv2.magnitude(cv2.Sobel(med, cv2.CV_32F, 1, 0), cv2.Sobel(med, cv2.CV_32F, 0, 1))
    mag = np.minimum(mag, np.percentile(mag, 97))
    h = mag.shape[0]
    row = np.convolve(np.pad(mag.mean(axis=1), 6, mode="edge"), np.ones(13) / 13, mode="valid")
    base = float(np.median(row[:max(4, h // 4)]))
    peak = float(np.percentile(row[h // 2:], 90))
    if peak < base * 2.5 + 1e-6:
        return None
    thr = base + 0.35 * (peak - base)
    above = row > thr
    tail = np.cumsum(above[::-1])[::-1] / np.arange(h, 0, -1)
    for y in range(h):
        if above[y] and tail[y] >= 0.85:
            return max(0.0, y / h - 0.015)
    return None


# ----- linear light + calibration frames (darks, flats, bias)
_SRGB_LUT = None


def load_linear(path, half_size=False):
    """Photo as linear-light float32 RGB (0..1). RAW is decoded linearly; other formats are decoded from sRGB."""
    global _SRGB_LUT
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXT:
        if rawpy is None:
            raise RuntimeError("rawpy is not installed (needed for RAW/DNG files)")
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=16,
                                  half_size=half_size, gamma=(1, 1))
        return rgb.astype(np.float32) / 65535.0
    img = load_image(path, half_size)
    if _SRGB_LUT is None:
        e = np.arange(65536, dtype=np.float32) / 65535.0
        _SRGB_LUT = np.where(e <= 0.04045, e / 12.92, ((e + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return _SRGB_LUT[img]


def linear_to_srgb16(lin):
    out = np.empty(lin.shape, np.uint16)
    for y in range(0, lin.shape[0], 256):                    # in strips to keep memory low
        l = np.clip(lin[y:y + 256], 0, 1)
        e = np.where(l <= 0.0031308, 12.92 * l, 1.055 * np.power(l, 1 / 2.4) - 0.055)
        out[y:y + 256] = np.clip(e * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    return out


def make_master(files, label, progress=_noop, cancel=_never):
    """Average of calibration frames (linear). Outliers such as cosmic-ray hits are rejected when there are 4+."""
    n = len(files)
    first = load_linear(files[0])
    total = np.zeros_like(first)
    total_sq = np.zeros_like(first)
    for i, f in enumerate(files):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(i, n, f"Building master {label} {i + 1}/{n}")
        x = first if i == 0 else load_linear(f)
        if x.shape != first.shape:
            raise ValueError(f"The {label} frames are not all the same size")
        total += x
        total_sq += x * x
    mean = total / n
    if n < 4:
        return mean
    sd = np.sqrt(np.maximum(total_sq / n - mean * mean, 0))
    kept_sum = np.zeros_like(first)
    kept_cnt = np.zeros_like(first)
    for i, f in enumerate(files):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(i, n, f"Cleaning master {label} {i + 1}/{n}")
        x = first if i == 0 else load_linear(f)
        keep = np.abs(x - mean) <= 3.0 * sd + 1e-4
        kept_sum += x * keep
        kept_cnt += keep
    return np.where(kept_cnt > 0, kept_sum / np.maximum(kept_cnt, 1), mean)


class Calibration:
    """(light - dark) / flat. Without darks, bias is subtracted instead (a dark already contains the bias)."""

    def __init__(self, dark=None, flat=None, bias=None):
        self.dark, self.flat, self.bias = dark, flat, bias

    def apply(self, lin):
        for name, m in (("dark", self.dark), ("flat", self.flat), ("bias", self.bias)):
            if m is not None and m.shape != lin.shape:
                raise ValueError(f"The {name} frames must be the same size as your light frames "
                                 f"({m.shape[1]}x{m.shape[0]} vs {lin.shape[1]}x{lin.shape[0]})")
        if self.dark is not None:
            lin = lin - self.dark
        elif self.bias is not None:
            lin = lin - self.bias
        if self.flat is not None:
            lin = lin / self.flat
        return np.maximum(lin, 0)


def build_calibration(darks, flats, biases, progress=_noop, cancel=_never):
    if not (darks or flats or biases):
        return None
    dark = make_master(darks, "dark", progress, cancel) if darks else None
    bias = make_master(biases, "bias", progress, cancel) if biases else None
    flat = None
    if flats:
        fm = make_master(flats, "flat", progress, cancel)
        if bias is not None and bias.shape == fm.shape:
            fm = fm - bias
        fm = np.maximum(fm, 0)
        h, w = fm.shape[:2]
        centre = fm[h // 4:3 * h // 4, w // 4:3 * w // 4].reshape(-1, 3).mean(axis=0)
        flat = np.maximum(fm / np.maximum(centre, 1e-6), 0.1)       # 1.0 at the centre, <1 where it vignettes
    return Calibration(dark, flat, bias)


# ----- sky / ground separation (Sequator's "sky region")
def auto_sky_mask(files, fixer=None, progress=_noop, cancel=_never, samples=8, work_w=800, grow=0.008):
    """
    Finds the sky automatically, including irregular horizons (ridges, trees).
    Idea: align a few frames on the stars. Stacking aligned makes the sky sharp and the ground blurry;
    stacking unaligned does the opposite. Wherever the unaligned stack has more fine detail it is ground.
    Returns a float mask (1 = sky, 0 = ground) at working resolution, or None if no ground was found.
    """
    n = len(files)
    idx = np.unique(np.linspace(0, n - 1, min(samples, n)).astype(int))
    G = []
    for k, i in enumerate(idx):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(k, len(idx), f"Finding the sky and ground {k + 1}/{len(idx)}")
        ext = os.path.splitext(files[i])[1].lower()
        lin = load_linear(files[i], half_size=(ext in RAW_EXT))
        g = lin.mean(axis=2).astype(np.float32)
        sc = min(1.0, work_w / g.shape[1])
        G.append(cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else g)
    shape = G[0].shape
    G = [g for g in G if g.shape == shape]
    if len(G) < 4:
        return None
    S = [detect_stars(None, 1.0, 150, gray_sc=(g, 1.0))[:, :2] for g in G]
    # stars that never move (street lights, hot pixels) are not sky
    moving = []
    for a, pts in enumerate(S):
        hits = np.zeros(len(pts), int)
        for b, other in enumerate(S):
            if a != b and len(pts) and len(other):
                q, _t = _match_pts(pts, other, 1.5)
                hits[q] += 1
        moving.append(pts[hits < 0.5 * (len(S) - 1)])
    mid = len(G) // 2
    if len(moving[mid]) < 8:
        return None
    Ms = align_frames([np.hstack([p, np.ones((len(p), 1), np.float32)]) for p in moving], mid)
    h0, w0 = shape
    acc = np.zeros(shape, np.float32)
    cnt = np.zeros(shape, np.float32)
    ones = np.ones(shape, np.uint8)
    for g, M in zip(G, Ms):
        if M is None:
            continue
        A = M[:2].astype(np.float64)
        acc += cv2.warpAffine(g, A, (w0, h0), flags=cv2.INTER_LINEAR)
        cnt += cv2.warpAffine(ones, A, (w0, h0), flags=cv2.INTER_NEAREST).astype(np.float32)
    if cnt.max() < 3:
        return None
    aligned = acc / np.maximum(cnt, 1)
    static = np.mean(np.stack(G), axis=0)

    def detail(x):
        hp = cv2.GaussianBlur(x, (0, 0), 1.2) - cv2.GaussianBlur(x, (0, 0), 6)
        return cv2.GaussianBlur(hp * hp, (0, 0), 10)
    EA, EU = detail(aligned), detail(static)
    noise_a = float(np.percentile(EA, 10)) + 1e-12            # each stack is compared with ITS OWN noise floor
    noise_u = float(np.percentile(EU, 10)) + 1e-12
    markers = np.zeros(shape, np.uint8)
    markers[(EA > 6 * noise_a) & (EA > 1.3 * EU)] = 1         # sharp only when aligned on the stars -> sky
    markers[(EU > 6 * noise_u) & (EU > 1.3 * EA)] = 2         # sharp only when NOT aligned -> ground
    if (markers == 2).mean() < 0.004:
        return None                                              # no ground in this picture
    if (markers == 1).mean() < 0.004:
        return np.zeros(shape, np.float32)
    _d, labels = cv2.distanceTransformWithLabels((markers == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(int(labels.max()) + 1, np.uint8)
    lut[labels[markers > 0]] = markers[markers > 0]
    filled = lut[labels]                                         # every pixel takes its nearest sky/ground label
    sky = (filled == 1).astype(np.uint8)
    k = max(3, int(0.02 * w0) | 1)
    sky = cv2.medianBlur(sky * 255, k) // 255
    if grow > 0:                                                 # let the sky edge creep towards the ground a little
        r = max(1, int(grow * w0))
        sky = cv2.dilate(sky, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    for cls in (1, 0):                                           # remove tiny islands
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats((sky == cls).astype(np.uint8), connectivity=8)
        small = np.nonzero(stats[1:, cv2.CC_STAT_AREA] < 0.004 * h0 * w0)[0] + 1
        for sidx in small:
            sky[lab == sidx] = 1 - cls
    return sky.astype(np.float32)


def _reduce_light_pollution(lin, mask, order=3, apply_mask=None):
    """Fit a smooth surface to the sky background (stars rejected) and subtract it - removes gradients."""
    h, w = lin.shape[:2]
    step = max(1, max(h, w) // 320)
    small = lin[::step, ::step]
    mk = mask[::step, ::step] > 0.95
    if mk.sum() < 500:
        return lin
    U, V = np.meshgrid(np.linspace(-1, 1, small.shape[1]), np.linspace(-1, 1, small.shape[0]))
    A, idx = _poly_cols(U[mk], V[mk], order)
    uf = np.linspace(-1, 1, w, dtype=np.float32)
    vf = np.linspace(-1, 1, h, dtype=np.float32)
    out = lin.copy()
    for c in range(3):
        vals = small[..., c][mk]
        keep = np.ones(len(vals), bool)
        coef = np.zeros(A.shape[1])
        for _ in range(6):
            coef = np.linalg.lstsq(A[keep], vals[keep], rcond=None)[0]
            res = vals - A @ coef
            sd = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-9
            keep = (res < 1.5 * sd) & (res > -4 * sd)
            if keep.sum() < A.shape[1] * 4:
                break
        surf = np.zeros((h, w), np.float32)
        for (j, i), cv_ in zip(idx, coef):
            surf += np.float32(cv_) * (vf[:, None] ** j) * (uf[None, :] ** i)
        ped = float(np.percentile(surf[mask > 0.95][::97], 1))
        if apply_mask is None:
            wgt = mask
        else:                                                    # beyond the core sky, only touch pixels that look like sky
            tau = max(0.008, 5.0 * sd)
            sl = np.exp(-(((lin[..., c] - surf) / tau) ** 2))
            wgt = np.maximum(mask, np.clip(apply_mask - mask, 0, 1) * sl)
        out[..., c] -= (surf - ped) * wgt
    return np.maximum(out, 0)


def _enhance_stars(lin, mask, k):
    """Boost the light of stars (Sequator's 'Enhance star light'); noise is left alone."""
    hp = lin - cv2.GaussianBlur(lin, (0, 0), 3)
    sel = hp[::4, ::4][mask[::4, ::4] > 0.9]
    noise = 1.4826 * float(np.median(np.abs(sel - np.median(sel)))) if sel.size else 0.0
    return lin + k * np.maximum(hp - 3.0 * noise, 0) * mask[..., None]


def stack_sky(files, align=True, reject=False, ground="auto", clip_sigma=2.5, hot_pixels=True,
              auto_levels=False, darks=None, flats=None, biases=None, distortion="auto",
              sky_mask=None, feather=0.012, unify=False, reduce_lp=False, star_boost=0.0,
              progress=_noop, cancel=_never):
    """
    Sequator-style stacking.
      1. light frames are calibrated (dark / flat / bias, if given) and hot pixels repaired
      2. stars are detected in the sky region and every frame is aligned to the middle frame, including a
         lens-distortion correction, so stars stay points even in the corners
      3. the aligned frames are averaged in linear light (optionally rejecting satellites, planes, meteors)
      4. the ground ("freeze ground") is averaged WITHOUT alignment so it stays sharp
      5. sky and ground are blended through a feathered sky mask
      6. optional: light-pollution gradient removal and star-light enhancement
    ground: "auto" (detect sky/ground, irregular horizons too), "mask" (use sky_mask, painted by the user),
            None (all sky), or a fraction 0..0.8 of the height from the bottom (straight horizon)
    unify:  match every frame's sky brightness to the middle frame first
    Returns (image uint16 sRGB, info dict).
    """
    n = len(files)
    if n < 3:
        raise ValueError("Sky stacking needs at least 3 photos")
    cal = build_calibration(darks, flats, biases, progress, cancel)
    fixer = build_hot_pixel_fixer(files, 5, progress=progress, cancel=cancel) if hot_pixels else None

    def read(i, gain=1.0):
        lin = load_linear(files[i])
        if cal is not None:
            lin = cal.apply(lin)                            # calibrate BEFORE aligning: sensor defects must not rotate
        if fixer is not None and fixer.shape == lin.shape[:2]:
            lin = fixer.apply(lin)
        return lin * np.float32(gain) if gain != 1.0 else lin

    ref = n // 2
    first = read(ref)
    h, w = first.shape[:2]

    # ---- sky region (1 = sky, 0 = ground)
    bin_mask = None
    mask_note = "all sky"
    if ground == "mask":
        if sky_mask is None:
            raise ValueError("Paint a sky mask first (Edit sky mask…), or choose another Sky region option")
        bin_mask = (cv2.resize(sky_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
        mask_note = "painted mask"
    elif ground == "auto":
        auto = None
        try:
            auto = auto_sky_mask(files, fixer, progress, cancel)
        except InterruptedError:
            raise
        except Exception:
            auto = None
        if auto is not None:
            bin_mask = (cv2.resize(auto, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
            mask_note = "auto-detected"
        else:
            hz = auto_horizon(files, fixer)
            if hz is not None:
                bin_mask = np.ones((h, w), np.float32)
                bin_mask[int(hz * h):] = 0
                mask_note = "horizon line"
    elif ground is not None and ground > 0:
        bin_mask = np.ones((h, w), np.float32)
        bin_mask[int((1.0 - float(ground)) * h):] = 0
        mask_note = "horizon line"
    if bin_mask is None:
        mask = np.ones((h, w), np.float32)
    else:
        mask = np.clip(cv2.GaussianBlur(bin_mask, (0, 0), max(1.0, feather * h)), 0, 1)
    rows_any = np.nonzero(mask.max(axis=1) > 0.002)[0]
    if len(rows_any) == 0:
        raise ValueError("The sky mask is empty - paint at least some sky")
    sky_rows = int(rows_any[-1]) + 1
    rows_gr = np.nonzero(mask.min(axis=1) < 0.998)[0]
    g0 = int(rows_gr[0]) if len(rows_gr) else None

    # ---- analysis pass: stars (sky only) and sky brightness
    stars, stars_count = [], []
    bgs = np.ones(n)
    if align or unify:
        sc = min(1.0, 1600.0 / w)
        for i in range(n):
            if cancel():
                raise InterruptedError("Cancelled")
            progress(i, n, f"Finding stars {i + 1}/{n}")
            lin = first if i == ref else read(i)
            if lin.shape[:2] != (h, w):
                stars.append(np.zeros((0, 3), np.float32))
                continue
            g = lin.mean(axis=2).astype(np.float32)
            if sc < 1:
                g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
            if unify:
                sel = g[mk > 0.9]
                bgs[i] = float(np.median(sel[::7])) if sel.size else 1.0
            if align:
                stars.append(detect_stars(None, 1.0, 180, gray_sc=(g, sc), sky=mk))
        stars_count = [len(x) for x in stars]
    gains = np.clip(bgs[ref] / np.maximum(bgs, 1e-9), 0.5, 2.0) if unify else np.ones(n)
    if align:
        if len(stars[ref]) < 8:
            raise RuntimeError("Not enough stars found in the sky of the middle photo to align the frames. "
                               "Check the sky region (mask) or use photos with more visible stars.")
        Ms = align_frames(stars, ref, progress, cancel)
        progress(0, n, "Correcting lens distortion…")
        xf, align_report = refine_alignment(stars, Ms, ref, w, h, distortion)
    else:
        xf = [FrameXform(np.eye(3)[:2], None, None, w, h) for _ in range(n)]
        align_report = {"rms_median": 0.0, "rms_worst": 0.0, "order": 0, "dropped_quality": []}
    usable = [i for i in range(n) if xf[i] is not None]
    failed = [i for i in range(n) if xf[i] is None]
    if len(usable) < 3:
        raise RuntimeError("Could not align enough frames (found %d). Try photos with more visible stars." % len(usable))

    # ---- stacking passes (linear light)
    sum_sky = np.zeros((sky_rows, w, 3), np.float32)
    cnt = np.zeros((sky_rows, w), np.float32)
    sumsq = np.zeros_like(sum_sky) if reject else None
    sum_g = np.zeros((h - g0, w, 3), np.float32) if g0 is not None else None
    n_g = 0

    def warped(i, x):
        return xf[i].warp(x, sky_rows)

    for k in range(n):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(k, n, f"Stacking {k + 1}/{n}")
        x = first * np.float32(gains[k]) if k == ref and gains[k] != 1.0 else (first if k == ref else read(k, gains[k]))
        if x.shape[:2] != (h, w):
            continue
        if sum_g is not None:
            sum_g += x[g0:]
            n_g += 1
        if xf[k] is not None:
            wx, vm = warped(k, x)
            sum_sky += wx * vm[..., None]
            cnt += vm
            if sumsq is not None:
                sumsq += (wx * wx) * vm[..., None]
    mean = sum_sky / np.maximum(cnt, 1.0)[..., None]
    sky = mean
    kept_fraction = 1.0
    if reject:
        var = np.maximum(sumsq / np.maximum(cnt, 1.0)[..., None] - mean * mean, 0)
        sd = np.sqrt(var)
        sum2 = np.zeros_like(sum_sky)
        cnt2 = np.zeros_like(sum_sky)
        for k in range(n):
            if cancel():
                raise InterruptedError("Cancelled")
            if xf[k] is None:
                continue
            progress(k, n, f"Rejecting satellites {k + 1}/{n}")
            x = first if (k == ref and gains[k] == 1.0) else read(k, gains[k])
            if x.shape[:2] != (h, w):
                continue
            wx, vm = warped(k, x)
            keep = (np.abs(wx - mean) <= clip_sigma * sd + 0.0008) & (vm[..., None] > 0)
            sum2 += wx * keep
            cnt2 += keep
        sky = np.where(cnt2 > 0, sum2 / np.maximum(cnt2, 1.0), mean)
        kept_fraction = float(cnt2.sum() / max(float((cnt[..., None] * 3).sum()), 1.0))
    del sum_sky, sumsq

    # ---- blend sky and ground through the mask
    result = np.zeros((h, w, 3), np.float32)
    result[:sky_rows] = sky * mask[:sky_rows, :, None]
    if g0 is not None:
        result[g0:] += (sum_g / max(n_g, 1)) * (1 - mask[g0:, :, None])
    if reduce_lp:
        progress(n, n, "Removing light-pollution gradient…")
        r = max(1, int(0.06 * h))                            # the glow also lies over the cautious strip above the ridge
        wide = cv2.dilate((mask > 0.5).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        wide = np.clip(cv2.GaussianBlur(wide, (0, 0), max(1.0, 0.5 * feather * h)), 0, 1)
        result = _reduce_light_pollution(result, mask, apply_mask=np.maximum(mask, wide))
    if star_boost > 0:
        result = _enhance_stars(result, mask, float(star_boost))
    out = linear_to_srgb16(result)
    if auto_levels:
        enc = out.astype(np.float32) / 65535.0
        lo = float(np.percentile(enc[::4, ::4], 0.5))
        hi = float(np.percentile(enc[::4, ::4], 99.8))
        out = (np.clip((enc - lo) / max(hi - lo, 1e-6), 0, 1) * 65535.0 + 0.5).astype(np.uint16)
    progress(n, n, "Done")
    return out, {"frames": n, "aligned": len(usable), "failed": failed, "mask": mask_note,
                 "sky_fraction": float(mask.mean()),
                 "stars": int(np.median(stars_count)) if stars_count else 0, "align": align_report,
                 "gains": (float(gains.min()), float(gains.max())), "kept_fraction": kept_fraction,
                 "darks": len(darks or []), "flats": len(flats or []), "biases": len(biases or [])}


# ===== dotted trails (follows actual stars across the photos) =====
def make_dotted_trail(files, dot_size=4, spacing=3, brightness=1.0, opacity=1.0,
                      trail_length=0, max_stars=80, background=True, bg_brightness=0.35,
                      loader=None, progress=_noop, cancel=_never):
    """
    Each star's real path across the photos, drawn as evenly spaced dots instead of one
    solid streak. Positions come from actual star detection and the same frame-to-frame
    star alignment used for Sky stack - nothing is placed at random.

    dot_size:     dot radius in pixels.
    spacing:      draw one dot every `spacing` photos along a star's path (1 = every photo).
    trail_length: use only the LAST `trail_length` photos (0 = every photo), like a comet tail.
    max_stars:    how many of the brightest stars get a dotted path.
    background:   lay the dots over a dimmed photo of the sky (bg_brightness) for context.
    loader:       image loader to use (defaults to the normal full-resolution loader; a faster
                  preview loader such as load_preview can be passed for a quick preview).
    """
    n = len(files)
    if n < 3:
        raise ValueError("Dotted trails need at least 3 photos")
    span = min(int(trail_length), n) if trail_length else n
    files_u = files[-span:]
    m = len(files_u)

    def _load(f):
        if loader is not None:
            return loader(f)
        ext = os.path.splitext(f)[1].lower()
        return load_image(f, half_size=(ext in RAW_EXT))

    base = None
    out_shape = None
    grays = []
    for i, f in enumerate(files_u):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(i, 3 * m, f"Reading photo {i + 1}/{m}")
        img = _load(f)
        if i == m - 1:
            out_shape = img.shape
            if background:
                base = img.astype(np.float32) * bg_brightness
        grays.append(_sky_gray(img))

    stars_u = []
    for i, gs in enumerate(grays):
        if cancel():
            raise InterruptedError("Cancelled")
        progress(m + i, 3 * m, f"Finding stars {i + 1}/{m}")
        pts = detect_stars(None, 1.0, max_stars, gray_sc=gs)
        stars_u.append(pts if len(pts) else np.zeros((0, 3), np.float32))

    mid = m // 2
    Ms = align_frames(stars_u, mid, progress=lambda i, t, msg: progress(2 * m + i, 3 * m, msg), cancel=cancel)
    if Ms[mid] is None or len(stars_u[mid]) < 3:
        raise RuntimeError("Not enough stars could be tracked. Try more photos, a shorter trail "
                          "length, or photos with a clearer sky.")

    h, w = out_shape[:2]
    canvas = base if base is not None else np.zeros((h, w, 3), np.float32)
    anchor = stars_u[mid][:, :2]
    dots = np.zeros((h, w), np.float32)
    rad = max(1, int(round(dot_size)))
    step = max(1, int(round(spacing)))
    tracked = 0
    for sx, sy in anchor:
        if cancel():
            raise InterruptedError("Cancelled")
        path = []
        for i, M in enumerate(Ms):
            if M is None:
                continue
            Minv = np.linalg.inv(M)
            x = Minv[0, 0] * sx + Minv[0, 1] * sy + Minv[0, 2]
            y = Minv[1, 0] * sx + Minv[1, 1] * sy + Minv[1, 2]
            if 0 <= x < w and 0 <= y < h:
                path.append((x, y))
        if len(path) < 2:
            continue
        tracked += 1
        idxs = list(range(0, len(path), step))
        if idxs[-1] != len(path) - 1:
            idxs.append(len(path) - 1)
        for k in idxs:                                        # draw oldest -> newest: newer dots
            x, y = path[k]                                    # sit brighter and on top where paths cross
            age = (len(path) - 1 - k) / max(1, len(path) - 1)
            val = float(np.clip(brightness * (1.0 - 0.55 * age), 0, 1))
            cv2.circle(dots, (int(round(x)), int(round(y))), rad, val, -1, cv2.LINE_AA)
    if tracked == 0:
        raise RuntimeError("No star could be tracked across enough photos to draw a trail.")
    dots = np.clip(dots, 0, 1) * min(max(opacity, 0.0), 1.0)
    out = canvas * (1.0 - dots[..., None]) + 65535.0 * dots[..., None]
    progress(3 * m, 3 * m, "Done")
    return np.clip(out, 0, 65535).astype(np.uint16)


def preview_dotted_trail(files, dot_size=4, spacing=3, brightness=1.0, opacity=1.0,
                         trail_length=0, max_stars=80, background=True, bg_brightness=0.35,
                         max_frames=25, progress=_noop, cancel=_never):
    """Quick, lower-resolution version of make_dotted_trail for on-screen preview: fewer and
    smaller photos. Uses real detected star positions throughout, just like the full version."""
    n = len(files)
    span = min(int(trail_length), n) if trail_length else n
    files_u = files[-span:]
    k = max(1, math.ceil(len(files_u) / max_frames))
    sub = files_u[::k]
    if len(sub) < 3:
        sub = files_u[-3:] if len(files_u) >= 3 else files_u
    return make_dotted_trail(sub, dot_size=max(1, round(dot_size * 0.6)), spacing=max(1, round(spacing / k)),
                             brightness=brightness, opacity=opacity, trail_length=0,
                             max_stars=min(max_stars, 40), background=background, bg_brightness=bg_brightness,
                             loader=load_preview, progress=progress, cancel=cancel)


# ===== starry sky art (generated in code, no image files needed) =====
def make_starry_sky(w, h, seed=7):
    """Night sky with a milky-way glow, star-trail arcs and stars. Returns RGB uint8."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny, nx = yy / h, xx / w
    top = np.array([3, 5, 18], np.float32)
    bot = np.array([46, 38, 96], np.float32)
    img = top + (bot - top) * (ny ** 1.6)[..., None]
    u = nx * 0.55 + ny * 0.85 - 0.62
    band = np.exp(-(u / 0.13) ** 2)
    tex = cv2.resize(rng.random((max(h // 10, 4), max(w // 10, 4))).astype(np.float32),
                     (w, h), interpolation=cv2.INTER_CUBIC)
    tex = cv2.GaussianBlur(tex, (0, 0), max(h, w) / 90)
    tex = (tex - tex.min()) / max(float(tex.max() - tex.min()), 1e-6)
    img += (band * (0.45 + 1.1 * tex) * 0.38)[..., None] * np.array([120, 135, 200], np.float32)
    arcs = np.zeros((h, w), np.uint8)
    cx, cy = int(w * 0.68), int(h * 1.12)
    for _ in range(max(10, w // 40)):
        r = int(rng.uniform(0.2, 1.25) * h)
        a0 = rng.uniform(190, 330)
        cv2.ellipse(arcs, (cx, cy), (r, r), 0, a0, a0 + rng.uniform(18, 55),
                    int(rng.uniform(70, 230)), 1, cv2.LINE_AA)
    arcs = cv2.GaussianBlur(arcs, (0, 0), 0.7).astype(np.float32) / 255.0
    img += arcs[..., None] * np.array([210, 225, 255], np.float32) * 0.8
    n = max(60, w * h // 1800)
    layer = np.zeros((h, w), np.float32)
    layer[rng.integers(0, h, n), rng.integers(0, w, n)] = rng.random(n) ** 3 * 255
    img += cv2.GaussianBlur(layer, (0, 0), 0.8)[..., None] * 4.0
    nb = max(5, n // 40)
    bright = np.zeros((h, w), np.float32)
    bright[rng.integers(0, h, nb), rng.integers(0, w, nb)] = 255
    img += cv2.GaussianBlur(bright, (0, 0), 2.2)[..., None] * np.array([1.0, 0.95, 0.85], np.float32) * 16
    return np.clip(img, 0, 255).astype(np.uint8)


def make_icon_array(size=256):
    """App icon: a star-trail photograph - concentric trails around the pole over a dark horizon (RGBA uint8)."""
    S = size * 2                                   # draw at 2x, then shrink for smooth edges
    rng = np.random.default_rng(21)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    top = np.array([3, 6, 22], np.float32)
    bot = np.array([40, 34, 92], np.float32)
    img = top + (bot - top) * ((yy / S) ** 1.3)[..., None]
    cx, cy = S * 0.52, S * 0.36                    # celestial pole
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / S
    img += (np.exp(-(d / 0.32) ** 2) * 34)[..., None] * np.array([0.45, 0.6, 1.0], np.float32)
    # star trails: many concentric arcs, some long, some short, cool and warm tints
    layer = np.zeros((S, S, 3), np.float32)
    tints = [(225, 236, 255), (255, 228, 176), (160, 195, 255), (255, 255, 255)]
    n_arcs = 30
    for k in range(n_arcs):
        r = (0.035 + 0.78 * (k / (n_arcs - 1)) ** 0.85) * S
        a0 = rng.uniform(0, 360)
        span = rng.uniform(90, 215) if k % 4 else rng.uniform(40, 90)
        th = max(2, int(S / 170)) + (1 if rng.random() < 0.35 else 0)
        tmp = np.zeros((S, S), np.uint8)
        cv2.ellipse(tmp, (int(cx), int(cy)), (int(r), int(r)), 0, a0, a0 + span, 255, th, cv2.LINE_AA)
        col = np.array(tints[int(rng.integers(0, len(tints)))], np.float32)
        layer += (tmp.astype(np.float32) / 255.0)[..., None] * col * rng.uniform(0.5, 1.0)
    glow = cv2.GaussianBlur(layer, (0, 0), S / 110)
    img += layer * 0.95 + glow * 1.4
    # a few stray stars
    pts = rng.integers(0, S, (60, 2))
    for x, y in pts:
        cv2.circle(img, (int(x), int(y)), max(1, S // 220), (230, 235, 255), -1, cv2.LINE_AA)
    # dark horizon with hills and a pine tree
    xs = np.arange(S)
    hill = S * 0.80 - S * 0.05 * np.sin(xs / S * 6.0 + 0.6) - S * 0.03 * np.sin(xs / S * 15.0)
    sil = np.zeros((S, S), np.uint8)
    poly = np.vstack([np.column_stack([xs, hill]), [[S, S], [0, S]]]).astype(np.int32)
    cv2.fillPoly(sil, [poly], 255)
    tx = int(S * 0.25); base = int(hill[tx]) + 4; th_ = int(S * 0.20)
    for j in range(4):
        w_ = int(S * 0.055 * (j + 1) / 2) + 3
        y1 = base - th_ + int(th_ * j / 4.5); y2 = base - th_ + int(th_ * (j + 1.6) / 4.5)
        cv2.fillPoly(sil, [np.array([[tx, y1], [tx - w_, y2], [tx + w_, y2]], np.int32)], 255)
    cv2.rectangle(sil, (tx - 3, base - 6), (tx + 3, base + 12), 255, -1)
    m3 = (cv2.GaussianBlur(sil, (0, 0), 1.2).astype(np.float32) / 255.0)[..., None]
    ground = np.array([5, 7, 16], np.float32) + (yy / S)[..., None] * 6
    img = img * (1 - m3) + ground * m3
    rgb = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)
    r = int(size * 0.22)
    m = np.zeros((size, size), np.uint8)
    cv2.rectangle(m, (r, 0), (size - r, size), 255, -1)
    cv2.rectangle(m, (0, r), (size, size - r), 255, -1)
    for p in [(r, r), (size - r, r), (r, size - r), (size - r, size - r)]:
        cv2.circle(m, p, r, 255, -1, cv2.LINE_AA)
    return np.dstack([rgb, m])


def save_icon(path="icon.ico"):
    """Write the starry-sky .ico used for the exe file icon (called by the build)."""
    Image.fromarray(make_icon_array(256), "RGBA").save(
        path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return path


# ===== GUI =====
from PySide6 import QtCore, QtGui, QtWidgets

APP_NAME = "Astro Star Stack Studio"
CREDIT = "Created by Vaishnav KV"
TAGLINE = "Star trails & timelapses from your night-sky photos"

STYLE = """
QWidget { background:#0a0f24; color:#dfe6ff; font-size:13px; }
QToolTip { background:#111a40; color:#ffffff; border:1px solid #f4b942; padding:4px; }
QGroupBox { border:1px solid #243060; border-radius:10px; margin-top:16px; padding:14px 10px 10px 10px;
            font-weight:bold; color:#ffd88a; }
QGroupBox::title { subcontrol-origin:margin; left:14px; padding:0 8px; }
QPushButton { background:#1a2552; border:1px solid #2f3f85; border-radius:8px; padding:9px 12px; min-height:18px; }
QPushButton:hover { background:#24357a; }
QPushButton:disabled { color:#6a7399; background:#121a3a; border-color:#1d2750; }
QPushButton#primary { background:#f4b942; color:#1a1300; font-weight:bold; font-size:14px;
                      padding:11px; border:none; }
QPushButton#primary:hover { background:#ffd36b; }
QPushButton#primary:disabled { background:#4a4228; color:#8a8160; }
QPushButton#danger { background:#3a1d2e; border-color:#7a2f55; }
QListWidget { background:#0d1431; border:1px solid #243060; border-radius:8px; outline:0; }
QListWidget::item { padding:3px; }
QListWidget::item:selected { background:#24357a; color:#ffffff; }
QListWidget::indicator, QCheckBox::indicator { width:16px; height:16px; border:1px solid #5a6bb5;
                                               border-radius:4px; background:#0d1431; }
QListWidget::indicator:checked, QCheckBox::indicator:checked { background:#f4b942; border-color:#f4b942; }
QComboBox, QDoubleSpinBox, QSpinBox { background:#111a40; border:1px solid #2f3f85; border-radius:6px;
                                      padding:5px 8px; min-height:18px; }
QComboBox QAbstractItemView { background:#111a40; selection-background-color:#24357a; border:1px solid #2f3f85; }
QTabWidget::pane { border:1px solid #243060; border-radius:10px; top:-1px; }
QTabBar::tab { background:#111a40; padding:9px 9px; border-top-left-radius:8px; border-top-right-radius:8px;
               margin-right:3px; color:#9aa6d6; }
QTabBar::tab:selected { background:#1f2d6b; color:#ffd88a; font-weight:bold; }
QProgressBar { border:1px solid #2f3f85; border-radius:8px; text-align:center; background:#0d1431;
               min-height:18px; color:#ffffff; }
QProgressBar::chunk { background:#f4b942; border-radius:7px; }
QSlider::groove:horizontal { height:6px; background:#243060; border-radius:3px; }
QSlider::sub-page:horizontal { background:#f4b942; border-radius:3px; }
QSlider::handle:horizontal { background:#ffd36b; width:16px; margin:-6px 0; border-radius:8px; }
QScrollArea { background:transparent; border:none; }
QScrollBar:vertical { background:#0a0f24; width:12px; }
QScrollBar::handle:vertical { background:#2f3f85; border-radius:5px; min-height:24px; }
QScrollBar::add-line, QScrollBar::sub-line { height:0; width:0; }
QSplitter::handle { background:#0a0f24; }
QLabel#muted { color:#8f9bc8; }
QLabel#header { background:#0b1020; }
QPushButton#navbtn { background:transparent; border:1px solid #243060; border-radius:8px;
                     padding:6px 14px; color:#c7cfea; font-weight:normal; }
QPushButton#navbtn:hover { background:#141c3d; border-color:#3a4a90; }
QLabel#navactive { background:#2548c8; color:#ffffff; border-radius:8px; padding:6px 14px; font-weight:bold; }
QLabel#toolHeading { color:#ffd88a; font-weight:bold; font-size:15px; padding-bottom:4px; }
"""


def rgb8_to_qimage(arr):
    h, w, _ = arr.shape
    arr = np.ascontiguousarray(arr)
    return QtGui.QImage(arr.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


def to_qimage(rgb16):
    return rgb8_to_qimage((rgb16 >> 8).astype(np.uint8))


def app_icon_pixmap(size=256):
    a = np.ascontiguousarray(make_icon_array(size))
    img = QtGui.QImage(a.data, size, size, 4 * size, QtGui.QImage.Format_RGBA8888).copy()
    return QtGui.QPixmap.fromImage(img)


class PreviewLabel(QtWidgets.QLabel):
    resized = QtCore.Signal()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.resized.emit()


class CircularProgress(QtWidgets.QWidget):
    """Small ring gauge for the processing queue bar. Purely a display - set_value() is the
    same percentage already shown by the horizontal progress bar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0
        self.setFixedSize(54, 54)

    def set_value(self, v):
        v = max(0, min(100, int(v)))
        if v != self._value:
            self._value = v
            self.update()

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(4, 4, self.width() - 8, self.height() - 8)
        bg = QtGui.QPen(QtGui.QColor("#1c2440")); bg.setWidth(6)
        p.setPen(bg); p.drawArc(rect, 0, 360 * 16)
        fg = QtGui.QPen(QtGui.QColor("#5b8dee")); fg.setWidth(6); fg.setCapStyle(QtCore.Qt.RoundCap)
        p.setPen(fg); p.drawArc(rect, 90 * 16, -int(360 * 16 * self._value / 100))
        p.setPen(QtGui.QColor("#e8ecf8"))
        f = p.font(); f.setBold(True); f.setPointSize(10); p.setFont(f)
        p.drawText(self.rect(), QtCore.Qt.AlignCenter, f"{self._value}%")
        p.end()


class Worker(QtCore.QThread):
    """Runs one engine function off the UI thread. Pause is real: the engine calls `progress()`
    after every frame, so pausing there blocks the worker between frames (not mid-frame) with
    no busy-waiting."""
    progress = QtCore.Signal(int, int, str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self._cancel = False
        self._run_evt = threading.Event()
        self._run_evt.set()                 # set = running, cleared = paused
        self.start_time = None

    def cancel(self):
        self._cancel = True
        self._run_evt.set()                 # don't stay blocked forever if cancelled while paused

    def pause(self):
        self._run_evt.clear()

    def resume(self):
        self._run_evt.set()

    def is_paused(self):
        return not self._run_evt.is_set()

    def run(self):
        self.start_time = time.time()

        def cb(i, n, m):
            self._run_evt.wait()
            self.progress.emit(i, n, m)
        try:
            res = self.fn(*self.args, progress=cb, cancel=lambda: self._cancel, **self.kwargs)
            self.done.emit(res)
        except InterruptedError:
            self.failed.emit("Cancelled")
        except Exception as e:  # noqa
            self.failed.emit(str(e))


TRAIL_OUTPUTS = [
    ("PNG 16-bit  (best quality)", ".png", 16, "PNG (*.png)"),
    ("PNG 8-bit", ".png", 8, "PNG (*.png)"),
    ("TIFF 16-bit (uncompressed)", ".tif", 16, "TIFF (*.tif)"),
    ("TIFF 8-bit (uncompressed)", ".tif", 8, "TIFF (*.tif)"),
    ("BMP 8-bit (uncompressed)", ".bmp", 8, "BMP (*.bmp)"),
]
TL_FORMATS = ["MP4  (H.264, high quality)", "Uncompressed AVI (8-bit)", "TIFF sequence (16-bit, uncompressed)"]
TL_FMT_KEYS = ["mp4", "avi_raw", "tiff_seq"]
TL_EFFECTS = ["Normal timelapse", "Growing star trails", "Forward Comet trails", "Reverse Comet trails"]
TL_EFFECT_KEYS = [None, "lighten", "forward", "reverse"]
TRAIL_MODES = [("Full trails (lighten)", "lighten"), ("Average (smooth, less noise)", "average"),
               ("Screen blend", "screen"), ("Additive", "additive"),
               ("Forward Comet", "forward"), ("Reverse Comet", "reverse")]
DEFAULT_HINT = "Drop your night-sky photos here"


def display_stretch(img16):
    """Brighten a dark 16-bit picture for ON-SCREEN viewing only (the saved file is not changed)."""
    f = img16.astype(np.float32) / 65535.0
    lo = float(np.percentile(f[::4, ::4], 1))
    hi = float(np.percentile(f[::4, ::4], 99.7))
    f = np.clip((f - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.6
    return (f * 255).astype(np.uint8)


class MaskCanvas(QtWidgets.QWidget):
    """Picture with a green overlay for the sky; paint with the mouse like in Sequator."""

    def __init__(self, base_rgb8, mask):
        super().__init__()
        self.h, self.w = base_rgb8.shape[:2]
        self.base = rgb8_to_qimage(base_rgb8)
        self.mask = (mask > 0).astype(np.uint8)
        self.brush = max(8, self.w // 25)
        self.paint_value = 1
        self._last = None
        self._value = 1
        self._cursor = None
        self._overlay = None
        self.setMouseTracking(True)
        self.setMinimumSize(640, 420)
        self.setCursor(QtCore.Qt.CrossCursor)
        self._rebuild()

    def _rebuild(self):
        rgba = np.zeros((self.h, self.w, 4), np.uint8)
        rgba[..., 1] = 255
        rgba[..., 3] = self.mask * 95
        self._rgba = np.ascontiguousarray(rgba)
        self._overlay = QtGui.QImage(self._rgba.data, self.w, self.h, 4 * self.w, QtGui.QImage.Format_RGBA8888)
        self.update()

    def _geom(self):
        sc = min(self.width() / self.w, self.height() / self.h)
        return sc, (self.width() - self.w * sc) / 2, (self.height() - self.h * sc) / 2

    def _to_img(self, pos):
        sc, ox, oy = self._geom()
        return int((pos.x() - ox) / sc), int((pos.y() - oy) / sc)

    def _stamp(self, a, b, val):
        cv2.line(self.mask, a, b, int(val), int(self.brush), cv2.LINE_8)
        cv2.circle(self.mask, b, int(self.brush // 2), int(val), -1)
        self._rebuild()

    def mousePressEvent(self, e):
        self._value = self.paint_value if e.button() == QtCore.Qt.LeftButton else 1 - self.paint_value
        p = self._to_img(e.position())
        self._last = p
        self._stamp(p, p, self._value)

    def mouseMoveEvent(self, e):
        self._cursor = e.position()
        if e.buttons() and self._last is not None:
            p = self._to_img(e.position())
            self._stamp(self._last, p, self._value)
            self._last = p
        else:
            self.update()

    def mouseReleaseEvent(self, e):
        self._last = None

    def wheelEvent(self, e):
        self.brush = int(np.clip(self.brush * (1.15 if e.angleDelta().y() > 0 else 1 / 1.15), 4, self.w // 4))
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#050816"))
        sc, ox, oy = self._geom()
        target = QtCore.QRectF(ox, oy, self.w * sc, self.h * sc)
        p.drawImage(target, self.base)
        p.drawImage(target, self._overlay)
        if self._cursor is not None:
            p.setPen(QtGui.QPen(QtGui.QColor("#ffd36b"), 1.5))
            p.drawEllipse(self._cursor, self.brush * sc / 2, self.brush * sc / 2)


class SkyMaskDialog(QtWidgets.QDialog):
    def __init__(self, parent, base_rgb8, mask, auto_fn):
        super().__init__(parent)
        self.setWindowTitle("Sky mask - paint the sky")
        self.resize(980, 700)
        self.auto_fn = auto_fn
        self.canvas = MaskCanvas(base_rgb8, mask)
        info = QtWidgets.QLabel("Paint the SKY (green) with the left mouse button; the right button paints GROUND. "
                                "Keep a small gap from the foreground. Mouse wheel changes the brush size.")
        info.setWordWrap(True)
        info.setObjectName("muted")
        self.r_sky = QtWidgets.QRadioButton("Paint sky"); self.r_sky.setChecked(True)
        self.r_gnd = QtWidgets.QRadioButton("Paint ground")
        self.r_sky.toggled.connect(lambda on: setattr(self.canvas, "paint_value", 1 if on else 0))
        size = QtWidgets.QSlider(QtCore.Qt.Horizontal); size.setRange(4, max(8, self.canvas.w // 4))
        size.setValue(self.canvas.brush); size.setFixedWidth(150)
        size.valueChanged.connect(lambda v: (setattr(self.canvas, "brush", v), self.canvas.update()))
        b_auto = QtWidgets.QPushButton("✨ Auto-detect"); b_auto.clicked.connect(self.run_auto)
        b_all = QtWidgets.QPushButton("All sky"); b_all.clicked.connect(lambda: self.fill(1))
        b_none = QtWidgets.QPushButton("All ground"); b_none.clicked.connect(lambda: self.fill(0))
        b_inv = QtWidgets.QPushButton("Invert"); b_inv.clicked.connect(self.invert)
        ok = QtWidgets.QPushButton("Use this mask"); ok.setObjectName("primary"); ok.clicked.connect(self.accept)
        cancel = QtWidgets.QPushButton("Cancel"); cancel.clicked.connect(self.reject)
        row = QtWidgets.QHBoxLayout()
        for wdg in (self.r_sky, self.r_gnd, QtWidgets.QLabel("Brush"), size, b_auto, b_all, b_none, b_inv):
            row.addWidget(wdg)
        row.addStretch()
        row.addWidget(cancel); row.addWidget(ok)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(info); lay.addWidget(self.canvas, 1); lay.addLayout(row)

    def fill(self, v):
        self.canvas.mask[:] = v
        self.canvas._rebuild()

    def invert(self):
        self.canvas.mask[:] = 1 - self.canvas.mask
        self.canvas._rebuild()

    def run_auto(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            m = self.auto_fn()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if m is None:
            QtWidgets.QMessageBox.information(self, "Auto-detect", "No ground was found in these photos (or there were too few stars). "
                                              "Paint the sky by hand, or leave it all sky.")
            return
        self.canvas.mask[:] = m
        self.canvas._rebuild()

    def result(self):
        return self.canvas.mask.copy()


COMET_DEFAULTS = {"length": 60, "fade": 60, "tail": 100, "head": 100, "smooth": 0}
COMET_ROWS = [
    ("length", "Tail length", 10, 300, "{} fr",
     "How many frames the tail reaches back (Forward) or ahead (Reverse) before it has faded away."),
    ("fade", "Fade", 0, 100, "{}%",
     "0% = the tail dims gently and stays bright for long. 100% = it fades out completely by the end."),
    ("tail", "Tail opacity", 0, 100, "{}%", "Brightness of the whole tail. The comet head is not affected."),
    ("head", "Head brightness", 0, 200, "{}%", "Brightness of the newest star position (the comet head)."),
    ("smooth", "Smoothness", 0, 100, "{}%",
     "Fills the small gaps between frames so the tail looks like one continuous streak."),
]


class CometPanel(QtWidgets.QWidget):
    """Comet controls. Forward and Reverse each remember their own settings (also between sessions)."""
    changed = QtCore.Signal()

    def __init__(self, key):
        super().__init__()
        self.key = key
        self.mode = "forward"
        self._loading = False
        self.cfg = {m: dict(COMET_DEFAULTS) for m in ("forward", "reverse")}
        self._restore()
        form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setVerticalSpacing(8)
        self.sl, self.lbl = {}, {}
        for k, label, lo, hi, fmt, tip in COMET_ROWS:
            s = QtWidgets.QSlider(QtCore.Qt.Horizontal); s.setRange(lo, hi); s.setToolTip(tip)
            l = QtWidgets.QLabel(); l.setFixedWidth(52)
            s.valueChanged.connect(lambda v, k=k: self._edited(k, v))
            row = QtWidgets.QHBoxLayout(); row.addWidget(s, 1); row.addWidget(l)
            form.addRow(label, row)
            self.sl[k], self.lbl[k] = s, l
        self.set_mode("forward")

    def _settings(self):
        return QtCore.QSettings(APP_NAME, APP_NAME)

    def _restore(self):
        try:
            import json
            st = self._settings()
            for m in self.cfg:
                raw = st.value(f"comet/{self.key}/{m}")
                if raw:
                    self.cfg[m].update({k: int(v) for k, v in json.loads(raw).items() if k in COMET_DEFAULTS})
        except Exception:
            pass

    def _save(self):
        try:
            import json
            self._settings().setValue(f"comet/{self.key}/{self.mode}", json.dumps(self.cfg[self.mode]))
        except Exception:
            pass

    def _edited(self, k, v):
        fmt = next(r[4] for r in COMET_ROWS if r[0] == k)
        self.lbl[k].setText(fmt.format(v))
        if self._loading:
            return
        self.cfg[self.mode][k] = v
        self._save()
        self.changed.emit()

    def set_mode(self, mode):
        self.mode = mode
        self._loading = True
        for k, s in self.sl.items():
            s.setValue(self.cfg[mode][k])
            self._edited(k, s.value())
        self._loading = False

    def params(self):
        c = self.cfg[self.mode]
        return CometParams(length=c["length"], fade=c["fade"] / 100, tail_opacity=c["tail"] / 100,
                           head_brightness=c["head"] / 100, smoothness=c["smooth"] / 100)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(QtGui.QIcon(app_icon_pixmap(256)))
        avail = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.resize(max(1000, min(1320, avail.width() - 40)), max(620, min(840, avail.height() - 60)))
        self.worker = None
        self.last_output = None
        self._job_t0 = None
        self._paused_at = None
        settings0 = QtCore.QSettings(APP_NAME, APP_NAME)
        self.default_out_dir = settings0.value("default_output_dir", "") or ""
        self._sky = None
        self._before_pix = None
        self._after_pix = None
        self._view_mode = "after"
        self._zoom = None
        self._hint = DEFAULT_HINT

        # ================= left: photos =================
        photos = QtWidgets.QGroupBox("1   Add your photos")
        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list.setToolTip("Tick the frames to use. Untick bad ones (planes, clouds, headlights).")
        self.list.currentItemChanged.connect(self.show_preview_of_current)
        b_folder = QtWidgets.QPushButton("📁  Add folder"); b_folder.clicked.connect(self.add_folder)
        b_files = QtWidgets.QPushButton("🖼  Add files"); b_files.clicked.connect(self.add_files)
        b_clear = QtWidgets.QPushButton("Clear"); b_clear.setObjectName("danger")
        b_clear.clicked.connect(lambda: (self.list.clear(), self.update_count()))
        b_all = QtWidgets.QPushButton("Tick all"); b_all.clicked.connect(lambda: self.set_checks(True))
        b_none = QtWidgets.QPushButton("Untick all"); b_none.clicked.connect(lambda: self.set_checks(False))
        b_off = QtWidgets.QPushButton("Untick selected"); b_off.clicked.connect(self.exclude_selected)
        self.sort_combo = QtWidgets.QComboBox()
        self.sort_combo.addItems(["Name (1, 2, 10, 100…)", "Date modified"])
        self.sort_combo.setToolTip("Order in which frames are stacked / rendered")
        self.sort_combo.currentIndexChanged.connect(self.sort_list)
        self.count_lbl = QtWidgets.QLabel("0 frames"); self.count_lbl.setObjectName("muted")
        hint = QtWidgets.QLabel("Tip: you can also drag & drop photos or a folder into this window.")
        hint.setObjectName("muted"); hint.setWordWrap(True)
        lv = QtWidgets.QVBoxLayout(photos)
        r1 = QtWidgets.QHBoxLayout(); r1.addWidget(b_folder); r1.addWidget(b_files); r1.addWidget(b_clear)
        r2 = QtWidgets.QHBoxLayout(); r2.addWidget(b_all); r2.addWidget(b_none); r2.addWidget(b_off)
        r3 = QtWidgets.QHBoxLayout(); r3.addWidget(QtWidgets.QLabel("Order:")); r3.addWidget(self.sort_combo, 1)
        lv.addLayout(r1); lv.addLayout(r2); lv.addLayout(r3); lv.addWidget(self.list, 1)
        lv.addWidget(self.count_lbl); lv.addWidget(hint)

        quick = QtWidgets.QGroupBox("⚡ Quick tools")
        qv = QtWidgets.QVBoxLayout(quick)

        def qbtn(label, tab_index, mode_key=None):
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(lambda: self.quick_tool(tab_index, mode_key))
            qv.addWidget(b)
        qbtn("⭐  Star trails", 0, "lighten")
        qbtn("☄  Comet", 0, "forward")
        qbtn("🚀  Reverse comet", 0, "reverse")
        qbtn("⚬  Dotted trails", 1)
        qbtn("🎞  Timelapse", 2)
        qbtn("☄  Meteors", 3)
        qbtn("🌌  Sky stack", 4)

        recent_box = QtWidgets.QGroupBox("🕐 Recent")
        rv2 = QtWidgets.QVBoxLayout(recent_box)
        self.recent_list = QtWidgets.QListWidget(); self.recent_list.setMaximumHeight(130)
        self.recent_list.setToolTip("Double-click to open the file's folder.")
        self.recent_list.itemDoubleClicked.connect(self.open_recent_item)
        clear_recent = QtWidgets.QPushButton("Clear"); clear_recent.clicked.connect(self.clear_recent)
        rv2.addWidget(self.recent_list); rv2.addWidget(clear_recent)
        self.load_recent()

        photos.setMinimumHeight(260)
        left_inner = QtWidgets.QWidget(); lcv = QtWidgets.QVBoxLayout(left_inner); lcv.setContentsMargins(0, 0, 4, 0)
        lcv.addWidget(photos, 1); lcv.addWidget(quick); lcv.addWidget(recent_box)
        left_col = QtWidgets.QScrollArea(); left_col.setWidget(left_inner); left_col.setWidgetResizable(True)
        left_col.setFrameShape(QtWidgets.QFrame.NoFrame)
        left_col.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        # ================= centre: preview =================
        self.preview = PreviewLabel()
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)

        self.preview_scroll = QtWidgets.QScrollArea()
        self.preview_scroll.setWidget(self.preview)
        self.preview_scroll.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_scroll.setMinimumSize(420, 320)
        self.preview_scroll.setStyleSheet("background:#050816;border:1px solid #243060;border-radius:10px;")
        self.preview.resized.connect(self.refresh_preview)

        self.before_btn = QtWidgets.QPushButton("Before"); self.before_btn.setCheckable(True)
        self.after_btn = QtWidgets.QPushButton("After"); self.after_btn.setCheckable(True); self.after_btn.setChecked(True)
        ba_grp = QtWidgets.QButtonGroup(self); ba_grp.setExclusive(True)
        ba_grp.addButton(self.before_btn); ba_grp.addButton(self.after_btn)
        self.before_btn.clicked.connect(lambda: self.set_view_mode("before"))
        self.after_btn.clicked.connect(lambda: self.set_view_mode("after"))
        zoom_out = QtWidgets.QPushButton("−"); zoom_out.setFixedWidth(30); zoom_out.clicked.connect(lambda: self.nudge_zoom(-1))
        zoom_in = QtWidgets.QPushButton("+"); zoom_in.setFixedWidth(30); zoom_in.clicked.connect(lambda: self.nudge_zoom(1))
        self.zoom_levels = [None, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
        self.zoom_combo = QtWidgets.QComboBox(); self.zoom_combo.addItems(["Fit", "50%", "75%", "100%", "150%", "200%", "300%"])
        self.zoom_combo.currentIndexChanged.connect(self.zoom_combo_changed)
        fit_btn = QtWidgets.QPushButton("⤢"); fit_btn.setFixedWidth(30); fit_btn.setToolTip("Fit to window")
        fit_btn.clicked.connect(lambda: self.zoom_combo.setCurrentIndex(0))
        prev_tools = QtWidgets.QWidget(); pth = QtWidgets.QHBoxLayout(prev_tools); pth.setContentsMargins(0, 0, 0, 6)
        pth.addWidget(self.before_btn); pth.addWidget(self.after_btn); pth.addStretch()
        pth.addWidget(zoom_out); pth.addWidget(self.zoom_combo); pth.addWidget(zoom_in); pth.addWidget(fit_btn)

        preview_col = QtWidgets.QWidget(); pcv = QtWidgets.QVBoxLayout(preview_col); pcv.setContentsMargins(0, 0, 0, 0)
        pcv.addWidget(prev_tools); pcv.addWidget(self.preview_scroll, 1)

        # ================= right: create =================
        tabs = QtWidgets.QTabWidget()
        self.tabs = tabs
        tabs.tabBar().hide()               # navigation is via the Quick tools sidebar (room for 5+ tools)
        self.tool_heading = QtWidgets.QLabel()
        self.tool_heading.setObjectName("toolHeading")
        TOOL_NAMES = ["⭐ Star trails / Comet", "⚬ Dotted trails", "🎞 Timelapse", "☄ Meteors", "🌌 Sky stack"]

        def _update_tool_heading(i):
            if 0 <= i < len(TOOL_NAMES):
                self.tool_heading.setText(TOOL_NAMES[i])
        tabs.currentChanged.connect(_update_tool_heading)
        tabs.setUsesScrollButtons(False)

        def scroll(widget):
            sa = QtWidgets.QScrollArea(); sa.setWidgetResizable(True); sa.setFrameShape(QtWidgets.QFrame.NoFrame)
            sa.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            for cb in widget.findChildren(QtWidgets.QComboBox):      # let long option names shrink instead of widening the panel
                cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
                cb.setMinimumContentsLength(12)
            sa.setWidget(widget); return sa

        def note(text):
            l = QtWidgets.QLabel(text); l.setObjectName("muted"); l.setWordWrap(True); return l

        def slider_row(sl, fmt="{}%"):
            lbl = QtWidgets.QLabel(fmt.format(sl.value())); lbl.setFixedWidth(42)
            sl.valueChanged.connect(lambda v: lbl.setText(fmt.format(v)))
            row = QtWidgets.QHBoxLayout(); row.addWidget(sl, 1); row.addWidget(lbl)
            return row

        def cleanup_widgets():
            hot = QtWidgets.QCheckBox("Remove hot pixels")
            hot.setToolTip("Finds pixels that stay bright in the same spot in your photos and repairs them.\n"
                           "Stops dotted lines in star trails and fixed bright dots in videos.")
            nr = QtWidgets.QComboBox(); nr.addItems(["Off", "Light (fast)", "Medium", "Strong (slower)"])
            nr.setToolTip("Light: removes colour speckle (fast).\nMedium/Strong: also smooth brightness noise - slower.\n"
                          "In timelapse it runs after resizing, so choosing a smaller video size is much faster.")
            return hot, nr
        self.hot_cb, self.nr_cb = cleanup_widgets()
        self.hot_cb2, self.nr_cb2 = cleanup_widgets()
        self.hot_cb.toggled.connect(self.hot_cb2.setChecked); self.hot_cb2.toggled.connect(self.hot_cb.setChecked)
        self.nr_cb.currentIndexChanged.connect(self.nr_cb2.setCurrentIndex)
        self.nr_cb2.currentIndexChanged.connect(self.nr_cb.setCurrentIndex)

        st = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(st)
        f.setVerticalSpacing(10)
        f.addRow(note("Combines every ticked photo into ONE star-trail picture."))
        self.mode = QtWidgets.QComboBox(); self.mode.addItems([m[0] for m in TRAIL_MODES])
        self.mode.setToolTip("Full trails / Screen / Additive: every streak stays.\n"
                             "Average: smooth, low-noise stack.\n"
                             "Forward Comet: bright head on the LAST photo, tail fading back in time.\n"
                             "Reverse Comet: bright head on the FIRST photo, tail fading forward in time.")
        self.mode.currentIndexChanged.connect(self.trail_mode_changed)
        self.comet_panel = CometPanel("trails")
        self.star_gain = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.star_gain.setRange(50, 300); self.star_gain.setValue(100)
        self.star_gain.setToolTip("Brightens or dims every photo before blending, so faint stars leave stronger trails.")
        self.trail_op = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.trail_op.setRange(0, 100); self.trail_op.setValue(100)
        self.trail_op.setToolTip("100% = full trails. Lower values blend the trails over your first photo.")
        self.exposure = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.exposure.setRange(-20, 20); self.exposure.setValue(0)
        self.exposure.setToolTip("Final brightness of the picture in stops (EV).")
        self.gap = QtWidgets.QCheckBox("Fill gaps between frames")
        self.gap.setToolTip("Smooths the tiny breaks in trails caused by shutter gaps")
        self.st_fmt = QtWidgets.QComboBox(); self.st_fmt.addItems([o[0] for o in TRAIL_OUTPUTS])
        self.b_trail = QtWidgets.QPushButton("✨  Create star trail image"); self.b_trail.setObjectName("primary")
        self.b_trail.clicked.connect(self.run_trails)
        ev_lbl = QtWidgets.QLabel("+0.0 EV"); ev_lbl.setFixedWidth(60)
        self.exposure.valueChanged.connect(lambda v: ev_lbl.setText(f"{v / 10:+.1f} EV"))
        ev_row = QtWidgets.QHBoxLayout(); ev_row.addWidget(self.exposure, 1); ev_row.addWidget(ev_lbl)
        f.addRow("Style", self.mode); f.addRow(self.comet_panel)
        f.addRow("Star intensity", slider_row(self.star_gain, "{}%")); f.addRow("Trail opacity", slider_row(self.trail_op))
        f.addRow("Exposure", ev_row); f.addRow("", self.gap)
        f.addRow("", self.hot_cb); f.addRow("Noise reduction", self.nr_cb)
        f.addRow("Save as", self.st_fmt); f.addRow(self.b_trail)
        tabs.addTab(scroll(st), "⭐ Trails")
        self.trail_mode_changed()

        dt = QtWidgets.QWidget(); df = QtWidgets.QFormLayout(dt)
        df.setVerticalSpacing(10)
        df.addRow(note("Follows each star's real path across your photos and draws it as dots "
                       "instead of one solid streak."))
        self.dot_size = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.dot_size.setRange(1, 40); self.dot_size.setValue(4)
        self.dot_spacing = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.dot_spacing.setRange(1, 20); self.dot_spacing.setValue(3)
        self.dot_spacing.setToolTip("1 = a dot on every photo. Higher = more space between dots.")
        self.dot_bright = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.dot_bright.setRange(10, 100); self.dot_bright.setValue(100)
        self.dot_opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.dot_opacity.setRange(0, 100); self.dot_opacity.setValue(100)
        self.dot_length = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.dot_length.setRange(0, 500); self.dot_length.setValue(0)
        self.dot_length.setToolTip("How many of the most recent photos the trail covers. 0 = every photo.")
        self.dot_count = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.dot_count.setRange(5, 250); self.dot_count.setValue(80)
        self.dot_count.setToolTip("How many of the brightest stars get a dotted path.")
        self.dot_bg = QtWidgets.QCheckBox("Show the sky behind the dots"); self.dot_bg.setChecked(True)
        self.dot_bg_b = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.dot_bg_b.setRange(0, 100); self.dot_bg_b.setValue(35)
        self.dot_fmt = QtWidgets.QComboBox(); self.dot_fmt.addItems([o[0] for o in TRAIL_OUTPUTS])
        self.b_dot_prev = QtWidgets.QPushButton("👁  Quick preview"); self.b_dot_prev.clicked.connect(self.preview_dotted)
        self.b_dot = QtWidgets.QPushButton("⚬  Create dotted trail"); self.b_dot.setObjectName("primary")
        self.b_dot.clicked.connect(self.run_dotted)
        df.addRow("Dot size", slider_row(self.dot_size, "{}px")); df.addRow("Spacing", slider_row(self.dot_spacing, "{} fr"))
        df.addRow("Dot brightness", slider_row(self.dot_bright)); df.addRow("Opacity", slider_row(self.dot_opacity))
        df.addRow("Trail length", slider_row(self.dot_length, "{} fr")); df.addRow("Star count", slider_row(self.dot_count, "{}"))
        df.addRow("", self.dot_bg); df.addRow("Sky brightness", slider_row(self.dot_bg_b))
        df.addRow("Save as", self.dot_fmt); df.addRow(self.b_dot_prev); df.addRow(self.b_dot)
        tabs.addTab(scroll(dt), "⚬ Dotted trails")

        tl = QtWidgets.QWidget(); g = QtWidgets.QFormLayout(tl)
        g.setVerticalSpacing(10)
        g.addRow(note("Turns your photos into a video. Choose a star-trail effect for growing or comet trails."))
        self.effect = QtWidgets.QComboBox(); self.effect.addItems(TL_EFFECTS)
        self.effect.currentIndexChanged.connect(self.effect_changed)
        self.tl_panel = CometPanel("timelapse")
        self.tl_gap = QtWidgets.QCheckBox("Fill gaps between frames")
        self.hold = QtWidgets.QDoubleSpinBox(); self.hold.setRange(0, 30); self.hold.setValue(2); self.hold.setSuffix(" s")
        self.hold.setToolTip("Keep the finished trail on screen at the end of the video")
        self.fps = QtWidgets.QDoubleSpinBox(); self.fps.setRange(1, 120); self.fps.setValue(24); self.fps.setSuffix(" fps")
        self.res = QtWidgets.QComboBox(); self.res.addItems(["Original size", "3840 x 2160 (4K)", "1920 x 1080 (Full HD)", "1280 x 720 (HD)"])
        self.defl = QtWidgets.QCheckBox("Deflicker")
        self.defl_w = QtWidgets.QSpinBox(); self.defl_w.setRange(3, 51); self.defl_w.setValue(7)
        self.defl.setToolTip("Smooths brightness changes between frames (normal timelapse only)")
        self.stab_cb = QtWidgets.QComboBox(); self.stab_cb.addItems(["Off", "Smooth (keeps slow drift)", "Lock (fixed camera)"])
        self.stab_cb.setToolTip("Removes tripod shake and wind jitter.\nSmooth: keeps slow movement, removes jitter.\n"
                                "Lock: holds the ground perfectly still (stars still turn naturally).\n"
                                "Needs ground / landmarks in the photos. Leave Off for sky-only shots.")
        self.stab_region = QtWidgets.QComboBox(); self.stab_region.addItems(["Ground / landscape (best)", "Whole frame"])
        self.stab_region.setToolTip("What the app locks onto. Ground is recommended because stars move.")
        self.blend_cb = QtWidgets.QComboBox(); self.blend_cb.addItems(["Off", "Light (2 frames)", "Medium (3 frames)", "Strong (5 frames)"])
        self.blend_cb.setToolTip("Blends neighbouring frames for silky, less jumpy motion (like a longer exposure).\n"
                                 "Stars become short soft streaks. Highlighted meteors stay sharp.")
        self.tl_fmt = QtWidgets.QComboBox(); self.tl_fmt.addItems(TL_FORMATS)
        self.warn = note("MP4 files are small. Uncompressed AVI/TIFF are huge (1080p ≈ 6 MB per frame, 4K ≈ 25 MB).")
        self.b_tl = QtWidgets.QPushButton("🎬  Render timelapse video"); self.b_tl.setObjectName("primary")
        self.b_tl.clicked.connect(lambda: self.run_timelapse(False))
        g.addRow("Effect", self.effect); g.addRow(self.tl_panel); g.addRow("", self.tl_gap)
        g.addRow("End hold", self.hold); g.addRow("Speed", self.fps); g.addRow("Size", self.res)
        g.addRow("", self.defl); g.addRow("Deflicker strength", self.defl_w)
        g.addRow("Stabilize", self.stab_cb); g.addRow("Lock onto", self.stab_region); g.addRow("Smoothing", self.blend_cb)
        g.addRow("", self.hot_cb2); g.addRow("Noise reduction", self.nr_cb2)
        g.addRow("Save as", self.tl_fmt); g.addRow(self.warn); g.addRow(self.b_tl)
        tabs.addTab(scroll(tl), "🎞 Timelapse")
        self.effect_changed()

        # ---- meteors tab
        mt = QtWidgets.QWidget(); mf = QtWidgets.QFormLayout(mt); mf.setVerticalSpacing(8)
        mf.addRow(note("Finds shooting stars: short, bright streaks that show up in only one or two frames. "
                       "First click Find meteors, then check the list below - planes and satellites can still "
                       "slip through, so untick anything that isn't really a meteor before exporting or combining."))
        self.m_sens = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.m_sens.setRange(1, 10); self.m_sens.setValue(5)
        self.m_sens.setToolTip("Higher finds fainter meteors but may add false detections")
        self.m_len = QtWidgets.QSpinBox(); self.m_len.setRange(10, 400); self.m_len.setValue(30); self.m_len.setSuffix(" px")
        self.m_len.setToolTip("Shortest streak to count (measured at 1600 px image width)")
        self.m_ground = QtWidgets.QSpinBox(); self.m_ground.setRange(0, 80); self.m_ground.setValue(0); self.m_ground.setSuffix(" %")
        self.m_ground.setToolTip("Skip the bottom part of the frame (ground, trees, cars, shaky edges).\nMeteors only appear in the sky.")
        self.m_ignore = QtWidgets.QCheckBox("Ignore planes && satellites"); self.m_ignore.setChecked(True)
        self.m_ignore.setToolTip("Streaks that continue over 3 or more frames are not meteors")
        self.b_find = QtWidgets.QPushButton("☄  Find meteors"); self.b_find.setObjectName("primary")
        self.b_find.clicked.connect(self.run_meteor_search)
        self.m_summary = QtWidgets.QLabel("No search yet."); self.m_summary.setObjectName("muted"); self.m_summary.setWordWrap(True)
        self.meteor_list = QtWidgets.QListWidget(); self.meteor_list.setMinimumHeight(90); self.meteor_list.setMaximumHeight(130)
        self.meteor_list.setToolTip("Tick the ones that are real meteors. Click a row (not the checkbox) to see "
                                    "it highlighted on the photo. Unticked ones are ignored everywhere below.")
        self.meteor_list.currentItemChanged.connect(self.show_meteor)
        self.meteor_list.itemChanged.connect(self.meteor_selection_changed)
        self.b_m_all = QtWidgets.QPushButton("Select all"); self.b_m_all.clicked.connect(lambda: self.set_meteor_checks(True))
        self.b_m_none = QtWidgets.QPushButton("Select none"); self.b_m_none.clicked.connect(lambda: self.set_meteor_checks(False))
        m_sel_row = QtWidgets.QHBoxLayout(); m_sel_row.addWidget(self.b_m_all); m_sel_row.addWidget(self.b_m_none)
        self.b_m_tick = QtWidgets.QPushButton("Tick only selected-meteor frames"); self.b_m_tick.clicked.connect(self.tick_meteor_frames)
        self.b_m_export = QtWidgets.QPushButton("Export meteor photos…"); self.b_m_export.clicked.connect(self.export_meteors)
        self.b_m_pic = QtWidgets.QPushButton("Save meteors-only picture…"); self.b_m_pic.clicked.connect(self.save_meteor_picture)
        self.m_persist = QtWidgets.QDoubleSpinBox(); self.m_persist.setRange(0, 30); self.m_persist.setValue(2); self.m_persist.setSuffix(" s")
        self.m_persist.setToolTip("How long each meteor keeps glowing in the video after it appears")
        self.m_boost = QtWidgets.QDoubleSpinBox(); self.m_boost.setRange(1.0, 8.0); self.m_boost.setSingleStep(0.5)
        self.m_boost.setValue(2.5); self.m_boost.setSuffix(" ×")
        self.m_boost.setToolTip("Makes ONLY the meteor streak brighter (not the sky around it).\n"
                                "1 × = original brightness. Used in the video and the meteors-only picture.")
        self.m_mark = QtWidgets.QCheckBox("Circle each meteor")
        self.b_m_video = QtWidgets.QPushButton("🎬  Timelapse with meteors highlighted…")
        self.b_m_video.clicked.connect(lambda: self.run_timelapse(True))
        mf.addRow("Sensitivity", slider_row(self.m_sens, "{}")); mf.addRow("Min. streak", self.m_len); mf.addRow("Skip ground", self.m_ground)
        mf.addRow("", self.m_ignore); mf.addRow(self.b_find); mf.addRow(self.m_summary); mf.addRow(self.meteor_list)
        mf.addRow(m_sel_row)
        mf.addRow(self.b_m_tick); mf.addRow(self.b_m_export); mf.addRow(self.b_m_pic)
        mf.addRow("Meteor brightness", self.m_boost); mf.addRow("Glow time", self.m_persist); mf.addRow("", self.m_mark); mf.addRow(self.b_m_video)
        mf.addRow(note("The video uses the speed, size and format chosen in the Timelapse tab."))
        tabs.addTab(scroll(mt), "☄ Meteors")
        self.meteor_result = None
        self.set_meteor_actions(False)

        # ---- sky stack tab (Sequator-style)
        sk = QtWidgets.QWidget(); kf = QtWidgets.QFormLayout(sk); kf.setVerticalSpacing(8)
        self.sky_mask = None

        def section(text):
            l = QtWidgets.QLabel(text); l.setStyleSheet("color:#ffd88a;font-weight:bold;padding-top:8px;"); return l
        kf.addRow(note("Sequator-style stacking. Your LIGHT frames are the photos in the list on the left. "
                       "Stars are aligned (lens distortion corrected), the sky is averaged, the ground stays frozen."))
        kf.addRow(section("① Alignment"))
        self.sk_align = QtWidgets.QCheckBox("Align stars (cancel Earth's rotation)"); self.sk_align.setChecked(True)
        self.sk_dist = QtWidgets.QComboBox(); self.sk_dist.addItems(["Auto (recommended)", "Off (shift + rotation only)"])
        self.sk_dist.setToolTip("Wide-angle lenses bend the picture, so stars in the corners drift differently.\\n"
                                "Auto fits a small correction for every frame so stars stay sharp points everywhere.")
        kf.addRow("", self.sk_align); kf.addRow("Lens distortion", self.sk_dist)
        kf.addRow(section("② Sky region"))
        self.sk_region = QtWidgets.QComboBox()
        self.sk_region.addItems(["Auto (detect sky & ground)", "Painted mask (Sequator style)", "Horizon line: bottom 20 %",
                                 "Horizon line: bottom 30 %", "Horizon line: bottom 40 %", "Horizon line: bottom 50 %",
                                 "No ground (all sky)"])
        self.sk_region.setToolTip("The ground does not turn with the stars, so it is stacked WITHOUT alignment.\\n"
                                  "Auto finds an irregular horizon (hills, trees). Painted mask = full control.")
        self.sk_edit = QtWidgets.QPushButton("🖌  Edit sky mask…"); self.sk_edit.clicked.connect(self.edit_sky_mask)
        self.sk_mask_lbl = QtWidgets.QLabel("no mask painted yet"); self.sk_mask_lbl.setObjectName("muted")
        self.sk_blend = QtWidgets.QComboBox(); self.sk_blend.addItems(["Narrow", "Normal", "Wide"]); self.sk_blend.setCurrentIndex(1)
        self.sk_blend.setToolTip("How softly the sky fades into the ground along the horizon.")
        kf.addRow("Sky region", self.sk_region); kf.addRow("", self.sk_edit); kf.addRow("", self.sk_mask_lbl)
        kf.addRow("Horizon blend", self.sk_blend)
        kf.addRow(section("③ Stacking"))
        self.sk_method = QtWidgets.QComboBox()
        self.sk_method.addItems(["Average (smoothest)", "Average + reject satellites & planes (slower)"])
        self.sk_method.setToolTip("The second option throws away anything that appears in only a few frames:\\n"
                                  "satellites, planes and meteors. It reads every photo twice.")
        self.sk_hot = QtWidgets.QCheckBox("Remove hot pixels (recommended)"); self.sk_hot.setChecked(True)
        self.sk_unify = QtWidgets.QCheckBox("Unify exposure")
        self.sk_unify.setToolTip("Matches every frame's brightness to the middle frame.\nUse when the light changes during the shoot (twilight, moon, auto exposure).")
        kf.addRow("Method", self.sk_method); kf.addRow("", self.sk_hot); kf.addRow("", self.sk_unify)
        kf.addRow(section("④ Composition"))
        self.sk_lp = QtWidgets.QCheckBox("Reduce light pollution")
        self.sk_stars = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.sk_stars.setRange(0, 100); self.sk_stars.setValue(0)
        self.sk_stars.setToolTip("Makes stars brighter without raising the sky background.")
        self.sk_lp.setToolTip("Fits a smooth surface to the sky background (stars ignored) and subtracts it,\nremoving glow and gradients.")
        self.sk_levels = QtWidgets.QCheckBox("Auto brightness")
        self.sk_levels.setToolTip("Stretches the levels so the stacked sky is easy to see.\\nLeave off to keep the data untouched for editing.")
        kf.addRow("", self.sk_lp); kf.addRow("Enhance star light", slider_row(self.sk_stars)); kf.addRow("", self.sk_levels)
        kf.addRow(section("⑤ Calibration frames (optional)"))
        self.calib = {"dark": [], "flat": [], "bias": []}

        def calib_row(key, title, tip):
            info = QtWidgets.QLabel("none"); info.setObjectName("muted")
            add = QtWidgets.QPushButton("Add…"); add.setToolTip(tip)
            clr = QtWidgets.QPushButton("Clear")
            add.clicked.connect(lambda: self.add_calib(key, info))
            clr.clicked.connect(lambda: self.clear_calib(key, info))
            row = QtWidgets.QHBoxLayout(); row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(info, 1); row.addWidget(add); row.addWidget(clr)
            holder = QtWidgets.QWidget(); holder.setLayout(row)
            kf.addRow(title, holder)
        kf.addRow(note("Same camera settings as the lights."))
        calib_row("dark", "Dark frames", "Lens cap ON, same exposure, ISO and temperature as the sky photos.\\n"
                                         "Removes hot pixels and amp glow.")
        calib_row("flat", "Flat frames", "An evenly lit white surface, same focus and aperture.\\n"
                                         "Removes vignetting and dust shadows. Use together with darks or bias.")
        calib_row("bias", "Bias frames", "Fastest-shutter photos with the lens cap ON.\\n"
                                         "Removes the sensor's readout offset (needed with flats).")
        kf.addRow(section("Output"))
        self.sk_fmt = QtWidgets.QComboBox(); self.sk_fmt.addItems([o[0] for o in TRAIL_OUTPUTS])
        self.b_sky = QtWidgets.QPushButton("🌌  Stack the sky"); self.b_sky.setObjectName("primary")
        self.b_sky.clicked.connect(self.run_sky_stack)
        kf.addRow("Save as", self.sk_fmt); kf.addRow(self.b_sky)
        kf.addRow(note("Needs enough stars to match between photos, and uses a lot of memory (about 3 bytes per pixel "
                       "per colour per processing step)."))
        tabs.addTab(scroll(sk), "🌌 Sky stack")

        create = QtWidgets.QGroupBox("2   Choose what to make")
        cv_ = QtWidgets.QVBoxLayout(create); cv_.addWidget(self.tool_heading); cv_.addWidget(tabs)
        _update_tool_heading(0)

        self.queue_progress = CircularProgress()
        self.progress = QtWidgets.QProgressBar()
        self.status = QtWidgets.QLabel("Ready."); self.status.setWordWrap(True)
        self.elapsed_lbl = QtWidgets.QLabel("Elapsed: 00:00"); self.elapsed_lbl.setObjectName("muted")
        self.remaining_lbl = QtWidgets.QLabel("Remaining: --:--"); self.remaining_lbl.setObjectName("muted")
        self.speed_lbl = QtWidgets.QLabel(""); self.speed_lbl.setObjectName("muted")
        self._queue_timer = QtCore.QTimer(self); self._queue_timer.setInterval(400)
        self._queue_timer.timeout.connect(self.tick_elapsed)
        self.pause_btn = QtWidgets.QPushButton("⏸  Pause"); self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.cancel_btn = QtWidgets.QPushButton("Cancel"); self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(lambda: self.worker and self.worker.cancel())
        self.open_btn = QtWidgets.QPushButton("📂  Open output folder"); self.open_btn.hide()
        self.open_btn.clicked.connect(self.open_output)
        right_w = QtWidgets.QWidget(); rv = QtWidgets.QVBoxLayout(right_w); rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(create, 1); rv.addWidget(self.status)
        queue_row = QtWidgets.QHBoxLayout()
        queue_row.addWidget(self.queue_progress)
        times = QtWidgets.QVBoxLayout(); times.setSpacing(2)
        times.addWidget(self.elapsed_lbl); times.addWidget(self.remaining_lbl); times.addWidget(self.speed_lbl)
        queue_row.addLayout(times, 1)
        rv.addLayout(queue_row)
        rv.addWidget(self.progress)
        rr = QtWidgets.QHBoxLayout(); rr.addWidget(self.open_btn, 1)
        rr.addWidget(self.pause_btn); rr.addWidget(self.cancel_btn)
        rv.addLayout(rr)
        right_w.setFixedWidth(440)

        split = QtWidgets.QSplitter()
        split.addWidget(left_col); split.addWidget(preview_col); split.addWidget(right_w)
        split.setStretchFactor(1, 1); split.setSizes([290, 590, 440]); split.setChildrenCollapsible(False)

        # ================= header & footer =================
        icon_lbl = QtWidgets.QLabel(); icon_lbl.setObjectName("header")
        icon_lbl.setPixmap(app_icon_pixmap(256).scaled(46, 46, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        title = QtWidgets.QLabel(APP_NAME); title.setObjectName("header")
        title.setStyleSheet("font-size:22px;font-weight:bold;color:#ffffff;background:#0b1020;")
        sub = QtWidgets.QLabel(TAGLINE); sub.setObjectName("header")
        sub.setStyleSheet("font-size:12px;color:#ffd88a;background:#0b1020;")
        tv = QtWidgets.QVBoxLayout(); tv.setSpacing(0); tv.addWidget(title); tv.addWidget(sub)
        header = QtWidgets.QWidget(); header.setStyleSheet("background:#0b1020;")
        hl = QtWidgets.QHBoxLayout(header); hl.setContentsMargins(16, 10, 16, 10)
        hl.addWidget(icon_lbl); hl.addSpacing(10); hl.addLayout(tv); hl.addStretch()
        home_lbl = QtWidgets.QLabel("🏠  Home"); home_lbl.setObjectName("navactive")
        nav_projects = QtWidgets.QPushButton("📁  Projects"); nav_projects.setObjectName("navbtn")
        nav_projects.clicked.connect(self.open_projects)
        nav_presets = QtWidgets.QPushButton("⭐  Presets"); nav_presets.setObjectName("navbtn")
        nav_presets.clicked.connect(self.open_presets)
        nav_settings = QtWidgets.QPushButton("⚙  Settings"); nav_settings.setObjectName("navbtn")
        nav_settings.clicked.connect(self.open_settings)
        hl.addWidget(home_lbl); hl.addWidget(nav_projects); hl.addWidget(nav_presets); hl.addWidget(nav_settings)
        hl.addSpacing(6)
        footer = QtWidgets.QLabel(CREDIT); footer.setAlignment(QtCore.Qt.AlignCenter)
        footer.setStyleSheet("color:#9aa3b8;background:#0b1020;padding:7px;font-size:12px;")

        central = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(central); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        body = QtWidgets.QWidget(); bl = QtWidgets.QVBoxLayout(body); bl.setContentsMargins(12, 8, 12, 8); bl.addWidget(split)
        v.addWidget(header); v.addWidget(body, 1); v.addWidget(footer)
        self.setCentralWidget(central)
        self.setAcceptDrops(True)
        self.refresh_preview()

    def effect_changed(self):
        idx = self.effect.currentIndex()
        trail = idx != 0
        if idx in (2, 3):
            self.tl_panel.set_mode(TL_EFFECT_KEYS[idx])
        self.tl_panel.setEnabled(idx in (2, 3))
        self.tl_gap.setEnabled(idx == 1)
        self.hold.setEnabled(trail)
        self.defl.setEnabled(not trail)
        self.defl_w.setEnabled(not trail)
        self.blend_cb.setEnabled(not trail)

    def trail_mode_changed(self):
        key = TRAIL_MODES[self.mode.currentIndex()][1]
        comet = key in ("forward", "reverse")
        if comet:
            self.comet_panel.set_mode(key)
        self.comet_panel.setEnabled(comet)
        self.star_gain.setEnabled(not comet)
        self.trail_op.setEnabled(not comet)
        self.gap.setEnabled(key == "lighten")

    # ---- drag & drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = []
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            paths += list_images(p) if os.path.isdir(p) else ([p] if is_supported(p) else [])
        self.add_paths(paths)

    # ---- list handling
    def add_paths(self, paths):
        existing = {self.list.item(i).data(QtCore.Qt.UserRole) for i in range(self.list.count())}
        for p in paths:
            if p in existing:
                continue
            it = QtWidgets.QListWidgetItem(os.path.basename(p))
            it.setData(QtCore.Qt.UserRole, p)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked)
            self.list.addItem(it)
        self.sort_list()

    def sort_list(self):
        """Re-order the whole list (keeps ticked/unticked state)."""
        items = [(self.list.item(i).data(QtCore.Qt.UserRole), self.list.item(i).checkState())
                 for i in range(self.list.count())]
        mode = "date" if self.sort_combo.currentIndex() == 1 else "name"
        state = dict(items)
        self.list.blockSignals(True)
        self.list.clear()
        for p in sort_paths([p for p, _ in items], mode):
            it = QtWidgets.QListWidgetItem(os.path.basename(p))
            it.setData(QtCore.Qt.UserRole, p)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(state[p])
            self.list.addItem(it)
        self.list.blockSignals(False)
        self.update_count()

    def add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose image folder")
        if d:
            self.add_paths(list_images(d))

    def add_files(self):
        pat = "Images (" + " ".join("*" + e for e in sorted(ALL_EXT)) + ")"
        fs, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Choose images", "", pat + ";;All files (*)")
        self.add_paths([f for f in fs if is_supported(f)])

    def set_checks(self, on):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.update_count()

    def exclude_selected(self):
        for it in self.list.selectedItems():
            it.setCheckState(QtCore.Qt.Unchecked)
        self.update_count()

    def checked_files(self):
        return [self.list.item(i).data(QtCore.Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == QtCore.Qt.Checked]

    def update_count(self):
        self.count_lbl.setText(f"{len(self.checked_files())} of {self.list.count()} frames ticked")

    # ---- preview (Before = the selected source photo, After = the latest result)
    def show_preview_of_current(self, cur, _prev):
        self.update_count()
        if cur is None:
            return
        try:
            self._before_pix = QtGui.QPixmap.fromImage(to_qimage(load_preview(cur.data(QtCore.Qt.UserRole))))
            self.set_view_mode("before")
        except Exception as e:
            self._before_pix = None
            self._hint = f"Cannot preview this file ({e})"
            self.refresh_preview()

    def show_image(self, rgb16):
        self._after_pix = QtGui.QPixmap.fromImage(to_qimage(rgb16))
        self.set_view_mode("after")

    def set_view_mode(self, mode):
        self._view_mode = mode
        self.before_btn.setChecked(mode == "before")
        self.after_btn.setChecked(mode == "after")
        self.refresh_preview()

    def _zoom_index(self, z):
        return self.zoom_levels.index(z) if z in self.zoom_levels else 0

    def nudge_zoom(self, direction):
        i = self.zoom_combo.currentIndex()
        i = max(0, min(len(self.zoom_levels) - 1, i + direction))
        self.zoom_combo.setCurrentIndex(i)

    def zoom_combo_changed(self, idx):
        self._zoom = self.zoom_levels[idx] if 0 <= idx < len(self.zoom_levels) else None
        self.refresh_preview()

    def _active_pixmap(self):
        pix = self._after_pix if self._view_mode == "after" else self._before_pix
        return pix if pix is not None else (self._after_pix or self._before_pix)

    def refresh_preview(self):
        pix = self._active_pixmap()
        if pix is None:
            size = self.preview_scroll.viewport().size()
            if size.width() < 10 or size.height() < 10:
                return
            self.preview_scroll.setWidgetResizable(True)
            if self._sky is None:
                self._sky = QtGui.QPixmap.fromImage(rgb8_to_qimage(make_starry_sky(1280, 720, seed=7)))
            pm = self._sky.scaled(size, QtCore.Qt.KeepAspectRatioByExpanding, QtCore.Qt.SmoothTransformation)
            pm = pm.copy((pm.width() - size.width()) // 2, (pm.height() - size.height()) // 2,
                         size.width(), size.height())
            p = QtGui.QPainter(pm)
            p.setRenderHint(QtGui.QPainter.TextAntialiasing)
            f = QtGui.QFont(); f.setPointSize(20); f.setBold(True); p.setFont(f)
            p.setPen(QtGui.QColor("#ffffff"))
            p.drawText(QtCore.QRect(0, int(size.height() * 0.38), size.width(), 50), QtCore.Qt.AlignCenter, self._hint)
            f2 = QtGui.QFont(); f2.setPointSize(10); p.setFont(f2)
            p.setPen(QtGui.QColor("#ffd88a"))
            p.drawText(QtCore.QRect(0, int(size.height() * 0.38) + 50, size.width(), 30), QtCore.Qt.AlignCenter,
                       "JPG · PNG · TIFF · HEIC · DNG · RAW (CR2, NEF, ARW …)")
            p.end()
            self.preview.setPixmap(pm)
            return
        if self._zoom is None:
            # setWidgetResizable(True) already keeps the label exactly viewport-sized; resizing it
            # ourselves here would fight that and thrash (the scrollbar flickering on/off forever).
            self.preview_scroll.setWidgetResizable(True)
            size = self.preview_scroll.viewport().size()
            if size.width() < 10 or size.height() < 10:
                return
            scaled = pix.scaled(size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
            self.preview.setPixmap(scaled)
        else:
            # Zoomed: we own the label's size (bigger than the viewport), so the scroll area
            # shows real scrollbars and the user can pan.
            self.preview_scroll.setWidgetResizable(False)
            target = pix.size() * self._zoom
            scaled = pix.scaled(target, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
            self.preview.setPixmap(scaled)
            self.preview.resize(scaled.size())

    # ---- jobs
    def set_busy(self, busy):
        self.cancel_btn.setEnabled(busy)
        self.pause_btn.setEnabled(busy)
        if not busy:
            self._queue_timer.stop()
            self.pause_btn.setText("⏸  Pause")
            self._job_t0 = None
            self._paused_at = None
        self.b_trail.setEnabled(not busy)
        self.b_tl.setEnabled(not busy)
        self.b_find.setEnabled(not busy)
        self.b_sky.setEnabled(not busy)
        self.b_dot.setEnabled(not busy)
        self.b_dot_prev.setEnabled(not busy)
        self.sk_edit.setEnabled(not busy)

    def toggle_pause(self):
        if self.worker is None or not self.worker.isRunning():
            return
        if self.worker.is_paused():
            self.worker.resume()
            self.pause_btn.setText("⏸  Pause")
            self.status.setText("Resumed.")
            if self._paused_at is not None and self._job_t0 is not None:
                self._job_t0 += time.time() - self._paused_at     # don't count the pause as elapsed time
            self._paused_at = None
        else:
            self.worker.pause()
            self.pause_btn.setText("▶  Resume")
            self.status.setText("Paused.")
            self._paused_at = time.time()

    def tick_elapsed(self):
        if self._job_t0 is None or (self.worker and self.worker.is_paused()):
            return
        s = int(time.time() - self._job_t0)
        self.elapsed_lbl.setText(f"Elapsed: {s // 60:02d}:{s % 60:02d}")

    def set_meteor_actions(self, on):
        for b in (self.b_m_tick, self.b_m_export, self.b_m_pic, self.b_m_video):
            b.setEnabled(on)

    # ---- meteors
    def run_meteor_search(self):
        def done(res):
            self.meteor_result = res
            ev = res["events"]
            self.meteor_list.blockSignals(True)
            self.meteor_list.clear()
            for e in sorted(ev, key=lambda e: e["frame"]):
                it = QtWidgets.QListWidgetItem(f"☄ Frame {e['frame'] + 1} · {os.path.basename(e['path'])} · {int(e['length'])} px")
                it.setData(QtCore.Qt.UserRole, e)
                it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                it.setCheckState(QtCore.Qt.Checked)          # all selected by default; untick false positives
                self.meteor_list.addItem(it)
            self.meteor_list.blockSignals(False)
            self.status.setText(f"☄ Found {len(ev)} meteor(s)" +
                                (f" · ignored {res['rejected']} plane/satellite streak(s) automatically" if res["rejected"] else ""))
            self.meteor_selection_changed()
            if not ev:
                QtWidgets.QMessageBox.information(self, "No meteors found",
                    "Nothing found. Try raising Sensitivity or lowering Min. streak.")
        self.start(detect_meteors, done, sensitivity=self.m_sens.value(), min_length=self.m_len.value(),
                   ignore_satellites=self.m_ignore.isChecked(), ignore_bottom=self.m_ground.value() / 100.0)

    def set_meteor_checks(self, on):
        self.meteor_list.blockSignals(True)
        for i in range(self.meteor_list.count()):
            self.meteor_list.item(i).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.meteor_list.blockSignals(False)
        self.meteor_selection_changed()

    def meteor_selection_changed(self, _item=None):
        total = self.meteor_list.count()
        sel = sum(1 for i in range(total) if self.meteor_list.item(i).checkState() == QtCore.Qt.Checked)
        msg = f"{sel} of {total} meteor(s) selected" if total else "No search yet."
        if self.meteor_result and self.meteor_result.get("rejected"):
            msg += f" · {self.meteor_result['rejected']} plane/satellite streak(s) already ignored automatically"
        self.m_summary.setText(msg)
        self.set_meteor_actions(sel > 0)

    def show_meteor(self, cur, _prev):
        if cur is None or not self.meteor_result:
            return
        e = cur.data(QtCore.Qt.UserRole)
        try:
            img = load_preview(e["path"])
            dw = self.meteor_result["det_size"][0]
            sc = img.shape[1] / dw
            x, y, w, h = e["bbox"]
            cv2.rectangle(img, (int(x * sc) - 14, int(y * sc) - 14), (int((x + w) * sc) + 14, int((y + h) * sc) + 14),
                          (65535, 54000, 15000), 2, cv2.LINE_AA)
            self.show_image(img)
        except Exception as ex:
            self.status.setText(f"Cannot preview: {ex}")

    def meteor_events(self):
        """Only the meteors the user has ticked in the list (all ticked by default)."""
        if not self.meteor_result:
            return []
        return [self.meteor_list.item(i).data(QtCore.Qt.UserRole) for i in range(self.meteor_list.count())
               if self.meteor_list.item(i).checkState() == QtCore.Qt.Checked]

    def tick_meteor_frames(self):
        paths = {e["path"] for e in self.meteor_events()}
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setCheckState(QtCore.Qt.Checked if it.data(QtCore.Qt.UserRole) in paths else QtCore.Qt.Unchecked)
        self.update_count()

    def export_meteors(self):
        if not self.meteor_events():
            QtWidgets.QMessageBox.information(self, "Nothing selected",
                "No meteors are ticked in the list. Tick at least one, or click Select all.")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose folder for the meteor photos", self.default_out_dir)
        if d:
            self.start(export_meteor_frames, self.mark_saved, self.meteor_events(), d)

    def save_meteor_picture(self):
        if not self.meteor_events():
            QtWidgets.QMessageBox.information(self, "Nothing selected",
                "No meteors are ticked in the list. Tick at least one, or click Select all.")
            return
        out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save meteors-only picture", self.default_path("meteors.png"), "PNG (*.png)")
        if not out:
            return
        out = self.with_ext(out, ".png")

        def done(img):
            save_uncompressed(out, img, 16)
            self.show_image(img)
            self.mark_saved(out)
        self.start(make_meteor_composite, done, self.meteor_events(), self.meteor_result["det_size"],
                   boost=self.m_boost.value())

    def start(self, fn, on_done, *args, **kw):
        if self.worker is not None and self.worker.isRunning():
            return
        files = self.checked_files()
        if not files:
            QtWidgets.QMessageBox.warning(self, "No photos", "Add some photos and tick the ones you want first.")
            return
        self.open_btn.hide()
        self.worker = Worker(fn, files, *args, **kw)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(lambda r: self.finish(on_done, r))
        self.worker.failed.connect(self.fail)
        self.set_busy(True)
        self._job_t0 = time.time()
        self.queue_progress.set_value(0)
        self.elapsed_lbl.setText("Elapsed: 00:00")
        self.remaining_lbl.setText("Remaining: --:--")
        self.speed_lbl.setText("")
        self._queue_timer.start()
        self.worker.start()

    def on_progress(self, i, n, msg):
        self.progress.setMaximum(max(n, 1)); self.progress.setValue(i); self.status.setText(msg)
        pct = int(100 * i / max(n, 1))
        self.queue_progress.set_value(pct)
        if self._job_t0 and i > 0 and n > 0:
            el = time.time() - self._job_t0
            rate = i / max(el, 1e-6)
            remain = max(0.0, (n - i) / max(rate, 1e-6))
            r = int(remain)
            self.remaining_lbl.setText(f"Remaining: {r // 60:02d}:{r % 60:02d}")
            self.speed_lbl.setText(f"{rate:.1f} frames/s")

    def finish(self, cb, res):
        self.set_busy(False)
        try:
            cb(res)
        except Exception as e:
            self.status.setText(f"Error: {e}")
            QtWidgets.QMessageBox.critical(self, "Error", str(e))

    def fail(self, msg):
        self.set_busy(False)
        self.status.setText(msg)
        if msg != "Cancelled":
            QtWidgets.QMessageBox.critical(self, "Error", msg)

    def mark_saved(self, path):
        self.last_output = path
        self.status.setText(f"✔ Saved: {path}")
        self.progress.setValue(self.progress.maximum())
        self.queue_progress.set_value(100)
        self.open_btn.show()
        self.add_recent(path)

    def default_path(self, filename):
        return os.path.join(self.default_out_dir, filename) if self.default_out_dir else filename

    # ---- top bar: Projects / Presets / Settings
    def open_projects(self):
        QtWidgets.QMessageBox.information(self, "Projects",
            "Saving and reopening whole projects is planned for a future update.\n\n"
            "For now, use Presets (above) to save and reuse your favourite Star-trail / Comet "
            "settings, and check Recent for your last exported files.")

    def preset_snapshot(self):
        return {"mode": self.mode.currentIndex(), "comet_fwd": dict(self.comet_panel.cfg["forward"]),
                "comet_rev": dict(self.comet_panel.cfg["reverse"]), "star_gain": self.star_gain.value(),
                "trail_op": self.trail_op.value(), "exposure": self.exposure.value(), "gap": self.gap.isChecked(),
                "hot": self.hot_cb.isChecked(), "nr": self.nr_cb.currentIndex(), "fmt": self.st_fmt.currentIndex()}

    def apply_preset(self, d):
        self.mode.setCurrentIndex(d.get("mode", 0))
        self.comet_panel.cfg["forward"].update(d.get("comet_fwd", {}))
        self.comet_panel.cfg["reverse"].update(d.get("comet_rev", {}))
        self.trail_mode_changed()
        self.comet_panel.set_mode(self.comet_panel.mode)
        self.star_gain.setValue(d.get("star_gain", 100))
        self.trail_op.setValue(d.get("trail_op", 100))
        self.exposure.setValue(d.get("exposure", 0))
        self.gap.setChecked(d.get("gap", False))
        self.hot_cb.setChecked(d.get("hot", False))
        self.nr_cb.setCurrentIndex(d.get("nr", 0))
        self.st_fmt.setCurrentIndex(d.get("fmt", 0))

    def open_presets(self):
        import json
        st = QtCore.QSettings(APP_NAME, APP_NAME)

        def names():
            try:
                return json.loads(st.value("presets/names") or "[]")
            except Exception:
                return []

        dlg = QtWidgets.QDialog(self); dlg.setWindowTitle("Star-trail presets"); dlg.resize(380, 340)
        v = QtWidgets.QVBoxLayout(dlg)
        v.addWidget(QtWidgets.QLabel("Save or load your Star trails / Comet settings (the Trails tab)."))
        lst = QtWidgets.QListWidget(); lst.addItems(names()); v.addWidget(lst, 1)
        name_edit = QtWidgets.QLineEdit(); name_edit.setPlaceholderText("Preset name")
        v.addWidget(name_edit)
        row = QtWidgets.QHBoxLayout()
        save_b = QtWidgets.QPushButton("Save current"); load_b = QtWidgets.QPushButton("Load")
        del_b = QtWidgets.QPushButton("Delete"); del_b.setObjectName("danger")
        row.addWidget(save_b); row.addWidget(load_b); row.addWidget(del_b)
        v.addLayout(row)

        def refresh():
            lst.clear(); lst.addItems(names())

        def do_save():
            name = name_edit.text().strip()
            if not name:
                return
            ns = names()
            if name not in ns:
                ns.append(name)
            st.setValue("presets/names", json.dumps(ns))
            st.setValue(f"presets/data/{name}", json.dumps(self.preset_snapshot()))
            refresh()

        def do_load():
            it = lst.currentItem()
            if not it:
                return
            raw = st.value(f"presets/data/{it.text()}")
            if raw:
                self.apply_preset(json.loads(raw))
                self.status.setText(f"Loaded preset '{it.text()}'")
                dlg.accept()

        def do_delete():
            it = lst.currentItem()
            if not it:
                return
            ns = names()
            if it.text() in ns:
                ns.remove(it.text())
            st.setValue("presets/names", json.dumps(ns))
            st.remove(f"presets/data/{it.text()}")
            refresh()
        save_b.clicked.connect(do_save); load_b.clicked.connect(do_load); del_b.clicked.connect(do_delete)
        dlg.exec()

    def open_settings(self):
        st = QtCore.QSettings(APP_NAME, APP_NAME)
        dlg = QtWidgets.QDialog(self); dlg.setWindowTitle("Settings"); dlg.resize(440, 170)
        v = QtWidgets.QVBoxLayout(dlg)
        v.addWidget(QtWidgets.QLabel("Default output folder"))
        row = QtWidgets.QHBoxLayout()
        edit = QtWidgets.QLineEdit(self.default_out_dir)
        browse = QtWidgets.QPushButton("Browse…")
        row.addWidget(edit, 1); row.addWidget(browse)
        v.addLayout(row)
        note_lbl = QtWidgets.QLabel("Used to pre-fill the Save dialogs. Leave blank to use your last used folder.")
        note_lbl.setWordWrap(True); note_lbl.setObjectName("muted")
        v.addWidget(note_lbl)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        v.addWidget(btns)

        def pick():
            d = QtWidgets.QFileDialog.getExistingDirectory(dlg, "Choose default output folder", edit.text())
            if d:
                edit.setText(d)

        def do_save():
            self.default_out_dir = edit.text().strip()
            st.setValue("default_output_dir", self.default_out_dir)
            dlg.accept()
        browse.clicked.connect(pick); btns.accepted.connect(do_save); btns.rejected.connect(dlg.reject)
        dlg.exec()

    # ---- left sidebar: quick tools + recent
    def quick_tool(self, tab_index, mode_key=None):
        self.tabs.setCurrentIndex(tab_index)
        if mode_key is not None:
            for i, (_, k) in enumerate(TRAIL_MODES):
                if k == mode_key:
                    self.mode.setCurrentIndex(i)
                    break

    def _recent_items(self):
        import json
        try:
            return json.loads(QtCore.QSettings(APP_NAME, APP_NAME).value("recent/items") or "[]")
        except Exception:
            return []

    def load_recent(self):
        self.recent_list.clear()
        for it in self._recent_items():
            li = QtWidgets.QListWidgetItem(f"{it['when']}  {os.path.basename(it['path'])}")
            li.setData(QtCore.Qt.UserRole, it["path"])
            li.setToolTip(it["path"])
            self.recent_list.addItem(li)

    def add_recent(self, path):
        import json, datetime
        items = self._recent_items()
        items = [it for it in items if it.get("path") != path]
        items.insert(0, {"path": path, "when": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")})
        items = items[:20]
        QtCore.QSettings(APP_NAME, APP_NAME).setValue("recent/items", json.dumps(items))
        self.load_recent()

    def clear_recent(self):
        QtCore.QSettings(APP_NAME, APP_NAME).setValue("recent/items", "[]")
        self.load_recent()

    def open_recent_item(self, item):
        path = item.data(QtCore.Qt.UserRole)
        if path:
            folder = path if os.path.isdir(path) else os.path.dirname(path)
            if os.path.isdir(folder):
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))
            else:
                QtWidgets.QMessageBox.information(self, "Not found", "That file's folder no longer exists.")

    def open_output(self):
        if self.last_output:
            folder = self.last_output if os.path.isdir(self.last_output) else os.path.dirname(self.last_output)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

    @staticmethod
    def with_ext(path, ext):
        return path if os.path.splitext(path)[1].lower() == ext else path + ext

    def dotted_args(self):
        return dict(dot_size=self.dot_size.value(), spacing=self.dot_spacing.value(),
                    brightness=self.dot_bright.value() / 100, opacity=self.dot_opacity.value() / 100,
                    trail_length=self.dot_length.value(), max_stars=self.dot_count.value(),
                    background=self.dot_bg.isChecked(), bg_brightness=self.dot_bg_b.value() / 100)

    def preview_dotted(self):
        self.start(preview_dotted_trail, self.show_image, **self.dotted_args())

    def run_dotted(self):
        _, ext, bits, flt = TRAIL_OUTPUTS[self.dot_fmt.currentIndex()]
        out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save dotted trail", self.default_path("dottedtrail" + ext), flt)
        if not out:
            return
        out = self.with_ext(out, ext)

        def done(img):
            save_uncompressed(out, img, bits)
            self.show_image(img)
            self.mark_saved(out)
        self.start(make_dotted_trail, done, **self.dotted_args())

    def run_trails(self):
        _, ext, bits, flt = TRAIL_OUTPUTS[self.st_fmt.currentIndex()]
        out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save star trail", self.default_path("startrail" + ext), flt)
        if not out:
            return
        out = self.with_ext(out, ext)
        mode = TRAIL_MODES[self.mode.currentIndex()][1]
        comet = self.comet_panel.params() if mode in ("forward", "reverse") else None

        def done(img):
            save_uncompressed(out, img, bits)
            self.show_image(img)
            self.mark_saved(out)
        self.start(stack_star_trails, done, mode=mode, comet=comet,
                   gap_fill=self.gap.isChecked() and mode == "lighten", hot_pixels=self.hot_cb.isChecked(),
                   denoise=self.nr_cb.currentIndex(), star_gain=self.star_gain.value() / 100,
                   opacity=self.trail_op.value() / 100, exposure=self.exposure.value() / 10)

    def add_calib(self, key, label):
        pat = "Images (" + " ".join("*" + e for e in sorted(ALL_EXT)) + ")"
        fs, _ = QtWidgets.QFileDialog.getOpenFileNames(self, f"Choose {key} frames", "", pat + ";;All files (*)")
        files = [f for f in fs if is_supported(f)]
        if files:
            self.calib[key] = sorted(set(self.calib[key]) | set(files), key=natural_key)
            label.setText(f"{len(self.calib[key])} frames")

    def clear_calib(self, key, label):
        self.calib[key] = []
        label.setText("none")

    def edit_sky_mask(self):
        files = self.checked_files()
        if len(files) < 3:
            QtWidgets.QMessageBox.information(self, "Sky mask", "Add and tick at least 3 photos first.")
            return
        try:
            prev = load_preview(files[len(files) // 2], max_side=1000)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Sky mask", f"Cannot open the photo: {e}")
            return
        h, w = prev.shape[:2]
        init = self.sky_mask if (self.sky_mask is not None and self.sky_mask.shape == (h, w)) else np.ones((h, w), np.uint8)

        def auto_fn():
            am = auto_sky_mask(files)
            return None if am is None else (cv2.resize(am, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        dlg = SkyMaskDialog(self, display_stretch(prev), init, auto_fn)
        if dlg.exec():
            self.sky_mask = dlg.result()
            self.sk_region.setCurrentIndex(1)
            self.sk_mask_lbl.setText(f"painted mask set ({int(100 * self.sky_mask.mean())}% sky)")

    def add_calib(self, key, label):
        pat = "Images (" + " ".join("*" + e for e in sorted(ALL_EXT)) + ")"
        fs, _ = QtWidgets.QFileDialog.getOpenFileNames(self, f"Choose {key} frames", "", pat + ";;All files (*)")
        files = [f for f in fs if is_supported(f)]
        if files:
            self.calib[key] = sorted(set(self.calib[key]) | set(files), key=natural_key)
            label.setText(f"{len(self.calib[key])} frames")

    def clear_calib(self, key, label):
        self.calib[key] = []
        label.setText("none")

    def run_sky_stack(self):
        region = self.sk_region.currentIndex()
        if region == 1 and self.sky_mask is None:
            QtWidgets.QMessageBox.information(self, "Sky region", "Paint the sky first: click 'Edit sky mask…'.")
            return
        _, ext, bits, flt = TRAIL_OUTPUTS[self.sk_fmt.currentIndex()]
        out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save stacked sky", self.default_path("sky_stack" + ext), flt)
        if not out:
            return
        out = self.with_ext(out, ext)
        ground = ["auto", "mask", 0.2, 0.3, 0.4, 0.5, None][region]

        def done(res):
            img, info = res
            save_uncompressed(out, img, bits)
            self.show_image(display_stretch(img).astype(np.uint16) << 8 if not self.sk_levels.isChecked() else img)
            self.mark_saved(out)
            a = info["align"]
            msg = f"✔ Saved: {out} · aligned {info['aligned']}/{info['frames']} frames"
            if info["align"]["order"]:
                msg += f" · lens correction order {a['order']}"
            if a["rms_median"] == a["rms_median"] and info["stars"]:
                msg += f" · residual {a['rms_median']:.2f} px"
            msg += f" · sky: {info['mask']} ({int(100 * info['sky_fraction'])}%)"
            if info["failed"]:
                msg += f" · skipped {len(info['failed'])} poor frame(s)"
            used = [f"{info[k]} {n}" for k, n in (("darks", "darks"), ("flats", "flats"), ("biases", "bias")) if info[k]]
            if used:
                msg += " · calibrated with " + ", ".join(used)
            if info["flats"] and not (info["darks"] or info["biases"]):
                msg += " · tip: flats work best together with darks or bias"
            self.status.setText(msg)
        self.start(stack_sky, done, align=self.sk_align.isChecked(), reject=self.sk_method.currentIndex() == 1,
                   ground=ground, sky_mask=self.sky_mask, hot_pixels=self.sk_hot.isChecked(),
                   auto_levels=self.sk_levels.isChecked(), darks=self.calib["dark"] or None,
                   flats=self.calib["flat"] or None, biases=self.calib["bias"] or None,
                   distortion="off" if self.sk_dist.currentIndex() == 1 else "auto",
                   feather=[0.004, 0.012, 0.03][self.sk_blend.currentIndex()], unify=self.sk_unify.isChecked(),
                   reduce_lp=self.sk_lp.isChecked(), star_boost=self.sk_stars.value() / 100.0 * 3.0)

    def run_timelapse(self, with_meteors=False):
        if with_meteors and not self.meteor_events():
            QtWidgets.QMessageBox.information(self, "Nothing selected",
                "No meteors are ticked in the list. Run 'Find meteors', then tick at least one "
                "(or click Select all) before rendering.")
            return
        if with_meteors and self.effect.currentIndex() == 3:
            QtWidgets.QMessageBox.information(self, "Not combinable",
                                              "Meteor highlights can't be combined with Reverse Comet trails.\n"
                                              "Pick another effect on the Timelapse tab first.")
            return
        fmt = TL_FMT_KEYS[self.tl_fmt.currentIndex()]
        if fmt == "tiff_seq":
            out = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose output folder for TIFF frames", self.default_out_dir)
        elif fmt == "mp4":
            out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save timelapse", self.default_path("timelapse.mp4"), "MP4 (*.mp4)")
            out = self.with_ext(out, ".mp4") if out else out
        else:
            out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save timelapse", self.default_path("timelapse.avi"), "AVI (*.avi)")
            out = self.with_ext(out, ".avi") if out else out
        if not out:
            return
        size = [None, (3840, 2160), (1920, 1080), (1280, 720)][self.res.currentIndex()]
        extra = {}
        if with_meteors:
            extra = dict(meteors={"by_path": _group_by_path(self.meteor_events()),
                                  "det_size": self.meteor_result["det_size"]},
                         meteor_persist=self.m_persist.value(), meteor_mark=self.m_mark.isChecked(),
                         meteor_boost=self.m_boost.value())
        self.start(render_timelapse, self.mark_saved, out,
                   fps=self.fps.value(), size=size, deflicker=self.defl.isChecked(),
                   deflicker_window=self.defl_w.value(), fmt=fmt,
                   trail_mode=TL_EFFECT_KEYS[self.effect.currentIndex()],
                   comet=self.tl_panel.params() if self.effect.currentIndex() in (2, 3) else None,
                   gap_fill=self.tl_gap.isChecked() and self.effect.currentIndex() == 1,
                   hold_seconds=self.hold.value(), hot_pixels=self.hot_cb2.isChecked(),
                   denoise=self.nr_cb2.currentIndex(),
                   stabilize=[None, "smooth", "lock"][self.stab_cb.currentIndex()],
                   stab_region=["ground", "all"][self.stab_region.currentIndex()],
                   blend=[1, 2, 3, 5][self.blend_cb.currentIndex()], **extra)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QtGui.QIcon(app_icon_pixmap(256)))
    app.setStyleSheet(STYLE)
    w = MainWindow(); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        report(traceback.format_exc())
        sys.exit(1)
