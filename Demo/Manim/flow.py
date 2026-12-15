"""A four-minute Manim animation of a measured Food-101 forward pass."""

from manim import Camera, VMobject, Animation, linear, Scene, config, rate_functions
from functools import lru_cache
import sys, math, os, cairo
import numpy as np
from pathlib import Path
from PIL import Image

root = Path(__file__).resolve().parent / "assets"
D = dict(np.load(root / "trace.npz"))
U = 105
H = 1
keys = [U, 107, 136, 79, 66, 63]
iv = D["w"][H, U]
score = D["s"][H, U]
gold = "ffcf65"
white = "f3f5fa"
dim = "a3b2c9"
teal = "59e7c2"
red = "ff766e"
blue = "66c2ff"
green = "86e78a"
vio = "c6a0ff"
dark = "060912"
colors = [red, green, blue]


def clamp(x):
    return min(1.0, max(0.0, x))


def ease(x):
    return rate_functions.ease_in_out_cubic(clamp(x))


def f(a, b):
    return ease((t - a) / (b - a))


def gate(a, b, c=250, d=251):
    return f(a, b) * (1 - f(c, d))


def L(a, b, p):
    return a + (b - a) * p


def between(a, b, p):
    return tuple(L(i, j, p) for i, j in zip(a, b))


@lru_cache(None)
def rgb(c):
    return tuple(int(c[i : i + 2], 16) / 255 for i in [4, 2, 0])


def ink(c, a=1):
    ctx.set_source_rgba(*rgb(c), clamp(a))


def rect(x, y, w, h, c, a=1, line=0):
    if a <= 0:
        return
    ctx.rectangle(x - w / 2, y - h / 2, w, h)
    ink(c, a)
    if line:
        ctx.set_line_width(line)
        ctx.stroke()
    else:
        ctx.fill()


def dot(x, y, r, c, a=1):
    if a <= 0 or r <= 0:
        return
    ink(c, a)
    ctx.arc(x, y, r, 0, math.tau)
    ctx.fill()


def ray(x, y, x1, y1, c=white, a=1, w=2):
    if a <= 0:
        return
    ink(c, a)
    ctx.set_line_width(w)
    ctx.move_to(x, y)
    ctx.line_to(x1, y1)
    ctx.stroke()


def pulse(x, y, c, a=1, r=5):
    for n, o in [(5, 0.04), (3, 0.10), (1.6, 0.25), (1, 1)]:
        dot(x, y, r * n, c, a * o)
    dot(x, y, r * 0.54, white, a)


def link(x, y, X, Y, p, c, a=1, bend=0, w=2, travel=None):
    if a <= 0 or p <= 0:
        return

    def point(v):
        return (L(x, X, v), L(y, Y, v) + 4 * v * (1 - v) * bend)

    ctx.move_to(x, y)
    ctx.curve_to(
        *[x + (X - x) * p / 3, y + (Y - y + 4 * bend) * p / 3],
        *[(x + 2 * (X - x) * p / 3), (y + (Y - y + 4 * bend) * p * 2 / 3 - 4 * bend * p * p / 3)],
        *point(p),
    )
    ink(c, a * 0.8)
    ctx.set_line_width(w)
    ctx.stroke()
    if travel is not None:
        pulse(*point(min(p, travel)), c, a)
    elif p < 1:
        pulse(*point(p), c, a)


def label(x, y, s, n=30, c=white, a=1, style="sans", align=0, limit=1550):
    if a <= 0.002:
        return
    ctx.save()
    face = {
        "sans": "Noto Sans",
        "title": "Liberation Serif",
        "math": "Liberation Serif",
        "mono": "Noto Sans Mono",
        "bold": "Noto Sans",
    }[style]
    ctx.select_font_face(face, int(style == "math"), int(style == "bold"))
    ctx.set_font_size(n)
    s = str(s)
    box = ctx.text_extents(s)
    if box.width > limit:
        ctx.set_font_size(n * limit / box.width)
        box = ctx.text_extents(s)
    ink(c, a)
    ctx.move_to(x - box.x_bearing - box.width * (align + 1) / 2, y - box.y_bearing - box.height / 2)
    ctx.show_text(s)
    ctx.restore()


def title(s, a=1, y=75, n=57):
    label(800, y, s, n, white, a, "title")


def eq(s, a=1, y=810, c=white, n=44):
    label(800, y, s, n, c, a, "math")


def surface(arr):
    h, w = arr.shape[:2]
    pix = np.full((h, w, 4), 255, dtype="uint8")
    pix[:, :, :3] = arr
    return cairo.ImageSurface.create_for_data(pix, cairo.FORMAT_ARGB32, w, h)


def paint(im, x, y, w, h=None, a=1, nearest=False):
    if a < 0.002 or w < 0.02:
        return
    if h is None:
        h = w
    if h < 0.02:
        return
    ctx.save()
    ctx.translate(x - w / 2, y - h / 2)
    ctx.scale(w / im.get_width(), h / im.get_height())
    ctx.rectangle(0, 0, im.get_width(), im.get_height())
    ctx.clip()
    ctx.set_source_surface(im)
    pat = ctx.get_source()
    pat.set_filter(cairo.FILTER_NEAREST if nearest else cairo.FILTER_BILINEAR)
    pat.set_extend(cairo.EXTEND_PAD)
    ctx.paint_with_alpha(clamp(a))
    ctx.restore()


photo = surface(D["rgb"])
ori = surface(np.asarray(Image.open(root / "input.png")))
planes = [surface(D["rgb"] * np.eye(3, dtype=np.uint8)[i]) for i in range(3)]
pieces = [
    surface(D["rgb"][j : j + 16, i : i + 16]) for j in range(0, 224, 16) for i in range(0, 224, 16)
]
tile = pieces[U - 1]
vals = D["rgb"][112:128, 96:112].transpose(2, 0, 1)
splits = [surface(vals[i, :, :, None] * np.eye(3, dtype=np.uint8)[i]) for i in range(3)]


def heat(a, c=teal, scale=None, negative="626deb"):
    a = np.asarray(a, dtype=float)
    scale = scale or np.max(abs(a)) * 0.72 + 1e-8
    alpha = np.minimum(1, abs(a) / scale) ** 0.62
    col = np.where(
        (a >= 0)[..., None], np.array(rgb(c)[::-1]) * 255, np.array(rgb(negative)[::-1]) * 255
    )
    return surface(
        (np.array([17, 23, 37]) + (col - [17, 23, 37]) * alpha[..., None]).astype("uint8")
    )


@lru_cache(1200)
def stripraw(b, c, h):
    return heat(np.frombuffer(b, dtype="float32").reshape(h, -1), c)


def strip(x, y, w, h, v, c=teal, a=1, rows=1):
    if a > 0.002:
        paint(stripraw(v.astype("float32").tobytes(), c, rows), x, y, w, h, a, True)


def mesh(x, y, w, n=14, a=1, p=1, c=white):
    if a <= 0:
        return
    s = x - w / 2
    b = y - w / 2
    for i in range(1, n):
        j = w * i / n
        l = w * ease(2 * p - i / n)
        ray(s + j, b, s + j, b + l, c, a, 1.35)
        ray(s, b + j, s + l, b + j, c, a, 1.35)
    rect(x, y, w, w, c, a * p, 1.3)


def center(i, x=800, y=450, w=672):
    r, k = divmod(i - 1, 14)
    return (x + (k - 6.5) * w / 14, y + (r - 6.5) * w / 14)


def focus(x, y, size, c=gold, a=1):
    rect(x, y, size, size, "030409", a * 0.7, 6)
    rect(x, y, size, size, c, a, 3)


def bg():
    grad = cairo.RadialGradient(800, 425, 40, 800, 425, 955)
    grad.add_color_stop_rgb(0, *rgb("0b1220"))
    grad.add_color_stop_rgb(1, *rgb("020409"))
    ctx.set_source(grad)
    ctx.paint()


A, B = 105, 155
C = green
ids = [A, 107, B]
cols = [gold, blue, C]
q = D["q"][H, A]
k = D["k"][H, B]
prod = q * k
v = D["v"][H, :, 0]
order = ids + [i for i in range(197) if i not in ids]
weighted = iv * v
cum = np.r_[0, np.cumsum(weighted[order])]


def num(x, y, s, a=1, c=white, n=34):
    label(x, y, s, n, c, a, "mono")


def chip(i, x, y, w, c, a=1):
    if a < 0.001:
        return
    paint(pieces[i - 1], x, y, w, a=a, nearest=True)
    focus(x, y, w + 1, c, a)


def barvec(x, y, width, height, v, c, a=1, progress=1, scale=None):
    if a < 0.001:
        return
    scale = scale or abs(v).max()
    ray(x - width / 2, y, x + width / 2, y, dim, a * 0.42, 1.3)
    for i, val in enumerate(v):
        b = clamp(progress * len(v) - i)
        if b <= 0:
            break
        h = height * 0.48 * val / scale * b
        rect(x + ((i + 0.5) / len(v) - 0.5) * width, y - h / 2, 0.77 * width / len(v), h, c, a)


def cursor(x, y, s, c, a=1):
    pulse(x, y, c, a, 6)
    label(x, y - 38, s, 27, c, a, "mono")


def locate(i, x, y, w, c, a, side):
    xx, yy = center(i, x, y, w)
    focus(xx, yy, w / 14, c, a)
    link(xx + side * w / 28, yy, 800 + side * 455, yy - 67, 1, c, a, 0, 2.1)
    label(800 + side * 547, yy - 67, "Patch " + str(i), 32, c, a, "math")


def start():
    command = "$ python predict.py ."
    num(
        800,
        440,
        command[: int(1 + len(command) * clamp(t / 2.5))] + ("▏" if t < 2.5 else ""),
        1 - f(2.8, 4.2),
        teal,
        47,
    )
    a = f(3, 6)
    w = 560 + 98 * a
    paint(ori, 800, 451, w, a=a * (1 - f(8, 10)))
    rect(800, 451, w * 0.875, w * 0.875, gold, gate(6, 7, 8, 10), 3)
    paint(photo, 800, 451, w * (0.875 + 0.125 * f(8, 10)), a=f(8, 9))
    title("One slice of pie", gate(4, 6, 9, 10))
    num(800, 839, "224 × 224    /    RGB", gate(7, 9, 12, 14), dim, 28)
    title("Can one patch change a distant one?", gate(10, 12, 23, 25))
    mesh(800, 451, w, 14, 0.58, f(11, 15))
    if t > 14:
        for i, col, side, beg in [(B, C, -1, 14), (A, gold, 1, 16)]:
            p = f(beg, beg + 2)
            x, y = center(i, 800, 451, w)
            paint(pieces[i - 1], x, y, w / 14, a=p)
            locate(i, 800, 451, w, col, p, side)
        x, y = center(B, 800, 451, w)
        X, Y = center(A, 800, 451, w)
        link(x, y, X, Y, f(18, 21), white, gate(18, 19, 23, 25), -117, 2.8)
        dot(581, 449, 35, dark, gate(20, 21, 23, 25) * 0.9)
        label(581, 449, "?", 66, white, gate(20, 21, 23, 25), "math")


def patches():
    split = f(25, 28)
    zoom = f(28, 32)
    planesplit = f(33, 36)
    w = 658 + 78 * split
    if t < 32:
        for i in range(1, 197):
            if i == A:
                continue
            x, y = center(i, 800, 451, w)
            paint(pieces[i - 1], x, y, 47 - 4 * split, a=1 - zoom)
        locate(B, 800, 451, w, C, 1 - f(25, 27), -1)
        locate(A, 800, 451, w, gold, 1 - f(25, 27), 1)
        title("196 patches", gate(25, 26.8, 28, 30), 51, 48)
    x, y = between(center(A, 800, 451, w), (800, 450), zoom)
    size = L(47 - 4 * split, 507, zoom)
    chip(A, x, y, size, gold, 1 - planesplit)
    mesh(x, y, size, 16, 0.47 * zoom * (1 - planesplit))
    title("Inside patch 105", gate(30, 32, 40, 41))
    eq("16 × 16 pixels", gate(30, 32, 33, 35))
    if t >= 33:
        unfold = f(39, 43)
        for j, c in enumerate(colors):
            d = planesplit
            xx = 800 + (j - 1) * 491 * d
            width = L(507, 365, d)
            if t < 43:
                paint(splits[j], xx, 450, width, a=d * (1 - unfold), nearest=True)
                mesh(xx, 450, width, 16, 0.34 * d * (1 - unfold))
                r = width / 16
                focus(xx + r / 2, 450 + r / 2, r, c, gate(35, 36, 39, 41))
                link(xx + r / 2, 450 + r, xx, 669, f(35.5, 37), c, gate(35, 36, 39, 41))
                num(xx, 712, int(vals[j, 8, 8]), gate(36.5, 37.5, 39, 41), c, 38)
                label(xx, 197, ["Red", "Green", "Blue"][j], 35, c, d * (1 - unfold), "math")
            if t >= 39:
                for r in range(16):
                    p = ease((t - 39 - 0.067 * r) / 2.8)
                    x0 = 800 + (j - 1) * 450 + (r - 7.5) * 450 / 16
                    y0 = 450 + (r - 7.5) * 365 / 16
                    strip(
                        L(xx, x0, p),
                        L(y0, 255, p),
                        L(365, 450 / 16, p),
                        L(22.8, 48, p),
                        D["patches"][104, 256 * j + r * 16 : 256 * j + r * 16 + 16],
                        c,
                        f(39, 40),
                    )
        eq("16 × 16 × 3 = 768", gate(35, 37, 42, 44), 820)
        title("768 normalized inputs", gate(41, 43, 44, 45))


def embedding():
    fade = 1 - f(54, 56)
    title("Where does one feature come from?", gate(45, 46, 54, 55))
    ray(120, 186, 1480, 186, dim, 0.31 * fade)
    for j, c in enumerate(colors):
        strip(
            800 + (j - 1) * 450, 255, 450, 48, D["patches"][104, j * 256 : j * 256 + 256], c, fade
        )
    p = f(46, 48)
    strip(800, 365, 1350, 43, D["W"][0], vio, p * fade)
    label(800, 153, "Patch 105", 32, gold, fade, "math")
    label(800, 446, "Weights for feature 1", 28, vio, p * fade)
    a = D["patches"][104] * D["W"][0]
    for j in range(3):
        x = 345 + j * 455
        i = 136 + 256 * j
        z = ease((t - 47.4 - j * 0.6) / 1.5)
        xx = 125 + (i + 0.5) * 1350 / 768
        rect(xx, 310, 9, 164, white, 0.82 * z * fade, 1.6)
        link(xx, 467 if j==1 else 395, x, 497, z, colors[j], fade, 0)
        num(x, 548, f"{D['patches'][104, i]:+.3f} × {D['W'][0, i]:+.4f}", z * fade, colors[j], 28)
        num(x, 607, f"≈ {a[i]:+.4f}", z * fade, white, 32)
    num(800, 705, "+ 765 other products  +  bias", gate(50, 51.3, 54, 56), dim, 29)
    y = L(794, 440, f(54, 56.5))
    val = D["raw"][A, 0]
    label(800, y, f"First feature   ≈   {val:.3f}", 46, gold, gate(51, 53, 56.5, 58), "math")
    if t >= 56:
        p = f(56, 60)
        title("192 features for every patch", gate(56, 58, 62, 64))
        barvec(800, 450, 1300, 360, D["raw"][A], gold, f(56.7, 58), p)
        label(800, 773, "e = W x + b", 48, white, gate(56.5, 58, 60, 62), "math")
        if t >= 60:
            r = f(60, 63)
            for i in range(1, 197):
                x = 113 + i * 7
                paint(pieces[i - 1], x, 650, 6, 52, a=r)
                strip(x, 722, 5.9, 68, D["z"][i], gold if i == A else C if i == B else teal, r, 192)
            strip(104, 722, 8, 68, D["z"][0], gold, r, 192)
            label(800, 820, "196 patch tokens + 1 class token, with positions", 29, dim, r)


def begin_attention():
    p = f(63, 66)
    if t < 66:
        ctx.save()
        ctx.push_group()
        embedding()
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(1 - p)
        ctx.restore()
    for i, c, x in [(A, gold, 413), (B, C, 1187)]:
        chip(i, L(113 + i * 7, x, p), L(650, 254, p), L(6, 137, p), c, p)
        label(x, 375, "Patch " + str(i), 34, c, f(65, 66), "math")
        z = f(66, 69)
        link(x, 410, x, 497, z, c, p, 0, 2)
        barvec(x, 582, 570, 147, q if i == A else k, red if i == A else C, z, f(67, 70))
        label(x, 720, "Query" if i == A else "Key", 41, red if i == A else C, z, "math")
    title("How closely do these patches match?", f(65, 67))
    num(800, 827, "Block 1    /    Head 2    /    64 coordinates", f(68, 70), dim, 25)


def dot_product():
    if t < 73:
        ctx.save()
        ctx.push_group()
        begin_attention()
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(1 - f(71, 72.8))
        ctx.restore()
    a = gate(72, 73.6, 81.4, 83.5)
    title("Multiply matching coordinates", a)
    chip(A, 170, 205, 64, gold, a)
    chip(B, 170, 335, 64, C, a)
    label(308, 205, "Query", 36, red, a, "math")
    label(308, 335, "Key", 36, C, a, "math")
    label(260, 484, "Product", 37, white, a, "math")
    for j in range(4):
        x = 537 + 254 * j
        p = ease((t - 73.2 - j * 0.85) / 1.5)
        z = ease((t - 74.4 - j * 0.85) / 1.25)
        b = f(79 + j * 0.45, 80.6 + j * 0.45)
        num(x, 205, f"{q[j]:+.4f}", a, red, 33)
        label(x, 270, "×", 35, white, a * p, "math")
        num(x, 335, f"{k[j]:+.4f}", a, C, 33)
        ray(x - 83, 407, x + 83, 407, dim, a * p)
        d = prod[j]
        num(
            L(x, 170 + j * 20, b),
            L(484, 682 - d * 31, b),
            f"{d:+.4f}",
            z * (1 - b),
            gold if d >= 0 else blue,
            33,
        )
    label(1511, 270, "…", 43, dim, a)
    s = f(78, 80)
    alpha = s * (1 - f(88.7, 89.9))
    progress = sum(f(79 + j * 0.45, 80.6 + j * 0.45) for j in range(4)) + 60 * f(82, 88)
    baseline = L(682, 511, f(82, 84))
    ray(151, baseline, 1440, baseline, dim, alpha * 0.5)
    for i, val in enumerate(prod):
        v0 = clamp(progress - i)
        x = 170 + i * 20
        h = val * L(31, 48, f(82, 84)) * v0
        rect(x, baseline - h / 2, 15, h, gold if val >= 0 else blue, alpha)
    if t >= 79:
        n = int(progress)
        total = prod[:n].sum() + ((progress - n) * prod[n] if n < 64 else 0)
        x = 170 + max(0, progress - 1) * 20
        pulse(x, baseline, gold, alpha)
        num(
            800,
            L(800, 681, f(82, 84)),
            f"{math.ceil(progress):2d} of 64 products",
            alpha * f(79, 80),
            dim,
            28,
        )
        title("Add all 64 products", gate(83, 84.6, 88, 89.8))
        r = f(89.8, 91.1)
        label(
            800,
            L(203, 270, r),
            "q · k   ≈   " + f"{total:.4f}",
            53,
            gold,
            gate(83, 84.7, 92, 94),
            "math",
        )
        eq(
            "Scaled score   ≈   23.9985 / 8   ≈   3.000",
            gate(89.85, 90.8, 93.8, 94.5),
            529,
            white,
            53,
        )
        num(800, 666, "Query 105    /    Key 155      √64 = 8", gate(90, 91, 93, 94.4), C, 26)


def normalize():
    a = f(94, 95.5)
    z = f(98, 102)
    title("How much of the total goes to patch 155?", a * (1 - f(105, 107)), 75, 52)
    ray(109, 674, 1491, 674, dim, a * (1 - f(104, 106)))
    for i in range(197):
        x = 114 + i * 7
        h = L(score[i] * 50, iv[i] * 2960, z)
        col = cols[ids.index(i)] if i in ids else dim
        u = a * (1 - f(104, 106))
        rect(x, 674 - h / 2, 5.6, h, col, u * (1 if i in ids else 0.54))
    for j, i in enumerate(ids):
        x = 114 + 7 * i
        X = [400, 1005, 1356][j]
        y = [231, 277, 231][j]
        target = 674 - L(score[i] * 50, iv[i] * 2960, z)
        u = gate(94.4 + j * 0.42, 96 + j * 0.42, 104, 106)
        link(x, target - 3, X, y + 44, 1, cols[j], u, -12, 1.8)
        label(X, y - 50, "Key " + str(i), 28, cols[j], u)
        r = f(104.7, 108)
        num(
            L(X, 440, r),
            L(y, 258 + j * 100, r),
            f"{score[i]:.3f}" if z < 0.5 else f"{iv[i]:.2%}",
            a * abs(1 - 2 * z),
            cols[j],
            37,
        )
    eq("Softmax over 197 scores", gate(94, 95, 97, 98), 815, white, 41)
    eq(
        "exp(3.000) / Σ exp(scores)   ≈   20.08 / 2327.98   ≈   0.86%",
        gate(98, 99.5, 104, 106),
        811,
        C,
        41,
    )


def contributions():
    a = f(106.5, 108.5)
    b = f(121, 123.5)
    title("One coordinate of the weighted sum", a * (1 - b))
    for x, s in [(235, "Patch"), (440, "Weight"), (815, "1st coordinate"), (1221, "Contribution")]:
        label(x, 163, s, 28, dim, a * (1 - b))
    for j, i in enumerate(ids):
        c = cols[j]
        y = 258 + j * 100
        p = f(108 + j * 0.8, 109.5 + j * 0.8)
        h = f(110.3 + j * 3, 111.7 + j * 3)
        v0 = weighted[i]
        chip(i, 166, y, 49, c, a * (1 - b))
        num(256, y, i, a * (1 - b), white, 30)
        if t >= 108:
            num(440, y, f"{iv[i]:.2%}", 1 - b, c, 37)
        label(632, y, "×", 41, white, p * (1 - b), "math")
        num(815, y, f"{v[i]:+.5f}", p * (1 - b), white, 34)
        label(1012, y, "≈", 39, dim, h * (1 - b), "math")
        num(1221, y, f"{v0:+.5f}", h * (1 - b), c, 38)
    # Accumulate three visible terms before widening the scale.
    scale = f(121, 124)
    y = L(671, 462, scale)
    zoom = L(118000, 17100, scale)
    origin = L(298, 278, scale)

    def pos(val):
        return origin + val * zoom

    fade = 1 - f(130, 132)
    axis = gate(109, 110.3, 130, 132)
    ray(109, y, 1491, y, dim, axis, 2)
    for step, opacity in [(0.002, 1 - f(121,122.4)), (0.01, f(122.4,124))]:
        for i in range(-1, 8):
            x = pos(i * step)
            if x < 122 or x > 1480:
                continue
            ray(x, y - 11, x, y + 11, white, axis * opacity, 1.5)
            num(x, y + 47, f"{i * step:.3f}", axis * opacity, dim, 24)
    active = 0.0
    for j, c in enumerate(cols):
        h = f(111.6 + j * 3, 113.1 + j * 3)
        xx = pos(cum[j])
        end = pos(cum[j + 1])
        yy = y - 35 - j * 37
        if h > 0:
            tip = L(xx, end, h)
            if j:
                ray(xx, yy + 37, xx, yy, c, fade * (1 - scale), 1.6)
            ray(xx, yy, tip, yy, c, (1 - scale) * fade, 5)
            for d in (-1, 1):
                ray(tip, yy, tip - (1 if end > xx else -1) * 13, yy + d * 9, c, h * (1 - scale), 3)
            active = L(cum[j], cum[j + 1], h)
    if t >= 121:
        amount = 3 + 194 * f(123.6, 129)
        n = int(amount)
        active = L(cum[n], cum[min(n + 1, 197)], amount - n)
        title("All 197 contributions", gate(123.3, 124.4, 129, 130.3))
        num(800, 223, f"{n} / 197", scale * fade, dim, 29)
        for i in range(1, n + 1):
            ray(
                pos(cum[i - 1]),
                y - 39,
                pos(cum[i]),
                y - 39,
                gold if cum[i] > cum[i - 1] else blue,
                0.56 * scale * fade,
                5,
            )
    if axis > 0:
        pulse(pos(active), y, white, axis, 8)
        num(800, L(807, 621, scale), f"Sum   {active:+.5f}", axis, gold, 39)
    if t > 129:
        m = f(130, 132)
        title("One attention head, 64 coordinates", gate(130.3, 132, 137.5, 139))
        barvec(800, 450, 1250, 327, D["mix"][H, A], blue, m*(1-f(136,138.5)), f(130, 135))
        xx = 175 + 1250 / 128
        link(xx, 450, 308, 703, f(132, 134), gold, gate(131, 132, 137, 139), 32)
        num(386, 751, "Coordinate 1    +0.06161", gate(133, 134, 137, 139), gold, 31)
        if t > 136:
            # Follow the token back to the image.
            r = f(136, 140)
            x, y = center(A)
            paint(photo, 800, 450, 672, a=r)
            focus(x, y, 48, gold, r)


def attention():
    if t < 94.5:
        dot_product()
    if 94 <= t < 108:
        normalize()
    if t >= 106.5:
        contributions()


def mask(x, y, w, a):
    xx, yy = center(B, x, y, w)
    rect(xx, yy, w / 14 * a, w / 14 * a, "000000")
    focus(xx, yy, w / 14, C, a)


def comparison_open():
    z = f(149, 153)
    w = 672 - 127 * z
    title("What changes if we hide patch 155?", gate(140, 142, 148, 149.5))
    a = 1 - f(148, 149)
    if t < 149:
        paint(photo, 800, 450, w)
        mesh(800, 450, w, 14, 0.62, f(140, 142.5))
        locate(A, 800, 450, w, gold, f(140, 141.5) * a, 1)
        locate(B, 800, 450, w, C, gate(141, 143, 148, 149), -1)
        mask(800, 450, w, f(144, 146))
        num(
            800, 840, "Same checkpoints    /    One masked patch", gate(144, 146, 148, 149), dim, 27
        )
        return
    for j in [-1, 1]:
        x = 800 + 393 * z * j
        paint(photo, x, 450, w)
        mesh(x, 450, w, 14, 0.62 * (1 - z))
        mask(x, 450, w, 1)
        focus(*center(A, x, 450, w), w / 14, gold)
        label(
            x,
            82,
            "ResNet-18" if j < 0 else "DeiT-Tiny",
            49,
            teal if j < 0 else vio,
            f(151, 153),
            "title",
        )
    if t >= 153:
        label(
            800,
            829,
            "Can the center detect the change?",
            39,
            white,
            gate(153, 154.6, 159, 161),
            "math",
        )
        for x, col, name in [
            (407, teal, "First convolution"),
            (1193, vio, "First attention block"),
        ]:
            label(x, 130, name, 28, col, f(154, 155.5))
            xx, yy = center(B, x, 450, w)
            X, Y = center(A, x, 450, w)
            a = f(154, 156)
            rect(x, 450, w, w, dark, 0.43 * a)
            focus(xx, yy, w / 14, C)
            focus(X, Y, w / 14, gold)
            if x == 407:
                size = w * 7 / 224
                # One output at the center of the highlighted patch.
                focus(X, Y, size, teal, a)
                for b in range(3):
                    r = clamp((t - 155 - b * 0.76) / 1.8)
                    rect(xx, yy, w / 14 + r * 19, w / 14 + r * 19, teal, math.sin(math.pi * r), 2.6)
            else:
                mesh(x, 450, w, 14, a * 0.58)
                link(xx, yy, X, Y, f(155, 158.4), C, a, -103, 3.8, clamp((t - 155) / 3.4))
                pulse(X, Y, gold, gate(158, 158.6, 160, 161), 7)
            label(
                x,
                769,
                "7 × 7 window" if x == 407 else "Patch 155 to patch 105",
                29,
                col,
                gate(156, 158, 159.5, 161),
                "math",
            )


def coverage(i):
    vals = D["change" + str(i)]
    tint = vio if i == 5 else teal
    pixels = np.where(
        (vals > 1e-6)[..., None], np.array(rgb(tint)[::-1]) * 255, [10, 18, 29]
    ).astype("uint8")
    return surface(pixels)


maps = [coverage(i) for i in range(6)]


def evidence():
    w = 545
    restore = f(195, 199)
    a = 1 - f(193.6, 196.4)
    for x, col, name in [(407, teal, "ResNet-18"), (1193, vio, "DeiT-Tiny")]:
        left = x == 407
        view = L(x, 800, restore)
        size = L(w, 619, restore)
        paint(photo, view, 450, size)
        mask(view, 450, size, 1 - f(193, 195))
        label(x, 82, name, 49, col, 1 - f(194, 195.5), "title")
        bx, by = center(B, x, 450, w)
        cx, cy = center(A, x, 450, w)
        intro = f(161, 165)
        rect(x, 450, w, w, dark, 0.43 * (1 - intro))
        if left:
            focus(cx, cy, w * 7 / 224, teal, 1 - intro)
        else:
            link(bx, by, cx, cy, 1, C, 1 - intro, -103, 3.8)
            mesh(x, 450, w, 14, 0.58 * (1 - intro))
        switch = [160, 170, 176, 182, 188]
        current = max(j for j, v0 in enumerate(switch) if v0 <= t) if left else 5
        index = current
        m = f(switch[index], switch[index] + 2) if left and index else intro
        cap = [
            "First convolution",
            "Stage 1",
            "Stage 2",
            "Stage 3",
            "Stage 4",
            "First attention block",
        ][index]
        label(x, 130, cap, 28, col, a)
        if index in range(1, 5):
            paint(maps[index - 1], x, 450, w, a=0.70 * (1 - m) * a, nearest=True)
        paint(maps[index], x, 450, w, a=0.70 * m * a, nearest=True)
        gridn = len(D["change" + str(index)])
        if gridn <= 28:
            mesh(x, 450, w, gridn, 0.32 * m * a)
        n = int((D["change" + str(index)] > 1e-6).sum())

        # Keep the gold square tied to the nearest sampled location.
        def marker(i):
            r, k = [(60, 52), (30, 26), (15, 13), (7, 6), (4, 3), (7, 6)][i]
            side = w / len(D["change" + str(i)])
            return x - w / 2 + side * (k + 0.5), 450 - w / 2 + side * (r + 0.5), max(28, side)

        px, py, pw = between(
            marker(index - 1) if index in range(1, 5) else (cx, cy, w / 14), marker(index), m
        )
        if intro > 0:
            focus(bx, by, w / 14, C, a)
            rect(bx, by, w / 14 - 3, w / 14 - 3, "030409", a * 0.25)
        if not left and t < 171:
            for n0, destination in enumerate(
                [20, 12, 68, 135, 105, 4, 91, 157, 191, 173, 196, 137, 123]
            ):
                u = clamp((t - 161 - 0.27 * n0) / 3.2)
                dx, dy = center(destination, x, 450, w)
                if 0 < u < 1:
                    link(
                        bx,
                        by,
                        dx,
                        dy,
                        ease(u),
                        white,
                        math.sin(math.pi * u) * 0.94,
                        (-1) ** n0 * 42,
                        2,
                        ease(u),
                    )
                    focus(dx, dy, 37, white, math.sin(math.pi * u) ** 3)
        if index == 3 or index == 5:
            reveal = clamp((t - (183 if left else 164)) / 3)
            if 0 < reveal < 1:
                focus(px, py, pw + 62 * reveal, gold, math.sin(reveal * math.pi))
        focus(px, py, pw, gold, a)
        status = "changed" if D["probe"][index] > 1e-6 else "unchanged"
        dot(px, py, 6, gold, a)
        z = a * m
        label(x, 768, "Center " + status, 34, gold, z, "bold")
        num(x, 821, f"{n:,} of {gridn**2:,} locations changed", z, white, 25)
    if t < 195:
        label(
            800,
            868,
            "Color marks a measured change after masking",
            24,
            dim,
            gate(162, 164, 192, 194),
        )
    else:
        title("Back to the original photograph", gate(195, 197, 200, 202))


def experiment():
    if t < 161:
        comparison_open()
    else:
        evidence()


def readout():
    if t < 202:
        title("Back to the original photograph", 1 - f(200, 202))
    split = f(200, 203.5)
    w = 619 - 78 * split
    for x, c, name in [(409, teal, "ResNet-18"), (1191, vio, "DeiT-Tiny")]:
        xx = L(800, x, split)
        paint(photo, xx, 450, w, a=1 - f(211.8, 214.3))
        label(x, 82, name, 49, c, f(202, 204), "title")
    if t < 201:
        return
    alpha = gate(203, 204.5, 211.5, 214)
    label(409, 140, "Residual stages", 27, dim, alpha)
    label(1191, 140, "Class token", 27, dim, alpha)
    u = clamp((t - 204) / 7)
    j = min(11, int(u * 12))
    n = min(3, int(u * 4))
    # Mean channel response retains the spatial dimensions of each stage.
    img = heat(D["map" + str(n)], teal)
    paint(img, 409, 450, w, a=alpha * 0.94, nearest=True)
    label(
        409,
        785,
        f"Stage {n + 1}     /     {56 // (2**n)} × {56 // (2**n)}",
        27,
        teal,
        alpha,
        "mono",
    )
    rect(1191, 450, w, w, dark, 0.55 * alpha)
    mesh(1191, 450, w, 14, 0.54 * alpha)
    row = D["att"][j, 0, 1:]
    for k in np.argsort(-row)[:6]:
        x, y = center(k + 1, 1191, 450, w)
        focus(x, y, w / 14, vio, alpha)
        link(x, y, 1191, 744, 1, gold, alpha, -40, 1.8, (t * 1.52 + k * 0.17) % 1)
    label(1191, 802, "Block " + str(j + 1) + " of 12", 27, vio, alpha, "mono")
    barvec(1191, 750, 450, 50, D["blocks"][j + 1, 0], gold, alpha)
    end = f(212.15, 215.2)
    for x, v0, c, name in [
        (409, D["pool"], teal, "Spatial mean"),
        (1191, D["d"], vio, "Final class token"),
    ]:
        barvec(x, 450, 600, 219, v0, c, end, end)
        label(x, 274, name, 36, c, end, "math")
        label(x, 631, str(len(v0)) + " features", 33, c, end)


def result():
    r = f(220, 223)
    p = f(225, 229)
    reduce = f(230, 233)
    end = f(233, 235)
    label(
        800,
        70,
        "Linear heads" if p < 0.5 else "Softmax",
        38,
        gold,
        r * abs(2 * p - 1) * (1 - reduce),
        "math",
    )
    for j, (x, v, c, name, net, key) in enumerate(
        [
            (409, D["pool"], teal, "Spatial mean", "ResNet-18", "cnn"),
            (1191, D["d"], vio, "Final class token", "DeiT-Tiny", "vit"),
        ]
    ):
        label(x, 82, net, 49, c, 1 - end, "title")
        barvec(x, L(450, 163, r), L(600, 564, r), L(219, 55, r), v, c, 1 - reduce)
        label(x, 274, name, 36, c, 1 - f(220, 221), "math")
        label(x, 631, str(len(v)) + " features", 33, c, 1 - r)
        probs = D[key + "prob"]
        scores = D[key]
        winner = probs.argmax()
        for i, l in enumerate(D["labels"]):
            y = 251 + i * 56
            if i == winner:
                y = L(y, 465, f(231, 233))
            a = (
                ease((t - 222.6 - i * 0.12) / 1.45)
                * (1 - end)
                * (1 if i == winner else 1 - f(230, 231))
            )
            length = L(scores[i] * 30, probs[i] * 518, p)
            x0 = L(x + 103, x - 30, p)
            label(
                x - 333,
                y,
                l.capitalize(),
                24 + 9 * reduce,
                c if i == winner else white,
                a,
                "bold" if i == winner else "sans",
                -1,
                261,
            )
            rect(
                x0 + length / 2,
                y,
                length,
                19,
                c if length >= 0 else blue,
                a * (1 if i == winner else 0.66),
            )
            label(
                x + 352,
                y,
                f"{probs[i]:.1%}" if p >= 0.5 else f"{scores[i]:+.2f}",
                24,
                c if i == winner else dim,
                a * abs(2 * p - 1),
                "mono",
                1,
            )
        ray(
            L(x + 103, x - 30, p), 221, L(x + 103, x - 30, p), 790, dim, 0.4 * r * (1 - f(230, 231))
        )
    if t >= 231:
        paint(photo, 800, L(264, 334, f(234.2, 235.6)), L(208, 389, f(234.2, 235.6)), a=f(232, 233))
        label(
            800,
            L(647, 587, f(234.2, 235.6)),
            "Food-101 label     Apple pie",
            35,
            gold,
            f(232, 233.5),
        )
        label(800, 647, "$ python predict.py .", 24, dim, f(234.5, 235.8), "mono")
        for j, (name, c) in enumerate(
            [("ResNet-18    Baklava      54.6%", teal), ("DeiT-Tiny    Apple pie    45.4%", vio)]
        ):
            label(800, 703 + 67 * j, name, 33, c, f(233 + j, 235.5 + j), "mono")


def draw(time, context):
    global t, ctx
    t = time
    ctx = context
    ctx.save()
    ctx.identity_matrix()
    ctx.scale(ctx.get_target().get_width() / 1600, ctx.get_target().get_height() / 900)
    bg()
    if t < 25:
        start()
    elif t < 45:
        patches()
    elif t < 63:
        embedding()
    elif t < 71:
        begin_attention()
    elif t < 140:
        attention()
    elif t < 200:
        experiment()
    elif t < 220:
        readout()
    else:
        result()
    ctx.restore()


class FlowDiagram(VMobject):
    time = 0.0

    def __init__(self):
        super().__init__()
        self.set_points_as_corners([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])


class FlowCamera(Camera):
    def display_vectorized(self, mob, ctx):
        if isinstance(mob, FlowDiagram):
            draw(mob.time, ctx)
            return self
        return super().display_vectorized(mob, ctx)


class ForwardPass(Animation):
    def __init__(self, mob, start, stop):
        self.start = start
        super().__init__(mob, run_time=stop - start, rate_func=linear)

    def interpolate_mobject(self, alpha):
        self.mobject.time = self.start + alpha * self.run_time


class FoodFlow(Scene):
    def __init__(self, **kwargs):
        super().__init__(camera_class=FlowCamera, **kwargs)

    def construct(self):
        start = int(os.environ.get("START", 0))
        stop = int(os.environ.get("STOP", 240))
        self.play(ForwardPass(FlowDiagram(), start, stop))


if __name__ == "__main__":
    Path("frames").mkdir(exist_ok=True)
    cam = FlowCamera(pixel_width=960, pixel_height=540)
    diagram = FlowDiagram()
    clip = ForwardPass(diagram, 0, 240)
    for n in sys.argv[1:]:
        clip.interpolate(float(n) / 240)
        cam.capture_mobjects([diagram])
        Image.fromarray(cam.pixel_array).convert("RGB").save("frames/" + n + ".jpg", quality=93)
