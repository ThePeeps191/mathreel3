"""Small drawing helpers shared by the renderer (same look as the first reel)."""
import math, os
import numpy as np
import skia


def clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def smooth(e0, e1, v):
    t = clamp((v - e0) / (e1 - e0))
    return t * t * (3 - 2 * t)


def ease_out(u, p=3):
    return 1 - (1 - clamp(u)) ** p


def lerp(a, b, k):
    return a + (b - a) * k


def mix(c1, c2, k):
    return tuple(c1[i] + (c2[i] - c1[i]) * k for i in range(3))


def c4(rgb, a=1.0):
    return skia.Color4f(clamp(rgb[0] / 255), clamp(rgb[1] / 255), clamp(rgb[2] / 255), clamp(a))


def col(rgb, a=1.0):
    return c4(rgb, a).toColor()


def paint(rgb, a, width=0.0, blur=0.0, add=False):
    p = skia.Paint(AntiAlias=True, Color4f=c4(rgb, a))
    if width > 0:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(width)
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    if blur > 0:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    if add:
        p.setBlendMode(skia.BlendMode.kPlus)
    return p


def radial(cv, cx, cy, r, rgb, a, mid=0.35):
    if a <= 0.003:
        return
    sh = skia.GradientShader.MakeRadial(skia.Point(cx, cy), r, [col(rgb, a), col(rgb, a * mid), col(rgb, 0)],
                                        [0.0, 0.45, 1.0])
    cv.drawRect(skia.Rect.MakeLTRB(cx - r, cy - r, cx + r, cy + r),
                skia.Paint(Shader=sh, BlendMode=skia.BlendMode.kPlus))


def poly(px, py, close=False):
    p = skia.Path()
    p.addPoly([skia.Point(float(a), float(b)) for a, b in zip(px, py)], close)
    return p


def mpl_font(name):
    import matplotlib
    return os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name)


def first_font(*paths):
    return next(p for p in paths if os.path.exists(p))


def tex_image(tex, px_size):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    dpi = 300
    fig = Figure(figsize=(12, 2.5), dpi=dpi)
    FigureCanvasAgg(fig)
    fig.patch.set_alpha(0)
    fig.text(0.02, 0.5, tex, fontsize=px_size * 72 / dpi, color="white", va="center")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba()).copy()
    ys, xs = np.nonzero(buf[..., 3] > 0)
    pad = 6
    buf = buf[max(0, ys.min() - pad): ys.max() + pad, max(0, xs.min() - pad): xs.max() + pad]
    buf[..., :3] = 255
    return skia.Image.fromarray(np.ascontiguousarray(buf), colorType=skia.kRGBA_8888_ColorType,
                                alphaType=skia.kUnpremul_AlphaType)


def draw_tex(cv, img, x, y, rgb, a, scale=1.0):
    if a <= 0.01:
        return
    rect = skia.Rect.MakeXYWH(x, y, img.width() * scale, img.height() * scale)
    samp = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    tint = skia.ColorFilters.Blend(col(rgb), skia.BlendMode.kSrcIn)
    sh = skia.Paint(ColorFilter=skia.ColorFilters.Blend(col((0, 0, 0)), skia.BlendMode.kSrcIn),
                    ImageFilter=skia.ImageFilters.Blur(8, 8))
    sh.setAlphaf(clamp(a * 0.9))
    cv.drawImageRect(img, rect, samp, sh)
    g = skia.Paint(ColorFilter=tint, ImageFilter=skia.ImageFilters.Blur(8, 8), BlendMode=skia.BlendMode.kPlus)
    g.setAlphaf(clamp(a * 0.55))
    cv.drawImageRect(img, rect, samp, g)
    p = skia.Paint(ColorFilter=tint)
    p.setAlphaf(clamp(a))
    cv.drawImageRect(img, rect, samp, p)
