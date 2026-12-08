#!/usr/bin/env python
"""Kuroko: Claude Code が rig.json を書き、このスクリプトで描き出す 2D キャラクターアニメーションツール。

サブコマンド:
  grid   <image>                    座標グリッドを重ねた画像を出力（パーツ位置の確認用）
  info   <rig.json>                 rig の中身を要約して表示
  debug  <rig.json>                 パーツ・変形器の範囲を1つずつ可視化した一覧画像を出力
  pose   <rig.json> --set k=v ...   指定したパラメータ値で1枚描く
  sweep  <rig.json> [--param p]     パラメータを最小→最大に動かした一覧画像を出力
  render <rig.json> --anim name     アニメーションを GIF と一覧画像で出力
  serve  [--port 8765] [--open]     ブラウザ用ビューアを起動（rig.json の変更を自動反映）
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NEUTRAL = {"translate": 0.0, "rotate": 0.0, "scale": 1.0, "wave": 0.0}
SHEET_TILE_W = 300


# ---------------------------------------------------------------- 共通

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def get_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class KurokoError(Exception):
    pass


def fail(msg: str):
    raise KurokoError(msg)


def to_premult(rgba_u8: np.ndarray) -> np.ndarray:
    a = rgba_u8.astype(np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    return a


def to_pil(premult: np.ndarray, background=None) -> Image.Image:
    img = premult.copy()
    if background is not None:
        bg = np.array(list(background[:3]) + [255], np.float32) / 255.0
        img = img + bg * (1.0 - img[..., 3:4])
    alpha = img[..., 3:4]
    rgb = np.where(alpha > 1e-6, img[..., :3] / np.maximum(alpha, 1e-6), 0.0)
    out = np.concatenate([rgb, alpha], axis=-1)
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")


def sample(img: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """premultiplied RGBA をバイリニア補間で取得。範囲外は透明。"""
    H, W = img.shape[:2]
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)))
    x = np.clip(X + 1.0, 0.0, W + 1 - 1e-4)
    y = np.clip(Y + 1.0, 0.0, H + 1 - 1e-4)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    a = p[y0, x0]
    b = p[y0, x0 + 1]
    c = p[y0 + 1, x0]
    d = p[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def contact_sheet(tiles: list[tuple[Image.Image, str]], cols: int, background=(255, 255, 255)) -> Image.Image:
    """ラベル付きのタイル一覧画像を作る。"""
    font = get_font(14)
    scaled = []
    for im, label in tiles:
        r = SHEET_TILE_W / im.width
        t = im.resize((SHEET_TILE_W, max(1, round(im.height * r))), Image.LANCZOS)
        scaled.append((t, label))
    th = max(t.height for t, _ in scaled)
    label_h = 22
    rows = math.ceil(len(scaled) / cols)
    sheet = Image.new("RGB", (cols * SHEET_TILE_W + (cols + 1) * 8, rows * (th + label_h) + (rows + 1) * 8), (235, 235, 235))
    draw = ImageDraw.Draw(sheet)
    for i, (t, label) in enumerate(scaled):
        cx = 8 + (i % cols) * (SHEET_TILE_W + 8)
        cy = 8 + (i // cols) * (th + label_h + 8)
        bg = Image.new("RGBA", t.size, tuple(background) + (255,))
        bg.alpha_composite(t.convert("RGBA"))
        sheet.paste(bg.convert("RGB"), (cx, cy))
        draw.text((cx + 2, cy + th + 3), label, fill=(20, 20, 20), font=font)
    return sheet


# ---------------------------------------------------------------- 領域（region）

def _polygon_inside_and_dist(points, X, Y):
    pts = np.asarray(points, dtype=np.float32)
    inside = np.zeros(X.shape, bool)
    dist = np.full(X.shape, np.inf, np.float32)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        cond = (y1 > Y) != (y2 > Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x1 + (Y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (X < xint)
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 == 0 else np.clip(((X - x1) * dx + (Y - y1) * dy) / l2, 0.0, 1.0)
        dist = np.minimum(dist, np.hypot(X - (x1 + t * dx), Y - (y1 + t * dy)))
    return inside, dist


def region_weight(region, X, Y):
    """各点の影響度 0〜1 を返す。region が None なら全域 1。"""
    if region is None:
        return np.ones(X.shape, np.float32)
    shape = region.get("shape", "all")
    feather = float(region.get("feather", 0))
    if shape == "all":
        w = np.ones(X.shape, np.float32)
    else:
        if shape == "ellipse":
            cx, cy = region["center"]
            rx, ry = region["radius"]
            r = np.sqrt(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2)
            d = (r - 1.0) * min(rx, ry)
        elif shape == "rect":
            x, y, w_, h = region["rect"]
            dx = np.maximum(np.maximum(x - X, X - (x + w_)), 0)
            dy = np.maximum(np.maximum(y - Y, Y - (y + h)), 0)
            d = np.hypot(dx, dy)
        elif shape == "polygon":
            inside, dist = _polygon_inside_and_dist(region["points"], X, Y)
            d = np.where(inside, -dist, dist)
        else:
            fail(f"未知の region.shape: {shape}（ellipse / rect / polygon / all）")
        w = 1.0 - smoothstep(d / feather) if feather > 0 else (d <= 0).astype(np.float32)
    g = region.get("gradient")
    if g:
        (fx, fy), (tx, ty) = g["from"], g["to"]
        vx, vy = tx - fx, ty - fy
        t = ((X - fx) * vx + (Y - fy) * vy) / (vx * vx + vy * vy)
        w = w * smoothstep(t)
    if region.get("invert"):
        w = 1.0 - w
    return np.asarray(w, np.float32)


# ---------------------------------------------------------------- 変形器（deformer）

def resolve_value(spec, pose: dict, neutral: float) -> float:
    """定数、または {"param": p, "map": [[入力, 出力], ...]}（複数可）から値を求める。
    複数のバインドは neutral からの差分を加算する。"""
    if spec is None:
        return neutral
    if isinstance(spec, (int, float)):
        return float(spec)
    binds = [spec] if isinstance(spec, dict) else spec
    total = neutral
    for b in binds:
        keys = sorted(b["map"], key=lambda k: k[0])
        total += float(np.interp(pose[b["param"]], [k[0] for k in keys], [k[1] for k in keys])) - neutral
    return total


def deform_backward(d: dict, pose: dict, X, Y):
    """出力座標 → 変形前の座標（逆写像）。"""
    t = d["type"]
    if t == "translate":
        x, y = resolve_value(d.get("x"), pose, 0), resolve_value(d.get("y"), pose, 0)
        if x == 0 and y == 0:
            return X, Y
        w = region_weight(d.get("region"), X, Y)
        return X - w * x, Y - w * y
    if t == "rotate":
        a = resolve_value(d.get("angle"), pose, 0)
        if a == 0:
            return X, Y
        cx, cy = d["pivot"]
        th = -math.radians(a) * region_weight(d.get("region"), X, Y)
        c, s = np.cos(th), np.sin(th)
        dx, dy = X - cx, Y - cy
        return cx + c * dx - s * dy, cy + s * dx + c * dy
    if t == "scale":
        sx, sy = resolve_value(d.get("sx"), pose, 1), resolve_value(d.get("sy"), pose, 1)
        if sx == 1 and sy == 1:
            return X, Y
        cx, cy = d["pivot"]
        w = region_weight(d.get("region"), X, Y)
        ex = 1.0 + w * (sx - 1.0)
        ey = 1.0 + w * (sy - 1.0)
        ex = np.where(np.abs(ex) < 1e-3, 1e-3, ex)
        ey = np.where(np.abs(ey) < 1e-3, 1e-3, ey)
        return cx + (X - cx) / ex, cy + (Y - cy) / ey
    if t == "wave":
        amp = resolve_value(d.get("amp"), pose, 0)
        if amp == 0:
            return X, Y
        wl = resolve_value(d.get("wavelength"), pose, 100)
        ph = math.radians(resolve_value(d.get("phase"), pose, 0))
        w = region_weight(d.get("region"), X, Y)
        if d.get("axis", "x") == "x":
            return X - w * amp * np.sin(2 * np.pi * Y / wl + ph), Y
        return X, Y - w * amp * np.sin(2 * np.pi * X / wl + ph)
    fail(f"未知の deformer.type: {t}（translate / rotate / scale / wave）")


# ---------------------------------------------------------------- 穴埋め

def fill_hole(base: np.ndarray, m: np.ndarray, fill) -> np.ndarray:
    hole = m > 0.01
    if not hole.any():
        return base
    if isinstance(fill, list):
        col = np.array([c / 255.0 for c in fill[:3]] + [1.0], np.float32)
        filled = np.broadcast_to(col, base.shape)
    elif fill == "auto":  # 穴の外周の中央値の色で塗る（髪などの少数色に引っ張られない）
        ring = hole.copy()
        for _ in range(6):
            r = ring.copy()
            r[1:] |= ring[:-1]
            r[:-1] |= ring[1:]
            r[:, 1:] |= ring[:, :-1]
            r[:, :-1] |= ring[:, 1:]
            ring = r
        ring &= ~hole
        col = np.median(base[ring], axis=0) if ring.any() else np.zeros(4, np.float32)
        filled = np.broadcast_to(col.astype(np.float32), base.shape)
    elif fill == "diffuse":  # 周囲の色をなめらかに拡散させて埋める（グラデーションのある肌向け）
        H, W = hole.shape
        ys, xs = np.nonzero(hole)
        pad = 4
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H)
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
        crop = base[y0:y1, x0:x1].copy()
        hm = hole[y0:y1, x0:x1]
        known = ~hm
        crop[hm] = crop[known].mean(axis=0) if known.any() else 0.0
        for _ in range(int(max(y1 - y0, x1 - x0) * 3)):
            p = np.pad(crop, ((1, 1), (1, 1), (0, 0)), mode="edge")
            avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.25
            crop[hm] = avg[hm]
        filled = base.copy()
        filled[y0:y1, x0:x1] = crop
    else:
        fail(f"未知の fill: {fill}（auto / diffuse / none / [r,g,b]）")
    mm = m[..., None]
    return base * (1.0 - mm) + filled * mm


# ---------------------------------------------------------------- トラック

def eval_track(track: dict, t: float) -> float:
    v = 0.0
    keys = track.get("keys")
    if keys:
        keys = sorted(keys, key=lambda k: k[0])
        if t <= keys[0][0]:
            v += keys[0][1]
        elif t >= keys[-1][0]:
            v += keys[-1][1]
        else:
            for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
                if t0 <= t <= t1:
                    u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                    if track.get("interp", "smooth") == "smooth":
                        u = u * u * (3 - 2 * u)
                    v += v0 + (v1 - v0) * u
                    break
    sines = track.get("sine")
    if sines:
        for s in [sines] if isinstance(sines, dict) else sines:
            v += s.get("offset", 0.0) + s.get("amp", 1.0) * math.sin(
                2 * math.pi * t / s.get("period", 1.0) + math.radians(s.get("phase", 0.0)))
    return v


# ---------------------------------------------------------------- Rig

class Rig:
    def __init__(self, path: str):
        self.path = Path(path).resolve()
        self.dir = self.path.parent
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            fail(f"rig.json の JSON が不正です: {e}")
        d = self.data
        src_path = self.dir / d["source"]
        if not src_path.exists():
            fail(f"source 画像が見つかりません: {src_path}")
        self.src = to_premult(np.asarray(Image.open(src_path).convert("RGBA")))
        self.H, self.W = self.src.shape[:2]
        self.background = d.get("background")
        self.params = d.get("params", {})
        self.parts = d.get("parts", [])
        self.deformers = d.get("deformers", [])
        self.animations = d.get("animations", {})
        self._validate()
        self._build_layers()

    def _validate(self):
        part_ids = {p["id"] for p in self.parts}
        targets = {"composite", "base"} | part_ids
        errors = []
        for dfm in self.deformers:
            if dfm.get("target", "composite") not in targets:
                errors.append(f"deformer '{dfm.get('id')}' の target '{dfm.get('target')}' が存在しません（{sorted(targets)}）")
            for key, spec in dfm.items():
                binds = [spec] if isinstance(spec, dict) and "param" in spec else (
                    spec if isinstance(spec, list) and spec and isinstance(spec[0], dict) else [])
                for b in binds:
                    if b.get("param") not in self.params:
                        errors.append(f"deformer '{dfm.get('id')}'.{key} の param '{b.get('param')}' が params に未定義です")
        for name, anim in self.animations.items():
            for p in anim.get("tracks", {}):
                if p not in self.params:
                    errors.append(f"animation '{name}' の track '{p}' が params に未定義です")
        if errors:
            fail("\n  " + "\n  ".join(errors))

    def _build_layers(self):
        Yg, Xg = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        base = self.src.copy()
        part_layers = []
        self.part_masks = {}
        for p in self.parts:
            m = region_weight(p["mask"], Xg, Yg)
            self.part_masks[p["id"]] = m
            layer = self.src * m[..., None]
            fill = p.get("fill", "auto")
            if fill != "none":
                base = fill_hole(base, m, fill)
            ys, xs = np.nonzero(layer[..., 3] > 0.002)
            bbox = (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None
            part_layers.append((p["id"], layer, bbox))
        self.layers = [("base", base, None)] + part_layers

    def default_pose(self) -> dict:
        return {k: float(v.get("default", 0.0)) for k, v in self.params.items()}

    def clamp(self, pose: dict) -> dict:
        out = {}
        for k, v in pose.items():
            spec = self.params[k]
            out[k] = float(min(max(v, spec.get("min", -1.0)), spec.get("max", 1.0)))
        return out

    def pose_at(self, anim: dict, t: float) -> dict:
        pose = self.default_pose()
        for name, tr in anim.get("tracks", {}).items():
            pose[name] = eval_track(tr, t)
        return self.clamp(pose)

    def render(self, pose: dict, scale: float = 1.0) -> np.ndarray:
        oh, ow = max(1, round(self.H * scale)), max(1, round(self.W * scale))
        yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
        X = (xx + 0.5) / scale - 0.5
        Y = (yy + 0.5) / scale - 0.5
        comp = [d for d in self.deformers if d.get("target", "composite") == "composite"]
        for dfm in reversed(comp):
            X, Y = deform_backward(dfm, pose, X, Y)
        out = np.zeros((oh, ow, 4), np.float32)
        for lid, img, bbox in self.layers:
            lx, ly = X, Y
            for dfm in reversed([d for d in self.deformers if d.get("target") == lid]):
                lx, ly = deform_backward(dfm, pose, lx, ly)
            if bbox is None:
                s = sample(img, lx, ly)
                out = s + out * (1.0 - s[..., 3:4])
            else:
                x0, y0, x1, y1 = bbox
                sel = (lx >= x0 - 2) & (lx <= x1 + 2) & (ly >= y0 - 2) & (ly <= y1 + 2)
                if sel.any():
                    s = sample(img, lx[sel], ly[sel])
                    out[sel] = s + out[sel] * (1.0 - s[..., 3:4])
        return out

    def image(self, pose: dict, scale: float = 1.0, background="rig") -> Image.Image:
        bg = self.background if background == "rig" else background
        return to_pil(self.render(pose, scale), bg)

    def out_dir(self, override: str | None = None) -> Path:
        p = Path(override) if override else self.dir / "out"
        p.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------- コマンド

def parse_sets(sets: list[str]) -> dict:
    pose = {}
    for s in sets or []:
        if "=" not in s:
            fail(f"--set は name=value 形式で指定してください: {s}")
        k, v = s.split("=", 1)
        pose[k.strip()] = float(v)
    return pose


def cmd_grid(a):
    path = Path(a.image)
    im = Image.open(path).convert("RGBA")
    base = Image.new("RGBA", im.size, (255, 255, 255, 255))
    base.alpha_composite(im)
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = get_font(12)
    step = a.step
    for x in range(0, im.width, step):
        major = x % (step * 2) == 0
        draw.line([(x, 0), (x, im.height)], fill=(255, 0, 0, 150 if major else 70), width=1)
        if major:
            draw.text((x + 2, 2), str(x), fill=(200, 0, 0, 255), font=font)
    for y in range(0, im.height, step):
        major = y % (step * 2) == 0
        draw.line([(0, y), (im.width, y)], fill=(0, 0, 255, 150 if major else 70), width=1)
        if major:
            draw.text((2, y + 2), str(y), fill=(0, 0, 200, 255), font=font)
    base.alpha_composite(overlay)
    out = Path(a.out) if a.out else path.parent / "out" / "grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(out)
    print(f"size: {im.width} x {im.height}")
    print(f"saved: {out}")


def cmd_info(a):
    rig = Rig(a.rig)
    print(f"source: {rig.data['source']} ({rig.W} x {rig.H})")
    print("params:")
    for k, v in rig.params.items():
        print(f"  {k}: {v.get('min', -1)}..{v.get('max', 1)} default={v.get('default', 0)}  {v.get('note', '')}")
    print("parts:")
    for p in rig.parts:
        print(f"  {p['id']}: mask={p['mask'].get('shape')} fill={p.get('fill', 'auto')}")
    print("deformers（上から順に適用。逆順に親）:")
    for d in rig.deformers:
        print(f"  {d.get('id')}: {d['type']} target={d.get('target', 'composite')}")
    print("animations:")
    for k, v in rig.animations.items():
        print(f"  {k}: {v.get('duration')}s @ {v.get('fps', 20)}fps tracks={list(v.get('tracks', {}))}")


def cmd_debug(a):
    rig = Rig(a.rig)
    sheet = debug_sheet(rig, a.only)
    out = rig.out_dir(a.out) / "debug.png"
    sheet.save(out)
    print(f"saved: {out}  （ピンク=パーツの切り抜き範囲 / 青=変形の影響範囲 / 赤丸=回転・拡大の中心 / 緑線=gradient）")


def debug_sheet(rig: Rig, only: str | None = None) -> Image.Image:
    rest = rig.image(rig.default_pose(), background=(255, 255, 255))
    Yg, Xg = np.mgrid[0:rig.H, 0:rig.W].astype(np.float32)
    tiles = []

    def tile(weight, color, label, pivot=None, gradient=None):
        im = rest.copy()
        ov = np.zeros((rig.H, rig.W, 4), np.uint8)
        ov[..., :3] = color
        ov[..., 3] = (np.clip(weight, 0, 1) * 150).astype(np.uint8)
        im.alpha_composite(Image.fromarray(ov, "RGBA"))
        draw = ImageDraw.Draw(im)
        if pivot:
            px, py = pivot
            r = max(6, rig.W // 80)
            draw.ellipse((px - r, py - r, px + r, py + r), outline=(255, 0, 0, 255), width=3)
            draw.line((px - 2 * r, py, px + 2 * r, py), fill=(255, 0, 0, 255), width=2)
            draw.line((px, py - 2 * r, px, py + 2 * r), fill=(255, 0, 0, 255), width=2)
        if gradient:
            draw.line([tuple(gradient["from"]), tuple(gradient["to"])], fill=(0, 160, 0, 255), width=3)
            fx, fy = gradient["to"]
            draw.ellipse((fx - 5, fy - 5, fx + 5, fy + 5), fill=(0, 160, 0, 255))
        tiles.append((im, label))

    for p in rig.parts:
        if only and p["id"] != only:
            continue
        tile(rig.part_masks[p["id"]], (255, 0, 200), f"part:{p['id']}")
    for d in rig.deformers:
        if only and d.get("id") != only:
            continue
        reg = d.get("region")
        w = region_weight(reg, Xg, Yg) if reg else np.zeros((rig.H, rig.W), np.float32)
        tile(w, (0, 120, 255), f"{d.get('id')} ({d['type']}->{d.get('target', 'composite')})",
             pivot=d.get("pivot"), gradient=(reg or {}).get("gradient"))
    if not tiles:
        fail("表示する対象がありません")
    return contact_sheet(tiles, cols=min(4, len(tiles)))


def cmd_pose(a):
    rig = Rig(a.rig)
    pose = rig.default_pose()
    sets = parse_sets(a.set)
    for k in sets:
        if k not in rig.params:
            fail(f"param '{k}' は未定義です（{list(rig.params)}）")
    pose.update(sets)
    im = rig.image(rig.clamp(pose), a.scale)
    out = rig.out_dir(a.out) / (a.name or "pose.png")
    im.save(out)
    print(f"saved: {out}")


def cmd_sweep(a):
    rig = Rig(a.rig)
    names = [a.param] if a.param else list(rig.params)
    for n in names:
        if n not in rig.params:
            fail(f"param '{n}' は未定義です（{list(rig.params)}）")
    tiles = []
    for n in names:
        spec = rig.params[n]
        lo, hi = spec.get("min", -1.0), spec.get("max", 1.0)
        for v in np.linspace(lo, hi, a.steps):
            pose = rig.default_pose()
            pose[n] = float(v)
            tiles.append((rig.image(pose, a.scale), f"{n}={v:+.2f}"))
    sheet = contact_sheet(tiles, cols=a.steps, background=tuple((rig.background or [255, 255, 255])[:3]))
    out = rig.out_dir(a.out) / (f"sweep_{a.param}.png" if a.param else "sweep_all.png")
    sheet.save(out)
    print(f"saved: {out}")


def cmd_render(a):
    rig = Rig(a.rig)
    if a.anim not in rig.animations:
        fail(f"animation '{a.anim}' は未定義です（{list(rig.animations)}）")
    anim = rig.animations[a.anim]
    fps = anim.get("fps", 20)
    duration = anim["duration"]
    n = max(1, round(duration * fps))
    bg = rig.background or [255, 255, 255]
    frames = []
    for i in range(n):
        t = i / fps
        frames.append(rig.image(rig.pose_at(anim, t), a.scale, background=bg).convert("RGB"))
        if (i + 1) % 20 == 0 or i + 1 == n:
            print(f"  frame {i + 1}/{n}", flush=True)
    out_dir = rig.out_dir(a.out)
    gif = out_dir / f"{a.anim}.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0)
    k = min(a.sheet_frames, n)
    idx = [round(i * n / k) for i in range(k)]
    tiles = [(frames[i], f"t={i / fps:.2f}s") for i in idx]
    sheet_path = out_dir / f"{a.anim}_sheet.png"
    contact_sheet(tiles, cols=min(4, k), background=tuple(bg[:3])).save(sheet_path)
    print(f"saved: {gif}")
    print(f"saved: {sheet_path}")


# ---------------------------------------------------------------- ビューア（serve）

class Workspace:
    """projects/ 配下の rig を、ファイルの更新時刻で読み直しながら保持する。"""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.rigs: dict = {}
        self.cache: dict = {}

    def projects(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / "rig.json").is_file())

    def version(self, name: str) -> str:
        if name not in self.projects():
            fail(f"project '{name}' がありません")
        d = self.root / name
        rig_path = d / "rig.json"
        parts = [str(rig_path.stat().st_mtime_ns)]
        try:
            src = json.loads(rig_path.read_text(encoding="utf-8")).get("source")
            if src and (d / src).is_file():
                parts.append(str((d / src).stat().st_mtime_ns))
        except (json.JSONDecodeError, OSError):
            pass
        return "-".join(parts)

    def rig(self, name: str):
        ver = self.version(name)
        with self.lock:
            cur = self.rigs.get(name)
        if cur and cur[0] == ver:
            res = cur[1]
        else:
            try:
                res = Rig(self.root / name / "rig.json")
            except KurokoError as e:
                res = e
            except Exception as e:  # 書きかけの rig.json など
                res = KurokoError(f"{type(e).__name__}: {e}")
            with self.lock:
                self.rigs[name] = (ver, res)
                self.cache = {k: v for k, v in self.cache.items() if not (k[0] == name and k[1] != ver)}
        if isinstance(res, KurokoError):
            raise res
        return ver, res


def png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def make_handler(ws: Workspace, html_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj, code: int = 200):
            self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)

            def arg(k, default=None):
                return q.get(k, [default])[0]

            try:
                if u.path == "/":
                    return self.send(200, html_path.read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/projects":
                    return self.send_json({"projects": ws.projects()})
                name = arg("project")
                if u.path == "/api/version":
                    return self.send_json({"version": ws.version(name)})
                ver, rig = ws.rig(name)
                if u.path == "/api/rig":
                    return self.send_json({
                        "version": ver, "width": rig.W, "height": rig.H, "background": rig.background,
                        "params": {k: {"min": v.get("min", -1.0), "max": v.get("max", 1.0),
                                       "default": v.get("default", 0.0), "note": v.get("note", "")}
                                   for k, v in rig.params.items()},
                        "animations": {k: {"duration": v["duration"], "fps": v.get("fps", 20),
                                           "frames": max(1, round(v["duration"] * v.get("fps", 20)))}
                                       for k, v in rig.animations.items()},
                    })
                scale = min(max(float(arg("scale", "0.5")), 0.1), 2.0)
                if u.path == "/api/pose":
                    pose = rig.default_pose()
                    for k, vals in q.items():
                        if k.startswith("p.") and k[2:] in rig.params:
                            pose[k[2:]] = float(vals[0])
                    return self.send(200, png_bytes(rig.image(rig.clamp(pose), scale)), "image/png")
                if u.path == "/api/frame":
                    anim_name = arg("anim")
                    if anim_name not in rig.animations:
                        fail(f"animation '{anim_name}' は未定義です")
                    anim = rig.animations[anim_name]
                    i = int(arg("i", "0"))
                    key = (name, ver, "frame", anim_name, i, scale)
                    data = ws.cache.get(key)
                    if data is None:
                        data = png_bytes(rig.image(rig.pose_at(anim, i / anim.get("fps", 20)), scale))
                        ws.cache[key] = data
                    return self.send(200, data, "image/png")
                if u.path == "/api/debug":
                    key = (name, ver, "debug")
                    data = ws.cache.get(key)
                    if data is None:
                        data = png_bytes(debug_sheet(rig))
                        ws.cache[key] = data
                    return self.send(200, data, "image/png")
                return self.send_json({"error": "not found"}, 404)
            except KurokoError as e:
                return self.send_json({"error": str(e)}, 400)
            except Exception as e:
                return self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    return Handler


def cmd_serve(a):
    root = Path(a.projects).resolve()
    html_path = Path(__file__).resolve().parent / "viewer" / "index.html"
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(Workspace(root), html_path))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Kuroko viewer: {url}  （projects: {root}）  Ctrl+C で終了", flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(prog="kuroko", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("grid", help="座標グリッドを重ねた画像を出力")
    p.add_argument("image")
    p.add_argument("--step", type=int, default=25)
    p.add_argument("--out")
    p.set_defaults(func=cmd_grid)

    p = sub.add_parser("info", help="rig の要約を表示")
    p.add_argument("rig")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("debug", help="パーツ・変形範囲の一覧画像")
    p.add_argument("rig")
    p.add_argument("--only", help="特定の id だけ表示")
    p.add_argument("--out")
    p.set_defaults(func=cmd_debug)

    p = sub.add_parser("pose", help="指定パラメータで1枚描く")
    p.add_argument("rig")
    p.add_argument("--set", action="append", help="name=value（複数可）")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--name", help="出力ファイル名")
    p.add_argument("--out")
    p.set_defaults(func=cmd_pose)

    p = sub.add_parser("sweep", help="パラメータを最小→最大に動かした一覧画像")
    p.add_argument("rig")
    p.add_argument("--param")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--scale", type=float, default=0.6)
    p.add_argument("--out")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("render", help="アニメーションを GIF で出力")
    p.add_argument("rig")
    p.add_argument("--anim", required=True)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--sheet-frames", type=int, default=8)
    p.add_argument("--out")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("serve", help="ブラウザで確認するビューアを起動")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--projects", default=str(Path(__file__).resolve().parent / "projects"))
    p.add_argument("--open", action="store_true", help="起動時にブラウザを開く")
    p.set_defaults(func=cmd_serve)

    a = ap.parse_args()
    try:
        a.func(a)
    except KurokoError as e:
        print(f"[kuroko] エラー: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
