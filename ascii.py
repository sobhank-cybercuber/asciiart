# ascii art
# I made this being really bored 
# claude did majority of the work. all the ASCII python shit you see on tiktok is vibecoded anyway 
# Copyright (c) Sobhan K 2026


import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# grid and canvas setup
CELL_W, CELL_H = 6, 10
COLS, ROWS = 184, 60
WIN_W, WIN_H = COLS * CELL_W, ROWS * CELL_H
SW, SH = COLS * 3, ROWS * 5 # the internal res, 3 by 5 looks good to me

BLANK_SECONDS = 5.0
ART_SECONDS = 10.0
TOTAL_SECONDS = BLANK_SECONDS + ART_SECONDS

HAND_IN = 1.7
GROW_START = 1.8
GROW_END = 8.7
LEVELS = 15
CHARSET = " .'`:,;-~=+*ox%O#W@"

U = 100.0
PHI = np.radians(52.0) # hand tilt angle
UX, UY = float(np.sin(PHI)), float(-np.cos(PHI))
RX, RY = float(np.cos(PHI)), float(np.sin(PHI))
OX, OY = 150.0, 252.0 # hand anchor coords

FOLIAGE = [
    ((18, 85, 40), (110, 230, 90)),
    ((12, 95, 78), (70, 225, 175)),
    ((70, 105, 18), (225, 235, 70)),
    ((22, 80, 34), (62, 195, 72)),
    ((30, 100, 60), (150, 240, 120)),
]

BLOOMS = [
    ((150, 20, 90), (255, 115, 205), (255, 215, 80)),
    ((205, 70, 10), (255, 195, 75), (120, 50, 10)),
    ((210, 150, 10), (255, 245, 120), (140, 80, 10)),
    ((185, 185, 215), (255, 255, 255), (255, 200, 60)),
    ((40, 70, 205), (155, 205, 255), (250, 240, 150)),
    ((140, 10, 30), (255, 85, 95), (255, 220, 100)),
    ((10, 130, 170), (150, 255, 240), (255, 230, 120)),
]


def rgb_f32(col):
    return np.array(col, np.float32)


def ease_step(lo, hi, val):
    t = np.clip((val - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def noise_cloud(h, w, rng, octaves=5, base=3):
    # multi-octave fractal noise using resized random grids
    buf = np.zeros((h, w), np.float32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        grid_n = base * 2 ** o
        # +3 border so bicubic resize doesn't clip edges badly
        grid = rng.random((int(grid_n * h / w) + 3, grid_n + 3)).astype(np.float32)
        buf += amp * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        norm += amp
        amp *= 0.5
    buf /= norm
    return (buf - buf.min()) / (buf.max() - buf.min() + 1e-6)


def world_to_canvas(px, py):
    return np.array([OX + U * (px * RX + py * UX), OY + U * (px * RY + py * UY)], np.float32)


def canvas_angle(theta):
    vx = np.sin(theta) * RX + np.cos(theta) * UX
    vy = np.sin(theta) * RY + np.cos(theta) * UY
    return float(np.arctan2(vy, vx))


def pill_height(lx, ly, p0, p1, r_start, r_end):
    # distance from point to segment for tapered capsule heightfield
    abx, aby = p1[0] - p0[0], p1[1] - p0[1]
    seg_len_sq = abx * abx + aby * aby
    t = np.clip(((lx - p0[0]) * abx + (ly - p0[1]) * aby) / seg_len_sq, 0.0, 1.0)
    cx = p0[0] + t * abx
    cy = p0[1] + t * aby
    dist = np.sqrt((lx - cx) ** 2 + (ly - cy) ** 2)
    rad = r_start + (r_end - r_start) * t
    z_h = np.sqrt(np.clip(rad * rad - dist * dist, 0.0, None))
    return z_h, t, dist, rad


def sculpt_palm_and_digits(rng):
    yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    dx, dy = xx - OX, yy - OY
    lx = (dx * RX + dy * RY) / U
    ly = (dx * UX + dy * UY) / U

    # superellipse-ish palm + forearm capsule
    palm_q = (np.abs(lx) / 0.50) ** 2.6 + (np.abs(ly - 0.03) / 0.58) ** 2.6
    palm_mask = np.clip(1.0 - palm_q, 0.0, 1.0)
    height_map = 0.30 * palm_mask ** 0.38
    z_arm, _, _, _ = pill_height(lx, ly, (0.0, -0.35), (0.0, -2.4), 0.29, 0.25)
    height_map = np.maximum(height_map, z_arm * 0.85)

    nail_mask = np.zeros((SH, SW), np.float32)
    crease_mask = np.zeros((SH, SW), np.float32)
    fingertips = {}

    digit_specs = [
        ("index", (-0.34, 0.50), -9.0, 5.0, (0.43, 0.27, 0.22), (0.115, 0.100, 0.088, 0.076)),
        ("middle", (-0.115, 0.56), -2.0, 3.0, (0.47, 0.30, 0.23), (0.118, 0.102, 0.090, 0.078)),
        ("ring", (0.11, 0.54), 5.0, -3.0, (0.43, 0.28, 0.22), (0.110, 0.096, 0.084, 0.072)),
        ("pinky", (0.325, 0.46), 13.0, -6.0, (0.33, 0.21, 0.19), (0.095, 0.083, 0.072, 0.062)),
    ]
    bone_chains = []
    for name, base_pt, start_deg, curl_deg, seg_lens, radii in digit_specs:
        joints = [np.array(base_pt, np.float32)]
        cur_ang = np.radians(start_deg)
        for seg_idx in range(3):
            step_vec = np.array([np.sin(cur_ang), np.cos(cur_ang)], np.float32)
            joints.append(joints[-1] + step_vec * seg_lens[seg_idx])
            cur_ang += np.radians(curl_deg)
        bone_chains.append((name, joints, radii, cur_ang))

    thumb_joints = [np.array(p, np.float32) for p in [(-0.40, -0.10), (-0.72, 0.20), (-0.95, 0.48), (-1.07, 0.76)]]
    bone_chains.append(("thumb", thumb_joints, (0.19, 0.15, 0.125, 0.105), np.radians(-28.0)))

    for name, joints, radii, tip_ang in bone_chains:
        for seg_idx in range(3):
            p_a, p_b = joints[seg_idx], joints[seg_idx + 1]
            bone_len = float(np.hypot(*(p_b - p_a)))
            z_seg, t_along, perp_d, seg_r = pill_height(lx, ly, p_a, p_b, radii[seg_idx], radii[seg_idx + 1])
            height_map = np.maximum(height_map, z_seg * 0.92)
            inside = perp_d < seg_r

            if seg_idx == 2:
                # fake fingernail near tip of distal phalanx
                n_band = ease_step(0.0, 1.0, np.clip((0.60 * seg_r - perp_d) / 0.035, 0.0, 1.0))
                n_band = n_band * ease_step(0.38, 0.46, t_along) * (1.0 - ease_step(0.93, 0.99, t_along))
                nail_mask = np.maximum(nail_mask, n_band.astype(np.float32))

            # joint wrinkle lines
            for off in (-0.03, 0.0, 0.03):
                if seg_idx >= 1 and name != "thumb":
                    dist_from_joint = t_along * bone_len
                    crease_mask = np.maximum(
                        crease_mask,
                        (np.exp(-((dist_from_joint - off) ** 2) / (2 * 0.008 ** 2)) * inside).astype(np.float32),
                    )
                if seg_idx <= 1 and name != "thumb":
                    dist_from_joint = -(1.0 - t_along) * bone_len
                    crease_mask = np.maximum(
                        crease_mask,
                        (np.exp(-((dist_from_joint - off) ** 2) / (2 * 0.008 ** 2)) * inside).astype(np.float32),
                    )

        tip_pos = joints[3]
        tip_dir = np.array([np.sin(tip_ang), np.cos(tip_ang)], np.float32)
        fingertips[name] = (world_to_canvas(*(tip_pos + tip_dir * 0.03)), canvas_angle(tip_ang))

    # little knuckle mounds + tendons on back of hand
    for name, base_pt, _, _, _, _ in digit_specs:
        bx, by = base_pt
        knuckle_bump = 0.045 * np.exp(-((lx - bx) ** 2 + (ly - (by - 0.06)) ** 2) / (2 * 0.075 ** 2))
        height_map += knuckle_bump * (height_map > 0.01)
        z_tendon, _, _, _ = pill_height(lx, ly, (bx * 0.55, -0.38), (bx, by - 0.10), 0.032, 0.034)
        height_map += 0.40 * z_tendon * palm_mask ** 0.5

    height_map = cv2.GaussianBlur((height_map * U).astype(np.float32), (0, 0), 1.3)

    vein_map = np.zeros((SH, SW), np.float32)
    vein_routes = [
        [(-0.26, 0.40), (-0.20, 0.18), (-0.13, -0.08), (-0.04, -0.34)],
        [(-0.05, 0.42), (-0.02, 0.15), (0.04, -0.10), (0.06, -0.36)],
        [(0.18, 0.38), (0.14, 0.14), (0.10, -0.12), (0.08, -0.36)],
        [(-0.13, -0.08), (-0.30, -0.14), (-0.38, -0.30)],
    ]
    for route in vein_routes:
        poly = np.array([world_to_canvas(*pt) for pt in route], np.int32)
        cv2.polylines(vein_map, [poly], False, 1.0, 2, cv2.LINE_AA)
    vein_map = cv2.GaussianBlur(vein_map, (0, 0), 1.4) * 0.9

    pore_noise = noise_cloud(SH, SW, rng, 4, 8)
    skin_tex = rgb_f32((214, 150, 122))[None, None, :] * (0.95 + 0.10 * pore_noise)[..., None]
    skin_tex = skin_tex * (1.0 - 0.20 * vein_map[..., None]) + 0.20 * vein_map[..., None] * rgb_f32((120, 140, 195))
    skin_tex = skin_tex * (1.0 - 0.28 * crease_mask[..., None])
    skin_tex = skin_tex * (1.0 - nail_mask[..., None]) + nail_mask[..., None] * rgb_f32((246, 205, 198))

    # normals from sobel gradients
    dh_dx = cv2.Sobel(height_map, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dh_dy = cv2.Sobel(height_map, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    inv_len = 1.0 / np.sqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1.0)
    nx, ny, nz = -dh_dx * inv_len, -dh_dy * inv_len, inv_len

    key_dir = np.array([-0.50, -0.62, 0.60], np.float32)
    key_dir /= np.linalg.norm(key_dir)
    bounce_dir = np.array([0.70, -0.35, 0.55], np.float32)
    bounce_dir /= np.linalg.norm(bounce_dir)
    half_vec = key_dir + np.array([0, 0, 1], np.float32)
    half_vec /= np.linalg.norm(half_vec)

    n_dot_l = nx * key_dir[0] + ny * key_dir[1] + nz * key_dir[2]
    key_wrap = np.clip((n_dot_l + 0.35) / 1.35, 0.0, 1.0)
    bounce_term = np.clip(nx * bounce_dir[0] + ny * bounce_dir[1] + nz * bounce_dir[2], 0.0, 1.0)
    spec_term = np.clip(nx * half_vec[0] + ny * half_vec[1] + nz * half_vec[2], 0.0, 1.0) ** 26
    spec_weight = 0.14 + 0.45 * nail_mask
    rim_term = (1.0 - nz) ** 3

    amb_c = rgb_f32((0.15, 0.15, 0.25))
    key_c = rgb_f32((0.80, 0.68, 0.58))
    bounce_c = rgb_f32((0.10, 0.30, 0.16))
    lit = skin_tex * (amb_c + key_c * key_wrap[..., None] + bounce_c * bounce_term[..., None])
    sss_glow = ((1.0 - key_wrap) ** 2 * 0.22)[..., None] * rgb_f32((190, 50, 32))
    lit += sss_glow * 0.35
    lit += (spec_term * spec_weight)[..., None] * rgb_f32((255, 246, 236))
    lit += (rim_term * 0.45)[..., None] * rgb_f32((170, 255, 150))
    lit = np.clip(lit, 0, 255).astype(np.float32)

    alpha = np.clip(height_map / 1.2, 0.0, 1.0).astype(np.float32)
    hand_rgba = np.empty((SH, SW, 4), np.float32)
    hand_rgba[..., :3] = lit * alpha[..., None]
    hand_rgba[..., 3] = alpha
    return hand_rgba, fingertips


class GrowthCanvas:
    # stores per-pixel color, spawn timestamp, and wind-sway factor
    def __init__(self):
        self.rgb_buf = np.zeros((SH, SW, 3), np.float32)
        self.spawn_t = np.full((SH, SW), 1000.0, np.float32) # 1000 = never spawns
        self.sway_w = np.zeros((SH, SW), np.float32)

    def dot(self, x, y, rad, col, t_birth, sway):
        pt = (int(round(x)), int(round(y)))
        r_px = max(int(round(rad)), 0)
        cv2.circle(self.rgb_buf, pt, r_px, tuple(float(v) for v in col), -1)
        cv2.circle(self.spawn_t, pt, r_px, float(t_birth), -1)
        cv2.circle(self.sway_w, pt, r_px, float(sway), -1)

    def stalk_bead(self, x, y, rad, col, t_birth, sway):
        c_arr = np.asarray(col, np.float32)
        self.dot(x, y, rad, c_arr * 0.55, t_birth, sway)
        if rad >= 1.0:
            self.dot(x - 0.18 * rad, y - 0.18 * rad, rad * 0.74, c_arr, t_birth, sway)
        if rad >= 1.6:
            hi = np.minimum(c_arr * 1.55 + 18, 255)
            self.dot(x - 0.34 * rad, y - 0.34 * rad, rad * 0.36, hi, t_birth, sway)

    def blade_patch(self, x, y, heading, length, width, c_root, c_tip, t0, grow_rate, sway,
                    curve=0.0, midrib=0.0, taper_p=0.75, tip_pinch=0.35):
        pad = int(length + width + 3)
        x_min, x_max = max(int(x) - pad, 0), min(int(x) + pad + 1, SW)
        y_min, y_max = max(int(y) - pad, 0), min(int(y) + pad + 1, SH)
        if x_min >= x_max or y_min >= y_max:
            return
        yy, xx = np.mgrid[y_min:y_max, x_min:x_max].astype(np.float32)
        dx, dy = xx - x, yy - y
        ca, sa = float(np.cos(heading)), float(np.sin(heading))
        along = dx * ca + dy * sa
        across = -dx * sa + dy * ca
        u_norm = along / length
        across = across - curve * length * u_norm * u_norm
        envelope = np.sin(np.pi * np.clip(u_norm, 0.0, 1.0)) ** taper_p * (1.0 - tip_pinch * np.clip(u_norm, 0, 1))
        half_w = width * envelope + 1e-3
        inside = (u_norm > 0) & (u_norm < 1) & (np.abs(across) < half_w)
        if not inside.any():
            return

        lat = np.clip(across / half_w, -1.0, 1.0)
        z_dome = np.sqrt(1.0 - lat * lat)
        side_bias = 0.6 * sa - 0.8 * ca
        shade = np.clip(0.42 + 0.38 * z_dome + 0.30 * side_bias * lat, 0.0, 1.0)
        grad_t = np.clip(shade * 0.85 + 0.20 * np.clip(u_norm, 0, 1), 0.0, 1.0)[..., None]
        ca0, ca1 = np.asarray(c_root, np.float32), np.asarray(c_tip, np.float32)
        px_col = ca0 * (1 - grad_t) + ca1 * grad_t
        px_col = px_col * (0.72 + 0.28 * z_dome[..., None])
        if midrib > 0:
            px_col = px_col + (midrib * 70.0 * np.exp(-(across * across) / 0.8))[..., None]
        px_col = np.clip(px_col, 0, 255)

        sub_c = self.rgb_buf[y_min:y_max, x_min:x_max]
        sub_b = self.spawn_t[y_min:y_max, x_min:x_max]
        sub_s = self.sway_w[y_min:y_max, x_min:x_max]
        sub_c[inside] = px_col[inside]
        sub_b[inside] = (t0 + np.clip(u_norm, 0, 1) * grow_rate)[inside]
        sub_s[inside] = sway

    def blossom_head(self, rng, x, y, radius, palette, t0, sway, petal_cnt=None):
        petal_base, petal_tip, center_col = palette
        cnt = int(petal_cnt or rng.integers(7, 13))
        spin_off = rng.uniform(0, 2 * np.pi)
        for tier in (0, 1):
            for idx in range(cnt):
                ang = spin_off + tier * np.pi / cnt + 2 * np.pi * idx / cnt
                scale = 1.0 - 0.30 * tier
                self.blade_patch(
                    x, y, ang, radius * scale, radius * 0.30 * scale,
                    rgb_f32(petal_base) * (1.0 - 0.25 * tier),
                    rgb_f32(petal_tip) * (1.0 - 0.10 * tier),
                    t0 + 0.04 * tier, 0.30, sway,
                    curve=rng.uniform(-0.18, 0.18), midrib=0.10, taper_p=0.55, tip_pinch=0.05,
                )
        core_r = radius * 0.22
        self.stalk_bead(x, y, max(core_r, 1.0), rgb_f32(center_col), t0 + 0.02, sway)
        stamen_hi = np.minimum(rgb_f32(center_col) * 1.4 + 30, 255)
        for idx in range(8):
            ang = 2 * np.pi * idx / 8 + spin_off
            self.dot(x + np.cos(ang) * core_r * 0.55, y + np.sin(ang) * core_r * 0.55, 0, stamen_hi, t0 + 0.04, sway)


def sprout_branch(canvas, rng, x, y, heading, total_len, r_base, r_tip, depth, t0, pace,
                  goal_ang, pull, jitter, col_pair, leaf_stride, fork_prob, max_depth,
                  sway_dist, wiggle=None, cap_style="flower", leaf_mult=1.0, bloom_r=14.0):
    step_px = 2.0
    steps = max(int(total_len / step_px), 3)
    ang_vel = 0.0
    cx, cy, cur_a, cur_t = x, y, heading, t0
    c_start, c_end = rgb_f32(col_pair[0]), rgb_f32(col_pair[1])
    leaf_side = 1 if rng.random() < 0.5 else -1

    for i in range(steps):
        frac = i / (steps - 1)
        ang_vel = ang_vel * 0.9 + rng.normal(0, jitter)
        cur_a += ang_vel + pull * np.sin(goal_ang - cur_a)
        if wiggle:
            cur_a += wiggle[0] * np.cos(wiggle[1] * i)
        cx += np.cos(cur_a) * step_px
        cy += np.sin(cur_a) * step_px
        cur_t += step_px / pace
        rad = r_base + (r_tip - r_base) * frac
        sway_amt = float(np.clip((sway_dist + i * step_px) / 170.0, 0.0, 1.0) ** 1.2)
        stem_c = c_start * (1 - frac) + c_end * frac
        canvas.stalk_bead(cx, cy, rad * 1.7, np.minimum(stem_c * 1.25 + 12, 255), cur_t, sway_amt)

        if i % leaf_stride == leaf_stride - 1 and i > 2:
            leaf_side = -leaf_side
            leaf_l = rng.uniform(13, 22) * leaf_mult * (1.0 - 0.15 * depth)
            leaf_pal = FOLIAGE[int(rng.integers(0, len(FOLIAGE)))]
            canvas.blade_patch(
                cx, cy, cur_a + leaf_side * rng.uniform(0.8, 1.25), leaf_l, leaf_l * 0.36,
                leaf_pal[0], leaf_pal[1], cur_t, 0.45, sway_amt, curve=leaf_side * 0.2, midrib=0.35,
            )

        if depth < max_depth and i > steps * 0.12 and i % 6 == 0 and rng.random() < fork_prob:
            fork_sign = 1 if rng.random() < 0.5 else -1
            child_len = total_len * rng.uniform(0.38, 0.62) * (1.0 - 0.45 * frac)
            child_ang = cur_a + fork_sign * rng.uniform(0.55, 1.05)
            child_pal = FOLIAGE[int(rng.integers(0, len(FOLIAGE)))] if rng.random() < 0.4 else col_pair
            sprout_branch(
                canvas, rng, cx, cy, child_ang, child_len, max(rad * 0.72, 0.8), 0.6,
                depth + 1, cur_t, pace, child_ang - fork_sign * 0.5, pull * 0.8, jitter * 1.1,
                child_pal, leaf_stride, fork_prob * 0.85, max_depth, sway_dist + i * step_px,
                None, "flower", leaf_mult, bloom_r * 0.85,
            )

    sway_amt = float(np.clip((sway_dist + steps * step_px) / 170.0, 0.0, 1.0) ** 1.2)
    if cap_style == "flower":
        canvas.blossom_head(
            rng, cx, cy, bloom_r * rng.uniform(0.8, 1.15),
            BLOOMS[int(rng.integers(0, len(BLOOMS)))], cur_t + 0.05, sway_amt,
        )
    elif cap_style == "tendril":
        curl_tendril(canvas, cx, cy, cur_a, 20, 0.13 * rng.choice([-1, 1]), cur_t, pace, c_end, sway_amt)
    return cx, cy


def curl_tendril(canvas, x, y, heading, n_steps, twist, t0, pace, col, sway):
    ang, t_cur = heading, t0
    for idx in range(n_steps):
        ang += twist * (1.0 + idx * 0.05)
        x += np.cos(ang) * 1.6
        y += np.sin(ang) * 1.6
        t_cur += 1.6 / pace
        canvas.stalk_bead(x, y, 0.9, col, t_cur, sway)


def grass_tuft(canvas, x, y_base, height, bend, c_bot, c_top, t0, pace, sway_mult=1.0):
    n_segs = max(int(height / 2.0), 3)
    for idx in range(n_segs):
        frac = idx / (n_segs - 1)
        px = x + bend * frac * frac * height
        py = y_base - frac * height
        col = rgb_f32(c_bot) * (1 - frac) + rgb_f32(c_top) * frac
        rad = 1.6 if frac < 0.6 else 1.0
        canvas.dot(px, py, rad, col, t0 + (idx * 2.0) / pace, min(1.0, frac * 1.2) * sway_mult)


def assemble_vines_and_meadow(rng, fingertips):
    bg_canvas, fg_canvas = GrowthCanvas(), GrowthCanvas()

    # hanging vines near top-left
    vine_a = world_to_canvas(0.10, -0.95)
    sprout_branch(
        fg_canvas, rng, float(vine_a[0]), float(vine_a[1]), float(np.arctan2(UY, UX)) + 0.2, 210,
        1.6, 0.9, 1, GROW_START, 120, float(np.arctan2(UY, UX)), 0.02, 0.01,
        FOLIAGE[3], 4, 0.0, 1, 0.0, wiggle=(0.07, 0.11), cap_style="flower", leaf_mult=0.8, bloom_r=7,
    )
    vine_b = world_to_canvas(-0.12, -1.05)
    sprout_branch(
        fg_canvas, rng, float(vine_b[0]), float(vine_b[1]), float(np.arctan2(UY, UX)) - 0.15, 150,
        1.4, 0.8, 1, GROW_START + 0.1, 120, float(np.arctan2(UY, UX)), 0.02, 0.01,
        FOLIAGE[1], 4, 0.0, 1, 0.0, wiggle=(-0.08, 0.13), cap_style="flower", leaf_mult=0.7, bloom_r=6,
    )

    # stems sprouting right out of each fingertip
    finger_stems = [
        ("index", -0.25, 300, 3.4, 1.0, 0, GROW_START, -0.95, 0.045, 0.035, ((120, 98, 50), (84, 195, 72)), 0.42, 2, 1.3, 30),
        ("middle", -0.1, 210, 2.6, 0.9, 0, GROW_START + 0.1, -1.25, 0.05, 0.035, ((92, 78, 38), (70, 190, 90)), 0.4, 2, 1.2, 26),
        ("ring", 0.0, 170, 2.2, 0.9, 0, GROW_START + 0.2, -1.45, 0.05, 0.035, ((88, 76, 40), (110, 200, 70)), 0.35, 1, 1.1, 22),
        ("pinky", 0.2, 120, 1.8, 0.8, 0, GROW_START + 0.3, -0.6, 0.05, 0.035, ((88, 76, 40), (60, 200, 140)), 0.3, 1, 1.0, 20),
        ("thumb", -0.1, 250, 2.6, 0.9, 0, GROW_START + 0.15, -2.2, 0.04, 0.03, ((88, 76, 40), (130, 215, 90)), 0.4, 2, 1.2, 26),
    ]
    for f_key, ang_off, slen, r0, r1, dep, tb, goal, pull_v, jit_v, cp, fp, md, lm, br in finger_stems:
        tip_xy, tip_a = fingertips[f_key]
        sprout_branch(
            fg_canvas, rng, float(tip_xy[0]), float(tip_xy[1]), tip_a + ang_off, slen,
            r0, r1, dep, tb, 82, goal, pull_v, jit_v, cp, 7, fp, md, 0.0,
            cap_style="flower", leaf_mult=lm, bloom_r=br,
        )

    # bottom grass strip
    for gx in np.arange(-4, SW + 4, 2.1):
        x_dist = max(gx - OX, 0.0)
        t_start = GROW_START + 0.1 + x_dist / 420.0 * 2.0 + rng.uniform(0, 0.2)
        if gx < 120:
            t_start = GROW_START + 0.3 + (120 - gx) / 120.0 * 0.5
        blade_h = rng.uniform(16, 70) * (0.8 + 0.5 * np.sin(gx * 0.03) ** 2)
        lean_amt = rng.uniform(-0.35, 0.35)
        pal = FOLIAGE[int(rng.integers(0, len(FOLIAGE)))]
        grass_tuft(fg_canvas, gx, SH + 1, blade_h, lean_amt, rgb_f32(pal[0]) * 0.8, pal[1], t_start, 150)

    # taller background wildflowers along bottom edge
    bg_xs = list(rng.uniform(-2, 110, 5)) + list(rng.uniform(170, SW, 16))
    for bx in bg_xs:
        x_dist = max(bx - OX, 0.0)
        t_start = GROW_START + 0.15 + x_dist / 420.0 * 2.0 + rng.uniform(0, 0.3)
        if bx < 120:
            t_start = GROW_START + 0.35 + (120 - bx) / 120.0 * 0.5
        stalk_h = rng.uniform(40, 105)
        sprout_branch(
            bg_canvas, rng, float(bx), SH + 1.0, -np.pi / 2 + rng.uniform(-0.2, 0.2), stalk_h,
            1.5, 0.9, 2, t_start, 90, -np.pi / 2, 0.06, 0.02,
            FOLIAGE[int(rng.integers(0, len(FOLIAGE)))], 5, 0.0, 2, 0.0,
            cap_style="flower", leaf_mult=0.8, bloom_r=rng.uniform(12, 18),
        )

    return bg_canvas, fg_canvas


def rescale_spawn_times(canvases):
    # stretch/shift whatever raw spawn timestamps we got into [GROW_START, GROW_END]
    active_times = np.concatenate([c.spawn_t[c.spawn_t < 500] for c in canvases])
    t_lo, t_hi = float(active_times.min()), float(active_times.max())
    factor = (GROW_END - GROW_START) / max(t_hi - t_lo, 1e-3)
    for c in canvases:
        mask = c.spawn_t < 500
        c.spawn_t[mask] = GROW_START + (c.spawn_t[mask] - t_lo) * factor
    return canvases


def crop_active_box(canvas):
    # NOTE: crashes if a canvas ever has zero spawned pixels
    ys, xs = np.where(canvas.spawn_t < 500)
    return max(int(ys.min()) - 6, 0), min(int(ys.max()) + 7, SH), max(int(xs.min()) - 6, 0), min(int(xs.max()) + 7, SW)


class SwayingLayer:
    def __init__(self, canvas):
        self.canvas = canvas
        y0, y1, x0, x1 = crop_active_box(canvas)
        self.box = (y0, y1, x0, x1)
        box_h, box_w = y1 - y0, x1 - x0
        self.colors = canvas.rgb_buf[y0:y1, x0:x1].copy()
        self.births = canvas.spawn_t[y0:y1, x0:x1].copy()
        self.sway = cv2.GaussianBlur(canvas.sway_w[y0:y1, x0:x1], (0, 0), 1.0)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        self.base_x, self.base_y = xx - x0, yy - y0
        self.wave_p1 = xx * 0.021 + yy * 0.017
        self.wave_p2 = xx * 0.053 - yy * 0.031
        self.frame_buf = np.empty((box_h, box_w, 4), np.float32)

    def render_frame(self, t_scene, gust):
        age = t_scene - self.births
        alpha = np.clip(age * 5.0, 0.0, 1.0)
        # brief warm flash right as each pixel pops in
        flash = np.clip(1.0 - age * 1.8, 0.0, 1.0) * alpha
        tinted = self.colors + flash[..., None] * rgb_f32((255, 245, 200)) * 0.55
        self.frame_buf[..., :3] = np.minimum(tinted, 255.0) * alpha[..., None]
        self.frame_buf[..., 3] = alpha

        shift_x = self.sway * (1.9 * np.sin(t_scene * 2.3 + self.wave_p1) + 0.7 * np.sin(t_scene * 5.2 + self.wave_p2)) * gust
        shift_y = self.sway * 0.5 * np.sin(t_scene * 2.9 + self.wave_p2) * gust
        return cv2.remap(
            self.frame_buf, self.base_x + shift_x, self.base_y + shift_y,
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )


def paint_night_sky(rng):
    yy = np.linspace(0, 1, SH, dtype=np.float32)[:, None]
    sky = rgb_f32((5, 8, 26))[None, None, :] * (1 - yy[..., None]) + rgb_f32((16, 14, 40))[None, None, :] * yy[..., None]
    sky = np.broadcast_to(sky, (SH, SW, 3)).copy()

    neb_a = noise_cloud(SH, SW, rng, 6, 2)
    neb_b = noise_cloud(SH, SW, rng, 6, 3)
    sky += (np.clip(neb_a - 0.35, 0, 1) ** 1.3)[..., None] * rgb_f32((60, 22, 110)) * 0.9
    sky += (np.clip(neb_b - 0.45, 0, 1) ** 1.4)[..., None] * rgb_f32((10, 80, 100)) * 0.9
    low_haze = np.clip((yy - 0.72) / 0.28, 0, 1) ** 2
    sky += low_haze[..., None] * rgb_f32((14, 60, 46))
    sky *= 0.62

    moon_x, moon_y, moon_r = 468.0, 62.0, 34.0
    Y, X = np.mgrid[0:SH, 0:SW].astype(np.float32)
    r_dist = np.sqrt((X - moon_x) ** 2 + (Y - moon_y) ** 2)
    glow = np.exp(-(r_dist / 78.0) ** 2) * 0.55 + np.exp(-(r_dist / 30.0) ** 2) * 0.35
    sky += glow[..., None] * rgb_f32((120, 150, 190))

    in_moon = r_dist < moon_r
    mx_n = (X - moon_x) / moon_r
    my_n = (Y - moon_y) / moon_r
    mz_n = np.sqrt(np.clip(1 - mx_n ** 2 - my_n ** 2, 0, 1))
    moon_light = np.clip(-0.55 * mx_n - 0.35 * my_n + 0.75 * mz_n, 0, 1)
    craters = noise_cloud(SH, SW, rng, 5, 10)
    moon_rgb = (0.45 + 0.55 * moon_light)[..., None] * (0.78 + 0.28 * craters[..., None]) * rgb_f32((240, 238, 214))
    sky = np.where(in_moon[..., None], moon_rgb, sky)

    # split stars into two sets so they twinkle out of phase
    star_set_a = np.zeros((SH, SW, 3), np.float32)
    star_set_b = np.zeros((SH, SW, 3), np.float32)
    for idx in range(260):
        sx, sy = int(rng.integers(0, SW)), int(rng.integers(0, int(SH * 0.78)))
        if np.hypot(sx - moon_x, sy - moon_y) < moon_r + 6:
            continue
        bright = float(rng.uniform(110, 255))
        star_c = rgb_f32((bright, bright * rng.uniform(0.85, 1.0), bright * rng.uniform(0.8, 1.0)))
        target = star_set_a if idx % 2 == 0 else star_set_b
        cv2.circle(target, (sx, sy), int(rng.integers(0, 2)), tuple(float(c) for c in star_c), -1)

    return sky.astype(np.float32), star_set_a, star_set_b


def pick_mono_font(pt_size):
    candidates = (
        "DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf", "consolab.ttf", "Consolas.ttf",
        "Menlo.ttc", "Courier New Bold.ttf", "LiberationMono-Bold.ttf", "cour.ttf",
    )
    for fname in candidates:
        try:
            return ImageFont.truetype(fname, pt_size)
        except OSError:
            continue
    return ImageFont.load_default()


def stamp_glyph(ch, font):
    scratch = Image.new("L", (60, 118), 0)
    ImageDraw.Draw(scratch).text((0, 0), ch, fill=255, font=font)
    alpha_cell = cv2.resize(np.asarray(scratch, np.float32) / 255.0, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)
    return np.clip(alpha_cell * 1.15, 0, 1)


def prepare_glyph_atlas():
    font = pick_mono_font(100)
    unique_chars = list(dict.fromkeys(CHARSET))
    bitmaps = {ch: stamp_glyph(ch, font) for ch in unique_chars}
    fill_frac = {ch: float(bitmaps[ch].mean()) for ch in unique_chars}
    sorted_chars = sorted(unique_chars, key=lambda c: fill_frac[c])
    max_fill = fill_frac[sorted_chars[-1]]

    chosen = []
    for target in np.linspace(0, max_fill, LEVELS):
        best = min(sorted_chars, key=lambda c: abs(fill_frac[c] - target))
        if best not in chosen:
            chosen.append(best)

    ramp_stack = np.stack([bitmaps[c] for c in chosen])
    edge_stack = np.stack([stamp_glyph(c, font) for c in "-/|\\"])
    return np.concatenate([ramp_stack, edge_stack]).astype(np.float32), len(chosen)


class GardenDemo:
    def __init__(self):
        rng = np.random.default_rng(7)
        self.hand_tex, tips = sculpt_palm_and_digits(rng)
        bg_c, fg_c = assemble_vines_and_meadow(rng, tips)
        rescale_spawn_times([bg_c, fg_c])
        self.back_layer = SwayingLayer(bg_c)
        self.front_layer = SwayingLayer(fg_c)
        self.sky_bg, self.stars_a, self.stars_b = paint_night_sky(rng)

        tip_xy = tips["index"][0]
        yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
        d_tip = np.sqrt((xx - tip_xy[0]) ** 2 + (yy - tip_xy[1]) ** 2)
        self.tip_glow = (np.exp(-(d_tip / 16.0) ** 2) * 0.8 + np.exp(-(d_tip / 4.5) ** 2) * 0.9).astype(np.float32)

        sparks = []
        for layer in (self.front_layer, self.back_layer):
            y0, y1, x0, x1 = layer.box
            ys, xs = np.where(layer.births < 500)
            picks = rng.choice(len(ys), size=min(110, len(ys)), replace=False)
            for idx in picks:
                sparks.append((xs[idx] + x0, ys[idx] + y0, layer.births[ys[idx], xs[idx]]))

        self.sparks = np.array(sparks, np.float32)
        n_sparks = len(self.sparks)
        self.sp_vx = rng.uniform(-5, 8, n_sparks).astype(np.float32)
        self.sp_vy = rng.uniform(-18, -6, n_sparks).astype(np.float32)
        self.sp_life = rng.uniform(3.0, 6.0, n_sparks).astype(np.float32)
        self.sp_delay = rng.uniform(0, 2.0, n_sparks).astype(np.float32)
        self.sp_phase = rng.uniform(0, 6.28, n_sparks).astype(np.float32)
        self.sp_col = np.array([BLOOMS[int(i)][1] for i in rng.integers(0, len(BLOOMS), n_sparks)], np.float32) * 0.5 + 125

        self.atlas, self.n_ramp = prepare_glyph_atlas()
        self.luma_weights = np.array([0.299, 0.587, 0.114], np.float32)

    def compose_frame(self, t_scene):
        sky_fade = float(ease_step(0.0, 1.6, np.array(t_scene)))
        frame = self.sky_bg * (0.25 + 0.75 * sky_fade)
        twinkle = 0.65 + 0.35 * np.sin(t_scene * 3.3)
        frame = frame + self.stars_a * twinkle * sky_fade + self.stars_b * (1.3 - twinkle) * sky_fade

        gust = float(ease_step(2.0, 4.6, np.array(t_scene))) * 0.9 + 0.1

        y0, y1, x0, x1 = self.back_layer.box
        w_back = self.back_layer.render_frame(t_scene, gust)
        patch = frame[y0:y1, x0:x1]
        patch *= (1.0 - w_back[..., 3:4])
        patch += w_back[..., :3]

        if t_scene < HAND_IN:
            slide_e = 1.0 - (1.0 - t_scene / HAND_IN) ** 3
            slide_dist = (1.0 - slide_e) * 330.0
            xform = np.float32([[1, 0, -UX * slide_dist], [0, 1, -UY * slide_dist]])
            hand_layer = cv2.warpAffine(
                self.hand_tex, xform, (SW, SH), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
            )
        else:
            hand_layer = self.hand_tex
        frame *= (1.0 - hand_layer[..., 3:4])
        frame += hand_layer[..., :3]

        y0, y1, x0, x1 = self.front_layer.box
        w_front = self.front_layer.render_frame(t_scene, gust)
        patch = frame[y0:y1, x0:x1]
        patch *= (1.0 - w_front[..., 3:4])
        patch += w_front[..., :3]

        pulse = (
            float(ease_step(1.3, 2.2, np.array(t_scene)))
            * (0.75 + 0.25 * np.sin(t_scene * 6.0))
            * (1.0 - 0.45 * float(ease_step(7.0, 10.0, np.array(t_scene))))
        )
        frame += self.tip_glow[..., None] * rgb_f32((190, 255, 175)) * pulse

        # drifting fireflies/spores
        rel_t = t_scene - self.sparks[:, 2] - self.sp_delay
        cycle_u = np.mod(rel_t, self.sp_life) / self.sp_life
        active = (rel_t > 0) & (t_scene > 2.0)
        sp_alpha = np.sin(np.pi * cycle_u) * (0.6 + 0.4 * np.sin(t_scene * 11.0 + self.sp_phase))
        age = np.mod(rel_t, self.sp_life)
        sx = self.sparks[:, 0] + self.sp_vx * age + 4.0 * np.sin(age * 2.2 + self.sp_phase)
        sy = self.sparks[:, 1] + self.sp_vy * age
        for idx in np.nonzero(active)[0]:
            ix, iy = int(sx[idx]), int(sy[idx])
            if 0 <= ix < SW and 0 <= iy < SH:
                sc = self.sp_col[idx] * float(sp_alpha[idx])
                cv2.circle(frame, (ix, iy), 1, (float(sc[0]), float(sc[1]), float(sc[2])), -1)

        # cheap bloom pass on bright highlights
        hi_pass = cv2.resize(np.clip(frame - 135.0, 0, None), (SW // 4, SH // 4), interpolation=cv2.INTER_AREA)
        hi_pass = cv2.GaussianBlur(hi_pass, (0, 0), 3.0)
        bloom_glow = cv2.resize(hi_pass, (SW, SH), interpolation=cv2.INTER_LINEAR)
        frame = frame + bloom_glow * (0.55 + 0.10 * float(ease_step(6.0, 9.0, np.array(t_scene))) * np.sin(t_scene * 2.2))
        return np.clip(frame, 0, 255)

    def render_ascii(self, frame):
        cells = cv2.resize(frame, (COLS, ROWS), interpolation=cv2.INTER_AREA)
        luma = (cells @ self.luma_weights) / 255.0
        lv = np.clip(luma * 1.32, 0, 1)
        glyph_idx = (lv * (self.n_ramp - 1) + 0.5).astype(np.int32)

        # swap in directional line chars on sharp edges
        gx = cv2.Sobel(luma.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / CELL_W
        gy = cv2.Sobel(luma.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / CELL_H
        grad_mag = np.sqrt(gx * gx + gy * gy)
        tx, ty = -gy, gx
        ax, ay = np.abs(tx), np.abs(ty)
        edge_kind = np.where(ay < 0.38 * ax, 0, np.where(ax < 0.38 * ay, 2, np.where(tx * ty > 0, 3, 1)))
        edge_mask = (grad_mag > 0.24) & (luma > 0.28) & (glyph_idx > 5)
        glyph_idx = np.where(edge_mask, self.n_ramp + edge_kind, glyph_idx)

        max_ch = np.maximum(cells.max(axis=2, keepdims=True), 1.0)
        sat_col = cells / max_ch
        ch_mean = sat_col.mean(axis=2, keepdims=True)
        sat_col = np.clip(ch_mean + (sat_col - ch_mean) * 1.25, 0, 1)
        sat_col *= np.clip(0.22 + lv * 1.6, 0, 1)[..., None]

        stamped = self.atlas[glyph_idx][..., None] * sat_col[:, :, None, None, :]
        # stitch (ROWS, COLS, CELL_H, CELL_W, 3) -> (ROWS*CELL_H, COLS*CELL_W, 3)
        out_rgb = stamped.transpose(0, 2, 1, 3, 4).reshape(ROWS * CELL_H, COLS * CELL_W, 3)
        return (np.clip(out_rgb, 0, 1) * 255.0).astype(np.uint8)[..., ::-1] # RGB -> BGR for cv2


def get_monitor_px():
    try:
        import tkinter as tk
        win_root = tk.Tk()
        win_root.withdraw()
        dims = (win_root.winfo_screenwidth(), win_root.winfo_screenheight())
        win_root.destroy()
        return dims
    except Exception:
        return 1920, 1080


def run():
    win_title = "ASCII Art"
    blank_img = np.zeros((WIN_H, WIN_W, 3), np.uint8)
    mon_w, mon_h = get_monitor_px()
    pos_x = max((mon_w - WIN_W) // 2, 0)
    pos_y = max((mon_h - WIN_H) // 2 - int(mon_h * 0.09), 0)

    cv2.namedWindow(win_title, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(win_title, blank_img)
    cv2.waitKey(1)
    cv2.moveWindow(win_title, pos_x, pos_y)
    cv2.waitKey(1)
    t_epoch = time.time()

    demo = GardenDemo()

    # if building the scene ate up most of the blank countdown, restart clock so the intro isn't skipped
    t_after_init = time.time()
    if t_after_init - t_epoch > BLANK_SECONDS - 1.0:
        t_epoch = t_after_init

    while True:
        elapsed = time.time() - t_epoch
        if elapsed >= TOTAL_SECONDS:
            break
        if elapsed < BLANK_SECONDS:
            frame = blank_img
        else:
            frame = demo.render_ascii(demo.compose_frame(elapsed - BLANK_SECONDS))
        cv2.imshow(win_title, frame)
        if cv2.waitKey(1) & 0xFF == 27: # ESC to bail early
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()