"""Deterministic 2D renderer: draws scene (meters) → BGR frame (pixels).

Draw order: background → bench → chamber → vials(on rack) → box → person
(legs, torso, head, arms) → held vial → occlusion overlay (box front wall
over an inserted hand) → photometric jitter (brightness/contrast/gamma/
noise/vignette). No text overlays (real footage has none).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .scene import (
    BENCH_BOTTOM, BENCH_TOP, BOX_H, BOX_TOP, BOX_W, CHAMBER_MOUTH,
    CHAMBER_X0, CHAMBER_X1, CHAMBER_Y0, CHAMBER_Y1, SCENE_H, SCENE_W,
    VIAL_H, VIAL_W, BodyFrame, Camera, SceneState, Subject,
)

_W = 1.0 / 255.0


def _c(cam: Camera, x: float, y: float) -> tuple[int, int]:
    X, Y = cam.transform(x, y)
    return int(round(X)), int(round(Y))


def render(cam: Camera, state: SceneState, body: BodyFrame,
           subject: Subject, frame_idx: int, rng_state: int) -> np.ndarray:
    W, H = cam.width, cam.height
    img = np.full((H, W, 3), (58, 54, 46), dtype=np.uint8)          # wall (BGR)
    # subtle wall paneling
    for i in range(1, 8):
        x = int(i * W / 8)
        cv2.line(img, (x, 0), (x, int(BENCH_TOP * H / SCENE_H)), (52, 49, 42), 1)

    # --- bench / rack -------------------------------------------------------
    b0 = _c(cam, 0.02, BENCH_TOP)
    b1 = _c(cam, SCENE_W - 0.02, BENCH_BOTTOM)
    cv2.rectangle(img, b0, b1, (96, 90, 80), -1)
    top_y0 = _c(cam, 0.02, BENCH_TOP)
    top_y1 = _c(cam, SCENE_W - 0.02, BENCH_TOP)
    cv2.line(img, top_y0, top_y1, (150, 142, 124), 2)
    for lx in (0.35, SCENE_W - 0.35):
        l0 = _c(cam, lx, BENCH_BOTTOM)
        l1 = _c(cam, lx + 0.10, 2.92)
        cv2.rectangle(img, l0, l1, (70, 66, 58), -1)

    # --- chamber -------------------------------------------------------------
    ch0 = _c(cam, CHAMBER_X0, CHAMBER_Y0)
    ch1 = _c(cam, CHAMBER_X1, CHAMBER_Y1)
    cv2.rectangle(img, ch0, ch1, (110, 104, 96), -1)
    cv2.rectangle(img, ch0, ch1, (70, 66, 60), 2)
    m0 = _c(cam, CHAMBER_X0 + 0.18, CHAMBER_Y0)
    m1 = _c(cam, CHAMBER_X1 - 0.18, CHAMBER_Y0 + 0.10)
    cv2.rectangle(img, m0, m1, (40, 38, 34), -1)                    # mouth slot
    led = _c(cam, CHAMBER_X0 + 0.06, CHAMBER_Y0 + 0.08)
    led_color = (80, 220, 80) if state.chamber_filled else (60, 60, 180)
    cv2.circle(img, led, 3, led_color, -1)

    # --- vials on the rack ----------------------------------------------------
    if state.vial_a == "rack":
        _draw_vial(img, cam, 0.80, (230, 210, 170))
    if state.vial_b == "rack":
        _draw_vial(img, cam, 1.05, (210, 200, 140))

    # --- yellow box -------------------------------------------------------------
    _draw_box(img, cam, state, body)

    # --- person -----------------------------------------------------------------
    _draw_person(img, cam, body, subject)

    # --- held vial (drawn over the hand) ------------------------------------------
    if state.vial_a == "in_hand" and body.wrist_r:
        _draw_held_vial(img, cam, body.wrist_r, body.hand_r_dir, (230, 210, 170))
    if state.vial_b == "in_hand" and body.wrist_r:
        _draw_held_vial(img, cam, body.wrist_r, body.hand_r_dir, (210, 200, 140))

    # --- photometric jitter ---------------------------------------------------------
    img = _apply_photometry(img, cam, rng_state)
    return img


def _draw_vial(img: np.ndarray, cam: Camera, cx: float, color: tuple[int, int, int]) -> None:
    x0, y0 = _c(cam, cx - VIAL_W / 2, BENCH_TOP - VIAL_H)
    x1, y1 = _c(cam, cx + VIAL_W / 2, BENCH_TOP)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
    cap0 = _c(cam, cx - VIAL_W / 2, BENCH_TOP - VIAL_H)
    cap1 = _c(cam, cx + VIAL_W / 2, BENCH_TOP - VIAL_H + 0.04)
    cv2.rectangle(img, cap0, cap1, (200, 200, 200), -1)


def _draw_box(img: np.ndarray, cam: Camera, state: SceneState, body: BodyFrame) -> None:
    bx = state.box_x
    x0, y0 = _c(cam, bx - BOX_W / 2, BOX_TOP)
    x1, y1 = _c(cam, bx + BOX_W / 2, BENCH_TOP)
    # body
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 190, 240), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (40, 130, 180), 2)
    # interior visible when lid is open
    if state.lid > 30:
        i0 = _c(cam, bx - BOX_W / 2 + 0.03, BOX_TOP + 0.02)
        i1 = _c(cam, bx + BOX_W / 2 - 0.03, BOX_TOP + 0.14)
        cv2.rectangle(img, i0, i1, (45, 120, 160), -1)
        if state.vial_b == "in_box":
            _draw_vial(img, cam, bx, (210, 200, 140))
    # lid: hinged at the back-top edge (x = bx + W/2), rotating up
    hinge = _c(cam, bx + BOX_W / 2, BOX_TOP)
    ang = math.radians(state.lid)
    L = int(BOX_W * cam.width / SCENE_W)
    tip = (int(hinge[0] - L * math.sin(ang)), int(hinge[1] - L * math.cos(ang)))
    if state.lid < 30:
        left_edge = _c(cam, bx - BOX_W / 2, BOX_TOP - 0.035)
        cv2.rectangle(img, left_edge, hinge, (70, 200, 250), -1)
        cv2.line(img, left_edge, hinge, (40, 130, 180), 2)
    else:
        cv2.line(img, hinge, tip, (70, 200, 250), 6)
        cv2.line(img, hinge, tip, (40, 130, 180), 1)
    # handle
    h0 = _c(cam, bx - 0.08, BOX_TOP + 0.14)
    h1 = _c(cam, bx + 0.08, BOX_TOP + 0.14)
    cv2.line(img, h0, h1, (30, 90, 140), 3)


def _draw_held_vial(img: np.ndarray, cam: Camera, wrist: tuple[float, float],
                    hand_dir: tuple[float, float] | None, color: tuple[int, int, int]) -> None:
    if hand_dir is None:
        dx, dy = 0.0, -0.06
    else:
        dx, dy = hand_dir[0] * 0.07, hand_dir[1] * 0.07
    x0, y0 = _c(cam, wrist[0] + dx - 0.045, wrist[1] + dy - 0.11)
    x1, y1 = _c(cam, wrist[0] + dx + 0.045, wrist[1] + dy + 0.02)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
    cv2.rectangle(img, (x0, y0), (x1, y0 + 3), (200, 200, 200), -1)


def _draw_person(img: np.ndarray, cam: Camera, body: BodyFrame, subject: Subject) -> None:
    p = subject.pose_colors
    suit = p["suit"]
    suit_dark = p["suit_dark"]
    skin = p["skin"]
    shoe = p["shoe"]

    pose = body.pose
    pt = [(_c(cam, x, y), v) for (x, y, v) in pose]
    l_sh, r_sh = pt[5], pt[6]
    l_el, r_el = pt[7], pt[8]
    l_wr, r_wr = pt[9], pt[10]
    l_hip, r_hip = pt[11], pt[12]
    l_kn, r_kn = pt[13], pt[14]
    l_an, r_an = pt[15], pt[16]
    head_c = pt[0][0]

    th = max(2, int(0.055 * subject.s * cam.width / SCENE_W))
    # legs
    for (hip, knee, ank) in ((l_hip, l_kn, l_an), (r_hip, r_kn, r_an)):
        cv2.line(img, hip[0], knee[0], suit, th)
        cv2.line(img, knee[0], ank[0], suit, th)
        cv2.ellipse(img, (ank[0][0], ank[0][1] + 2), (8, 4), 0, 0, 360, shoe, -1)
    # torso
    chest = ((l_sh[0][0] + r_sh[0][0]) // 2, (l_sh[0][1] + r_sh[0][1]) // 2)
    hip_mid = ((l_hip[0][0] + r_hip[0][0]) // 2, (l_hip[0][1] + r_hip[0][1]) // 2)
    cv2.line(img, chest, hip_mid, suit, th + 4)
    cv2.line(img, l_sh[0], r_sh[0], suit, th + 3)
    # head (draw at head center, not nose)
    hr = max(4, int(subject.head_r * 1.15 * cam.width / SCENE_W))
    hc = _c(cam, *(body.head))
    cv2.circle(img, hc, hr, skin, -1)
    cv2.circle(img, hc, hr, (50, 45, 40), 1)
    # neck
    cv2.line(img, hc, chest, skin, th - 1)
    # arms + hands
    for (sh, el, wr, hand, open_) in (
        (l_sh, l_el, l_wr, body.left_hand, body.open_l),
        (r_sh, r_el, r_wr, body.right_hand, body.open_r),
    ):
        cv2.line(img, sh[0], el[0], suit_dark, th)
        cv2.line(img, el[0], wr[0], suit_dark, th - 1)
        _draw_hand(img, cam, wr[0], hand, skin)


def _draw_hand(img: np.ndarray, cam: Camera, wrist_px: tuple[int, int],
               landmarks: list[tuple[float, float, float]], skin: tuple[int, int, int]) -> None:
    r = max(3, int(0.035 * cam.width / SCENE_W))
    cv2.circle(img, wrist_px, r, skin, -1)
    wrist = landmarks[0]
    wx, wy = _c(cam, wrist[0], wrist[1])
    for i in (4, 8, 12, 16, 20):
        j = _c(cam, landmarks[i][0], landmarks[i][1])
        cv2.line(img, (wx, wy), j, skin, 2)


def _apply_photometry(img: np.ndarray, cam: Camera, rng_state: int) -> np.ndarray:
    f = cam.brightness
    img = np.clip(img.astype(np.float32) * f, 0, 255)
    c = cam.contrast
    img = np.clip((img - 127.5) * c + 127.5, 0, 255)
    if abs(cam.gamma - 1.0) > 1e-3:
        img = 255.0 * (img / 255.0) ** cam.gamma
    if cam.noise_sigma > 0:
        rng = np.random.default_rng(rng_state)
        img = np.clip(img + rng.normal(0, cam.noise_sigma, img.shape), 0, 255)
    if cam.vignette > 0:
        h, w = img.shape[:2]
        y, x = np.ogrid[:h, :w]
        d = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2)
        v = 1.0 - cam.vignette * np.clip(d - 0.6, 0, 1)
        img = img * v[:, :, None]
    return img.astype(np.uint8)
