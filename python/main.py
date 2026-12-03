"""
===============================================================================
3D GESTURE REACTION CAMERA (PYTHON EDITION)
Real-Time MediaPipe Tasks (HandLandmarker + ImageSegmenter) + Multi-Layer VFX
- Multi-threaded AI worker for smooth, high-FPS performance
- Foreground / Background person segmentation (person stays 100% natural)
- 4 Two-Handed Gesture Reactions:
  1. 👎🏻👎🏻 Thumbs Down  -> Full-Screen Light Gray Storm Cloud & Dual-Depth Rain
  2. 🫶🏻 Heart Hands   -> Exactly 6 Matte-Satin Pure Red 3D Hearts (Pooled)
  3. 🤟🏻🤟🏻 Love / Rock   -> Sequential Upward Burst Strobe + 2.5s Persistence
  4. ✌🏻✌🏻 Peace Sign    -> 3D Confetti Celebration
===============================================================================
"""

import os
import sys
import time
import math
import random
import threading
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# =============================================================================
# 1. AUTO-DOWNLOAD OFFICIAL MEDIAPIPE TASK MODELS
# =============================================================================
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mp_models")
HAND_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
SEG_MODEL_PATH = os.path.join(MODEL_DIR, "selfie_segmenter.tflite")

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
SEG_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)


def ensure_models_downloaded() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(HAND_MODEL_PATH):
        print("[INFO] Mengunduh model MediaPipe HandLandmarker (~7.5 MB)...")
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
        print("[OK] hand_landmarker.task berhasil diunduh.")
    if not os.path.exists(SEG_MODEL_PATH):
        print("[INFO] Mengunduh model MediaPipe SelfieSegmenter (~250 KB)...")
        urllib.request.urlretrieve(SEG_MODEL_URL, SEG_MODEL_PATH)
        print("[OK] selfie_segmenter.tflite berhasil diunduh.")


# =============================================================================
# 2. DATA STRUCTURES FOR OBJECT POOLING (ZERO PER-FRAME ALLOCATION)
# =============================================================================
@dataclass
class RainDrop:
    x: float
    y: float
    speed: float
    length: int
    thickness: int


@dataclass
class RedHeart3D:
    active: bool = False
    x: float = 0.0
    y: float = 0.0
    z: float = 1.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    rot_y: float = 0.0
    rot_speed: float = 0.0
    sway_phase: float = 0.0
    age: float = 0.0
    max_age: float = 2.6
    max_size: float = 42.0
    base_bgr: Tuple[int, int, int] = (38, 38, 220)


@dataclass
class StrobeBeam:
    spawn_time: float
    upward_angle: float
    target_radial_angle: float
    upward_speed_mod: float
    rot_speed: float
    sway_amp: float
    sway_speed: float
    phase: float
    pulse_speed: float
    width_deg: float
    color_bgr: Tuple[int, int, int]
    burst_energy: float = 0.0
    next_burst_time: float = 1.0


@dataclass
class ConfettiPiece:
    active: bool = False
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    angle: float = 0.0
    spin: float = 0.0
    flip_phase: float = 0.0
    flip_speed: float = 0.0
    w: int = 14
    h: int = 8
    color_bgr: Tuple[int, int, int] = (248, 189, 56)


# =============================================================================
# 3. DUAL-LAYER VISUAL EFFECTS ENGINE (BACKGROUND & FOREGROUND SEPARATED)
# =============================================================================
class DualLayerVFXEngine:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height

        # Background darkening state (only darkens non-person pixels)
        self.bg_darkness = 0.0
        self.target_bg_darkness = 0.0

        # Storm state (👎🏻👎🏻)
        self.storm_intensity = 0.0
        self.target_storm_intensity = 0.0
        self._init_clouds()
        self._init_rain_pools()

        # 6 Pure Red Hearts pool (🫶🏻)
        self.heart_pool: List[RedHeart3D] = [RedHeart3D() for _ in range(6)]
        self._heart_contour_unit = self._build_unit_heart_polygon()

        # Strobe state (🤟🏻🤟🏻) with 2.5s persistence
        self.strobe_state = "idle"  # "idle" | "active" | "persisting"
        self.strobe_timer = 0.0
        self.strobe_persist_timer = 0.0
        self.strobe_persist_duration = 2.5
        self.strobe_master_fade = 0.0
        self.target_strobe_fade = 0.0
        self.global_burst = 0.0
        self.next_global_burst = 0.90
        self._init_strobe_beams()

        # Confetti pool (✌🏻✌🏻)
        self._init_confetti_pool()

    def resize(self, width: int, height: int) -> None:
        if width == self.w and height == self.h:
            return
        self.w = width
        self.h = height
        self._init_clouds()
        self._init_rain_pools()

    # -------------------------------------------------------------------------
    # INITIALIZERS
    # -------------------------------------------------------------------------
    def _init_clouds(self) -> None:
        # Multi-layered light gray storm clouds spanning full top width
        tones_bgr = [
            (240, 232, 226),  # #e2e8f0
            (225, 213, 203),  # #cbd5e1
            (235, 225, 216),  # #d8e1eb
            (249, 245, 241),  # #f1f5f9
            (184, 163, 148),  # #94a3b8
        ]
        self.cloud_puffs = []
        puff_count = 34
        for i in range(puff_count):
            layer = i % 3
            t_norm = i / max(1, puff_count - 1)
            rx = int(self.w * (0.095 + (i % 5) * 0.018))
            ry = int(self.h * (0.055 + (i % 4) * 0.012))
            self.cloud_puffs.append({
                "t_norm": t_norm,
                "layer": layer,
                "rx": rx,
                "ry": ry,
                "phase": i * 0.67,
                "speed": 0.30 + (i % 4) * 0.08,
                "color": tones_bgr[(i + layer) % len(tones_bgr)],
            })

    def _init_rain_pools(self) -> None:
        # Background rain (behind person) + Foreground rain (in front of person)
        self.bg_rain: List[RainDrop] = [
            RainDrop(
                x=random.uniform(0, self.w * 1.15),
                y=random.uniform(-self.h, self.h),
                speed=random.uniform(720, 1250),
                length=random.randint(20, 38),
                thickness=random.choice([1, 2]),
            )
            for _ in range(180)
        ]
        self.fg_rain: List[RainDrop] = [
            RainDrop(
                x=random.uniform(0, self.w * 1.15),
                y=random.uniform(-self.h, self.h),
                speed=random.uniform(950, 1480),
                length=random.randint(26, 46),
                thickness=2,
            )
            for _ in range(55)
        ]

    def _build_unit_heart_polygon(self) -> np.ndarray:
        pts = []
        steps = 48
        for i in range(steps):
            t = (i / steps) * 2.0 * math.pi
            x = 16.0 * (math.sin(t) ** 3)
            y = -(
                13.0 * math.cos(t)
                - 5.0 * math.cos(2.0 * t)
                - 2.0 * math.cos(3.0 * t)
                - math.cos(4.0 * t)
            )
            pts.append((x / 17.0, y / 17.0))
        return np.array(pts, dtype=np.float32)

    def _init_strobe_beams(self) -> None:
        # BGR concert palette: cool white, soft sky blue, violet, cyan, pink, indigo
        self.edm_palette_bgr = [
            (248, 189, 56),   # Sky Blue
            (246, 92, 139),   # Violet
            (238, 211, 34),   # Cyan
            (182, 114, 244),  # Soft Pink
            (254, 242, 224),  # Cool White
            (241, 102, 99),   # Indigo
        ]
        beam_count = 18
        spawn_order = list(range(beam_count))
        random.Random(42).shuffle(spawn_order)

        self.strobe_beams: List[StrobeBeam] = []
        for i in range(beam_count):
            target_angle = (i / beam_count) * 2.0 * math.pi
            upward_angle = -math.pi * 0.5 + (((i / (beam_count - 1)) - 0.5) * 0.42)
            self.strobe_beams.append(
                StrobeBeam(
                    spawn_time=0.18 + spawn_order[i] * 0.017,
                    upward_angle=upward_angle,
                    target_radial_angle=target_angle,
                    upward_speed_mod=0.94 + (i % 4) * 0.05,
                    rot_speed=(1 if i % 2 == 0 else -1) * (0.18 + (i % 3) * 0.05),
                    sway_amp=0.16 + (i % 3) * 0.04,
                    sway_speed=0.85 + (i % 4) * 0.16,
                    phase=i * 0.85,
                    pulse_speed=1.6 + (i % 5) * 0.35,
                    width_deg=9.0 + (i % 4) * 3.2,
                    color_bgr=self.edm_palette_bgr[i % len(self.edm_palette_bgr)],
                    next_burst_time=0.90 + (i % 6) * 0.20,
                )
            )

    def _init_confetti_pool(self) -> None:
        palette_bgr = [
            (248, 189, 56),   # Sky Blue
            (94, 63, 244),    # Rose Red
            (21, 204, 250),   # Yellow
            (128, 222, 74),   # Emerald Green
            (252, 132, 192),  # Purple
            (60, 146, 251),   # Orange
        ]
        self.confetti_pool: List[ConfettiPiece] = [
            ConfettiPiece(color_bgr=palette_bgr[i % len(palette_bgr)])
            for i in range(130)
        ]

    # -------------------------------------------------------------------------
    # TRIGGERS & TRANSITIONS
    # -------------------------------------------------------------------------
    def trigger_storm(self) -> None:
        self.target_storm_intensity = 1.0
        self.target_bg_darkness = 0.55

    def spawn_six_red_hearts(self, center_norm_x: float, center_norm_y: float) -> None:
        origin_x = center_norm_x * self.w
        origin_y = center_norm_y * self.h
        pure_reds_bgr = [
            (38, 38, 220),
            (28, 28, 185),
            (68, 68, 239),
            (30, 30, 200),
            (38, 38, 220),
            (28, 28, 185),
        ]
        for i in range(6):
            h = self.heart_pool[i]
            spread = (i - 2.5) / 2.5
            h.active = True
            h.x = origin_x + spread * 36.0
            h.y = origin_y + random.uniform(-14.0, 14.0)
            h.z = 1.0
            h.vx = spread * 145.0 + random.uniform(-25.0, 25.0)
            h.vy = -(210.0 + (i % 3) * 38.0)
            h.vz = 0.22 + (i % 2) * 0.12
            h.rot_y = random.uniform(-0.4, 0.4)
            h.rot_speed = (1 if i % 2 == 0 else -1) * (1.8 + (i % 3) * 0.45)
            h.sway_phase = i * 1.1
            h.age = 0.0
            h.max_age = 2.45 + (i % 3) * 0.22
            h.max_size = 38.0 + (i % 2) * 7.0
            h.base_bgr = pure_reds_bgr[i]

    def start_strobe(self) -> None:
        resuming = (
            self.strobe_state in ("active", "persisting")
            and self.strobe_master_fade > 0.15
        )
        self.strobe_state = "active"
        self.strobe_persist_timer = 0.0
        self.target_strobe_fade = 1.0
        self.target_bg_darkness = 0.85

        if not resuming:
            self.strobe_timer = 0.0
            self.global_burst = 0.0
            self.next_global_burst = 0.90
            for idx, b in enumerate(self.strobe_beams):
                b.burst_energy = 0.0
                b.next_burst_time = 0.90 + (idx % 6) * 0.16

    def stop_strobe(self) -> None:
        if self.strobe_state == "active":
            self.strobe_state = "persisting"
            self.strobe_persist_timer = 0.0
            self.target_strobe_fade = 1.0

    def launch_confetti(self) -> None:
        for p in self.confetti_pool:
            p.active = True
            p.x = random.uniform(-self.w * 0.05, self.w * 1.05)
            p.y = random.uniform(-self.h * 0.35, -12.0)
            p.vx = random.uniform(-110.0, 110.0)
            p.vy = random.uniform(180.0, 340.0)
            p.angle = random.uniform(0, 360)
            p.spin = random.uniform(-240.0, 240.0)
            p.flip_phase = random.uniform(0, math.pi * 2)
            p.flip_speed = random.uniform(5.0, 10.0)
            p.w = random.randint(12, 18)
            p.h = random.randint(7, 11)

    def stop_looping_effects(self) -> None:
        self.target_storm_intensity = 0.0
        self.stop_strobe()
        if self.strobe_state == "idle":
            self.target_bg_darkness = 0.0

    def reset_all(self) -> None:
        self.target_storm_intensity = 0.0
        self.storm_intensity = 0.0
        for h in self.heart_pool:
            h.active = False
        self.strobe_state = "idle"
        self.strobe_timer = 0.0
        self.strobe_persist_timer = 0.0
        self.strobe_master_fade = 0.0
        self.target_strobe_fade = 0.0
        for p in self.confetti_pool:
            p.active = False
        self.bg_darkness = 0.0
        self.target_bg_darkness = 0.0

    # -------------------------------------------------------------------------
    # EASING HELPERS
    # -------------------------------------------------------------------------
    @staticmethod
    def _ease_out_cubic(x: float) -> float:
        c = max(0.0, min(1.0, x))
        return 1.0 - ((1.0 - c) ** 3)

    @staticmethod
    def _ease_in_out_cubic(x: float) -> float:
        c = max(0.0, min(1.0, x))
        return 4.0 * c * c * c if c < 0.5 else 1.0 - ((-2.0 * c + 2.0) ** 3) / 2.0

    def _smooth_range(self, t: float, start: float, end: float) -> float:
        if end <= start:
            return 1.0 if t >= start else 0.0
        return self._ease_in_out_cubic((t - start) / (end - start))

    @staticmethod
    def _shortest_angle_lerp(a: float, b: float, t: float) -> float:
        diff = ((b - a + math.pi * 3.0) % (math.pi * 2.0)) - math.pi
        return a + diff * t

    def is_background_effect_active(self) -> bool:
        return (
            self.bg_darkness > 0.01
            or self.target_bg_darkness > 0.01
            or self.storm_intensity > 0.01
            or self.strobe_master_fade > 0.01
            or self.strobe_state != "idle"
        )

    # -------------------------------------------------------------------------
    # STEP & RENDER BACKGROUND LAYER (DARKENING, STROBE, STORM CLOUD, BACK RAIN)
    # -------------------------------------------------------------------------
    def update_and_render_background(
        self,
        bg_frame: np.ndarray,
        dt: float,
        elapsed: float,
        head_norm_x: float,
    ) -> np.ndarray:
        # Smooth background darkness (applied ONLY to non-person pixels)
        self.bg_darkness += (self.target_bg_darkness - self.bg_darkness) * min(1.0, dt * 5.0)
        if self.bg_darkness > 0.005:
            scale = max(0.08, 1.0 - self.bg_darkness)
            cv2.convertScaleAbs(bg_frame, alpha=scale, beta=0, dst=bg_frame)

        # 1. Concert Strobe Choreography + 2.5s Persistence (Layer 3)
        if self.strobe_state == "persisting":
            self.strobe_persist_timer += dt
            if self.strobe_persist_timer >= self.strobe_persist_duration:
                self.strobe_state = "idle"
                self.target_strobe_fade = 0.0
                if self.target_storm_intensity <= 0.0:
                    self.target_bg_darkness = 0.0

        is_strobe_running = self.strobe_state in ("active", "persisting")
        fade_step = min(1.0, dt * (9.0 if is_strobe_running else 6.0))
        self.strobe_master_fade += (self.target_strobe_fade - self.strobe_master_fade) * fade_step

        if self.strobe_master_fade > 0.005:
            if is_strobe_running:
                self.strobe_timer += dt
            t = self.strobe_timer

            orb_appear = self._smooth_range(t, 0.0, 0.22)
            upward_surge = self._smooth_range(t, 0.45, 0.75)
            radial_burst = self._ease_in_out_cubic((t - 0.75) / 0.50)
            sustain_mode = self._smooth_range(t, 1.15, 1.50)

            # Render volumetric lights at half resolution for ultra-fast Gaussian blur
            sw, sh = max(160, self.w // 2), max(90, self.h // 2)
            light_small = np.zeros((sh, sw, 3), dtype=np.uint8)

            cx = int(sw * (0.5 + (head_norm_x - 0.5) * 0.25))
            cy = int(sh * 0.56)

            if is_strobe_running and t >= 0.85 and self.strobe_timer >= self.next_global_burst:
                self.global_burst = random.uniform(0.32, 0.52)
                self.next_global_burst = self.strobe_timer + random.uniform(0.60, 1.05)
            self.global_burst *= math.exp(-dt * 4.5)

            # Central glowing portal orb (multi-ring soft radial glow)
            orb_radius = int(min(sw, sh) * (0.14 * orb_appear + 0.16 * upward_surge + 0.08 * radial_burst))
            if orb_radius > 4:
                orb_gain = min(1.0, (0.55 * orb_appear + 0.35 * upward_surge + self.global_burst * 0.45) * self.strobe_master_fade)
                orb_rings = [
                    (int(orb_radius * 2.2), (165, 85, 65), 0.35),
                    (int(orb_radius * 1.45), (235, 145, 75), 0.55),
                    (int(orb_radius * 0.88), (246, 175, 195), 0.78),
                    (int(orb_radius * 0.44), (255, 245, 232), 0.95),
                ]
                for rad, col, w_mul in orb_rings:
                    if rad > 1:
                        c_scaled = tuple(int(min(255, c * orb_gain * w_mul)) for c in col)
                        cv2.circle(light_small, (cx, cy), rad, c_scaled, -1, lineType=cv2.LINE_AA)

            # Sequential volumetric beams (0.3s upward burst -> 360 radial spread)
            max_beam_len = math.hypot(sw, sh) * 0.95
            for b in self.strobe_beams:
                local_spawn = self._ease_out_cubic((t - b.spawn_time) / 0.20)
                if local_spawn <= 0.005:
                    continue

                upward_local = self._ease_out_cubic(((t - 0.45) * b.upward_speed_mod) / 0.30)
                reach = min(1.0, 0.34 * local_spawn + 0.66 * upward_local)

                dynamic_angle = (
                    b.target_radial_angle
                    + elapsed * b.rot_speed * sustain_mode
                    + math.sin(elapsed * b.sway_speed + b.phase) * b.sway_amp * radial_burst
                )
                upward_sway = math.sin(elapsed * 2.2 + b.phase) * 0.05 * (1.0 - radial_burst)
                cur_angle = self._shortest_angle_lerp(b.upward_angle + upward_sway, dynamic_angle, radial_burst)

                if is_strobe_running and t >= 0.85 and self.strobe_timer >= b.next_burst_time:
                    b.burst_energy = random.uniform(0.24, 0.48)
                    b.next_burst_time = self.strobe_timer + random.uniform(0.55, 1.25)
                    b.color_bgr = random.choice(self.edm_palette_bgr)
                b.burst_energy *= math.exp(-dt * 5.5)

                pulse = 0.08 * (0.5 + 0.5 * math.sin(elapsed * b.pulse_speed + b.phase))
                intensity = min(0.78, (0.34 + 0.16 * upward_local + pulse + b.burst_energy * 0.45) * local_spawn)
                intensity *= self.strobe_master_fade

                if intensity > 0.005:
                    beam_len = max_beam_len * reach
                    half_spread = math.radians(b.width_deg * 0.5)
                    for cone_scale, alpha_mul in ((1.55, 0.55), (0.85, 0.95)):
                        hs = half_spread * cone_scale
                        p1 = (cx, cy)
                        p2 = (int(cx + math.cos(cur_angle - hs) * beam_len), int(cy + math.sin(cur_angle - hs) * beam_len))
                        p3 = (int(cx + math.cos(cur_angle + hs) * beam_len), int(cy + math.sin(cur_angle + hs) * beam_len))
                        poly = np.array([p1, p2, p3], dtype=np.int32)
                        col = tuple(int(min(255, c * intensity * alpha_mul)) for c in b.color_bgr)
                        cv2.fillConvexPoly(light_small, poly, col, lineType=cv2.LINE_AA)

            light_small = cv2.GaussianBlur(light_small, (0, 0), sigmaX=5, sigmaY=5)
            light_layer = cv2.resize(light_small, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            cv2.add(bg_frame, light_layer, dst=bg_frame)

        # 2. Full-Screen Light Gray Storm Clouds & Background Rain (Layer 3)
        self.storm_intensity += (self.target_storm_intensity - self.storm_intensity) * min(1.0, dt * 4.5)
        if self.storm_intensity > 0.005:
            # Background rain streaks (additive bright blue-white glow)
            rain_layer = np.zeros_like(bg_frame)
            for d in self.bg_rain:
                d.y += d.speed * dt
                d.x -= 48.0 * dt
                if d.y > self.h + 30:
                    d.y = random.uniform(-60, -10)
                    d.x = random.uniform(0, self.w * 1.1)
                x1, y1 = int(d.x), int(d.y)
                x2, y2 = int(d.x - 4), int(d.y + d.length)
                c_mul = 0.72 * self.storm_intensity
                col = (int(253 * c_mul), int(230 * c_mul), int(186 * c_mul))
                cv2.line(rain_layer, (x1, y1), (x2, y2), col, d.thickness + 1, lineType=cv2.LINE_AA)
            cv2.add(bg_frame, rain_layer, dst=bg_frame)

            # Multi-layered light gray storm clouds across full top width
            cloud_overlay = bg_frame.copy()
            head_shift = (head_norm_x - 0.5) * self.w * 0.12
            for p in self.cloud_puffs:
                layer = p["layer"]
                cx = int(p["t_norm"] * self.w + math.sin(elapsed * p["speed"] + p["phase"]) * 18.0 + head_shift * (0.4 + layer * 0.2))
                cy = int(self.h * (0.03 + layer * 0.042) + math.cos(elapsed * 0.65 + p["phase"]) * 6.0)
                rx = int(p["rx"] * (1.0 + math.sin(elapsed * 0.9 + p["phase"]) * 0.04))
                ry = int(p["ry"] * (1.0 + math.cos(elapsed * 0.9 + p["phase"]) * 0.04))
                cv2.ellipse(cloud_overlay, (cx, cy), (rx, ry), 0, 0, 360, p["color"], -1, lineType=cv2.LINE_AA)

            cloud_alpha = 0.88 * self.storm_intensity
            cv2.addWeighted(cloud_overlay, cloud_alpha, bg_frame, 1.0 - cloud_alpha, 0, dst=bg_frame)

        return bg_frame

    # -------------------------------------------------------------------------
    # STEP & RENDER FOREGROUND LAYER (6 RED HEARTS, CONFETTI, FRONT RAIN)
    # -------------------------------------------------------------------------
    def update_and_render_foreground(
        self,
        composite_frame: np.ndarray,
        dt: float,
        elapsed: float,
    ) -> np.ndarray:
        # 1. Foreground Rain Drops (Depth layer in front of person)
        if self.storm_intensity > 0.005:
            fg_rain_layer = np.zeros_like(composite_frame)
            for d in self.fg_rain:
                d.y += d.speed * dt
                d.x -= 64.0 * dt
                if d.y > self.h + 40:
                    d.y = random.uniform(-60, -10)
                    d.x = random.uniform(0, self.w * 1.1)
                x1, y1 = int(d.x), int(d.y)
                x2, y2 = int(d.x - 5), int(d.y + d.length)
                c_mul = 0.65 * self.storm_intensity
                col = (int(255 * c_mul), int(242 * c_mul), int(215 * c_mul))
                cv2.line(fg_rain_layer, (x1, y1), (x2, y2), col, d.thickness, lineType=cv2.LINE_AA)
            cv2.add(composite_frame, fg_rain_layer, dst=composite_frame)

        # 2. Exactly 6 Pure Red Matte-Satin 3D Hearts (Foreground Layer)
        active_hearts = [h for h in self.heart_pool if h.active]
        if active_hearts:
            for h in active_hearts:
                h.age += dt
                life = h.age / h.max_age
                if life >= 1.0:
                    h.active = False
                    continue

                sway_x = math.sin(elapsed * 2.8 + h.sway_phase) * 28.0
                h.x += (h.vx + sway_x) * dt
                h.y += h.vy * (1.0 - life * 0.35) * dt
                h.z += h.vz * (1.0 - life * 0.5) * dt
                h.rot_y += h.rot_speed * dt

                if life < 0.16:
                    scale_factor = life / 0.16
                elif life > 0.55:
                    shrink_t = (life - 0.55) / 0.45
                    scale_factor = max(0.02, 1.0 - shrink_t * 0.72)
                else:
                    scale_factor = 1.0

                alpha = 1.0 if life <= 0.55 else max(0.0, 1.0 - (life - 0.55) / 0.45)
                size = h.max_size * scale_factor * h.z
                cos_rot = max(0.28, abs(math.cos(h.rot_y)))

                pts = self._heart_contour_unit.copy()
                pts[:, 0] = pts[:, 0] * size * cos_rot + h.x
                pts[:, 1] = pts[:, 1] * size + h.y
                poly = pts.astype(np.int32)

                x0, y0, bw, bh = cv2.boundingRect(poly)
                pad = 14
                rx1 = max(0, x0 - pad)
                ry1 = max(0, y0 - pad)
                rx2 = min(self.w, x0 + bw + pad)
                ry2 = min(self.h, y0 + bh + pad)
                if rx2 <= rx1 or ry2 <= ry1:
                    continue

                roi = composite_frame[ry1:ry2, rx1:rx2]
                heart_patch = roi.copy()

                local_poly = poly - np.array([rx1, ry1], dtype=np.int32)
                shadow_poly = local_poly + np.array([4, 6], dtype=np.int32)
                cv2.fillPoly(heart_patch, [shadow_poly], (18, 12, 55), lineType=cv2.LINE_AA)

                extrude_offset = int(max(2, 6 * (1.0 - cos_rot)))
                back_poly = local_poly + np.array([extrude_offset, 2], dtype=np.int32)
                dark_red = (18, 18, 130)
                cv2.fillPoly(heart_patch, [back_poly], dark_red, lineType=cv2.LINE_AA)

                cv2.fillPoly(heart_patch, [local_poly], h.base_bgr, lineType=cv2.LINE_AA)

                inner_pts = self._heart_contour_unit.copy()
                inner_pts[:, 0] = inner_pts[:, 0] * (size * 0.72 * cos_rot) + (h.x - rx1 - size * 0.08)
                inner_pts[:, 1] = inner_pts[:, 1] * (size * 0.72) + (h.y - ry1 - size * 0.08)
                satin_red = (72, 72, 244)
                cv2.fillPoly(heart_patch, [inner_pts.astype(np.int32)], satin_red, lineType=cv2.LINE_AA)

                hl_x = int((h.x - rx1) - size * 0.28 * cos_rot)
                hl_y = int((h.y - ry1) - size * 0.25)
                hl_rx = max(2, int(size * 0.14 * cos_rot))
                hl_ry = max(2, int(size * 0.08))
                cv2.ellipse(heart_patch, (hl_x, hl_y), (hl_rx, hl_ry), -28, 0, 360, (145, 145, 252), -1, lineType=cv2.LINE_AA)

                cv2.addWeighted(heart_patch, alpha, roi, 1.0 - alpha, 0, dst=roi)

        # 3. 3D Confetti Pieces (Foreground Layer)
        active_confetti = [p for p in self.confetti_pool if p.active]
        if active_confetti:
            for p in active_confetti:
                p.vy += 240.0 * dt
                wind_x = math.sin(elapsed * 2.8 + p.flip_phase) * 95.0
                p.x += (p.vx + wind_x) * dt
                p.y += p.vy * dt
                p.angle += p.spin * dt
                p.flip_phase += p.flip_speed * dt

                if p.y > self.h + 40:
                    p.active = False
                    continue

                flip_scale = max(0.22, abs(math.cos(p.flip_phase)))
                rect = ((p.x, p.y), (p.w, p.h * flip_scale), p.angle)
                box = cv2.boxPoints(rect).astype(np.int32)
                shaded = tuple(int(c * (0.65 + 0.35 * flip_scale)) for c in p.color_bgr)
                cv2.fillConvexPoly(composite_frame, box, shaded, lineType=cv2.LINE_AA)

        return composite_frame


# =============================================================================
# 4. TWO-HANDED GESTURE CLASSIFIER & STATE MACHINE
# =============================================================================
def _dist2d(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _is_finger_extended(lm, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    wrist = lm[0]
    return (
        _dist2d(lm[tip_idx], wrist) > _dist2d(lm[pip_idx], wrist) * 1.12
        and _dist2d(lm[tip_idx], wrist) > _dist2d(lm[mcp_idx], wrist) * 1.18
    )


def _is_finger_curled(lm, tip_idx: int, pip_idx: int) -> bool:
    wrist = lm[0]
    return _dist2d(lm[tip_idx], wrist) < _dist2d(lm[pip_idx], wrist) * 1.05


def classify_single_hand(lm) -> str:
    index_ext = _is_finger_extended(lm, 8, 6, 5)
    middle_ext = _is_finger_extended(lm, 12, 10, 9)
    ring_ext = _is_finger_extended(lm, 16, 14, 13)
    pinky_ext = _is_finger_extended(lm, 20, 18, 17)

    index_curl = _is_finger_curled(lm, 8, 6)
    middle_curl = _is_finger_curled(lm, 12, 10)
    ring_curl = _is_finger_curled(lm, 16, 14)
    pinky_curl = _is_finger_curled(lm, 20, 18)

    # Peace sign ✌🏻
    if index_ext and middle_ext and ring_curl and pinky_curl:
        return "peace"

    # Love / Rock gesture 🤟🏻
    thumb_out = _dist2d(lm[4], lm[5]) > _dist2d(lm[3], lm[5]) * 1.05
    if index_ext and pinky_ext and middle_curl and ring_curl and thumb_out:
        return "rock_love"

    # Thumbs down 👎🏻
    thumb_down = (
        lm[4].y > lm[3].y + 0.03
        and lm[4].y > lm[2].y + 0.05
        and lm[4].y > lm[5].y + 0.02
    )
    if thumb_down and index_curl and middle_curl and ring_curl and pinky_curl:
        return "thumbs_down"

    return "other"


def detect_two_handed_gesture(hand_a, hand_b) -> Optional[str]:
    # Check 🫶🏻 Heart Hands first
    index_tip_dist = _dist2d(hand_a[8], hand_b[8])
    thumb_tip_dist = _dist2d(hand_a[4], hand_b[4])
    wrist_dist = _dist2d(hand_a[0], hand_b[0])
    avg_finger_len = (_dist2d(hand_a[0], hand_a[9]) + _dist2d(hand_b[0], hand_b[9])) * 0.5

    tips_close = index_tip_dist < avg_finger_len * 0.68 and thumb_tip_dist < avg_finger_len * 0.72
    index_above_thumb = ((hand_a[8].y + hand_b[8].y) * 0.5) < ((hand_a[4].y + hand_b[4].y) * 0.5) - 0.02
    wrists_separated = wrist_dist > index_tip_dist * 0.85

    if tips_close and index_above_thumb and wrists_separated:
        return "heart_hands"

    ga = classify_single_hand(hand_a)
    gb = classify_single_hand(hand_b)

    if ga == "thumbs_down" and gb == "thumbs_down":
        return "thumbs_down"
    if ga == "rock_love" and gb == "rock_love":
        return "rock_love"
    if ga == "peace" and gb == "peace":
        return "peace_sign"

    return None


class GestureStateMachine:
    HOLD_TO_TRIGGER_SEC = 0.36
    COOLDOWN_SEC = 0.85
    GRACE_PERIOD_SEC = 0.45

    def __init__(self, vfx: DualLayerVFXEngine):
        self.vfx = vfx
        self.candidate_gesture: Optional[str] = None
        self.candidate_start: float = 0.0
        self.active_reaction: Optional[str] = None
        self.is_gesture_held: bool = False
        self.last_trigger_time: float = 0.0
        self.gesture_lost_time: float = 0.0
        self.hold_progress: float = 0.0

    def update(
        self,
        detected_gesture: Optional[str],
        both_hands: bool,
        hands_center_norm: Tuple[float, float],
        now: float,
    ) -> None:
        if not both_hands or not detected_gesture:
            self.candidate_gesture = None
            self.candidate_start = 0.0
            self.hold_progress = 0.0

            if self.active_reaction is not None:
                if self.gesture_lost_time == 0.0:
                    self.gesture_lost_time = now
                elif (now - self.gesture_lost_time) > self.GRACE_PERIOD_SEC:
                    self.active_reaction = None
                    self.is_gesture_held = False
                    self.vfx.stop_looping_effects()
                    self.gesture_lost_time = 0.0
            return

        self.gesture_lost_time = 0.0

        # Anti-retrigger while still holding the active gesture
        if self.active_reaction == detected_gesture and self.is_gesture_held:
            self.hold_progress = 1.0
            return

        if (now - self.last_trigger_time) < self.COOLDOWN_SEC:
            return

        if self.candidate_gesture != detected_gesture:
            self.candidate_gesture = detected_gesture
            self.candidate_start = now
            self.hold_progress = 0.0
            return

        elapsed_hold = now - self.candidate_start
        self.hold_progress = min(1.0, elapsed_hold / self.HOLD_TO_TRIGGER_SEC)

        if self.hold_progress >= 1.0:
            if self.active_reaction and self.active_reaction != detected_gesture:
                self.vfx.stop_looping_effects()

            self.active_reaction = detected_gesture
            self.is_gesture_held = True
            self.last_trigger_time = now
            self.candidate_gesture = None
            self.candidate_start = 0.0

            if detected_gesture == "thumbs_down":
                self.vfx.trigger_storm()
            elif detected_gesture == "heart_hands":
                self.vfx.spawn_six_red_hearts(hands_center_norm[0], hands_center_norm[1])
            elif detected_gesture == "rock_love":
                self.vfx.start_strobe()
            elif detected_gesture == "peace_sign":
                self.vfx.launch_confetti()

    def reset(self) -> None:
        self.candidate_gesture = None
        self.candidate_start = 0.0
        self.active_reaction = None
        self.is_gesture_held = False
        self.gesture_lost_time = 0.0
        self.hold_progress = 0.0
        self.vfx.reset_all()


# =============================================================================
# 5. ASYNC MEDIAPIPE AI WORKER (DEDICATED BACKGROUND THREAD FOR HIGH FPS)
# =============================================================================
class AsyncMediaPipeWorker:
    """
    Runs HandLandmarker and ImageSegmenter in a dedicated worker thread on
    downscaled 480x270 frames so the main camera & VFX loop never stalls.
    """

    def __init__(self, hand_model_path: str, seg_model_path: str):
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.60,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self.hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opts)

        seg_opts = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=seg_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self.image_segmenter = mp_vision.ImageSegmenter.create_from_options(seg_opts)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending_rgb: Optional[np.ndarray] = None
        self._pending_ts_ms: int = 0
        self._need_segmentation: bool = False
        self._running: bool = True

        self._latest_hands = []
        self._latest_handedness = []
        self._latest_mask: Optional[np.ndarray] = None
        self._prev_mask_f: Optional[np.ndarray] = None

        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def submit_frame(self, bgr_frame: np.ndarray, ts_ms: int, need_segmentation: bool) -> None:
        # Downscale to 384x216 for ultra-fast, flicker-free AI inference
        small_bgr = cv2.resize(bgr_frame, (384, 216), interpolation=cv2.INTER_LINEAR)
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        with self._cond:
            self._pending_rgb = small_rgb
            self._pending_ts_ms = ts_ms
            self._need_segmentation = need_segmentation
            self._cond.notify()

    def get_latest_results(self):
        with self._lock:
            return self._latest_hands, self._latest_handedness, self._latest_mask

    def _worker_loop(self) -> None:
        last_ts = -1
        while self._running:
            with self._cond:
                while self._running and (self._pending_rgb is None or self._pending_ts_ms <= last_ts):
                    self._cond.wait(timeout=0.05)
                if not self._running:
                    break
                rgb = self._pending_rgb
                ts_ms = self._pending_ts_ms
                need_seg = self._need_segmentation
                self._pending_rgb = None
                last_ts = ts_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            hand_res = self.hand_landmarker.detect_for_video(mp_image, ts_ms)
            hands = hand_res.hand_landmarks if hand_res.hand_landmarks else []
            handedness = hand_res.handedness if hand_res.handedness else []

            mask_u8 = None
            if need_seg:
                seg_res = self.image_segmenter.segment_for_video(mp_image, ts_ms)
                if seg_res.confidence_masks:
                    raw_mask = seg_res.confidence_masks[0].numpy_view()
                    if raw_mask.ndim == 3:
                        raw_mask = raw_mask[:, :, 0]
                    blurred = cv2.GaussianBlur(raw_mask, (7, 7), 0)
                    # Temporal EMA smoothing prevents edge jitter / flickering
                    if self._prev_mask_f is None or self._prev_mask_f.shape != blurred.shape:
                        self._prev_mask_f = blurred.copy()
                    else:
                        cv2.addWeighted(blurred, 0.65, self._prev_mask_f, 0.35, 0.0, dst=self._prev_mask_f)
                    mask_u8 = np.clip(self._prev_mask_f * 255.0, 0, 255).astype(np.uint8)

            with self._lock:
                self._latest_hands = hands
                self._latest_handedness = handedness
                if mask_u8 is not None:
                    self._latest_mask = mask_u8

    def close(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        self.hand_landmarker.close()
        self.image_segmenter.close()


# =============================================================================
# 6. HUD OVERLAY & HAND SKELETON RENDERING
# =============================================================================
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

GESTURE_LABELS = {
    None: "Menunggu Gestur...",
    "thumbs_down": "[THUMBS DOWN] Full-Screen Storm",
    "heart_hands": "[HEART HANDS] 6x Pure Red Hearts",
    "rock_love": "[LOVE / ROCK] Concert Strobe",
    "peace_sign": "[PEACE SIGN] 3D Confetti Party",
}


def draw_hand_skeleton(frame: np.ndarray, multi_landmarks, multi_handedness) -> None:
    h, w = frame.shape[:2]
    for idx, lm_list in enumerate(multi_landmarks):
        label = "Right"
        if multi_handedness and idx < len(multi_handedness) and multi_handedness[idx]:
            label = multi_handedness[idx][0].category_name
        color = (248, 189, 56) if label == "Left" else (182, 114, 244)

        for i, j in HAND_CONNECTIONS:
            p1 = (int(lm_list[i].x * w), int(lm_list[i].y * h))
            p2 = (int(lm_list[j].x * w), int(lm_list[j].y * h))
            cv2.line(frame, p1, p2, color, 2, lineType=cv2.LINE_AA)

        for p_idx, pt in enumerate(lm_list):
            cx, cy = int(pt.x * w), int(pt.y * h)
            r = 5 if p_idx in (4, 8) else 3
            col = (255, 255, 255) if p_idx in (4, 8) else color
            cv2.circle(frame, (cx, cy), r, col, -1, lineType=cv2.LINE_AA)


def draw_futuristic_hud(
    frame: np.ndarray,
    fps: float,
    left_ok: bool,
    right_ok: bool,
    active_gesture: Optional[str],
    hold_progress: float,
    show_hud: bool,
    toast_text: str,
) -> None:
    h, w = frame.shape[:2]

    # Corner reticles
    rc = (248, 189, 56)
    cl = 22
    cv2.line(frame, (14, 14), (14 + cl, 14), rc, 2)
    cv2.line(frame, (14, 14), (14, 14 + cl), rc, 2)
    cv2.line(frame, (w - 14, 14), (w - 14 - cl, 14), rc, 2)
    cv2.line(frame, (w - 14, 14), (w - 14, 14 + cl), rc, 2)
    cv2.line(frame, (14, h - 14), (14 + cl, h - 14), rc, 2)
    cv2.line(frame, (14, h - 14), (14, h - 14 - cl), rc, 2)
    cv2.line(frame, (w - 14, h - 14), (w - 14 - cl, h - 14), rc, 2)
    cv2.line(frame, (w - 14, h - 14), (w - 14, h - 14 - cl), rc, 2)

    if not show_hud:
        return

    # Top-left status bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (22, 22), (430, 92), (15, 20, 32), -1)
    cv2.rectangle(overlay, (w - 435, 22), (w - 22, 92), (15, 20, 32), -1)
    cv2.rectangle(overlay, (22, h - 56), (w - 22, h - 20), (15, 20, 32), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, dst=frame)

    cv2.putText(
        frame,
        "3D GESTURE REACTION CAMERA",
        (36, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.circle(frame, (42, 72), 5, (128, 222, 74), -1)
    cv2.putText(
        frame,
        f"LIVE AI  |  {fps:4.1f} FPS",
        (56, 77),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )

    # Top-right hand & gesture indicators
    l_col = (248, 189, 56) if left_ok else (100, 116, 139)
    r_col = (182, 114, 244) if right_ok else (100, 116, 139)
    cv2.putText(frame, f"KIRI: {'OK' if left_ok else '--'}", (w - 418, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, l_col, 2, cv2.LINE_AA)
    cv2.putText(frame, f"KANAN: {'OK' if right_ok else '--'}", (w - 295, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, r_col, 2, cv2.LINE_AA)

    label = GESTURE_LABELS.get(active_gesture, "Menunggu Gestur...")
    g_col = (248, 189, 56) if active_gesture else (226, 232, 240)
    cv2.putText(frame, label, (w - 418, 77), cv2.FONT_HERSHEY_SIMPLEX, 0.48, g_col, 1, cv2.LINE_AA)

    if hold_progress > 0.01:
        bar_w = int(395 * hold_progress)
        cv2.rectangle(frame, (w - 435, 92), (w - 435 + bar_w, 96), (248, 189, 56), -1)

    # Bottom controls legend
    controls_txt = (
        "Gestur: Thumbs Down | Heart Hands | Love/Rock | Peace   ||   "
        "[S] Screenshot   [H] Toggle HUD   [R] Reset   [F] Fullscreen   [Q] Keluar"
    )
    cv2.putText(
        frame,
        controls_txt,
        (36, h - 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )

    if toast_text:
        cv2.putText(
            frame,
            toast_text,
            (w // 2 - 140, h - 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (128, 222, 74),
            2,
            cv2.LINE_AA,
        )


# =============================================================================
# 7. MAIN APPLICATION LOOP
# =============================================================================
def main() -> None:
    ensure_models_downloaded()

    # Use default Windows Media Foundation backend first (prevents CAP_DSHOW exposure flicker)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[ERROR] Gagal membuka webcam. Pastikan kamera terhubung dan tidak dipakai aplikasi lain.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, test_frame = cap.read()
    if not ret:
        print("[ERROR] Gagal membaca frame awal dari kamera.")
        sys.exit(1)

    fh, fw = test_frame.shape[:2]
    vfx = DualLayerVFXEngine(fw, fh)
    state_machine = GestureStateMachine(vfx)
    ai_worker = AsyncMediaPipeWorker(HAND_MODEL_PATH, SEG_MODEL_PATH)

    win_name = "3D Gesture Reaction Camera (Python)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, fw, fh)

    show_hud = True
    is_fullscreen = False
    head_norm_x = 0.5
    toast_text = ""
    toast_until = 0.0

    start_time = time.perf_counter()
    prev_time = start_time
    fps_smooth = 60.0

    print("[READY] Aplikasi berjalan! Tekan [Q] atau [ESC] untuk keluar.")

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                continue

            # Mirror flip for natural selfie experience
            frame = cv2.flip(raw_frame, 1)
            h, w = frame.shape[:2]
            vfx.resize(w, h)

            now = time.perf_counter()
            dt = min(now - prev_time, 0.05)
            prev_time = now
            elapsed = now - start_time
            if dt > 0:
                fps_smooth = fps_smooth * 0.90 + (1.0 / dt) * 0.10

            ts_ms = int(elapsed * 1000.0)
            need_seg = vfx.is_background_effect_active()

            # Submit frame asynchronously to background AI thread (always keep mask warm)
            ai_worker.submit_frame(frame, ts_ms, True)
            multi_landmarks, multi_handedness, seg_mask_small = ai_worker.get_latest_results()

            # Evaluate two-handed gestures
            left_ok = False
            right_ok = False
            for idx, _ in enumerate(multi_landmarks):
                if multi_handedness and idx < len(multi_handedness) and multi_handedness[idx]:
                    lbl = multi_handedness[idx][0].category_name
                    if lbl == "Left":
                        left_ok = True
                    elif lbl == "Right":
                        right_ok = True
            if len(multi_landmarks) >= 2 and (not left_ok or not right_ok):
                left_ok = True
                right_ok = True

            if len(multi_landmarks) >= 2:
                h0, h1 = multi_landmarks[0], multi_landmarks[1]
                cx_norm = (h0[9].x + h1[9].x) * 0.5
                cy_norm = (h0[9].y + h1[9].y) * 0.5
                head_norm_x += (cx_norm - head_norm_x) * 0.14
                detected = detect_two_handed_gesture(h0, h1)
                state_machine.update(detected, True, (cx_norm, cy_norm), now)
            else:
                state_machine.update(None, False, (0.5, 0.5), now)

            # Fast Multi-Layer Compositing:
            # 1-3: Background darkening + Strobe + Storm Clouds + Back Rain
            if need_seg:
                bg_layer = frame.copy()
                bg_layer = vfx.update_and_render_background(bg_layer, dt, elapsed, head_norm_x)

                # 4: Composite unfiltered natural person foreground using alpha mask
                if seg_mask_small is not None:
                    mask_full = cv2.resize(seg_mask_small, (w, h), interpolation=cv2.INTER_LINEAR)
                    m = mask_full[:, :, None].astype(np.uint16)
                    inv_m = 255 - m
                    composited = ((frame.astype(np.uint16) * m + bg_layer.astype(np.uint16) * inv_m) >> 8).astype(np.uint8)
                else:
                    composited = bg_layer
            else:
                composited = frame

            # 5: Foreground VFX (6 Pure Red Hearts, Confetti, Front Rain Drops)
            composited = vfx.update_and_render_foreground(composited, dt, elapsed)

            # 6: Hand landmarks & HUD
            if show_hud and multi_landmarks:
                draw_hand_skeleton(composited, multi_landmarks, multi_handedness)

            active_toast = toast_text if now < toast_until else ""
            draw_futuristic_hud(
                composited,
                fps_smooth,
                left_ok,
                right_ok,
                state_machine.active_reaction,
                state_machine.hold_progress,
                show_hud,
                active_toast,
            )

            cv2.imshow(win_name, composited)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                out_name = f"3d-gesture-reaction-{int(time.time())}.png"
                cv2.imwrite(out_name, composited)
                toast_text = f"Screenshot disimpan: {out_name}"
                toast_until = now + 2.5
                print(f"[SAVED] {out_name}")
            elif key in (ord("h"), ord("H")):
                show_hud = not show_hud
            elif key in (ord("r"), ord("R")):
                state_machine.reset()
                toast_text = "Semua efek visual di-reset"
                toast_until = now + 2.0
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, prop)

    finally:
        ai_worker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
