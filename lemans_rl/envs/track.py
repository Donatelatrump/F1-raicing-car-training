"""Le Mans/F1 style track geometry extracted from the background asphalt centerline.

Replace: lemans_rl/envs/track.py

This file defines the physical/mathematical circuit used by the RL environment.
It is NOT an image background. The model uses this centerline + width for:
- collisions
- sensors/raycast
- progress calculation
- brake plan / target speed
- start position

The anchor points below follow the geometry from the provided top-down track
reference: long diagonal main straight, top chicanes/kinks, large right sweeper,
right-side descent, lower-right S/hairpin, bottom flowing section, lower-left
technical area, left sweeper and return to the main straight.
"""

import math
import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .constants import (
    TRACK_WIDTH_M,
    REAL_TRACK_LENGTH_M,
    SENSOR_RANGE_M,
    RAYCAST_STEP_M,
    MAX_TARGET_SPEED_MPS,
    MIN_TARGET_SPEED_MPS,
    BRAKE_PLAN_LOOKAHEAD_M,
    BRAKE_SAFETY_MARGIN_M,
    CURVE_DETECTION_THRESHOLD,
    EFFECTIVE_BRAKE_MPS2,
)


@dataclass(frozen=True)
class SpeedPlan:
    target_speed_mps: float
    curve_speed_mps: float
    curve_ahead: float
    distance_to_curve_m: float
    braking_distance_m: float
    in_brake_zone: bool


class LeMansTrack:
    """Closed circuit generated from editable centerline anchors.

    Important coordinate convention:
    - The anchors are in an artist/map coordinate space similar to the plot.
    - The code centers/scales them so the final arc length is either:
      * REAL_TRACK_LENGTH_M by default, or
      * LEMANS_SHORT_TRACK_LENGTH_M when LEMANS_SHORT_TRACK=1.
    - This means the same shape can be used as long or short track.
    """

    # ------------------------------------------------------------------
    # 1) EDITABLE GEOMETRY: anchor points from the reference image/map.
    # ------------------------------------------------------------------
    # These points are the centerline, ordered clockwise from start/finish.
    # You can tune the shape by moving these points. More points = more control.
    # Units here are arbitrary map units; they are scaled to meters later.
    BASE_ANCHORS = np.array([
        # V12.7: centro de pista extraído del esqueleto del asfalto de la imagen.
        # Estas coordenadas son píxeles del fondo assets/tracks/lemans_f1_bg.png.
        # La física usa exactamente esta línea central, por eso el overlay debe caer
        # sobre el centro del asfalto sin depender de una caja aproximada.
        [563.000, 287.000],
        [512.936, 310.064],
        [460.337, 334.663],
        [407.630, 359.000],
        [354.782, 383.000],
        [302.247, 407.753],
        [249.941, 433.059],
        [199.685, 463.315],
        [158.358, 506.642],
        [157.000, 563.069],
        [201.548, 601.548],
        [255.450, 623.000],
        [313.268, 635.000],
        [373.986, 640.000],
        [405.000, 678.803],
        [441.996, 720.996],
        [489.666, 754.666],
        [517.093, 806.093],
        [572.036, 818.964],
        [618.777, 780.223],
        [669.047, 750.000],
        [726.026, 760.026],
        [779.712, 782.000],
        [840.596, 783.404],
        [900.225, 775.775],
        [958.096, 763.904],
        [1015.540, 751.000],
        [1073.253, 738.747],
        [1130.831, 726.169],
        [1188.993, 715.000],
        [1246.811, 703.000],
        [1276.777, 666.777],
        [1220.663, 650.663],
        [1230.936, 601.064],
        [1285.585, 581.415],
        [1332.000, 543.710],
        [1366.704, 495.296],
        [1399.000, 445.885],
        [1431.000, 396.351],
        [1463.129, 346.871],
        [1495.506, 297.494],
        [1527.176, 247.824],
        [1544.000, 192.004],
        [1529.182, 136.182],
        [1483.269, 98.269],
        [1428.048, 80.000],
        [1368.573, 72.000],
        [1307.027, 69.000],
        [1245.067, 71.000],
        [1191.863, 94.137],
        [1143.373, 71.000],
        [1100.011, 108.000],
        [1043.850, 124.000],
        [987.689, 140.000],
        [931.113, 155.000],
        [875.259, 171.741],
        [822.105, 195.000],
        [775.404, 222.404],
        [734.381, 188.000],
        [692.847, 228.000],
        [640.000, 252.000],
        [692.847, 228.000],
        [734.381, 188.000],
        [775.404, 222.404],
        [822.105, 195.000],
        [875.259, 171.741],
        [931.113, 155.000],
        [987.689, 140.000],
        [1043.850, 124.000],
        [1100.011, 108.000],
        [1143.373, 71.000],
        [1191.863, 94.137],
        [1245.067, 71.000],
        [1307.027, 69.000],
        [1368.573, 72.000],
        [1428.048, 80.000],
        [1483.269, 98.269],
        [1529.182, 136.182],
        [1544.000, 192.004],
        [1527.176, 247.824],
        [1495.506, 297.494],
        [1463.129, 346.871],
        [1431.000, 396.351],
        [1399.000, 445.885],
        [1366.704, 495.296],
        [1332.000, 543.710],
        [1285.585, 581.415],
        [1230.936, 601.064],
        [1220.663, 650.663],
        [1276.777, 666.777],
        [1246.811, 703.000],
        [1188.993, 715.000],
        [1130.831, 726.169],
        [1073.253, 738.747],
        [1015.540, 751.000],
        [958.096, 763.904],
        [900.225, 775.775],
        [840.596, 783.404],
        [779.712, 782.000],
        [726.026, 760.026],
        [669.047, 750.000],
        [618.777, 780.223],
        [572.036, 818.964],
        [517.093, 806.093],
        [489.666, 754.666],
        [441.996, 720.996],
        [405.000, 678.803],
        [373.986, 640.000],
        [313.268, 635.000],
        [255.450, 623.000],
        [201.548, 601.548],
        [157.000, 563.069],
        [158.358, 506.642],
        [199.685, 463.315],
        [249.941, 433.059],
        [302.247, 407.753],
        [354.782, 383.000],
        [407.630, 359.000],
        [460.337, 334.663],
        [512.936, 310.064],
    ], dtype=np.float64)

    def __init__(self, width_m: float = TRACK_WIDTH_M):
        self.width_m = float(width_m)
        self.half_width_m = self.width_m / 2.0

        target_length_m = float(REAL_TRACK_LENGTH_M)
        if os.environ.get("LEMANS_SHORT_TRACK", "0") == "1":
            target_length_m = float(os.environ.get("LEMANS_SHORT_TRACK_LENGTH_M", "3000"))

        self._build_track(target_length_m)

    # ------------------------------------------------------------------
    # Build/smoothing/resampling
    # ------------------------------------------------------------------
    def _build_track(self, target_length_m: float):
        anchors = self.BASE_ANCHORS.copy()
        anchors = self._normalize_orientation(anchors)

        # Smooth by periodic Catmull-Rom, then resample uniformly by distance.
        dense = self._catmull_rom_closed(anchors, samples_per_segment=6)
        dense = self._remove_duplicate_near_points(dense, min_dist=1e-6)

        # Scale to desired real length.
        # IMPORTANT for V12.7 background alignment:
        # keep the exact affine transform between the original image-pixel
        # coordinates of BASE_ANCHORS and the final world/meters coordinates.
        # The watch renderer can then map world -> image pixels exactly instead
        # of trying to align with an approximate bounding rectangle.
        raw_source = dense.copy()
        raw_len = self._polyline_length_closed(raw_source)
        scale = float(target_length_m) / max(raw_len, 1e-9)
        source_min_xy = raw_source.min(axis=0)
        source_offset_world = np.array([120.0, 120.0], dtype=np.float64) - source_min_xy * scale

        self.source_image_size_px = np.array([1672.0, 941.0], dtype=np.float64)
        self.source_to_world_scale = float(scale)
        self.source_to_world_offset = source_offset_world.astype(np.float64)
        self.source_px_per_m = 1.0 / max(float(scale), 1e-9)

        dense = raw_source * self.source_to_world_scale + self.source_to_world_offset

        # Uniform points every ~6 meters; enough for stable progress/raycast.
        step_m = 6.0
        n_points = max(480, int(target_length_m / step_m))
        self.points = self._resample_closed(dense, n_points)
        self.length_m = self._polyline_length_closed(self.points)

        # Cumulative distance at each point.
        nxt = np.roll(self.points, -1, axis=0)
        seg = nxt - self.points
        self.seg_lengths = np.linalg.norm(seg, axis=1)
        self.seg_lengths = np.maximum(self.seg_lengths, 1e-9)
        self.cum_lengths = np.concatenate([[0.0], np.cumsum(self.seg_lengths)])
        self.length_m = float(self.cum_lengths[-1])

        # Tangents/normals.
        self.seg_dirs = seg / self.seg_lengths[:, None]
        self.seg_angles = np.arctan2(self.seg_dirs[:, 1], self.seg_dirs[:, 0])
        self.normals = np.stack([-self.seg_dirs[:, 1], self.seg_dirs[:, 0]], axis=1)

        # For rendering/collision approximation: one quad per segment.
        self.road_polygons = self._make_road_polygons()

        # Start in the same visual area as the reference: main straight after left sector.
        self.start_progress_m = 0.0
        self.start_pos = self.point_at_progress_m(self.start_progress_m)
        self.start_angle = self.tangent_at_progress_m(self.start_progress_m)

        # Tiles for progress anti-stall logic.
        self.tile_length_m = 42.0
        self.num_tiles = max(1, int(self.length_m / self.tile_length_m))

    @staticmethod
    def _normalize_orientation(points: np.ndarray) -> np.ndarray:
        # Keep y-down map style; no rotation. Only ensure ndarray shape.
        return np.asarray(points, dtype=np.float64).reshape(-1, 2)

    @staticmethod
    def _remove_duplicate_near_points(points: np.ndarray, min_dist: float = 1e-6) -> np.ndarray:
        out = [points[0]]
        for p in points[1:]:
            if np.linalg.norm(p - out[-1]) > min_dist:
                out.append(p)
        if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= min_dist:
            out.pop()
        return np.asarray(out, dtype=np.float64)

    @staticmethod
    def _catmull_rom_closed(points: np.ndarray, samples_per_segment: int = 16) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        n = len(pts)
        result = []
        for i in range(n):
            p0 = pts[(i - 1) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
            for j in range(samples_per_segment):
                t = j / float(samples_per_segment)
                t2 = t * t
                t3 = t2 * t
                # Standard Catmull-Rom spline, tension 0.5.
                p = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                result.append(p)
        return np.asarray(result, dtype=np.float64)

    @staticmethod
    def _polyline_length_closed(points: np.ndarray) -> float:
        nxt = np.roll(points, -1, axis=0)
        return float(np.linalg.norm(nxt - points, axis=1).sum())

    def _resample_closed(self, points: np.ndarray, n_points: int) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        nxt = np.roll(pts, -1, axis=0)
        seg = nxt - pts
        seg_len = np.linalg.norm(seg, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        total = float(cum[-1])
        targets = np.linspace(0.0, total, n_points, endpoint=False)
        out = []
        for d in targets:
            idx = int(np.searchsorted(cum, d, side="right") - 1)
            idx = max(0, min(idx, len(pts) - 1))
            local = (d - cum[idx]) / max(seg_len[idx], 1e-9)
            out.append(pts[idx] + seg[idx] * local)
        return np.asarray(out, dtype=np.float64)

    def _make_road_polygons(self):
        polys = []
        pts = self.points
        n = len(pts)
        half = self.half_width_m
        # Use averaged vertex normals for smoother quads.
        vertex_normals = []
        for i in range(n):
            n0 = self.normals[(i - 1) % n]
            n1 = self.normals[i]
            v = n0 + n1
            norm = np.linalg.norm(v)
            if norm < 1e-9:
                v = n1
            else:
                v = v / norm
            vertex_normals.append(v)
        vertex_normals = np.asarray(vertex_normals)
        for i in range(n):
            j = (i + 1) % n
            p0 = pts[i]
            p1 = pts[j]
            n0 = vertex_normals[i]
            n1 = vertex_normals[j]
            polys.append(np.array([
                p0 + n0 * half,
                p1 + n1 * half,
                p1 - n1 * half,
                p0 - n0 * half,
            ], dtype=np.float64))
        return polys

    # ------------------------------------------------------------------
    # Progress / closest point
    # ------------------------------------------------------------------
    def _progress_to_index_frac(self, progress_m: float) -> Tuple[int, float]:
        d = float(progress_m) % self.length_m
        idx = int(np.searchsorted(self.cum_lengths, d, side="right") - 1)
        idx = max(0, min(idx, len(self.points) - 1))
        frac = (d - self.cum_lengths[idx]) / max(self.seg_lengths[idx], 1e-9)
        return idx, float(np.clip(frac, 0.0, 1.0))

    def point_at_progress_m(self, progress_m: float) -> np.ndarray:
        idx, frac = self._progress_to_index_frac(progress_m)
        p0 = self.points[idx]
        p1 = self.points[(idx + 1) % len(self.points)]
        return p0 + (p1 - p0) * frac

    def tangent_at_progress_m(self, progress_m: float) -> float:
        idx, _ = self._progress_to_index_frac(progress_m)
        return float(self.seg_angles[idx])

    def _closest_on_segment(self, p: np.ndarray, idx: int):
        a = self.points[idx]
        b = self.points[(idx + 1) % len(self.points)]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-12:
            t = 0.0
            q = a
        else:
            t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
            q = a + ab * t
        progress = self.cum_lengths[idx] + self.seg_lengths[idx] * t
        return q, progress, idx

    def closest(self, p):
        p = np.asarray(p, dtype=np.float64)
        # Vectorized distance to all segments using point samples first.
        # Then refine around nearest point's neighboring segments.
        d2_pts = np.sum((self.points - p) ** 2, axis=1)
        base = int(np.argmin(d2_pts))
        candidates = [(base + k) % len(self.points) for k in range(-4, 5)]
        best = None
        for idx in candidates:
            q, progress, seg_idx = self._closest_on_segment(p, idx)
            dist2 = float(np.sum((p - q) ** 2))
            if best is None or dist2 < best[0]:
                best = (dist2, q, progress, seg_idx)
        _, q, progress, seg_idx = best
        tangent = float(self.seg_angles[seg_idx])
        center_dist = float(np.linalg.norm(p - q))
        signed = self._signed_center_distance(p, q, seg_idx)
        return q, center_dist, signed, tangent, seg_idx

    def closest_window(self, p, center_progress_m: float, window_m: float = 500.0):
        """Closest point near a progress window, vectorized for fast sensors.

        V12.7 performance note:
        The old version looped over hundreds of segments in Python for every
        sensor sample. With 7 sensors x many ray steps, that was the main reason
        the watch dropped to ~2 FPS. This version evaluates the local candidate
        segments using NumPy arrays in one shot.
        """
        p = np.asarray(p, dtype=np.float64)
        n = len(self.points)
        center_progress_m = float(center_progress_m) % self.length_m
        approx_idx, _ = self._progress_to_index_frac(center_progress_m)

        mean_seg = self.length_m / max(n, 1)
        radius = int(max(6, math.ceil(float(window_m) / max(mean_seg, 1e-9))))
        offsets = np.arange(-radius, radius + 1, dtype=np.int64)
        idxs = (approx_idx + offsets) % n

        a = self.points[idxs]
        b = self.points[(idxs + 1) % n]
        ab = b - a
        denom = np.einsum("ij,ij->i", ab, ab)
        denom = np.maximum(denom, 1e-12)
        ap = p[None, :] - a
        t = np.einsum("ij,ij->i", ap, ab) / denom
        t = np.clip(t, 0.0, 1.0)
        q_all = a + ab * t[:, None]
        diff = p[None, :] - q_all
        d2 = np.einsum("ij,ij->i", diff, diff)
        best_i = int(np.argmin(d2))

        seg_idx = int(idxs[best_i])
        q = q_all[best_i]
        tangent = float(self.seg_angles[seg_idx])
        center_dist = float(math.sqrt(float(d2[best_i])))
        signed = self._signed_center_distance(p, q, seg_idx)
        return q, center_dist, signed, tangent, seg_idx

    def _signed_center_distance(self, p, closest_point, seg_idx: int) -> float:
        n = self.normals[seg_idx]
        return float(np.dot(np.asarray(p) - closest_point, n))

    def sequential_progress_delta(
        self,
        p,
        previous_progress_m: float,
        window_m: float = 520.0,
        max_step_m: float = 12.0,
    ):
        q, center_dist, _signed, tangent, seg_idx = self.closest_window(
            p,
            previous_progress_m,
            window_m=window_m,
        )
        current_progress = float(self.cum_lengths[seg_idx])
        # Add local fraction along segment by reprojecting.
        a = self.points[seg_idx]
        b = self.points[(seg_idx + 1) % len(self.points)]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom > 1e-12:
            t = float(np.clip(np.dot(q - a, ab) / denom, 0.0, 1.0))
            current_progress += self.seg_lengths[seg_idx] * t

        prev = float(previous_progress_m) % self.length_m
        raw_delta = current_progress - prev
        if raw_delta < -self.length_m * 0.5:
            raw_delta += self.length_m
        elif raw_delta > self.length_m * 0.5:
            raw_delta -= self.length_m

        # No reverse progress reward; limit forward jump for anti-teleport stability.
        delta = float(np.clip(raw_delta, 0.0, max_step_m))
        new_progress = (prev + delta) % self.length_m
        return new_progress, delta, center_dist, tangent, seg_idx

    def tile_index_at_progress_m(self, progress_m: float) -> int:
        return int((float(progress_m) % self.length_m) / self.length_m * self.num_tiles) % self.num_tiles

    # ------------------------------------------------------------------
    # Track bounds / sensors
    # ------------------------------------------------------------------
    def is_on_track(self, p) -> bool:
        _, center_dist, _, _, _ = self.closest(p)
        return bool(center_dist <= self.half_width_m)

    def is_on_track_local(self, p, progress_m: float, window_m: float = 320.0) -> bool:
        _, center_dist, _, _, _ = self.closest_window(p, progress_m, window_m=window_m)
        return bool(center_dist <= self.half_width_m)

    def ray_distance_to_wall_local(self, pos, angle: float, center_progress_m: float = 0.0) -> float:
        """Fast approximate raycast against the centerline-width track.

        V12.7: The old raycast used a huge 900m local search window for every
        small step. That is accurate but extremely slow with the image-extracted
        geometry. For the watch/viewer, a smaller local window + binary refinement
        is visually and behaviorally good enough and much faster.

        Tune if needed from PowerShell:
          $env:LEMANS_RAYCAST_FAST_STEP_M="5.0"     # more FPS, less precision
          $env:LEMANS_RAYCAST_WINDOW_M="360"       # larger if sensors fail in hairpins
        """
        pos = np.asarray(pos, dtype=np.float64)
        direction = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
        max_range = float(SENSOR_RANGE_M)
        step = max(float(os.environ.get("LEMANS_RAYCAST_FAST_STEP_M", "4.0")), float(RAYCAST_STEP_M), 1.0)
        window_m = max(float(os.environ.get("LEMANS_RAYCAST_WINDOW_M", "320.0")), max_range * 1.7)

        prev_d = 0.0
        d = 0.0
        while d <= max_range:
            p = pos + direction * d
            if not self.is_on_track_local(p, center_progress_m, window_m=window_m):
                # Refine between previous inside point and current outside point.
                lo = prev_d
                hi = d
                for _ in range(4):
                    mid = 0.5 * (lo + hi)
                    mp = pos + direction * mid
                    if self.is_on_track_local(mp, center_progress_m, window_m=window_m):
                        lo = mid
                    else:
                        hi = mid
                return float(max(0.0, hi))
            prev_d = d
            d += step
        return max_range

    # ------------------------------------------------------------------
    # Curvature / brake planning
    # ------------------------------------------------------------------
    def _angle_delta(self, a: float, b: float) -> float:
        return math.atan2(math.sin(b - a), math.cos(b - a))

    def _smooth_tangent_at_progress_m(self, progress_m: float, span_m: float = 34.0) -> float:
        """Smoothed tangent used by the speed planner.

        The V12 image-derived centerline has small pixel/skeleton wobble.  Using
        one local segment can make a perfectly straight section look like a
        tight curve and drop the target speed to the minimum.  This tangent is
        measured as a chord across a short span, which filters that noise.
        """
        half = max(float(span_m) * 0.5, 1.0)
        p0 = self.point_at_progress_m(progress_m - half)
        p1 = self.point_at_progress_m(progress_m + half)
        d = p1 - p0
        return float(math.atan2(d[1], d[0]))

    def curvature_ahead(self, progress_m: float, lookahead_m: float) -> float:
        # Use smoothed/chord tangents so long straights do not inherit small
        # skeleton wiggles from the background extraction.
        span = float(np.clip(lookahead_m * 0.42, 24.0, 58.0))
        a0 = self._smooth_tangent_at_progress_m(progress_m, span_m=span)
        a1 = self._smooth_tangent_at_progress_m(progress_m + lookahead_m, span_m=span)
        # Normalize by distance. Scaled so values around 0.15-0.70 are useful.
        return abs(self._angle_delta(a0, a1)) / max(lookahead_m / 70.0, 1e-6)

    def _speed_from_curve_value(self, curve_value: float):
        severity = float(np.clip(curve_value, 0.0, 1.2) / 1.2)
        speed = MAX_TARGET_SPEED_MPS - (MAX_TARGET_SPEED_MPS - MIN_TARGET_SPEED_MPS) * (severity ** 0.72)
        return float(np.clip(speed, MIN_TARGET_SPEED_MPS, MAX_TARGET_SPEED_MPS)), severity

    def raw_curve_speed_at_progress_m(self, progress_m: float, lookahead_m: float = 90.0):
        """Return (recommended_curve_speed_mps, curve_severity_0_1).

        This is the *local* curve target, not the slowest curve found far ahead.
        V12.8 keeps straights fast and only asks for very low speed when the car
        is actually inside/near a tight corner.
        """
        curve = self.curvature_ahead(progress_m, lookahead_m)
        return self._speed_from_curve_value(curve)

    def brake_plan_at_progress_m(self, progress_m: float, current_speed_mps: float = 0.0):
        """Speed plan that does not slow the whole straight for a far curve.

        Older V12 versions sampled up to BRAKE_PLAN_LOOKAHEAD_M and directly used
        the slowest upcoming curve as target_speed.  With a 620 m lookahead this
        made the HUD show 28.8 km/h on a straight simply because a hairpin was
        somewhere ahead.

        Now:
        - local_target controls straights/open curves,
        - upcoming_target is blended in only when the braking distance says it is
          actually time to prepare for that curve.
        """
        current_speed = max(float(current_speed_mps), 0.0)

        # Local road speed: what this exact piece of track allows.
        local_curve = self.curvature_ahead(progress_m, lookahead_m=85.0)
        local_target, local_severity = self._speed_from_curve_value(local_curve)

        # Look ahead only to decide *when* to begin braking, not to cap the whole straight.
        lookahead = float(BRAKE_PLAN_LOOKAHEAD_M)
        sample_ds = np.linspace(30.0, lookahead, 20)
        upcoming_target = MAX_TARGET_SPEED_MPS
        best_dist = lookahead
        best_curve = 0.0
        for d in sample_ds:
            curve = self.curvature_ahead(progress_m + d, lookahead_m=70.0)
            speed, curve01 = self._speed_from_curve_value(curve)
            if speed < upcoming_target:
                upcoming_target = float(speed)
                best_dist = float(d)
                best_curve = float(curve01)

        # Braking distance required to slow from current speed to upcoming curve target.
        braking_distance = 0.0
        if current_speed > upcoming_target:
            braking_distance = ((current_speed ** 2) - (upcoming_target ** 2)) / max(2.0 * EFFECTIVE_BRAKE_MPS2, 1e-6)
        braking_distance += float(BRAKE_SAFETY_MARGIN_M)

        needs_brake = bool(
            best_curve >= CURVE_DETECTION_THRESHOLD
            and current_speed > upcoming_target + 1.5
        )

        # Soft pre-brake band: begin blending shortly before the exact braking zone
        # so the target falls smoothly instead of instantly.
        prebrake_band_m = 85.0
        if needs_brake:
            blend = float(np.clip((braking_distance + prebrake_band_m - best_dist) / prebrake_band_m, 0.0, 1.0))
        else:
            blend = 0.0

        # If not close enough to the real braking point, keep the straight/open-curve target.
        target = (1.0 - blend) * local_target + blend * upcoming_target
        target = float(np.clip(target, MIN_TARGET_SPEED_MPS, MAX_TARGET_SPEED_MPS))

        # Only expose far-curve severity to the policy/shield when braking is relevant.
        curve_ahead = float((1.0 - blend) * local_severity + blend * best_curve)
        in_brake_zone = bool(blend > 0.18 and needs_brake)

        plan = SpeedPlan(
            target_speed_mps=target,
            curve_speed_mps=float(upcoming_target),
            curve_ahead=float(np.clip(curve_ahead, 0.0, 1.0)),
            distance_to_curve_m=best_dist,
            braking_distance_m=float(braking_distance),
            in_brake_zone=in_brake_zone,
        )
        return {
            "target_speed_mps": plan.target_speed_mps,
            "curve_speed_mps": plan.curve_speed_mps,
            "curve_ahead": plan.curve_ahead,
            "distance_to_curve_m": plan.distance_to_curve_m,
            "braking_distance_m": plan.braking_distance_m,
            "in_brake_zone": plan.in_brake_zone,
            # Extra debug values; ignored by old envs/watchers but useful in HUD later.
            "local_target_speed_mps": float(local_target),
            "upcoming_target_speed_mps": float(upcoming_target),
            "brake_blend": float(blend),
        }

    # ------------------------------------------------------------------
    # Source-image mapping helpers for V12 background renderers
    # ------------------------------------------------------------------
    def source_px_to_world(self, source_px):
        """Map original background/image pixels to world/meters coordinates."""
        p = np.asarray(source_px, dtype=np.float64)
        return p * self.source_to_world_scale + self.source_to_world_offset

    def world_to_source_px(self, world_p):
        """Map world/meters coordinates back to original background/image pixels."""
        p = np.asarray(world_p, dtype=np.float64)
        return (p - self.source_to_world_offset) / max(self.source_to_world_scale, 1e-9)


# Optional helper for scripts/preview/debug.
def get_f1_photo_anchor_points() -> np.ndarray:
    return LeMansTrack.BASE_ANCHORS.copy()
