import math
import numpy as np


def length_polyline(points):
    total = 0.0
    for i in range(len(points)):
        a = np.array(points[i], dtype=float)
        b = np.array(points[(i + 1) % len(points)], dtype=float)
        total += float(np.linalg.norm(b - a))
    return total


def closest_point_on_segment(p, a, b):
    p = np.array(p, dtype=float)
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-9:
        return a, 0.0, float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    q = a + t * ab
    return q, t, float(np.linalg.norm(p - q))


def rotate_point(local_x, local_y, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    return np.array([local_x * c - local_y * s, local_x * s + local_y * c], dtype=float)


def oriented_box_corners(x, y, angle, length, width):
    half_l = length / 2.0
    half_w = width / 2.0
    local = [(half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w)]
    center = np.array([x, y], dtype=float)
    return [center + rotate_point(px, py, angle) for px, py in local]


def polygon_axes(poly):
    axes = []
    for i in range(len(poly)):
        p1 = poly[i]
        p2 = poly[(i + 1) % len(poly)]
        edge = p2 - p1
        axis = np.array([-edge[1], edge[0]], dtype=float)
        norm = np.linalg.norm(axis)
        if norm > 1e-9:
            axes.append(axis / norm)
    return axes


def project_polygon(poly, axis):
    vals = [float(np.dot(p, axis)) for p in poly]
    return min(vals), max(vals)


def polygons_intersect(poly_a, poly_b):
    for axis in polygon_axes(poly_a) + polygon_axes(poly_b):
        min_a, max_a = project_polygon(poly_a, axis)
        min_b, max_b = project_polygon(poly_b, axis)
        if max_a < min_b or max_b < min_a:
            return False
    return True


def angle_wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
