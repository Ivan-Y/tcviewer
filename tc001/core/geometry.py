"""Orientation normalization and screen-space coordinate/matrix transforms."""

import cv2
import numpy as np


def normalize_rotation_deg(value: int) -> int:
    rot = int(round(float(value) / 90.0)) * 90
    return rot % 360


def apply_orientation(temp_frame: np.ndarray, rotation_deg: int, flip_h: bool, flip_v: bool) -> np.ndarray:
    out = temp_frame
    rot = normalize_rotation_deg(rotation_deg)
    if rot == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if flip_h and flip_v:
        out = cv2.flip(out, -1)
    elif flip_h:
        out = cv2.flip(out, 1)
    elif flip_v:
        out = cv2.flip(out, 0)
    return np.ascontiguousarray(out)


def transform_matrix_screen(arr: np.ndarray, op: str) -> np.ndarray:
    if arr is None:
        return None
    if op == "rot90":
        return np.ascontiguousarray(cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE))
    if op == "rot270":
        return np.ascontiguousarray(cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE))
    if op == "rot180":
        return np.ascontiguousarray(cv2.rotate(arr, cv2.ROTATE_180))
    if op == "fliph":
        return np.ascontiguousarray(cv2.flip(arr, 1))
    if op == "flipv":
        return np.ascontiguousarray(cv2.flip(arr, 0))
    return arr


def transform_point_screen(pt, w: int, h: int, op: str):
    if pt is None:
        return None
    x, y = int(pt[0]), int(pt[1])
    if op == "rot90":
        return (h - 1 - y, x)
    if op == "rot270":
        return (y, w - 1 - x)
    if op == "rot180":
        return (w - 1 - x, h - 1 - y)
    if op == "fliph":
        return (w - 1 - x, y)
    if op == "flipv":
        return (x, h - 1 - y)
    return (x, y)


def transform_rect_screen(rect, w: int, h: int, op: str):
    if rect is None:
        return None
    x0, y0, x1, y1 = rect
    p1 = transform_point_screen((x0, y0), w, h, op)
    p2 = transform_point_screen((x1 - 1, y1 - 1), w, h, op)
    return (
        min(p1[0], p2[0]),
        min(p1[1], p2[1]),
        max(p1[0], p2[0]) + 1,
        max(p1[1], p2[1]) + 1,
    )
