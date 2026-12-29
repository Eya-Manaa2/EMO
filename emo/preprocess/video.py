"""Prétraitement vidéo : images à intervalle régulier, détection + recadrage du visage (OpenCV).

Les visages recadrés sont stockés en JPEG dans un seul .npz par clip
(data = octets concaténés, offsets, times) : ~10 Ko par image au lieu de 150 Ko.
"""
from __future__ import annotations

import cv2
import numpy as np

_CASCADE = None


def _detector():
    global _CASCADE
    if _CASCADE is None:
        _CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _CASCADE


def detect_face(frame_bgr: np.ndarray):
    """Boîte (x, y, w, h) du plus grand visage, ou None."""
    h, w = frame_bgr.shape[:2]
    scale = 320.0 / max(h, w) if max(h, w) > 320 else 1.0
    small = cv2.resize(frame_bgr, None, fx=scale, fy=scale) if scale != 1.0 else frame_bgr
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    faces = _detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(int(40 * scale) or 20, int(40 * scale) or 20))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    return tuple(int(round(v / scale)) for v in (x, y, fw, fh))


def square_crop(frame: np.ndarray, box, margin: float, size: int) -> np.ndarray:
    H, W = frame.shape[:2]
    if box is None:  # repli : carré central
        s = min(H, W)
        cx, cy = W / 2, H / 2
    else:
        x, y, w, h = box
        s = max(w, h) * (1 + 2 * margin)
        cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x1, y1 = x0 + int(round(s)), y0 + int(round(s))
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def extract_faces(path: str, fps: float = 5, size: int = 224, margin: float = 0.25,
                  max_seconds: float = 10.0):
    """Renvoie (liste d'images RGB uint8 size×size, temps en s, taux de détection)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"vidéo illisible : {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = 1.0 / fps
    next_t, i = 0.0, 0
    crops, times, hits, last_box = [], [], 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / src_fps
        i += 1
        if t > max_seconds:
            break
        if t + 1e-6 < next_t:
            continue
        next_t += step
        box = detect_face(frame)
        if box is not None:
            hits += 1
            last_box = box
        crop = square_crop(frame, box if box is not None else last_box, margin, size)
        crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        times.append(t)
    cap.release()
    if not crops:
        raise RuntimeError(f"aucune image lue : {path}")
    return crops, np.asarray(times, np.float32), hits / len(crops)


def save_faces(path, crops, times, quality: int = 90) -> None:
    blobs = [cv2.imencode(".jpg", cv2.cvtColor(c, cv2.COLOR_RGB2BGR),
                          [cv2.IMWRITE_JPEG_QUALITY, quality])[1].ravel() for c in crops]
    offsets = np.cumsum([0] + [len(b) for b in blobs]).astype(np.int64)
    np.savez(path, data=np.concatenate(blobs), offsets=offsets, times=times)


def load_faces(path) -> np.ndarray:
    """(T, H, W, 3) uint8 RGB."""
    z = np.load(path)
    data, off = z["data"], z["offsets"]
    imgs = [cv2.imdecode(data[off[k]:off[k + 1]], cv2.IMREAD_COLOR) for k in range(len(off) - 1)]
    return np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs])
