"""Largest frontal-face crop for the offline video pilot."""

import cv2
from av import VideoFrame


class FaceCrop:
    def __init__(self, weights):
        self.detector = cv2.FaceDetectorYN.create(str(weights), "", (320, 320), 0.8)
        self.hits = 0

    def bounds(self, frame):
        w, h = frame.width, frame.height
        scale = min(1, 640 / max(w, h))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        bgr = frame.reformat(width=size[0], height=size[1], format="bgr24").to_ndarray()
        self.detector.setInputSize(size)
        _, boxes = self.detector.detect(bgr)
        if boxes is None or not len(boxes):
            return None
        x, y, bw, bh = map(float, max(boxes, key=lambda b: b[2] * b[3])[:4])
        side = min(w, h, round(1.4 * max(bw, bh) / scale))
        left = min(w - side, max(0, round((x + bw / 2) / scale - side / 2)))
        top = min(h - side, max(0, round((y + bh / 2) / scale - side / 2)))
        return left, top, left + side, top + side

    def __call__(self, frame):
        bounds = self.bounds(frame)
        if bounds is None:
            return frame
        left, top, right, bottom = bounds
        rgb = frame.to_ndarray(format="rgb24")
        self.hits += 1
        return VideoFrame.from_ndarray(rgb[top:bottom, left:right], format="rgb24")
