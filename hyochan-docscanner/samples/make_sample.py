"""테스트·데모용 가상 문서 사진을 만든다: 나무색 책상 위에 비스듬히 놓인 종이 + 그림자.

실행: python samples/make_sample.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

LINES = [
    "DocScan Sample Document",
    "",
    "1. Take a photo of a paper.",
    "2. DocScan finds the four corners.",
    "3. Perspective is corrected.",
    "4. Shadows are removed.",
    "",
    "OpenCV / Python / Streamlit",
]


def make_flat_page(w: int = 850, h: int = 1100) -> np.ndarray:
    page = np.full((h, w, 3), 245, np.uint8)
    y = 120
    for i, line in enumerate(LINES):
        scale = 1.4 if i == 0 else 1.0
        cv2.putText(page, line, (70, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 2, cv2.LINE_AA)
        y += 90
    cv2.rectangle(page, (70, 830), (780, 1000), (60, 60, 60), 2)
    return page


def make_photo(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """가상 사진과 실제 꼭짓점 좌표(정답)를 반환한다."""
    rng = np.random.default_rng(seed)
    H, W = 1200, 1600
    desk = np.zeros((H, W, 3), np.uint8)
    desk[:] = (60, 95, 140)  # BGR 나무색
    desk = cv2.add(desk, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))

    page = make_flat_page()
    ph, pw = page.shape[:2]
    corners = np.float32([[430, 120], [1230, 210], [1150, 1100], [330, 1010]])
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), corners)
    warped = cv2.warpPerspective(page, m, (W, H))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), m, (W, H))
    photo = desk.copy()
    photo[mask > 0] = warped[mask > 0]

    # 왼쪽 위에서 오른쪽 아래로 갈수록 어두워지는 조명
    xx, yy = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    light = (1.0 - 0.35 * (xx * 0.6 + yy * 0.4)).astype(np.float32)
    photo = (photo.astype(np.float32) * light[..., None]).clip(0, 255).astype(np.uint8)
    return photo, corners


if __name__ == "__main__":
    out = Path(__file__).parent / "sample.jpg"
    photo, _ = make_photo()
    cv2.imwrite(str(out), photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"저장: {out}")
