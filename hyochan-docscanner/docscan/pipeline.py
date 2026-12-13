"""검출 → 펼치기 → 보정을 한 번에 실행하는 모듈."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .detect import find_document_corners
from .enhance import enhance
from .warp import four_point_transform


@dataclass
class ScanResult:
    scanned: np.ndarray            # 최종 스캔 이미지
    corners: np.ndarray | None     # 찾은 꼭짓점 (못 찾으면 None)
    preview: np.ndarray            # 원본 위에 꼭짓점을 그린 확인용 이미지

    @property
    def found(self) -> bool:
        return self.corners is not None


def draw_corners(image: np.ndarray, corners: np.ndarray | None) -> np.ndarray:
    """원본 사진 위에 찾은 문서 테두리를 초록색으로 그린다."""
    preview = image.copy()
    if corners is None:
        return preview
    thickness = max(2, max(image.shape[:2]) // 250)
    pts = corners.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(preview, [pts], True, (0, 200, 0), thickness, cv2.LINE_AA)
    for x, y in corners.astype(int):
        cv2.circle(preview, (int(x), int(y)), thickness * 3, (0, 0, 255), -1, cv2.LINE_AA)
    return preview


def scan(image: np.ndarray, mode: str = "bw") -> ScanResult:
    """사진 한 장을 스캔본으로 만든다. 문서를 못 찾으면 전체 이미지를 보정만 한다."""
    corners = find_document_corners(image)
    warped = image
    if corners is not None:
        warped = four_point_transform(image, corners)
        # 종이 테두리·배경이 조금 섞이는 것을 막기 위해 가장자리 1.5%를 잘라낸다.
        h, w = warped.shape[:2]
        mh, mw = int(h * 0.015), int(w * 0.015)
        warped = warped[mh:h - mh, mw:w - mw]
    return ScanResult(
        scanned=enhance(warped, mode),
        corners=corners,
        preview=draw_corners(image, corners),
    )
