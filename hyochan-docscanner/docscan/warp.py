"""기울어진 문서를 위에서 본 것처럼 반듯하게 펴는 모듈 (원근 변환)."""

from __future__ import annotations

import cv2
import numpy as np

from .detect import order_points


def four_point_transform(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """네 꼭짓점으로 둘러싸인 영역을 직사각형 이미지로 펼친다."""
    rect = order_points(corners)
    tl, tr, br, bl = rect

    # 위/아래 변 중 긴 쪽을 폭, 왼/오른 변 중 긴 쪽을 높이로 사용
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 10 or height < 10:
        raise ValueError("문서 영역이 너무 작습니다.")

    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)
