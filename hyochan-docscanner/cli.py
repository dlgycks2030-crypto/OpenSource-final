"""명령줄에서 문서 스캔하기.

사용 예:
    python cli.py samples/sample.jpg -o result.png --mode bw
    python cli.py samples/sample.jpg -o result.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from docscan import MODES, scan


def save_output(image: np.ndarray, path: Path) -> None:
    if path.suffix.lower() == ".pdf":
        from PIL import Image

        rgb = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).convert("RGB").save(path, "PDF", resolution=150)
    else:
        ok, buf = cv2.imencode(path.suffix or ".png", image)
        if not ok:
            raise ValueError(f"지원하지 않는 확장자입니다: {path.suffix}")
        path.write_bytes(buf.tobytes())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenCV 문서 스캐너")
    parser.add_argument("input", type=Path, help="입력 사진 경로")
    parser.add_argument("-o", "--output", type=Path, default=Path("scanned.png"), help="저장 경로 (.png/.jpg/.pdf)")
    parser.add_argument("--mode", choices=MODES, default="bw", help="보정 방식 (기본: bw)")
    parser.add_argument("--preview", type=Path, help="테두리를 표시한 확인용 이미지 저장 경로")
    args = parser.parse_args(argv)

    # 한글 경로도 읽을 수 있도록 imdecode 사용
    data = np.fromfile(str(args.input), dtype=np.uint8) if args.input.exists() else None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data is not None else None
    if image is None:
        print(f"이미지를 열 수 없습니다: {args.input}", file=sys.stderr)
        return 1

    result = scan(image, args.mode)
    save_output(result.scanned, args.output)
    if args.preview:
        save_output(result.preview, args.preview)

    status = "문서 영역을 찾았습니다" if result.found else "문서 영역을 못 찾아 전체 이미지를 보정했습니다"
    print(f"{status} → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
