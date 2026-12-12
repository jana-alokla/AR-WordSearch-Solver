"""Reproducible T1 filter, CLAHE, threshold, and blur-detection experiments."""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from .preprocessing import (
    FILTERS, THRESHOLDS, apply_clahe, apply_filter, apply_motion_blur,
    apply_threshold, corrupt_image, laplacian_variance, psnr,
)


def _median_runtime_ms(function, repeats: int) -> tuple[object, float]:
    times = []
    output = None
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        output = function()
        times.append((time.perf_counter() - start) * 1e3)
    return output, float(np.median(times))


def run_benchmark(images: list[Path], output_dir: Path, max_width: int = 1000,
                  repeats: int = 3, blur_threshold: float = 100.0) -> dict[str, list[dict]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    illumination_rows: list[dict] = []
    blur_rows: list[dict] = []
    corruptions = ("gaussian_noise", "salt_pepper", "motion_blur", "uneven_light")
    rng = np.random.default_rng(2026)

    for image_path in images:
        original = cv2.imread(str(image_path))
        if original is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        if max_width > 0 and gray.shape[1] > max_width:
            scale = max_width / gray.shape[1]
            gray = cv2.resize(gray, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(output_dir / f"{image_path.stem}_original_gray.png"), gray)

        # Existing T1 filter benchmark: 2 images x 4 degradations x 4 filters = 32 rows.
        for corruption in corruptions:
            noisy = corrupt_image(gray, corruption, rng)
            stem = f"{image_path.stem}_{corruption}"
            cv2.imwrite(str(output_dir / f"{stem}_input.png"), noisy)
            for threshold in THRESHOLDS:
                binary = apply_threshold(noisy, threshold)
                cv2.imwrite(str(output_dir / f"{stem}_{threshold}.png"), binary)
            for filter_name in FILTERS:
                cleaned, elapsed_ms = _median_runtime_ms(
                    lambda: apply_filter(noisy, filter_name), repeats
                )
                cv2.imwrite(str(output_dir / f"{stem}_{filter_name}.png"), cleaned)
                rows.append({
                    "image": image_path.name,
                    "distortion": corruption,
                    "filter": filter_name,
                    "input_psnr_db": round(psnr(gray, noisy), 3),
                    "output_psnr_db": round(psnr(gray, cleaned), 3),
                    "filter_time_ms_median": round(elapsed_ms, 3),
                    "blur_score_laplacian_variance": round(laplacian_variance(cleaned), 2),
                })

        # Uneven-light experiment: compare thresholding with CLAHE OFF and ON.
        uneven = corrupt_image(gray, "uneven_light", rng)
        cv2.imwrite(str(output_dir / f"{image_path.stem}_uneven_light_input.png"), uneven)
        for clahe_enabled in (False, True):
            if clahe_enabled:
                enhanced, clahe_ms = _median_runtime_ms(lambda: apply_clahe(uneven), repeats)
                cv2.imwrite(str(output_dir / f"{image_path.stem}_uneven_light_clahe.png"), enhanced)
            else:
                enhanced, clahe_ms = uneven.copy(), 0.0
            for threshold_name in THRESHOLDS:
                binary, threshold_ms = _median_runtime_ms(
                    lambda: apply_threshold(enhanced, threshold_name), repeats
                )
                tag = "clahe_on" if clahe_enabled else "clahe_off"
                cv2.imwrite(
                    str(output_dir / f"{image_path.stem}_uneven_{tag}_{threshold_name}.png"),
                    binary,
                )
                white_ratio = float(np.count_nonzero(binary == 255) / binary.size)
                illumination_rows.append({
                    "image": image_path.name,
                    "distortion": "uneven_light_gradient",
                    "clahe": clahe_enabled,
                    "threshold": threshold_name,
                    "clahe_time_ms_median": round(clahe_ms, 3),
                    "threshold_time_ms_median": round(threshold_ms, 3),
                    "white_pixel_ratio": round(white_ratio, 4),
                    "black_pixel_ratio": round(1.0 - white_ratio, 4),
                })

        # Blur-threshold calibration: same image with increasing horizontal blur kernels.
        for kernel_size in (1, 3, 5, 7, 9, 11, 15):
            blurred = apply_motion_blur(gray, kernel_size)
            score = laplacian_variance(blurred)
            tag = f"k{kernel_size}"
            cv2.imwrite(str(output_dir / f"{image_path.stem}_motion_blur_{tag}.png"), blurred)
            blur_rows.append({
                "image": image_path.name,
                "motion_kernel_size": kernel_size,
                "laplacian_variance": round(score, 2),
                "warning_threshold": blur_threshold,
                "detected_blurry": score < blur_threshold,
                "psnr_vs_original_db": round(psnr(gray, blurred), 3),
            })

    def write_csv(filename: str, data: list[dict]) -> None:
        if not data:
            return
        with (output_dir / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    write_csv("filter_comparison.csv", rows)
    write_csv("illumination_comparison.csv", illumination_rows)
    write_csv("blur_detection_calibration.csv", blur_rows)
    return {
        "filters": rows,
        "illumination": illumination_rows,
        "blur_detection": blur_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T1 classical preprocessing experiments")
    parser.add_argument("--images", nargs="+", required=True, help="one or more JPG/PNG images")
    parser.add_argument("--out", default="experiments/t1")
    parser.add_argument("--max-width", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--blur-threshold", type=float, default=100.0,
                        help="threshold used only to label blur calibration rows")
    args = parser.parse_args()
    results = run_benchmark(
        [Path(p) for p in args.images], Path(args.out),
        args.max_width, args.repeats, args.blur_threshold,
    )
    print(f"Created {len(results['filters'])} filter measurements in "
          f"{Path(args.out) / 'filter_comparison.csv'}")
    print(f"Created {len(results['illumination'])} CLAHE/threshold measurements in "
          f"{Path(args.out) / 'illumination_comparison.csv'}")
    print(f"Created {len(results['blur_detection'])} blur calibration measurements in "
          f"{Path(args.out) / 'blur_detection_calibration.csv'}")
    print("PSNR and white-pixel ratio are image metrics, not letter-recognition accuracy.")
    print("Validate character reading later with T3 ground-truth labels/confusion matrix.")


if __name__ == "__main__":
    main()
