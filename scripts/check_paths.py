#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from object_erasure.data.roi_loader import list_roi_files
from object_erasure.utils.io import load_yaml, resolve_path


@dataclass
class CheckResult:
    name: str
    path: Path
    status: str
    details: str
    required: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate object_erasure configured paths")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "data.yaml"),
        help="Path to data config YAML",
    )
    parser.add_argument(
        "--create-output-dirs",
        action="store_true",
        help="Create missing scratch/output directories when possible",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Run deeper checks (HDF5 key check, processed array load check)",
    )
    return parser.parse_args()


def _status_line(result: CheckResult) -> str:
    label = result.status.upper().ljust(4)
    req = "REQ" if result.required else "OPT"
    return f"[{label}] [{req}] {result.name}: {result.path} :: {result.details}"


def _check_exists(path: Path, expect: str, name: str, required: bool = True) -> CheckResult:
    if expect == "dir":
        ok = path.is_dir()
    elif expect == "file":
        ok = path.is_file()
    else:
        raise ValueError(f"Unsupported expect={expect}")

    if ok:
        return CheckResult(name=name, path=path, status="pass", details=f"{expect} exists", required=required)

    return CheckResult(
        name=name,
        path=path,
        status="fail" if required else "warn",
        details=f"missing {expect}",
        required=required,
    )


def _check_writable_dir(path: Path, name: str, create: bool = False, required: bool = True) -> CheckResult:
    if not path.exists():
        if create:
            try:
                path.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                return CheckResult(
                    name=name,
                    path=path,
                    status="fail" if required else "warn",
                    details=f"cannot create dir ({exc})",
                    required=required,
                )
        else:
            return CheckResult(
                name=name,
                path=path,
                status="warn" if not required else "fail",
                details="dir missing (use --create-output-dirs)",
                required=required,
            )

    if not path.is_dir():
        return CheckResult(
            name=name,
            path=path,
            status="fail" if required else "warn",
            details="path is not a directory",
            required=required,
        )

    try:
        with tempfile.NamedTemporaryFile(prefix=".write_test_", dir=path, delete=True):
            pass
    except Exception as exc:
        return CheckResult(
            name=name,
            path=path,
            status="fail" if required else "warn",
            details=f"not writable ({exc})",
            required=required,
        )

    return CheckResult(name=name, path=path, status="pass", details="directory is writable", required=required)


def _check_hdf5(hdf5_path: Path) -> CheckResult:
    try:
        import h5py

        with h5py.File(hdf5_path, "r") as handle:
            if "imgBrick" not in handle:
                return CheckResult(
                    name="stimuli_hdf5_dataset",
                    path=hdf5_path,
                    status="fail",
                    details="missing dataset key 'imgBrick'",
                    required=True,
                )
            count = int(handle["imgBrick"].shape[0])
            return CheckResult(
                name="stimuli_hdf5_dataset",
                path=hdf5_path,
                status="pass",
                details=f"imgBrick present, images={count}",
                required=True,
            )
    except Exception as exc:
        return CheckResult(
            name="stimuli_hdf5_dataset",
            path=hdf5_path,
            status="fail",
            details=f"cannot read HDF5 ({exc})",
            required=True,
        )


def _required_processed_files(processed_dir: Path, subject_num: int, preferred_mask: str) -> list[Path]:
    sub = f"sub{subject_num}"
    return [
        processed_dir / f"nsd_train_fmriavg_{preferred_mask}_{sub}.npy",
        processed_dir / f"nsd_test_fmriavg_{preferred_mask}_{sub}.npy",
        processed_dir / f"nsd_train_stim_{sub}.npy",
        processed_dir / f"nsd_test_stim_{sub}.npy",
    ]


def _check_processed_arrays(files: list[Path]) -> list[CheckResult]:
    results: list[CheckResult] = []
    try:
        import numpy as np
    except Exception as exc:
        for path in files:
            results.append(
                CheckResult(
                    name=f"processed_array_load::{path.name}",
                    path=path,
                    status="warn",
                    details=f"numpy unavailable for deep check ({exc})",
                    required=True,
                )
            )
        return results

    for path in files:
        if not path.is_file():
            results.append(
                CheckResult(
                    name=f"processed_array_load::{path.name}",
                    path=path,
                    status="fail",
                    details="file missing",
                    required=True,
                )
            )
            continue

        try:
            arr = np.load(path, mmap_mode="r")
            results.append(
                CheckResult(
                    name=f"processed_array_load::{path.name}",
                    path=path,
                    status="pass",
                    details=f"shape={tuple(arr.shape)} dtype={arr.dtype}",
                    required=True,
                )
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    name=f"processed_array_load::{path.name}",
                    path=path,
                    status="fail",
                    details=f"cannot load array ({exc})",
                    required=True,
                )
            )

    return results


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    results: list[CheckResult] = []

    project_root = resolve_path(cfg["project"]["cluster_project_root"])
    scratch_root = resolve_path(cfg["project"]["scratch_root"])

    results.append(_check_exists(project_root, expect="dir", name="cluster_project_root", required=True))
    results.append(
        _check_writable_dir(
            scratch_root,
            name="scratch_root",
            create=args.create_output_dirs,
            required=True,
        )
    )

    input_paths = {
        "nsd_design_dir": (cfg["paths"]["nsd_design_dir"], "dir"),
        "stimuli_hdf5": (cfg["paths"]["stimuli_hdf5"], "file"),
        "betas_dir": (cfg["paths"]["betas_dir"], "dir"),
        "roi_dir": (cfg["paths"]["roi_dir"], "dir"),
        "processed_subject_dir": (cfg["paths"]["processed_subject_dir"], "dir"),
    }

    resolved_inputs: dict[str, Path] = {}
    for key, (path_like, expect) in input_paths.items():
        path = resolve_path(path_like)
        resolved_inputs[key] = path
        results.append(_check_exists(path, expect=expect, name=key, required=True))

    roi_dir = resolved_inputs["roi_dir"]
    if roi_dir.is_dir():
        try:
            roi_files = list_roi_files(roi_dir)
            if roi_files:
                results.append(
                    CheckResult(
                        name="roi_files",
                        path=roi_dir,
                        status="pass",
                        details=f"found {len(roi_files)} ROI files",
                        required=True,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        name="roi_files",
                        path=roi_dir,
                        status="fail",
                        details="no ROI files found",
                        required=True,
                    )
                )
        except Exception as exc:
            results.append(
                CheckResult(
                    name="roi_files",
                    path=roi_dir,
                    status="fail",
                    details=f"cannot list ROI files ({exc})",
                    required=True,
                )
            )

    processed_dir = resolved_inputs["processed_subject_dir"]
    processed_files = _required_processed_files(
        processed_dir=processed_dir,
        subject_num=int(cfg["project"]["subject_num"]),
        preferred_mask=cfg["roi"].get("preferred_mask", "nsdgeneral"),
    )
    for path in processed_files:
        results.append(_check_exists(path, expect="file", name=f"processed::{path.name}", required=True))

    if args.deep and resolved_inputs["stimuli_hdf5"].is_file():
        results.append(_check_hdf5(resolved_inputs["stimuli_hdf5"]))

    if args.deep:
        results.extend(_check_processed_arrays(processed_files))

    output_cfg = cfg.get("outputs", {})
    for key, path_like in output_cfg.items():
        path = resolve_path(path_like)

        # Keys ending with _dir are directories; others are files and we validate parent directory.
        target_dir = path if key.endswith("_dir") else path.parent
        results.append(
            _check_writable_dir(
                target_dir,
                name=f"output::{key}",
                create=args.create_output_dirs,
                required=False,
            )
        )

    # Report
    print("==== Path Check Report ====")
    for result in results:
        print(_status_line(result))

    pass_count = sum(r.status == "pass" for r in results)
    warn_count = sum(r.status == "warn" for r in results)
    fail_count = sum(r.status == "fail" for r in results)

    print("==== Summary ====")
    print(f"pass={pass_count} warn={warn_count} fail={fail_count}")

    if fail_count > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
