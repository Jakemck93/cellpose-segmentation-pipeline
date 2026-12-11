"""
Run provenance manifest.

Writes a `run_manifest.json` (+ `resolved_config.yaml`) into every output directory so a
result set can always be traced back to the exact code, model, parameters, and environment
that produced it. This is the prerequisite for trusting any "did we improve?" comparison.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _pkg_version(module_name: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(module_name)
    except Exception:
        try:
            mod = __import__(module_name)
            return getattr(mod, "__version__", None)
        except Exception:
            return None


def _git_commit() -> Optional[Dict[str, Any]]:
    """Best-effort git commit of the installed package's source tree."""
    pkg_dir = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "-C", str(pkg_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if sha.returncode != 0:
            return None
        dirty = subprocess.run(
            ["git", "-C", str(pkg_dir), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        return {"commit": sha.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except Exception:
        return None


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA256 of a file (streamed, so multi-GB model weights are fine)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _model_identity(model_type: str) -> Dict[str, Any]:
    """Record the model id and, for a custom weights path, its SHA256."""
    info: Dict[str, Any] = {"model_type": model_type}
    p = Path(model_type)
    if p.exists() and p.is_file():
        info["model_path"] = str(p.resolve())
        info["model_size_bytes"] = p.stat().st_size
        try:  # provenance is best-effort — never abort a run over a hash failure
            info["model_sha256"] = sha256_file(p)
        except Exception as e:
            info["model_sha256"] = None
            logger.warning("Could not hash model %s: %s", p, e)
    return info


def _device_info(gpu_requested: bool) -> Dict[str, Any]:
    info: Dict[str, Any] = {"gpu_requested": gpu_requested}
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def build_manifest(
    config,
    inputs: List[str],
    pipeline_version: str,
    extra: Optional[Dict[str, Any]] = None,
    now: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the run manifest dict. `now` is injectable for deterministic tests."""
    seg = config.segmentation
    manifest: Dict[str, Any] = {
        "timestamp_utc": now or datetime.now(timezone.utc).isoformat(),
        "pipeline_version": pipeline_version,
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git": _git_commit(),
        "model": _model_identity(seg.model_type),
        "device": _device_info(seg.gpu),
        "seed": seg.seed,
        "inputs": [str(i) for i in inputs],
        "key_params": {
            "diameter": seg.diameter,
            "flow_threshold": seg.flow_threshold,
            "cellprob_threshold": seg.cellprob_threshold,
            "min_size": seg.min_size,
            "niter": seg.niter,
            "min_area": seg.min_area,
            "min_area_frac": seg.min_area_frac,
            "segment_channels": seg.segment_channels,
            "normalize": seg.normalize,
            "normalize_percentile": [seg.normalize_percentile_low, seg.normalize_percentile_high],
            "use_well_mask": seg.use_well_mask,
            "augment": seg.augment,
        },
        "package_versions": {
            name: _pkg_version(name)
            for name in ("cellpose", "torch", "numpy", "scipy", "scikit-image",
                         "opencv-python-headless", "opencv-python", "tifffile")
        },
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(
    output_dir: Path,
    config,
    inputs: List[str],
    pipeline_version: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write run_manifest.json and resolved_config.yaml into output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(config, inputs, pipeline_version, extra)
    manifest_path = output_dir / "run_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    try:
        config.to_yaml(output_dir / "resolved_config.yaml")
    except Exception as e:  # never let provenance-writing break a run
        logger.warning("Could not write resolved_config.yaml: %s", e)

    logger.info("Wrote run manifest: %s", manifest_path)
    return manifest_path
