"""Tests for the consolidated CLI helpers and the run manifest."""

import csv
from pathlib import Path

import pytest

from organoid_pipeline import cli, manifest, PipelineConfig


# ------------------------------------------------------------------ helpers

def test_extract_frame_index():
    assert cli.extract_frame_index("stack_frame042") == 42
    assert cli.extract_frame_index("stack_frame000") == 0
    assert cli.extract_frame_index("no_frame_here") is None
    assert cli.extract_frame_index("C04_s1_composite") is None


def test_load_well_map(tmp_path: Path):
    p = tmp_path / "wm.csv"
    p.write_text("frame,well,site,condition\n0,D02,1,KO1\n1,D02,2,KO1\n5,D11,1,ctrl\n")
    wm = cli.load_well_map(str(p))
    assert wm[0] == {"well": "D02", "site": "1", "condition": "KO1"}
    assert wm[5]["condition"] == "ctrl"
    assert 1 in wm


# ------------------------------------------------------------------ config build / sentinel fix

def _run_args(argv):
    return cli.build_parser().parse_args(["run"] + argv)


def test_cli_overrides_yaml_even_when_value_equals_default(tmp_path: Path):
    # The OLD bug: passing a value equal to the hardcoded default didn't override YAML.
    cfg = PipelineConfig()
    cfg.segmentation.min_area = 500
    yaml_path = tmp_path / "c.yaml"
    cfg.to_yaml(yaml_path)

    args = _run_args(["dummy", "--config", str(yaml_path), "--min-area", "200"])
    built = cli.build_config_from_args(args)
    assert built.segmentation.min_area == 200  # explicit CLI value wins (was 500 from YAML)


def test_cli_without_flag_keeps_yaml_value(tmp_path: Path):
    cfg = PipelineConfig()
    cfg.segmentation.min_area = 500
    yaml_path = tmp_path / "c.yaml"
    cfg.to_yaml(yaml_path)

    args = _run_args(["dummy", "--config", str(yaml_path)])
    built = cli.build_config_from_args(args)
    assert built.segmentation.min_area == 500  # untouched flag -> YAML value preserved


def test_cli_parses_segment_channels_and_flags():
    args = _run_args(["dummy", "--segment-channels", "0,2", "--no-gpu",
                      "--diameter", "60", "--seed", "5", "--no-bfloat16"])
    built = cli.build_config_from_args(args)
    s = built.segmentation
    assert s.segment_channels == [0, 2]
    assert s.gpu is False
    assert s.diameter == 60.0
    assert s.seed == 5
    assert s.use_bfloat16 is False


def test_cli_no_masks_overlays_flags():
    args = _run_args(["dummy", "--no-masks", "--no-overlays"])
    built = cli.build_config_from_args(args)
    assert built.processing.save_masks is False
    assert built.processing.save_overlays is False


# ------------------------------------------------------------------ manifest

def test_build_manifest_fields():
    cfg = PipelineConfig()
    cfg.segmentation.diameter = 60.0
    cfg.segmentation.seed = 7
    m = manifest.build_manifest(cfg, ["./data/"], pipeline_version="7.0.0", now="2026-06-05T00:00:00Z")

    assert m["timestamp_utc"] == "2026-06-05T00:00:00Z"
    assert m["pipeline_version"] == "7.0.0"
    assert m["seed"] == 7
    assert m["key_params"]["diameter"] == 60.0
    assert m["model"]["model_type"] == "cpsam"  # builtin -> no sha256
    assert "model_sha256" not in m["model"]
    assert "cellpose" in m["package_versions"]
    assert m["inputs"] == ["./data/"]


def test_write_manifest_creates_files(tmp_path: Path):
    cfg = PipelineConfig()
    manifest.write_manifest(tmp_path, cfg, ["x"], pipeline_version="7.0.0")
    assert (tmp_path / "run_manifest.json").exists()
    assert (tmp_path / "resolved_config.yaml").exists()


def test_reconcile_csv_drops_unmarked_rows(tmp_path: Path):
    # Simulates a crash where f001's rows were written but its .done marker was not.
    p = tmp_path / "summary.csv"
    p.write_text("image_name,status,organoid_count\nf000,success,5\nf001,success,3\n")
    cli._reconcile_csv(p, ["image_name", "status", "organoid_count"], keep_names={"f000"})
    rows = list(csv.DictReader(open(p)))
    assert [r["image_name"] for r in rows] == ["f000"]  # uncommitted f001 dropped


def test_reconcile_csv_realigns_columns(tmp_path: Path):
    # Old file had no well columns; new layout does — kept rows must realign by name.
    p = tmp_path / "summary.csv"
    p.write_text("image_name,status\nf000,success\n")
    cli._reconcile_csv(p, ["image_name", "well", "status"], keep_names={"f000"})
    row = next(csv.DictReader(open(p)))
    assert row["image_name"] == "f000" and row["status"] == "success" and row["well"] == ""


def test_reconcile_csv_noop_on_missing(tmp_path: Path):
    cli._reconcile_csv(tmp_path / "nope.csv", ["image_name"], {"x"})  # must not raise


def test_sha256_file(tmp_path: Path):
    f = tmp_path / "blob.bin"
    f.write_bytes(b"hello world")
    # sha256("hello world")
    assert manifest.sha256_file(f) == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
