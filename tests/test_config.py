"""Config defaults and YAML round-trip (catches drift in the new accuracy/QC knobs)."""

from pathlib import Path

from organoid_pipeline import PipelineConfig, SegmentationConfig


def test_new_segmentation_fields_have_defaults():
    c = SegmentationConfig()
    # Cellpose 4.x default model
    assert c.model_type == "cpsam"
    # Newly exposed accuracy knobs
    assert c.min_size is None
    assert c.niter is None
    assert c.augment is False
    assert c.segment_channels is None
    assert c.normalize is True
    assert c.normalize_percentile_low == 1.0
    assert c.normalize_percentile_high == 99.0
    assert c.max_area_frac == 0.6
    assert c.use_well_mask is False
    assert c.overseg_count_threshold is None
    assert c.lowsignal_max_frac == 0.0
    assert c.seed is None


def test_yaml_round_trip_preserves_new_fields(tmp_path: Path):
    cfg = PipelineConfig()
    cfg.segmentation.diameter = 45.0
    cfg.segmentation.min_size = 80
    cfg.segmentation.niter = 250
    cfg.segmentation.segment_channels = [0, 2]
    cfg.segmentation.normalize_percentile_high = 99.9
    cfg.segmentation.use_well_mask = True
    cfg.segmentation.overseg_count_threshold = 800
    cfg.segmentation.seed = 7

    out = tmp_path / "cfg.yaml"
    cfg.to_yaml(out)
    loaded = PipelineConfig.from_yaml(out)

    s = loaded.segmentation
    assert s.diameter == 45.0
    assert s.min_size == 80
    assert s.niter == 250
    assert s.segment_channels == [0, 2]
    assert s.normalize_percentile_high == 99.9
    assert s.use_well_mask is True
    assert s.overseg_count_threshold == 800
    assert s.seed == 7
