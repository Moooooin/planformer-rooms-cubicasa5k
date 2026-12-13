"""Unit tests for the research-only Raster2Seq wrapper (research/baselines/raster2seq.py)."""

import pytest


def test_refused_in_product_mode():
    """TU-BASE-10 (M1): Every entry point raises LicenceViolation when PRODUCT_MODE is on."""
    pytest.skip("TODO BASE-06")


def test_output_conversion():
    """TU-BASE-11 (M1): A stored official output converts to Polygons and a CandidateGraph."""
    pytest.skip("TODO BASE-06")


def test_protocol_reproduction_metadata():
    """TU-BASE-12 (M1): reproduce_cubicasa reports ours and the published 88.7 side by side."""
    pytest.skip("TODO BASE-07")


def test_vlm_variant_is_separate():
    """TU-BASE-13 (M3): raster2seq_vlm is its own method and records CLI version and budget."""
    pytest.skip("TODO BASE-10")


def test_fine_tune_needs_clearance():
    """TU-BASE-14 (M3): fine_tune raises while FINE_TUNE_ALLOWED is False."""
    pytest.skip("TODO BASE-11")
