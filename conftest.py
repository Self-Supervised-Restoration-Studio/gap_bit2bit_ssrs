"""Test configuration for gap_bit2bit_ssres."""

import os

# Force CPU for all tests
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["FORCE_CPU"] = "1"
