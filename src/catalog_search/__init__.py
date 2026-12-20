"""Catalog search lab."""

import os

# ONNX Runtime reports usage to Microsoft by default, from the moment it is imported.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
