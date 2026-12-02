"""
Shared test setup.

Unit tests run anywhere (including GitHub Actions) with fake models.
Tests marked `integration` need the real embedding model, the vector index and (for some)
Ollama. They are skipped unless you run:  RUN_INTEGRATION=1 pytest
"""
import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.getenv("RUN_INTEGRATION") == "1":
        return
    skip = pytest.mark.skip(reason="integration test: set RUN_INTEGRATION=1 to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
