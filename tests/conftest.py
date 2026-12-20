import pytest

from football_rag.pipeline import build_pipeline, load_config


@pytest.fixture(scope="session")
def rag():
    return build_pipeline(load_config())
