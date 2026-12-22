import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest  # noqa: E402

from citation_verified_rag_api import RagPipeline, load_sample_corpus  # noqa: E402


@pytest.fixture()
def pipeline() -> RagPipeline:
    pipe = RagPipeline()
    pipe.ingest(load_sample_corpus())
    return pipe
