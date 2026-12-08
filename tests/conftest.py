import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, db  # noqa: E402
from src.ingest import ingest  # noqa: E402


@pytest.fixture(scope="session")
def template_db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tmpl") / "template.db"
    ingest(config.DATA_XLSX, path, verbose=False)
    return path


@pytest.fixture()
def fresh_db(template_db, tmp_path) -> Path:
    """Every test gets its own copy, so DNC flips and stock reservations never leak between tests."""
    path = tmp_path / "marico_test.db"
    shutil.copy(template_db, path)
    db.use_database(path)
    return path
