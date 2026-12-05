import io
import sys

import pytest

from phyloframe.legacy import alifestd_from_usher_mat_polars


@pytest.mark.parametrize("missing", ["ptars", "google.protobuf"])
def test_missing_extras(monkeypatch: pytest.MonkeyPatch, missing: str):
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError, match=r"phyloframe\[usher\]"):
        alifestd_from_usher_mat_polars(io.BytesIO())
