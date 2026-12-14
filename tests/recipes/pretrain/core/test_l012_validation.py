# SPDX-License-Identifier: Apache-2.0
# Standard-library tests also run in the frozen runtime without adding pytest.
# ruff: noqa: PT009
"""Identity-only evidence scans preserve rows without materializing their payload."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from curator_pretrain.core.l012_validation import channel_rows

if TYPE_CHECKING:
    from collections.abc import Iterator


class EvidenceProjectionTests(unittest.TestCase):
    def test_projection_keeps_the_same_ordered_identity_rows_and_omits_payload_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "data").mkdir()
            rows = [
                {"trace_record_id": str(i), "trace_source_snapshot_id": "source", "text": "body" * 1000}
                for i in range(7)
            ]
            pq.write_table(pa.Table.from_pylist(rows[:3]), folder / "data/part-000000.parquet", row_group_size=2)
            pq.write_table(pa.Table.from_pylist(rows[3:]), folder / "data/part-000001.parquet", row_group_size=3)
            snapshot = SimpleNamespace(_artifact_io_settings={"parquet_batch_rows": 2})
            columns = frozenset({"trace_record_id", "trace_source_snapshot_id"})
            parquet_file = pq.ParquetFile
            selected = []

            class Reader:
                def __init__(self, *args, **kwargs):
                    self.reader = parquet_file(*args, **kwargs)
                    self.schema_arrow = self.reader.schema_arrow

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.reader.close()

                def iter_batches(self, **kwargs) -> Iterator[pa.RecordBatch]:
                    selected.append(kwargs["columns"])
                    return self.reader.iter_batches(**kwargs)

            with patch("curator_pretrain.core.l012_validation.pq.ParquetFile", Reader):
                projected = list(channel_rows(snapshot, folder, columns=columns))
            self.assertEqual(projected, [{key: row[key] for key in columns} for row in rows])
            self.assertTrue(all(set(value) == columns for value in selected))
            self.assertEqual(list(channel_rows(snapshot, folder)), rows)


if __name__ == "__main__":
    unittest.main()
