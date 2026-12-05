"""Write move rows to disk in batches, so memory use stays flat.

.parquet files need the pyarrow package; they are small and fast to read.
.csv and .csv.gz files need nothing extra and are handy for a quick look.
"""

import csv
import gzip
import os

from .extract import COLUMN_NAMES, COLUMNS

BATCH_ROWS = 200_000


class RowWriter:
    """Use as: with RowWriter(path) as w: w.write(rows)"""

    def __init__(self, path):
        self.path = str(path)
        self.rows_written = 0
        self._buffer = []
        self._parquet = None
        self._csv_file = None
        self._csv = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        if self.path.endswith(".parquet"):
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise SystemExit(
                    "Writing .parquet needs pyarrow: pip install pyarrow "
                    "(or give an output name ending in .csv.gz)"
                ) from exc
            types = {"str": pa.string(), "int": pa.int32(), "float": pa.float32(), "bool": pa.bool_()}
            self._schema = pa.schema([(name, types[kind]) for name, kind in COLUMNS])
            self._pa = pa
            self._parquet = pq.ParquetWriter(self.path, self._schema, compression="zstd")
        else:
            opener = gzip.open if self.path.endswith(".gz") else open
            self._csv_file = opener(self.path, "wt", newline="", encoding="utf-8")
            self._csv = csv.DictWriter(self._csv_file, fieldnames=COLUMN_NAMES)
            self._csv.writeheader()
        return self

    def write(self, rows):
        self._buffer.extend(rows)
        if len(self._buffer) >= BATCH_ROWS:
            self.flush()

    def flush(self):
        if not self._buffer:
            return
        if self._parquet is not None:
            table = self._pa.Table.from_pylist(self._buffer, schema=self._schema)
            self._parquet.write_table(table)
        else:
            self._csv.writerows(self._buffer)
        self.rows_written += len(self._buffer)
        self._buffer = []

    def __exit__(self, *exc):
        self.flush()
        if self._parquet is not None:
            self._parquet.close()
        if self._csv_file is not None:
            self._csv_file.close()
        return False
