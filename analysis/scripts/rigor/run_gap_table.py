"""Write the generalization-gap tables (train, validation, held-out, era metrics) for F1 and F2."""

from __future__ import annotations

import logging

from rigor.gaptable import write_gap_tables

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

if __name__ == "__main__":
    t = write_gap_tables()
    logging.getLogger("run_gap_table").info("wrote %d rows", len(t))
