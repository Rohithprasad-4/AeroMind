"""Regenerate ``data/schema.sql`` from the ORM metadata.

    python scripts/dump_schema.py

``data/schema.sql`` is documentation, not the schema. Alembic creates the real
tables. This script keeps the readable version honest by generating it from the
same ``app/memory/orm.py`` definitions the migrations come from, so the file
cannot drift into describing a database that no longer exists.

Run it after any schema change, in the same commit as the migration.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy.dialects import postgresql  # noqa: E402
from sqlalchemy.schema import CreateIndex, CreateTable  # noqa: E402

from app.memory.orm import ALL_TABLES  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "schema.sql"

HEADER = f"""\
-- ---------------------------------------------------------------------------
-- AeroMind — PostgreSQL schema (PHASE 2)
--
-- GENERATED FILE. Do not edit.
--   Source:     app/memory/orm.py
--   Regenerate: python scripts/dump_schema.py
--   Generated:  {date.today().isoformat()}
--
-- This file is for reading. The schema is created and evolved by Alembic:
--   alembic upgrade head
--
-- It is kept in the repository so the table design can be reviewed without
-- starting a database, and so schema changes show up as a readable diff in
-- code review rather than only as Python operations in a migration.
-- ---------------------------------------------------------------------------

"""


def main() -> None:
    dialect = postgresql.dialect()
    parts: list[str] = [HEADER]

    for table in ALL_TABLES:
        parts.append(str(CreateTable(table).compile(dialect=dialect)).strip() + ";\n")
        for index in sorted(table.indexes, key=lambda i: i.name or ""):
            parts.append(str(CreateIndex(index).compile(dialect=dialect)).strip() + ";")
        parts.append("")

    OUTPUT.write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(Path.cwd())} ({len(ALL_TABLES)} tables)")


if __name__ == "__main__":
    main()
