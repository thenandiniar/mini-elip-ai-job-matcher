"""Upsert a JSON catalog into PostgreSQL."""
import argparse
import json
import os
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, TypeAdapter

from .catalog import Job, write_jobs


ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Skill = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class JobRecord(BaseModel):
    id: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,80}$")]
    title: ShortText
    company: ShortText
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2500)]
    skills: list[Skill] = Field(max_length=40)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    arguments = parser.parse_args()
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        parser.error("Set DATABASE_URL before importing jobs")
    records = TypeAdapter(list[JobRecord]).validate_python(
        json.loads(arguments.catalog.read_text(encoding="utf-8"))
    )
    if len({record.id for record in records}) != len(records):
        parser.error("Job IDs must be unique within a catalog file")
    write_jobs(dsn, [Job(**record.model_dump()) for record in records], update=True)
    print(f"Upserted {len(records)} jobs")


if __name__ == "__main__":
    main()
