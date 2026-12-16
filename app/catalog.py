import json
import os
from dataclasses import dataclass
from pathlib import Path

import psycopg


@dataclass(frozen=True)
class Job:
    id: str
    title: str
    company: str
    description: str
    skills: list[str]

    @property
    def search_text(self):
        return f"{self.title}. {', '.join(self.skills)}. {self.description}"


def demo_jobs():
    path = Path(__file__).with_name("jobs.json")
    return [Job(**row) for row in json.loads(path.read_text(encoding="utf-8"))]


def write_jobs(dsn, jobs, *, update=False):
    update_clause = """DO UPDATE SET title = excluded.title, company = excluded.company,
                       description = excluded.description, skills = excluded.skills"""
    conflict = update_clause if update else "DO NOTHING"
    with psycopg.connect(dsn, connect_timeout=10) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id text PRIMARY KEY,
                title text NOT NULL,
                company text NOT NULL,
                description text NOT NULL,
                skills text[] NOT NULL
            )
        """)
        with connection.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO jobs (id, title, company, description, skills)
                   VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) """ + conflict,
                [(j.id, j.title, j.company, j.description, j.skills) for j in jobs],
            )


def load_jobs():
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        return demo_jobs()
    with psycopg.connect(dsn, connect_timeout=10) as connection:
        rows = connection.execute(
            "SELECT id, title, company, description, skills FROM jobs ORDER BY id"
        ).fetchall()
    return [Job(*row) for row in rows]
