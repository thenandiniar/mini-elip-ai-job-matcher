"""Build the GitHub Pages demo from the shared app UI and sample catalog."""
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    jobs = json.loads((ROOT / "app/jobs.json").read_text(encoding="utf-8"))
    vectors = json.loads((ROOT / "demo/vectors.json").read_text(encoding="utf-8"))
    if set(vectors) != {job["id"] for job in jobs} or any(len(vector) != 384 for vector in vectors.values()):
        raise ValueError("Demo embeddings must cover the bundled jobs")
    for source in ("app/jobs.json", "demo/vectors.json", "demo/demo.mjs"):
        shutil.copy2(ROOT / source, site)
    html = (ROOT / "app/index.html").read_text(encoding="utf-8")
    html = html.replace('<a href="/docs">API docs</a>', (
        '<a href="https://github.com/thenandiniar/mini-elip-ai-job-matcher">Source code</a>'
    ))
    html = html.replace(
        "Explore demo jobs by interest and see how your skills line up.",
        "Explore fictional jobs with a matching model that runs in your browser.",
    )
    start = html.index("<section>\n<h2>Job assistant</h2>")
    end = html.index("</section>", start) + len("</section>")
    html = html[:start] + html[end:]
    html = html[:html.index("byId('agent').addEventListener")] + "</script>\n</body></html>\n"
    html = html.replace("<script>", "<script type=\"module\">\nimport { demoSearch } from './demo.mjs';", 1)
    html = html.replace("const history = [];\n", "")
    start = html.index("async function post(")
    end = html.index("function tagRow(", start)
    html = html[:start] + html[end:]
    html = html.replace("post('/api/matches', {", "demoSearch({")
    html = html.replace("Searching the job catalog…", "Searching the catalog. The first search loads the matching model…")
    html = html.replace("const modes = {", (
        "const modes = {browser_hybrid: 'Keyword and semantic matching', "
        "browser_lexical: 'Keyword matching · semantic model unavailable', "
    ))
    (site / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
