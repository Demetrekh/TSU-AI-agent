"""Read the syllabus text files with the LLM and save the course JSON, without touching Qdrant.

Usage (from anywhere; relative paths are taken from the project root):
    python -m scripts.extract_courses                  # data/ -> data/courses.json
    python -m scripts.extract_courses data -o out.json

Review / edit the JSON, then load it with `python -m scripts.ingest_courses data/courses.json`.
The extraction itself is in app/services/syllabus.py.
"""

import argparse
import json
import logging

from app.config import DATA_DIR, get_settings
from app.logging_config import setup_logging
from app.services.syllabus import extract_courses, resolve_path

logger = logging.getLogger("extract")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=str(DATA_DIR), help="Folder of syllabus files (default: data)")
    parser.add_argument("-o", "--output", help="Output JSON (default: <folder>/courses.json)")
    args = parser.parse_args()

    setup_logging(get_settings())
    folder = resolve_path(args.folder)
    output = resolve_path(args.output) if args.output else folder / "courses.json"
    courses = extract_courses(folder)
    output.write_text(json.dumps(courses, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %d courses to %s", len(courses), output)


if __name__ == "__main__":
    main()
