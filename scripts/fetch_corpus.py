"""Download a research corpus from arXiv into data/pdf/.

The paper ids are not hardcoded. The script queries the arXiv API per topic and
takes the most relevant results, so the corpus can be regrown or changed by
editing TOPICS rather than by hunting for ids.

arXiv asks API users to identify themselves and to leave a pause between
requests, both of which this does.

    python scripts/fetch_corpus.py --per-topic 4
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

API = "http://export.arxiv.org/api/query"
NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "rag-system-corpus-builder/1.0 (educational portfolio project)"
REQUEST_PAUSE = 3.0

# Deliberately overlapping topics. Papers that discuss the same ideas in
# different words are what make retrieval hard enough to measure.
TOPICS = [
    "transformer architecture attention",
    "word embeddings vector representations",
    "object detection neural network",
    "retrieval augmented generation",
    "dense passage retrieval question answering",
    "knowledge distillation model compression",
    "contrastive learning sentence embeddings",
    "large language model evaluation benchmark",
]


def safe_name(title: str, arxiv_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", title).strip("-").lower()[:60]
    return f"{arxiv_id}-{slug}.pdf"


def search(topic: str, limit: int) -> List[Dict[str, str]]:
    query = urllib.parse.urlencode(
        {
            "search_query": f"all:{topic}",
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        feed = ET.fromstring(response.read())

    papers = []
    for entry in feed.findall("atom:entry", NS):
        entry_id = entry.findtext("atom:id", default="", namespaces=NS)
        title = " ".join((entry.findtext("atom:title", default="", namespaces=NS) or "").split())
        arxiv_id = entry_id.rsplit("/", 1)[-1]
        if not arxiv_id or not title:
            continue
        papers.append({"id": arxiv_id, "title": title, "pdf": f"https://arxiv.org/pdf/{arxiv_id}"})
    return papers


def download(paper: Dict[str, str], target_dir: Path) -> bool:
    destination = target_dir / safe_name(paper["title"], paper["id"].replace("/", "_"))
    if destination.exists():
        print(f"  have   {destination.name}")
        return False

    request = urllib.request.Request(paper["pdf"], headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    except Exception as exc:
        print(f"  failed {paper['id']}: {exc}")
        return False

    if not data.startswith(b"%PDF"):
        print(f"  failed {paper['id']}: not a PDF")
        return False

    destination.write_bytes(data)
    print(f"  got    {destination.name} ({len(data) // 1024} kB)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an arXiv corpus into data/pdf/")
    parser.add_argument("--per-topic", type=int, default=4, help="papers per topic")
    parser.add_argument("--out", default="data/pdf", help="where to write the PDFs")
    args = parser.parse_args()

    target_dir = Path(args.out)
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for topic in TOPICS:
        print(f"\n{topic}")
        try:
            papers = search(topic, args.per_topic)
        except Exception as exc:
            print(f"  search failed: {exc}")
            continue
        for paper in papers:
            if download(paper, target_dir):
                downloaded += 1
            time.sleep(REQUEST_PAUSE)
        time.sleep(REQUEST_PAUSE)

    print(f"\n{downloaded} new papers in {target_dir}")
    print("Next: python -m rag.cli build-index --force")


if __name__ == "__main__":
    main()
