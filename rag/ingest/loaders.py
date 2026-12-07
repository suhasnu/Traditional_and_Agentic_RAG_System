"""Load every supported file under a directory into LangChain documents.

Each document carries where it came from, so a citation can be built later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List

from ..logging_setup import get_logger

log = get_logger(__name__)


def _pdf_loader(path: Path):
    from langchain_community.document_loaders import PyPDFLoader

    return PyPDFLoader(str(path))


def _text_loader(path: Path):
    from langchain_community.document_loaders import TextLoader

    return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)


def _csv_loader(path: Path):
    from langchain_community.document_loaders import CSVLoader

    return CSVLoader(str(path))


def _excel_loader(path: Path):
    from langchain_community.document_loaders.excel import UnstructuredExcelLoader

    return UnstructuredExcelLoader(str(path))


def _word_loader(path: Path):
    from langchain_community.document_loaders import Docx2txtLoader

    return Docx2txtLoader(str(path))


def _json_loader(path: Path):
    from langchain_community.document_loaders import JSONLoader

    return JSONLoader(str(path), jq_schema=".", text_content=False)


# Extension to loader factory. Imports happen inside the factories so a missing
# optional dependency only fails for the file types that need it.
LOADERS: Dict[str, Callable[[Path], Any]] = {
    ".pdf": _pdf_loader,
    ".txt": _text_loader,
    ".md": _text_loader,
    ".csv": _csv_loader,
    ".xlsx": _excel_loader,
    ".xls": _excel_loader,
    ".docx": _word_loader,
    ".json": _json_loader,
}

SKIP_DIRS = {"vector_store", "faiss_store", ".git", "__pycache__", ".ipynb_checkpoints"}


def load_all_documents(data_dir: str | Path) -> List[Any]:
    data_path = Path(data_dir).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    log.info("Scanning %s", data_path)
    documents: List[Any] = []
    failures = 0

    for file_path in sorted(p for p in data_path.rglob("*") if p.is_file()):
        if any(part in SKIP_DIRS for part in file_path.parts):
            continue
        factory = LOADERS.get(file_path.suffix.lower())
        if factory is None:
            continue

        relative = file_path.relative_to(data_path).as_posix()
        try:
            loaded = factory(file_path).load()
        except Exception as exc:
            failures += 1
            log.warning("Skipped %s: %s", relative, exc)
            continue

        for doc in loaded:
            doc.metadata["source"] = relative
            doc.metadata["source_file"] = file_path.name
            doc.metadata["file_type"] = file_path.suffix.lower().lstrip(".")
        documents.extend(loaded)
        log.info("Loaded %-40s %3d document(s)", relative, len(loaded))

    log.info("Loaded %d documents from %d files (%d skipped)", len(documents), len({d.metadata["source"] for d in documents}), failures)
    return documents
