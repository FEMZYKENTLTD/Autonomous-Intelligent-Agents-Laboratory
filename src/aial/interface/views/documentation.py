"""Project documentation from the repository's docs folder."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

# src/aial/interface/views/documentation.py -> repository root is four levels above this folder
ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT / "docs" / "AIAL_Practical_Report.docx"
_MERMAID = re.compile(r"```mermaid\n(.*?)```", re.DOTALL)
_IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)[ \t]*$", re.MULTILINE)  # on its own line
_INLINE_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_FILE_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\((?!https?:|mailto:|#)([^)\s]+)\)")


def documents() -> dict[str, Path]:
    """Markdown documents available in this checkout, by title."""
    paths = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    found = {}
    for path in paths:
        if path.is_file():
            first = path.read_text(encoding="utf-8").lstrip().splitlines()
            title = first[0].lstrip("# ").strip() if first else path.stem
            found[f"{title} ({path.relative_to(ROOT)})"] = path
    return found


def _name_file(match: re.Match) -> str:
    """A link to another repository file would be broken inside the app, so name the file."""
    label, target = match.group(1), match.group(2)
    if label.strip("`") == target:
        return f"`{target}`"
    return f"{label} (`{target}`)"


def _markdown(text: str) -> None:
    text = _INLINE_IMAGE.sub(r"*[image: \1]*", _FILE_LINK.sub(_name_file, text))
    if text.strip():
        st.markdown(text)


def _prose(text: str, folder: Path) -> None:
    """Markdown with the repository's own images displayed where they appear."""
    pieces = _IMAGE.split(text)  # text, alt, source, text, alt, source, ..., text
    for index in range(0, len(pieces), 3):
        _markdown(pieces[index])
        if index + 2 < len(pieces):
            caption, source = pieces[index + 1], pieces[index + 2]
            image = (folder / source).resolve()
            if image.is_file() and image.is_relative_to(ROOT):
                st.image(str(image), caption=caption or None)
            else:
                _markdown(f"*[image: {caption}]*")


def _show(path: Path) -> None:
    parts = _MERMAID.split(path.read_text(encoding="utf-8"))
    for index, part in enumerate(parts):
        if index % 2:
            with st.expander("Diagram source (Mermaid - GitHub renders it as a diagram)"):
                st.code(part, language="text")
        else:
            _prose(part, path.parent)


def render() -> None:
    st.title("Project Documentation")
    available = documents()
    if REPORT.is_file():
        st.download_button(
            "Download the practical report (DOCX)",
            REPORT.read_bytes(),
            REPORT.name,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            type="primary",
        )
    if not available:
        st.info("The documentation is part of the source repository (docs/ folder).")
        return
    choice = st.selectbox("Document", list(available))
    with st.container(border=True):
        _show(available[choice])
