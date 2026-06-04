import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def _section_body(section_text: str) -> str:
    """Drop the first header line (e.g. 'About Me:') and return the rest."""
    return re.sub(r"^[^\n]+:\s*\n", "", section_text, count=1).strip()


def _section_name(header: str) -> str:
    """Normalize a section header to a short key, e.g. 'About Me' -> 'about'."""
    return header.strip().split()[0].lower()


def _pair_paragraphs(section: str, section_text: str) -> list[Chunk]:
    """Group every two paragraphs of a section into one chunk."""
    paragraphs = _paragraphs(_section_body(section_text))
    chunks: list[Chunk] = []
    for i in range(0, len(paragraphs), 2):
        group = paragraphs[i : i + 2]
        chunks.append(Chunk(text="\n\n".join(group), metadata={"section": section}))
    return chunks


def chunk_profile(text: str) -> list[Chunk]:
    """
    Split a structured profile document into chunks.

    Sections are delimited by '---' dividers. Within each section, paragraphs
    are grouped two at a time so related content stays together (e.g. a job
    description with its tech-stack line, or a pair of 'About' paragraphs).
    """
    raw_sections = re.split(r"\n-{3,}\n", text)
    chunks: list[Chunk] = []

    for raw in raw_sections:
        raw = raw.strip()
        if not raw:
            continue
        header_match = re.match(r"^([^\n:]+):", raw)
        if not header_match:
            continue
        section = _section_name(header_match.group(1))
        chunks.extend(_pair_paragraphs(section, raw))

    return chunks
