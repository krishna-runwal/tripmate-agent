"""Load destination guides and split them into one chunk per section."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    city: str
    section: str
    text: str

    def render(self) -> str:
        return f"{self.city} | {self.section}: {self.text}"


def parse_guide(content: str) -> list[Chunk]:
    city, section = "", ""
    lines: list[str] = []
    chunks: list[Chunk] = []

    def flush() -> None:
        body = " ".join(lines).strip()
        if city and section and body:
            chunks.append(Chunk(city, section, body))
        lines.clear()

    for line in content.splitlines():
        line = line.strip()
        if line.startswith("## "):
            flush()
            section = line[3:].strip()
        elif line.startswith("# "):
            city = line[2:].strip()
        elif line and section and not line.startswith(">"):
            lines.append(line)
    flush()
    return chunks


def load_chunks(directory: Path) -> list[Chunk]:
    files = sorted(directory.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No destination guides found in {directory}")
    return [chunk for path in files for chunk in parse_guide(path.read_text(encoding="utf-8"))]