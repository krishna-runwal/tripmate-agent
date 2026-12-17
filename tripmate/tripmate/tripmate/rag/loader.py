"""Load destination guides and split them into one chunk per section."""

from dataclasses import dataclass
from pathlib import Path

TITLE_PREFIX = "DESTINATION GUIDE:"


@dataclass(frozen=True)
class Chunk:
    city: str
    section: str
    text: str

    def render(self) -> str:
        # The city and section name are part of the text that gets embedded.
        return f"{self.city} | {self.section}: {self.text}"


def parse_guide(content: str) -> list[Chunk]:
    """Parse one guide.

    Format: a 'DESTINATION GUIDE: CITY, COUNTRY' title, an optional 'Note:' line,
    then sections that start with an all-capital heading such as 'VISA & ENTRY'.
    """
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
        if line.upper().startswith(TITLE_PREFIX):
            city = line[len(TITLE_PREFIX):].split(",")[0].strip().title()
        elif line and line.isupper():
            flush()
            section = line.title().replace(" To ", " to ")
        elif line and section and not line.startswith("Note:"):
            lines.append(line)
    flush()
    return chunks


def load_chunks(directory: Path) -> list[Chunk]:
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No destination guides found in {directory}")
    return [chunk for path in files for chunk in parse_guide(path.read_text(encoding="utf-8"))]
