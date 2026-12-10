"""Write single-section skills for the section ablation: skills/blind/ablation_<source>__s<k>/skill.md (every
skill the runs use is named skill.md, because the harness shows the model the file name; see skills/README.md).
The paper's ablation uses source agent_specific.

Each file keeps the source's "# " title line and exactly one of its five "## " sections, verbatim.
A trailing attribution block (a line "---" and the lines after it, as in textbook.md) is kept in every file.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "skills"
SOURCES = ["agent_specific"]


def split(text):
    lines = text.rstrip("\n").split("\n")
    assert lines[0].startswith("# "), "first line must be the title"
    title = lines[0]
    footer = []
    if "---" in lines:
        i = lines.index("---")
        lines, footer = lines[:i], lines[i:]
    sections, cur = [], None
    for line in lines[1:]:
        if line.startswith("## "):
            cur = [line]
            sections.append(cur)
        elif cur is not None:
            cur.append(line)
        else:
            assert not line.strip(), f"text between title and first section: {line!r}"
    return title, ["\n".join(s).strip("\n") for s in sections], footer


def main():
    for src in SOURCES:
        title, sections, footer = split((ROOT / f"{src}.md").read_text())
        assert len(sections) == 5, (src, len(sections))
        for k, body in enumerate(sections, 1):
            parts = [title, body] + (["\n".join(footer)] if footer else [])
            text = "\n\n".join(parts) + "\n"
            blind = ROOT / "blind" / f"ablation_{src}__s{k}"
            blind.mkdir(parents=True, exist_ok=True)
            (blind / "skill.md").write_text(text)
            print(blind / "skill.md", body.split("\n")[0])


if __name__ == "__main__":
    main()
