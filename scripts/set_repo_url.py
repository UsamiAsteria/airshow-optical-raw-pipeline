import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER = "https://github.com/<YOUR_GITHUB_USER>/airshow-optical-pipeline.git"


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/set_repo_url.py https://github.com/<user>/<repo>.git")
        sys.exit(1)
    url = sys.argv[1].strip()
    targets = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "prompts" / "COPY_PASTE_PROMPT_CN.md",
        REPO_ROOT / "prompts" / "COPY_PASTE_PROMPT_EN.md",
        REPO_ROOT / "skills" / "airshow-offline-docker-pipeline" / "SKILL.md",
    ]
    for p in targets:
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            if PLACEHOLDER in txt:
                p.write_text(txt.replace(PLACEHOLDER, url), encoding="utf-8")
                print(f"Updated: {p}")


if __name__ == "__main__":
    main()
