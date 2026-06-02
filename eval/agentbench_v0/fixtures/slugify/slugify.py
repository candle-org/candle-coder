import re


def slugify(title: str) -> str:
    lowered = title.lower().strip()
    return re.sub(r"\s+", "-", lowered)
