"""Normalize bracketed article numbers without changing the teacher's prose."""

import re

_CODE_OR_ARTICLE = re.compile(
    r"(?P<fence>`{3,}|~{3,})[\s\S]*?(?:(?P=fence)|\Z)"
    r"|(?P<ticks>`{1,2})(?!`)[^\n]*?(?P=ticks)(?!`)"
    r"|\[\s*(?P<articles>\d+\.\d+(?:\s*[,;]\s*\d+\.\d+)*)\s*\]"
)
_ARRAY_PREFIX = re.compile(r"(?:\b[A-Za-z_]\w*(?:\.\w+)*\(|\b\w+\s*=(?!=))[ \t]*$")


def normalize_citations(text, articles):
    def replace_group(match):
        group = match.group("articles")
        if group is None:
            return match.group(0)
        # An unfenced expression such as np.diag([0.1, 0.1]) is also code.
        start = text.rfind("\n", 0, match.start()) + 1
        if _ARRAY_PREFIX.search(text, start, match.start()):
            return match.group(0)
        identifiers = re.findall(r"\d+\.\d+", group)
        unknown = set(identifiers).difference(articles)
        if unknown:
            raise ValueError(f"Unknown constitution article: {', '.join(sorted(unknown))}")
        return " ".join(f"[{identifier}]" for identifier in identifiers)

    return _CODE_OR_ARTICLE.sub(replace_group, text)
