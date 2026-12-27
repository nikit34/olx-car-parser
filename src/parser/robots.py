"""robots.txt read the way RFC 9309 defines it, wildcards included.

Each reader keeps the rules that shape it in its own ``robots_allows``. This
module is for the file as it stands today: a classified edits it without
telling anybody, and the runner asks the live copy before every request.
``urllib.robotparser`` is not enough, because it treats ``*`` inside a path as
a literal and every rule that matters here contains one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _pattern(rule: str) -> re.Pattern:
    anchored = rule.endswith("$")
    body = rule[:-1] if anchored else rule
    return re.compile(".*".join(re.escape(part) for part in body.split("*"))
                      + ("$" if anchored else ""))


@dataclass(frozen=True)
class Robots:
    """The rules one agent has to follow: ``(length, allowed, pattern)``."""

    rules: tuple[tuple[int, bool, re.Pattern], ...] = ()

    @classmethod
    def parse(cls, text: str, agent: str) -> "Robots":
        """The group naming *agent*, or the ``*`` group when no group does."""
        groups: dict[str, list[tuple[int, bool, re.Pattern]]] = {}
        names: list[str] = []
        reading_rules = False
        for line in str(text or "").splitlines():
            key, _, value = line.split("#", 1)[0].partition(":")
            key, value = key.strip().lower(), value.strip()
            if key == "user-agent":
                if reading_rules:
                    names, reading_rules = [], False
                names.append(value.lower())
                groups.setdefault(value.lower(), [])
            elif key in ("allow", "disallow"):
                reading_rules = True
                if value:
                    rule = (len(value), key == "allow", _pattern(value))
                    for name in names:
                        groups[name].append(rule)
        return cls(tuple(groups.get(agent.lower(), groups.get("*", []))))

    def allows(self, path: str) -> bool:
        """The longest matching rule decides, and a tie goes to ``Allow``."""
        matched = [(length, allowed) for length, allowed, pattern in self.rules
                   if pattern.match(path)]
        return max(matched)[1] if matched else True
