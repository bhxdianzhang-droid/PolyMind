from __future__ import annotations

import json
from pathlib import Path
import re


class ReflectiveMemory:
    DEFAULT_PRIORS = {
        "code": [
            "Check boundary inputs (empty, single element, duplicates) and off-by-one loop bounds before rewriting.",
            "Verify exact return type (list vs tuple vs int) and parameter order against the example test.",
            "Trace the algorithm on a minimal failing example to isolate logic bugs vs edge-case bugs.",
        ],
        "math": [
            "Re-read every constraint in the problem statement and verify no condition or sign was dropped.",
            "Independently recompute intermediate arithmetic/algebra and plug the candidate answer back into the problem.",
            "Check domain restrictions (integers, positive values, distinctness) and simplify the final answer cleanly.",
        ],
        "qa": [
            "Locate the exact bridge entity in paragraph 1 before checking the second-hop attribute in paragraph 2.",
            "Do not confuse similarly named entities; verify dates and relations directly against verbatim sentences.",
            "Output ONLY the minimal exact entity, date, or yes/no requested by the question.",
        ],
    }

    def __init__(self, entries: dict[str, list[str]] | None = None):
        self.entries = entries or {k: list(v) for k, v in self.DEFAULT_PRIORS.items()}

    def retrieve(self, family: str, k: int = 3) -> str:
        items = self.entries.get(family, self.DEFAULT_PRIORS.get(family, []))[:k]
        return "\n".join(f"- {item}" for item in items)

    @classmethod
    def from_trajectories(cls, path: str | Path) -> "ReflectiveMemory":
        by_fam: dict[str, list[str]] = {"code": [], "math": [], "qa": []}
        p = Path(path)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                fam = rec.get("family", "")
                brief = rec.get("brief", "")
                if fam in by_fam and brief and len(by_fam[fam]) < 8:
                    m = re.search(r"(?i)Revise\s*:\s*(.+)", brief)
                    if m:
                        by_fam[fam].append(m.group(1).strip()[:180])
        for fam in by_fam:
            if len(by_fam[fam]) < 3:
                by_fam[fam].extend(cls.DEFAULT_PRIORS[fam])
        return cls(by_fam)
