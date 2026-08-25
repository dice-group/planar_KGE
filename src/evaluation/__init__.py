from pathlib import Path


class ExpDir:
    """Wraps an Experiments/ root so lookups prefer Experiments/paper/<name>
    when present (paper/ holds the curated base-variant reruns), then check
    every other category subfolder run directories were sorted into
    (escalation/, coverage_ladder/, reflexive_sampler/, nr50_e300/, ...),
    falling back to Experiments/<name> directly for anything not yet
    categorized. The category list isn't hardcoded -- any subdirectory of
    the Experiments/ root is a search location, so reorganizing run dirs
    into new category folders never requires touching this class."""

    def __init__(self, root):
        self._root = Path(root)
        self._paper = self._root / "paper"

    def _search_order(self):
        yield self._paper
        if self._root.is_dir():
            for p in sorted(self._root.iterdir()):
                if p.is_dir() and p != self._paper:
                    yield p
        yield self._root

    def __truediv__(self, name):
        for base in self._search_order():
            p = base / str(name)
            if p.exists():
                return p
        return self._root / str(name)

    def glob(self, pattern):
        seen = set()
        for base in self._search_order():
            for p in sorted(base.glob(pattern)):
                if p.name not in seen:
                    seen.add(p.name)
                    yield p

    def __fspath__(self):
        return str(self._root)

    def __str__(self):
        return str(self._root)
