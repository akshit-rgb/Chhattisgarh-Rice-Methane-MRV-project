"""Static checks: no np.random in ingest/extraction and no stale literals in outputs/docs."""

import re

from mrv.config import load_config


def test_no_nprandom_outside_uncertainty_and_validation() -> None:
    cfg = load_config()
    allowed = {"uncertainty.py", "validation.py"}
    for py in (cfg.root / "src" / "mrv").glob("*.py"):
        if py.name in allowed:
            continue
        text = py.read_text(encoding="utf-8")
        assert not re.search(r"\bnp\.random\b|default_rng|random\.", text), (
            f"Unexpected random call in {py.name}"
        )


def test_no_stale_literals_in_readme_dashboard_or_src() -> None:
    cfg = load_config()
    stale = ["104,478", "121,659", "68,218", "75,412", "258,457.1", "$47.66", "10/10"]
    files = [
        cfg.root / "README.md",
        cfg.root / "index.html",
        *sorted((cfg.root / "src" / "mrv").glob("*.py")),
    ]
    for fp in files:
        text = fp.read_text(encoding="utf-8")
        for lit in stale:
            assert lit not in text, f"Stale literal '{lit}' found in {fp.relative_to(cfg.root)}"
