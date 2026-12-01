"""
The tables of the public card of a built corpus, from its manifest: what it is made of, the
licences of the collected sources, one row per source, the subsets taken from GiftEvalPretrain
and the synthetic families.

    python scripts/dataset_card.py /workspace/data/corpus/manifest.json [docs] > tables.md

A subset is synthetic when its name starts with "synth" (as the sampler reads it), collected
when its builder wrote a licence, and of the base (GiftEvalPretrain) otherwise. The holder of
a source is read in the tables of docs/ (DATA*.md, sources_d/*.md: third column), where each
source is described; a collected subset that no table names stops the script.
"""

import collections
import json
import re
import sys
from pathlib import Path

SHARE_ALIKE = ("ODbL", "CC-BY-SA")


def licence(text: str) -> str:
    """The licence as the card names it: the collectors wrote the same one in several ways."""
    low = text.lower()
    if ";" in text:
        return text
    if text.startswith("CC0"):
        return "CC0-1.0"
    if "public domain" in low or "government work" in low:
        return "Public domain"
    if "etalab" in low or text.startswith("Licence Ouverte"):
        return "Licence Ouverte 2.0 (Etalab)"
    if text == "Open Government Licence v3.0":
        return "OGL-UK-3.0"
    if text.startswith("Eurostat"):
        return "Eurostat re-use policy (source acknowledged)"
    return text


def holders(docs: Path) -> dict:
    """Subset -> holder, from the rows of the source tables: names in backticks, rate, holder, ...
    A name written _15T takes the stem of the name before it; kelmarsh_* stands for its subsets."""
    found = {}
    for doc in sorted(docs.glob("DATA*.md")) + sorted(docs.glob("sources_d/*.md")):
        for line in doc.read_text().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not line.startswith("| `") or len(cells) < 5:
                continue
            last = None
            for name in re.findall(r"`([^`]+)`", cells[0]):
                if name.startswith("_") and last:
                    name = last.rsplit("_", name.count("_"))[0] + name
                else:
                    last = name
                found.setdefault(name, cells[2])
    return found


def holder_of(name: str, found: dict) -> str:
    if name in found:
        return found[name]
    stems = [k for k in found if k.endswith("*") and name.startswith(k[:-1])]
    if not stems:
        raise SystemExit(f"{name}: no table of docs/ names this subset")
    return found[max(stems, key=len)]


def kind(name: str, entry: dict) -> str:
    return "synthetic" if name.startswith("synth") else "collected" if entry.get("license") else "base"


def counts(rows) -> str:
    rows = list(rows)
    return f"{len(rows)} | {sum(e['n_series'] for e in rows):,} | {sum(e['n_obs'] for e in rows) / 1e9:.3f}"


def tables(manifest: dict, docs: Path = Path(__file__).resolve().parents[1] / "docs") -> str:
    found = holders(docs)
    by = collections.defaultdict(dict)
    for name, e in manifest.items():
        by[kind(name, e)][name] = e
    out = ["| Part | Subsets | Series | Points (billions) |", "|---|---|---|---|"]
    out += [f"| {label} | {counts(by[k].values())} |" for k, label in (
        ("base", "GiftEvalPretrain, converted"), ("collected", "Collected sources"), ("synthetic", "Synthetic"))]
    out += [f"| All | {counts(manifest.values())} |", ""]

    per = collections.defaultdict(list)
    for e in by["collected"].values():
        per[licence(e["license"])].append(e)
    out += ["| Licence of the source | Subsets | Series | Points (billions) | Share-alike |", "|---|---|---|---|---|"]
    out += [f"| {name} | {counts(rows)} | {'yes' if name.startswith(SHARE_ALIKE) else ''} |"
            for name, rows in sorted(per.items(), key=lambda kv: -sum(e["n_obs"] for e in kv[1]))]
    out.append("")

    sources = collections.defaultdict(list)          # subsets of one origin under one licence: one row
    for name, e in by["collected"].items():
        sources[(e.get("origin", ""), licence(e["license"]), e.get("domain", ""), holder_of(name, found))].append((name, e))
    out += ["| Subsets | Cadence | Series | Points | Domain | Holder | Licence | Origin |", "|---|---|---|---|---|---|---|---|"]
    for (origin, lic, domain, holder), rows in sources.items():
        names = ", ".join(f"`{n}`" for n, _ in rows)
        freqs = ", ".join(dict.fromkeys(e["freq"] for _, e in rows))
        out.append(f"| {names} | {freqs} | {sum(e['n_series'] for _, e in rows):,} | "
                   f"{sum(e['n_obs'] for _, e in rows):,} | {domain} | {holder} | {lic} | {origin} |")
    out.append("")

    out += ["Subsets converted from GiftEvalPretrain: " + ", ".join(f"`{n}`" for n in by["base"]) + ".", ""]
    families = collections.defaultdict(list)
    for name, e in by["synthetic"].items():
        families[name.rsplit("_", 1)[0]].append(e)         # synth_<kind>_<cadence>
    out += ["| Synthetic family | Subsets | Series | Points (billions) |", "|---|---|---|---|"]
    out += [f"| `{name}` | {counts(rows)} |" for name, rows in families.items()]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(tables(json.loads(Path(sys.argv[1]).read_text()), *map(Path, sys.argv[2:3])))
