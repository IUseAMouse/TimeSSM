"""The measured state of the fourth batch as a Markdown table: one row per subset of the
manifests given (the validated root, the waiting folder), with what was written and under
which licence. docs/DATA_d.md holds the last table made; make it again after each run:

    python scripts/data_d_status.py $DATA/ext_d/manifest.json $DATA/ext_d_stage/manifest.json
"""
import json
import sys
from pathlib import Path


def table(manifests: dict) -> str:
    rows, total = [], [0, 0, 0]
    for where, manifest in manifests.items():
        for name in sorted(manifest):
            e = manifest[name]
            roles = e.get("channels")
            said = sorted({r for r in roles.values() if r}) if isinstance(roles, dict) else []
            rows.append(f"| `{name}` | {where} | {e['freq']} | {e.get('n_items', '')} | {e['n_series']} | {e['n_obs']} | "
                        f"{', '.join(said) or 'aucun'} | {e.get('license', '')} |")
            total = [total[0] + 1, total[1] + e["n_series"], total[2] + e["n_obs"]]
    head = ("| Sous-ensemble | Racine | Cadence | Items | Séries | Points | Rôles présents | Licence |\n"
            "|---|---|---|---|---|---|---|---|\n")
    return head + "\n".join(rows) + f"\n\nTotal : {total[0]} sous-ensembles, {total[1]} séries, {total[2]} points.\n"


if __name__ == "__main__":
    print(table({Path(p).parent.name: json.loads(Path(p).read_text()) for p in sys.argv[1:]}))
