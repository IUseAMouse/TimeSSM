#!/bin/bash
# The training corpus, rebuilt from nothing on a new machine. Nothing of it is kept between
# machines: this script and the fingerprint of the last build (docs/corpus/) are what stays.
#
#     DATA=/workspace/data bash scripts/build_corpus.sh             # every step
#     STEPS="audit merge fingerprint" bash scripts/build_corpus.sh  # some of them
#     EXPECT=docs/corpus/fingerprint.json bash scripts/build_corpus.sh
#
# Steps, each one skipped when its marker $LOGS/<step>.done exists (a rerun resumes):
#   tests       the tests of the repository in the libraries of this machine (the collectors
#               were written under one pandas and run under another: read as nanoseconds, the
#               hourly stamps of a source of corpus v12 fell on one slot in a thousand)
#   base        GiftEvalPretrain downloaded and converted, with identity files   -> $BASE
#   ext_a       collected sources, first batch  (fetch_sources.py,   docs/DATA.md)   -> $DATA/ext_a
#   ext_b       collected sources, second batch (fetch_sources_b.py, docs/DATA_b.md) -> $DATA/ext_b
#   ext_c       collected sources, third batch  (fetch_sources_c.py, docs/DATA_c.md) -> $DATA/ext_c
#   ext_d       collected sources, fourth batch (fetch_sources_d.py, docs/DATA_d.md) -> $DATA/ext_d
#               (sources kept as items: a target and what drives it, with names, units, roles)
#   synthetic   the three synthetic families (fixed seeds)        -> $DATA/syn_v4, syn_template, syn_v8
#   references  GIFT-Eval and the series of fev-bench, the benchmarks nothing may be trained on
#   audit       every real root against every reference, by value -> $DATA/audit/*_verified_5.json
#   merge       all roots linked into $OUT, without the series the audits flagged and without
#               the subsets of $DROP_SUBSETS
#   fingerprint counts and SHA-256 per subset -> $OUT/fingerprint.json, compared with $EXPECT
#
# A collector that fails on one source prints FAILED and goes on: the step then stops here,
# names the sources, and leaves no marker. Rerun it (downloads are cached), or accept a corpus
# without them with ALLOW_FAILED=1; the fingerprint comparison will name what is missing.
#
# Not identical from one build to the next: the live sources (statistical offices, river
# gauges, weather and air stations) revise and extend their data. The base and the synthetic
# families are. The fingerprint comparison says which subsets changed and by how much.
set -u
cd "$(dirname "$0")/.."
DATA=${DATA:-/workspace/data}
OUT=${OUT:-$DATA/corpus}
BASE=${BASE:-$DATA/base}
LOGS=${LOGS:-$DATA/build_logs}
PY=${PY:-python}
WORKERS=${WORKERS:-16}
JEPA=${JEPA:-$(cd .. && pwd)/TimeJEPA}          # the evaluation repository: export_fev_series.py
STEPS=${STEPS:-"tests base ext_a ext_b ext_c ext_d synthetic references audit merge fingerprint"}
DROP_SUBSETS=${DROP_SUBSETS:-"weather wdi_A"}  # the rule of corpus v6 (docs/DATA.md)
MIN_ALIGNED=${MIN_ALIGNED:-5}
EXPECT=${EXPECT:-}
ALLOW_FAILED=${ALLOW_FAILED:-0}
export PYTHONPATH=src:scripts:$JEPA/src${PYTHONPATH:+:$PYTHONPATH}   # the synthetic generators read timejepa
mkdir -p "$LOGS" "$DATA/audit"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOGS/build.log"; }

this_run() { awk '/^#RUN /{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$1"; }   # the log since the last start
collected() {   # collected <step> <log>: a collector's failures stop the build
  local failed
  failed=$(this_run "$2" | grep -c "FAILED" || true)
  if [ "$failed" -gt 0 ] && [ "$ALLOW_FAILED" != 1 ]; then
    say "$1: $failed source(s) failed:"; this_run "$2" | grep "FAILED" | cut -c1-200 | tee -a "$LOGS/build.log"
    return 1
  fi
}

step_tests() { $PY -m pytest tests -q -x -p no:cacheprovider; }
step_base() {
  [ -f "$BASE/manifest.json" ] && { say "base: $BASE exists, kept"; return 0; }
  $PY scripts/build_corpus_v4.py download --raw "$DATA/raw" &&
  $PY scripts/build_corpus_v4.py convert --raw "$DATA/raw" --out "$BASE" --workers "$WORKERS"
}
step_ext_a() { $PY scripts/fetch_sources.py --raw "$DATA/raw_a" --out "$DATA/ext_a" && collected ext_a "$LOGS/ext_a.log"; }
step_ext_b() { $PY scripts/fetch_sources_b.py --raw "$DATA/raw_b" --out "$DATA/ext_b" && collected ext_b "$LOGS/ext_b.log"; }
step_ext_c() { $PY scripts/fetch_sources_c.py --raw "$DATA/raw_c" --out "$DATA/ext_c" && collected ext_c "$LOGS/ext_c.log"; }
step_ext_d() { $PY scripts/fetch_sources_d.py --raw "$DATA/raw_d2" --out "$DATA/ext_d" && collected ext_d "$LOGS/ext_d.log"; }
step_synthetic() {
  $PY scripts/build_synthetic_v4.py --out "$DATA/syn_v4" --workers "$WORKERS" &&
  $PY scripts/build_synthetic_template.py --out "$DATA/syn_template" --workers "$WORKERS" &&
  $PY scripts/build_synthetic_v8.py --out "$DATA/syn_v8" --workers "$WORKERS" &&
  $PY scripts/build_synthetic_items.py --out "$DATA/syn_items" --workers "$WORKERS"
}
step_references() {
  [ -d "$DATA/gift_eval" ] || $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Salesforce/GiftEval', repo_type='dataset', local_dir='$DATA/gift_eval')" || return 1
  [ -d "$DATA/fev_series" ] && return 0
  PYTHONPATH="$JEPA/scripts:$PYTHONPATH" $PY "$JEPA/scripts/export_fev_series.py" --out "$DATA/fev_series"
}
REAL_ROOTS() { for r in "$BASE" "$DATA/ext_a" "$DATA/ext_b" "$DATA/ext_c" "$DATA/ext_d"; do [ -f "$r/manifest.json" ] && echo "$r"; done; }
step_audit() {
  local root ref out
  for root in $(REAL_ROOTS); do
    for ref in gift_eval fev_series; do
      out="$DATA/audit/$(basename "$root")_${ref}.json"
      [ -f "${out%.json}_verified_${MIN_ALIGNED}.json" ] && continue
      say "audit: $(basename "$root") against $ref"
      $PY scripts/audit_overlap.py --gift "$DATA/$ref" --corpus "$root" --out "$out" \
        --verify --all --min-aligned "$MIN_ALIGNED" --workers "$WORKERS" || return 1
    done
  done
}
step_merge() {
  [ -e "$OUT/manifest.json" ] && { say "merge: $OUT exists; move it away or choose another OUT"; return 1; }
  local drops=() roots=() r
  for r in "$DATA"/audit/*_verified_"$MIN_ALIGNED".json; do [ -f "$r" ] && drops+=(--drop "$r"); done
  for r in $(REAL_ROOTS) "$DATA/syn_v4" "$DATA/syn_template" "$DATA/syn_v8" "$DATA/syn_items"; do
    [ -f "$r/manifest.json" ] && roots+=("$r")
  done
  [ ${#drops[@]} -gt 0 ] || { say "merge: no audit report, nothing would be left out"; return 1; }
  # The roots come before --drop-subset, which takes every word after it.
  $PY scripts/merge_corpus.py --out "$OUT" "${drops[@]}" "${roots[@]}" --drop-subset $DROP_SUBSETS
}
step_fingerprint() {
  $PY scripts/corpus_fingerprint.py write --corpus "$OUT" --out "$OUT/fingerprint.json" --workers "$WORKERS" || return 1
  [ -z "$EXPECT" ] && return 0
  $PY scripts/corpus_fingerprint.py compare "$EXPECT" "$OUT/fingerprint.json"
  say "fingerprint: comparison with $EXPECT ended with $? (0 identical, 1 different: see $LOGS/fingerprint.log)"
}

# What the steps need on a new machine, checked before hours of downloads: a collector that
# lacks a module or a tool fails on its source alone, long after the build has started.
missing=""
for module in numpy pandas pyarrow scipy h5py datasets huggingface_hub torch pytest; do
  $PY -c "import $module" 2>/dev/null || missing="$missing python:$module"
done
for tool in git tar unrar unzip; do
  command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"
done
[ -z "$missing" ] || { say "missing on this machine:$missing (pip install the modules, apt-get install the tools)"; exit 1; }

for step in $STEPS; do
  [ -f "$LOGS/$step.done" ] && { say "$step: done before, skipped"; continue; }
  say "$step: start"
  echo "#RUN $(date -u +%FT%TZ)" >> "$LOGS/$step.log"
  if "step_$step" >> "$LOGS/$step.log" 2>&1; then
    date -u +%FT%TZ > "$LOGS/$step.done"; say "$step: done"
  else
    say "$step: FAILED, see $LOGS/$step.log"; exit 1
  fi
done
say "corpus: $OUT"
