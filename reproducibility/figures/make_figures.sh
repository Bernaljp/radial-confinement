#!/bin/bash
# Rebuild every figure and table of the paper from the per-run records.
#
#   RADCONF_RECORDS=/path/to/records reproducibility/figures/make_figures.sh            # every step, in order
#   RADCONF_RECORDS=/path/to/records reproducibility/figures/make_figures.sh fig1 layout # some steps
#
# RADCONF_RECORDS: the folder that holds factorial/, sweeps/, capacity/ and ablation6/ (one subfolder per run with
# metrics.json and rollouts.npz), as written by scripts/run_grid.py. Outputs go to RADCONF_FIGURES (default
# figures_out/ in the repository). WORKERS (default 8) single-threaded processes run the retraining steps.
#
# Steps:
#   fig1     Fig. 1 (from the systems' equations; no records needed)
#   fields   retrain the four Hopf models of Fig. 4A exactly and save their fields (4 runs)
#   models   retrain the 120 Lorenz models of Fig. 2 exactly (vanilla and RD data-derived) and save them
#   fig2     Fig. 2: diagnostics of the 120 models, the two field slices, the figure
#   layout   Figs. 3 and 4 and figs. S1 to S3 (Fig. 4 needs the fields step)
#   tables   Tables S1 to S9 (tables.md) and Table B2 (table_B2.md)
# The retraining steps compare every retrained run with its stored record (check.json files next to the outputs).
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${RADCONF_RECORDS:?set RADCONF_RECORDS to the records folder (factorial/, sweeps/, capacity/, ablation6/)}"
export RADCONF_RECORDS
export RADCONF_FIGURES=${RADCONF_FIGURES:-$PWD/figures_out}
export PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-8}
D=reproducibility/figures
mkdir -p "$RADCONF_FIGURES"
one() { OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$@"; }
export -f one

for step in ${*:-fig1 fields models fig2 layout tables}; do
  echo "== $step"
  case $step in
    fig1) "$PY" $D/fig1.py ;;
    fields)
      cell=$("$PY" -c "import sys; sys.path.insert(0, '$D'); import panels as P; print(*P.cell5())")
      for m in unc rdo_sh rdo_shn rdf; do echo "$D/retrain_capture.py S3 $m $cell"; done \
        | xargs -P "$WORKERS" -L 1 bash -c 'one "$@"' _ ;;
    models)
      for m in unc rdf; do for reg in ss_noT ss_cleanT ss_noisyT ms_noT ms_cleanT ms_noisyT; do
        for w in 64 256; do for s in 0 1 2 3 4; do echo "$D/capture_models.py $m $reg $w $s"; done; done
      done; done | xargs -P "$WORKERS" -L 1 bash -c 'one "$@"' _ ;;
    fig2)
      "$PY" $D/analyze_models.py "$WORKERS"
      "$PY" $D/field_slices.py wing+ -20 22 -14 28
      "$PY" $D/field_slices.py wing- -20 22 -14 28
      "$PY" $D/fig2.py ;;
    layout) "$PY" $D/layout.py ;;
    tables)
      "$PY" $D/tables.py
      "$PY" $D/table_b2.py > "$RADCONF_FIGURES/table_B2.md" ;;
    *) echo "unknown step: $step"; exit 1 ;;
  esac
done
grep -h '"identical"' "$RADCONF_FIGURES"/cache/field_*.check.json "$RADCONF_FIGURES"/fig2/models/*.check.json 2>/dev/null \
  | sort | uniq -c | sed 's/^/retrained runs: /' || true
