#!/usr/bin/env bash
# Prepare WP5/WP3 predictions for the MATLAB cross-check (wp5_xcheck.m).
# Unzips every WP5 and WP3 .npz (WP3: mlp, teacher, xgb) into plain .npy files and writes the WP3 group IDs (a pickled object array that
# MATLAB cannot read) as text. Format conversion only: no metric is computed here. Project files are only read.
#
# Usage (from anywhere):  WP5_NPY_DIR=/some/work/dir bash revizyon_v22/wp5/matlab_crosscheck/prep_npy.sh
# Needs: unzip, and a Python with numpy (override with PYTHON=/path/to/python).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RES="$(cd "$HERE/../../results" && pwd)"
OUT="${WP5_NPY_DIR:-${TMPDIR:-/tmp}/wp5_npy}"
PY="${PYTHON:-python3}"
rm -rf "$OUT"; mkdir -p "$OUT"
for d in "$RES"/wp5_revision/*/; do
  c="$(basename "$d")"
  compgen -G "${d}seed*_mlp.npz" > /dev/null || continue  # cohort folders only (skips logs, summary, cost, ...)
  for f in "$d"seed*.npz; do b="$(basename "$f" .npz)"; mkdir -p "$OUT/$c/wp5_$b"; unzip -q "$f" -d "$OUT/$c/wp5_$b"; done
  for f in "$RES/wp3/$c"/seed*_mlp.npz "$RES/wp3/$c"/seed*_teacher.npz "$RES/wp3/$c"/seed*_xgb.npz; do
    s="$(basename "$f" .npz)"; mkdir -p "$OUT/$c/wp3_$s"; unzip -q "$f" -d "$OUT/$c/wp3_$s"
  done
done
"$PY" - "$RES" "$OUT" <<'EOF'
import glob, os, sys
import numpy as np
res, out = sys.argv[1], sys.argv[2]
for c in sorted(os.listdir(out)):
    files = [("wp3", f) for f in sorted(glob.glob(f"{res}/wp3/{c}/seed*_mlp.npz")) + sorted(glob.glob(f"{res}/wp3/{c}/seed*_teacher.npz")) + sorted(glob.glob(f"{res}/wp3/{c}/seed*_xgb.npz"))]
    files += [("wp5", f) for f in sorted(glob.glob(f"{res}/wp5_revision/{c}/seed*.npz"))]
    for src, f in files:
        s = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        for key in ("group", "uid"):  # object (pickled) string arrays -> one value per line
            if key in z.files:
                with open(f"{out}/{c}/{src}_{s}/{key}.txt", "w") as fh:
                    fh.write("\n".join(map(str, z[key])) + "\n")
        if "group" in z.files:
            print(c, src, s, "records", len(z["group"]), "groups", len(set(z["group"])))
EOF
echo "prepared: $OUT"
