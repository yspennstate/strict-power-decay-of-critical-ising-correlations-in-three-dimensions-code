#!/usr/bin/env bash
# Run every script from its own directory with a per-script time limit. Usage: LIMIT=120 ./run_all.sh
LIMIT="${LIMIT:-120}"
PY="${PYTHON:-python3}"
root="$(cd "$(dirname "$0")" && pwd)"
fail=0
run_one() {
  d="$1"; f="$2"; shift 2
  cd "$root/$d" || return 1
  PYTHONDONTWRITEBYTECODE=1 "$PY" - "$LIMIT" "$f" "$@" <<'PYEOF'
import subprocess, sys, time
lim, f, *a = sys.argv[1:]
t = time.time()
try:
    r = subprocess.run([sys.executable, f] + a, capture_output=True, text=True, timeout=float(lim))
    ok = r.returncode == 0
    print(("PASS " if ok else "FAIL ") + "%5.1fs  %s" % (time.time() - t, f))
    if not ok:
        print((r.stdout[-800:] + r.stderr[-800:]))
    sys.exit(0 if ok else 1)
except subprocess.TimeoutExpired:
    print("TIMEOUT %5.1fs %s" % (time.time() - t, f))
    sys.exit(2)
PYEOF
}
run_one "checks/set1_main_lemmas" "audit2_verify.py"  || fail=1
run_one "checks/set1_main_lemmas" "test_analysis_and_geometry.py"  || fail=1
run_one "checks/set1_main_lemmas" "test_currents_and_exploration.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "audit2_currents_and_folding.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "audit2_end_to_end_bounds.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "audit2_exploration_and_capacity.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "audit2_spectral_and_geometry.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "verify_currents_and_switching.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "verify_diagonal_hankel_and_full_folding.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "verify_end_to_end_tree_and_box_folding.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "verify_exploration_and_folding.py"  || fail=1
run_one "checks/set2_independent_cross_checks" "verify_reflection_spectral_and_geometry.py"  || fail=1
run_one "checks/set3_lower_bound_and_main_theorem" "verify_diagonal_slice_and_harmonic.py"  || fail=1
run_one "checks/set3_lower_bound_and_main_theorem" "verify_lower_section.py"  || fail=1
run_one "checks/set3_lower_bound_and_main_theorem" "verify_main_theorem.py"  || fail=1
run_one "checks/set3_lower_bound_and_main_theorem" "verify_spectral_and_newton.py"  || fail=1
run_one "checks/set4_lower_bound_cross_checks" "verify_lem14_thm16.py"  || fail=1
run_one "checks/set4_lower_bound_cross_checks" "verify_lem15_dss.py"  || fail=1
run_one "checks/set4_lower_bound_cross_checks" "verify_paper_core.py"  || fail=1
exit $fail
