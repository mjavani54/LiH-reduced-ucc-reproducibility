# Stage 3B | Single-thread classical benchmark

Use Ubuntu/WSL, Python 3.12, preferably the earlier PySCF environment.
Keep this computer idle, on AC power. Do not launch parallel jobs.
From the extracted directory:

    python -m pip install -r requirements.txt
    python stage3b.py smoke
    python report.py stage3b_smoke.zip
    set -o pipefail
    python -u stage3b.py full 2>&1 | tee stage3b_run.log
    python report.py 2>&1 | tee stage3b_report.log

Outputs: stage3b_full.zip and both logs. Smoke is functional only. Full reuses
completed molecule/repeat checkpoints if interrupted. Prefer a clean extraction
for a continuous benchmark. report.py replays saved runs and writes or replaces
full_setup.csv, full_timings.csv and full_paired.csv. To inspect the reference
archive, extract the outer package separately and give report.py the path to
its inner stage3b_full.zip. Keep local and reference CSVs separate.

## Protocol and accounting

Three serial wall-clock repeats per molecule with deterministic shuffled
method order, single numerical threads, H4 warm-up. Each repeat rebuilds
anchors and test Hamiltonians. Common build time includes mapping (not
additive), integral construction and SCF. Four-electron cases share the first
anchor as orbital reference; only two additional builds are charged to ranking.
LiH builds all three anchors separately with the inherited compact-basis
tracking reference. No shared test-build time is counted in either paired
total. Exact diagonalization for validation, generator creation, file I/O,
imports and exploratory rule development are excluded. Scores are timed
separately. This is a deployment benchmark for already chosen rules, not a
measurement of the cost of discovering them. No hardware shots or speedup.

LiH 2e10o: 38 operators from the established 2.1/2.5/3.0 angstrom RMS rule,
40 cap, checked against frozen membership. The 47-operator partner comparison
is preselected (zero discovery charge), not the primary comparison. Linear H4
and frozen-core BeH2 use the Stage 2D-4 symmetry-restricted RMS prefixes of
10 and 12 respectively, plus symmetry alone (14 and 18). H4 includes a
negative block gap and is diagnostic only. Same retrospective grids as
earlier work. There is no new prospective evidence.

Suffix 1 = zero initialization. Suffix 3 = best of zero and two Gaussian
starts, all three charged. Fixed order ascending. ADAPT: unused fermionic
pool, analytic derivatives, no repeats, maximum absolute gradient rounded
to 12 places, index tie break, append and warm-start BFGS. Same analytic
objective/gradient engine and BFGS settings for all fits, different restart
policies. Full ADAPT stops at max unused derivative below 1e-6 or exhaustion.
screened uses the symmetry pool. First hits (_chem 1.6 mHa; _tight 0.05 mHa)
are oracle comparisons using exact energies retrospectively, not practical
stopping rules. The extra threshold is a sensitivity analysis. First hits
exclude the next pool scan. Missing hits have no first-hit row. Endpoint
rows retain all failures. A joint_call computes objective AND analytic
gradient; pool_derivatives counts individual candidate derivatives.
Optimizer status and gradients are separate from energy eligibility.

Matched comparisons use only geometries meeting the same energy threshold
for both methods. Each paired total includes applicable setup plus that
subset's measured method times. model_cross is the first positive integer
N with fixed setup + N * mean fixed time strictly below adaptive setup +
N * mean adaptive time. Blank if per-point savings are nonpositive. Values
above matched count extrapolate beyond the available data. The model assumes
a repeated mix of comparable geometries and no cached test results.
Machine, threading, orbitals, optimizer and background load matter.
Do not treat the model as a measured universal crossing or claim superiority
from mismatched terminal accuracy. Benchmark selection itself was informed
by the earlier data. The primary comparison is rank1 vs adapt_chem (also
screened_chem when available); inspect rank3 for restart sensitivity.

Only stage3b.py and report.py are entry points. The other modules are
dependencies from the archived LiH and four-electron workflows.
