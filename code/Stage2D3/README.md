# Stage 2D-3 | Four active electrons

Run in Ubuntu/WSL from this directory, Python 3.12:

    python -m pip install -r requirements.txt
    python stage2d3.py smoke
    python report.py stage2d3_smoke.zip
    set -o pipefail
    python -u stage2d3.py full 2>&1 | tee stage2d3_run.log
    python report.py 2>&1 | tee stage2d3_report.log

Outputs: stage2d3_full.zip, exploratory_full.json and both logs. Smoke tests
the first test point of each system only. Full reuses per-geometry checkpoints
in an unchanged environment. For an independent run extract into a new folder.
Run report.py on a full archive to replay and rerun the separate 22-generator
diagnostic (replaces exploratory_full.json in this script's directory).

## Scope and protocol history

Linear equally spaced H4 (R = H-H) and symmetric linear H-Be-H (R = Be-H),
angstrom, STO-3G RHF, Dooh symmetry, frozen Be 1s. Active 4e4o and 4e6o,
36 and 225 determinants at fixed (2,2). Exact = lowest sector eigenvalue,
including core and nuclear energy. Anchors H4 1.2/1.5/1.9; BeH2 1.35/1.7/2.1.
Test H4 0.8/1/1.4/1.6/2, BeH2 1.1/1.45/1.6/1.9/2.3. Some H4 points
are previously studied. Pinned choices are not a formal preregistration.

The first strict attempt stopped before test energies: the smallest shifted
block eigenvalue at H4 1.9 was -0.210286 Ha. The distributed script records
strict_eligible=false for ANY nonpositive or <=1e-8 Ha gap, and additionally
computes a signed diagnostic if every absolute eigenvalue exceeds 1e-8 Ha.
No clipping or anchor replacement. H4 RMS is diagnostic only. BeH2 passes
the strict guard. Strict eligibility concerns selection, not the full or
adaptive baseline. The root-level prior failed protocol hash is not needed.

## Method

Match each geometry directly to anchor one by maximum absolute AO-metric
overlap within core/occupied/virtual and exact irrep, correct signs.
Inspect audit overlaps: matching does not certify orbital continuity.
Signed sector rotations in fermion.py are adapted from the project's
post_review_extension/h4_transfer_validation.py. New pool order: rank,
lexicographic occupied and virtual tuples, alpha before beta. Blocks share
unordered spatial hole and particle labels, grouping the x/y pair. Unlike
LiH there is no transferred seed. Solve (H_BB-E_HF I)u_B=-H_B0 independently
for doubles, then use -H_SD u_D for singles, omitting direct singles.
Rank block norms by RMS or first anchor, rounded to 12 decimals then indices.
Retain the longest whole prefix fitting floor(0.4 N), even for zero scores.
No selection at test geometries; ascending application order and three
deterministic BFGS starts for fixed supports; report lowest energy found.
Full = one ordered product, not conventional exponential UCCSD or FCI.

ADAPT comparison: same fermionic pool, no reuse, append largest absolute
unused analytic derivative (12-decimal ties by index), warm-start one BFGS
fit per step, stop below 1e-6 or exhaustion. First <=1.6 mHa uses exact energy
retrospectively, not a feasible stopping rule. All counts are classical;
timings include unequal restart strategies and do not establish speedup.
Check S^2, optimizer messages and gradients independently of energy passes.
The stored gradient_check is an analytic vs central directional check.
An ADAPT endpoint at BeH2 1.1 slightly exceeded 1e-7 in the reference run.

## Results

Archive includes frozen selections, scores, orbital audits, matrices, every
fit and trajectory, gradient and evaluation counts. report.py replays every
recorded run against saved matrices, not independent integral generation.
The post hoc test removes selected blocks with RMS rounded to zero from BeH2
and refits. It is not the frozen primary rule. No symmetry-only comparator
has established that score ordering was necessary. Further validation must
distinguish symmetry filtering from ranking and compare matched budgets.
