# Stage 2D-1: multi-geometry selection in frozen-core LiH

Ubuntu / WSL, Python 3.12. From the extracted directory:

    python -m pip install -r requirements.txt
    python stage2d1.py smoke
    python report.py stage2d1_smoke.zip
    set -o pipefail
    python -u stage2d1.py full 2>&1 | tee stage2d1_run.log
    python report.py

Repeat the full command to resume unchanged inputs. Use --output repeat for a
new run and python report.py repeat.zip to check it. Do not share an output
directory between concurrent runs. Smoke uses only one old and one new bond;
it is not scientific evidence. Report the full zip and log.

## Fixed exploratory comparison

Use the same mapped orbital indices and frozen-core 2e/10o Hamiltonians as
Stage 2C. Recompute block scores separately at 1.4, 1.595, 2.1, 2.5 and
3.0 angstrom. Abort if partitions, candidate blocks or closed seed differ.
Index alignment assumes the existing orbital mapping; identical index groups
alone do not prove physical equivalence. For each anchor, subspace.py solves
independent shifted doubles blocks and uses doubles-mediated singles, with
no direct singles term in the scores. Rank norms in each common block by
arithmetic mean, root mean square or maximum across anchors, without rescaling.
Break ties after 12 decimal places by the sorted index list.

Compare five single anchors, all ten triples and the five-anchor set.
Start with the closed 12-operator seed; stop before the first complete
block exceeding a total cap of 40. No skipping or partial blocks. Actual
sizes can differ. Freeze all 38 plans before constructing eight new points
(1.43, 1.56, 1.68, 1.83, 2.04, 2.41, 2.72, 2.99 angstrom). These are
interpolation checks, not independent molecules. Known grid = original
16 development points, excluding Stage 2C's six later points.

Fit each distinct sorted support once per geometry using three deterministic
starts, L-BFGS-B then BFGS, lowest recorded energy. Joint pass requires
absolute error vs exact sector diagonalization <=1.6 mHa and infinity norm
of gradient <=1e-7 at every tested point. Inspect solver warnings separately;
no proof of a global minimum. No significance tests: plans share supports
and data. Any best triple identified here requires prospective confirmation.

freeze.json stores rankings, plans and grids; results.json indexes fits.
Set numbers are zero-based lexicographic support positions in results.json.
The fit records include all three starts. audit.json and new.npz describe
the fresh Hamiltonians. stats.json and environment.json track provenance.
report.py checks records, not an independent quantum chemistry calculation.
The single-anchor controls use the same Stage 2C ranking, not ADAPT-VQE.
