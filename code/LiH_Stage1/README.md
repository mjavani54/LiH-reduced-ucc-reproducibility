# LiH Stage 1 | EST-100913
Run in a fresh folder with Python 3.12 on macOS or Linux. No Git checkout, credentials, Qiskit, GPU or IBM access needed. After installing dependencies, computation is offline. From this directory:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python audit.py smoke
    python audit.py full
    python report.py

Outputs: results_full.zip. Smoke uses only archived matrices at 1.595 Å for two fits; rank runs the complete ranking without optimization. Full includes both. Rerun the same command to resume in a trusted, unmodified directory. For an independent repeat use python audit.py full --output second then python report.py second.zip. Keep the individual results folders until the ZIP is verified. Use a fresh output directory if the environment changes.

## Design
Source: https://github.com/mjavani54/LiH-reduced-ucc-reproducibility at 044a7ea69fb648b500348b2328859611edde4a13. Selected source files, archive data and license included unchanged. inputs.json holds SHA-256 checks. Test environment differs from original paper; use environment.json to report the actual versions. Numerical ties can differ across platforms.

1. Verify archived matrix spectra and reproduce Boundary-46, Partner-47 and archived block order. Rebuild only the ranking geometry with the original embedding at SCF tolerances 1e-10, 1e-12 and 1e-14. Check historical external top-37 membership. Compare indices in the submitted convention; rotations of degenerate virtual orbitals can change individual indices. This is a selection sensitivity experiment, not a new orbital matching study.
2. rankings.json: raw entries by zero-based operator ID are [signed coupling, target diagonal, HF diagonal] in Ha. Scores = absolute coupling / max(d,floor). gap: d=|a-c| (submitted code); absdiff: ||a|-|c||; signed_absdiff: |a|-|c| (literal alternative stress test only). a=target, c=reference. Test 1e-8 and 1e-18 Ha. Zero sets only the singles ranking numerators to zero; never edit Hamiltonians. The transferred compact ten are retained. Compare individual top 37 external additions and whole partner blocks ranked by maximum, lexicographic ties, through first size >=47. A block crossing 47 is never split.
3. ties.json: on archived zero-single scores compare ascending, reverse and 100 seeded exact tie permutations. Also collapse block scores <=1e-14 to zero as a separate exploratory roundoff sensitivity test, not the primary result. Tail doubles at roundoff can outrank zeroed singles. Repeated supports are not independent evidence. Matched controls fix the original 37 doubles and compact ten and enumerate all 10 choices of three external single pairs. This conditions on the original composition; it is not a predictive selector.
4. supports.json and summary.json share zero-based indices. Optimize each distinct support in ascending index order on seven fixed archived Hamiltonians. Original three starts: zero and two reproducible Gaussian starts, L-BFGS-B then BFGS; use lowest observed energy, not a global-minimum certificate. fit files contain all starts. Iteration and evaluation counts are for the winning solver stage of each start only. Inspect optimizer messages, gradients and restart spreads. Energy thresholds are separate from stationarity. Chemical 1.6e-3 Ha; strict 1e-6 Ha; block path target 1e-8 Ha.
5. paths.json: compare archived raw vs zero-single sequential block paths until worst error <=1e-8 Ha on 1.595, 2.5 and 3.0 Å or exhaustion. Evaluate the first crossing on 1.4, 1.8, 2.1 and 2.75 Å. Use the same three cold starts on both paths rather than the historical two-start warm path. Holdout energies never determine the stopping rule. These are previously examined geometries, not fresh prospective data. A fixed-budget failure is not a failure of every larger prefix. This audit does not establish a new selector or practical advantage.
