# Stage 3C | Symbolic circuit resources for factorized UCC

Ubuntu/WSL (x86-64): extract into a fresh directory in the Linux filesystem.
Use standard Linux CPython 3.14.6 with venv and pip, not Windows python.exe
or a free-threaded build. Do not reuse an older Stage3C runs folder.
From Stage3C_Py3146 run:

    python3.14 -V
    PYTHON=python3.14 bash run_wsl.sh 2 smoke
    PYTHON=python3.14 bash run_wsl.sh 2
    explorer.exe .

If your interpreter is named python3, substitute python3 above.
If using uv in Ubuntu, you can instead run:

    uv python install 3.14.6
    export PYTHON="$(uv python find 3.14.6)"
    bash run_wsl.sh 2 smoke
    bash run_wsl.sh 2

Smoke mode checks the generators and compiles nine cases per version.
Only the full command makes the results ZIP. The worker start method
is explicitly spawn. Each environment's packages.txt records installed
versions and is included in the results. If installation fails, check
the first pip error before changing any version pins.

The wrapper installs two isolated environments (internet needed), runs
verification, smoke and full compilation plus the explicit synthesis
control, then bundles Stage3C_WSL_results.zip.
Use 1 worker for lower memory. Repeating the wrapper resumes default
compilations in unchanged environments. Use a fresh copy if inputs change.
requirements.txt pins shared dependencies; the wrapper pins Qiskit separately.
The archive supplied as reference is separate and not a required input.

## Design

35 symbolic circuits per version. Gates include Hartree–Fock preparation,
one ordered factor per unbound excitation, no tapering, measurement or noise.
Alpha orbitals precede beta. JW on 20 qubits (LiH), 8 (linear H4), 12
(frozen-core BeH2). No hardware credentials. Seeds 20261012, 17, 73 and
optimization levels 0, 1, 3. Basis u,cx. Unconstrained all-to-all, bidirectional
path, and same-width connected induced heavy-hex patches (BFS from a central
node of distance 3 or 5 parent; see protocol.json for edges). No extra
routing ancillas. Initial layouts chosen by transpiler. Depth is unit gate
depth, not duration; cx_depth filters to two-qubit gates. Each output CX is
checked against allowed directed edges. Compiler version and routing choices
can change counts, even at fixed seeds. These are not device performance data.

The six original circuits come from archived Phase 7D and ADAPT records.
The report compares level 3, seed 20261012, all-to-all with the deposited
matched_circuit_resources.csv. True is required for Qiskit 2.5.2. False
is expected for 2.6.3. The input stage3b_supports.json is a compact extract
of WSL Stage 3B repeat 0 with its source digest: fixed IDs, errors for
one start, and ADAPT IDs at the first retrospective energy crossing.
Paired rows require both methods to meet 1.6 mHa (chem) or 0.05 mHa
(tight). No retrospective energy information is needed to compile a
supplied circuit. The first crossing is not a deployable stopping rule.
The H4 ranking is diagnostic (Stage 2D-3 negative gap).
Seeds are repeated compilations, not independent molecules. Aggregate
ratios are medians of matched ratios, not ratios of marginal medians.

## Synthesis and checks

verify.py compares the signed action of each mapped generator on every
determinant of its fixed particle sector. In these conventions, for
determinant amplitude theta use Qiskit parameter -theta for singles and
+theta for doubles. Each single has two and each double eight mutually
commuting Pauli terms. This does not imply commutation across excitations.
Full H4, seed 20261012 and level 3: verify a nontrivial test state after
accounting for final layout on each topology. This is not an exhaustive
unitary equivalence check for all transpiled circuits.

Default UCC synthesis is delegated to Qiskit. Separately explicit.py
implements each exp(-i c t P) by changing X to Z with H and Y to Z with
SX, cascading CX along nonidentity qubits in ascending order, rotating
the last qubit by RZ(2 c t), and undoing parity and basis changes.
This costs 2(w-1) CX before compilation for Pauli weight w. The ordered
product is exact per excitation because its Pauli strings commute. H4
statevector check against default at nonzero angles precedes 27 explicit
LiH compilations per version: Partner47, Full99 and LiH_rank, level 3.
Do not assume the default compiler uses this same ladder.

Raw default ZIPs contain one JSON per compilation and a protocol.
report.py accepts a raw ZIP and writes version-specific raw, summary and
paired CSVs. Main comparison: level 3, version 2.5.2 for archived results;
report 2.6.3 and the explicit ladder as sensitivity checks. Lower
optimization levels and min/max across seeds are retained. No angles were
pruned using numerical fit values.
