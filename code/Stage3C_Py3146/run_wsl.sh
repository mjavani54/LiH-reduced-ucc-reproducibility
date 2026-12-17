#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
workers=${1:-2}
[[ $workers =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive worker count"; exit 2; }
mode=${2:-full}
[[ $mode == full || $mode == smoke ]] || { echo "Use full or smoke"; exit 2; }
py=${PYTHON:-python3.14}
if [[ -z ${PYTHON:-} ]] && ! command -v "$py" &>/dev/null; then
    py=python3
fi
validate() {
    "$1" -c 'import sys, sysconfig
print(sys.executable, sys.version)
if sys.platform!="linux" or sys.implementation.name!="cpython" or sys.version_info[:3]!=(3,14,6) or sys.version_info.releaselevel!="final" or sysconfig.get_config_var("Py_GIL_DISABLED"):
    sys.exit("Use standard Linux CPython 3.14.6 inside Ubuntu/WSL. See README.md.")'
}
validate "$py"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
for version in 2.5.2 2.6.3; do
    d="runs/$version"
    mkdir -p "$d"
    if [[ ! -e "$d/env/bin/python" ]]; then
        "$py" -m venv "$d/env"
    fi
    p="$d/env/bin/python"
    validate "$p"
    "$p" -m pip install --only-binary=:all: "qiskit==$version" -r requirements.txt
    "$p" -m pip check
    "$p" -m pip freeze > "$d/packages.txt"
    for f in *.py *.json matched_circuit_resources.csv; do
        if [[ -e "$d/$f" ]]; then cmp "$f" "$d/$f"; else cp "$f" "$d/"; fi
    done
    (
        cd "$d"
        {
            env/bin/python -V
            env/bin/python verify.py
            env/bin/python stage3c.py smoke "$workers"
            env/bin/python report.py stage3c_smoke.zip
            if [[ $mode == full ]]; then
                env/bin/python stage3c.py full "$workers"
                env/bin/python report.py
                env/bin/python explicit.py
            fi
        } 2>&1 | tee stage3c.log
    )
done
if [[ $mode == full ]]; then "$py" bundle.py; else echo "Both smoke tests passed."; fi
