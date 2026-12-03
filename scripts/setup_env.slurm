#!/bin/bash
#SBATCH --job-name=setup-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=03:00:00
#SBATCH --account=eel5840
#SBATCH --qos=eel5840
#SBATCH --output=results/slurm-setup-%j.out
#SBATCH --error=results/slurm-setup-%j.err

# CPU-only. Builds .conda-env from environment.yml. Do not run this on a login node.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results

module load conda
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if [ -x .conda-env/bin/python ]; then
  conda env update -p .conda-env -f environment.yml
else
  conda env create -p .conda-env -f environment.yml
fi

# Keep ~/.local from shadowing the env during the smoke import.
export PYTHONNOUSERSITE=1
.conda-env/bin/python - <<'PY'
import torch, torchvision, diffusers, transformers, PIL, lpips
from pathlib import Path
for name, mod in [
    ("torch", torch),
    ("torchvision", torchvision),
    ("diffusers", diffusers),
    ("transformers", transformers),
]:
    path = Path(mod.__file__).resolve()
    print(f"{name} {mod.__version__} @ {path}")
    if ".local" in str(path):
        raise SystemExit(f"{name} resolved under ~/.local; env is contaminated")
print("env ok", torch.__version__)
PY
