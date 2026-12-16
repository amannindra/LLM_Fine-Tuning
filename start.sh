#!/usr/bin/env bash
# Run on the VS Code login host after salloc: bash start_jupyter.sh [job_id] [port]
set -eo pipefail
die() { echo "$*" >&2; exit 1; }
job=${1:-${SLURM_JOB_ID:-}}
port=${2:-8888}
[[ $port =~ ^[1-9][0-9]{3,4}$ ]] && ((port >= 1024 && port <= 65535)) || die "Choose a port from 1024 to 65535."
if [[ -z $job ]]; then
  ids=$(squeue -h -u "$USER" -t RUNNING -o '%i')
  [[ $ids =~ ^[0-9]+$ ]] || die "Run squeue -u $USER and specify your running GPU job ID as argument 1."
  job=$ids
fi
[[ $job =~ ^[0-9]+$ ]] || die "Expected a numeric SLURM job ID."
nodes=$(squeue -h -u "$USER" -j "$job" -t RUNNING -o '%N')
[[ -n $nodes ]] || die "No running allocation found for job $job."
hosts=$(scontrol show hostnames "$nodes")
node=${hosts%%$'\n'*}
[[ $node =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]] || die "Invalid node name."
[[ $(hostname -s) != "$node" ]] || die "Run this from the VS Code login node before SSHing to the GPU."
echo "Job $job on $node. Paste the printed token URL into VS Code. Keep this terminal open."
# One interactive SSH connection handles both the tunnel and Jupyter.
exec ssh -tt -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L "127.0.0.1:$port:127.0.0.1:$port" "$node" "bash -ic '
    set -e
    conda activate LLM_fineTuning
    cd ~
    python -c \"import jupyterlab, ipykernel\" || python -m pip install jupyterlab ipykernel
    python -m ipykernel install --user --name LLM_fineTuning --display-name \"Python (LLM_fineTuning)\"
    exec python -m jupyterlab --no-browser --ip=127.0.0.1 --port=$port --ServerApp.port_retries=0
  '"
