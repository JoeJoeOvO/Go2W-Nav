#!/usr/bin/env bash
# After setup_project + project_pip + project_numpy. Never change system packages.
set -euo pipefail
cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
if [[ ${1:-} == --check ]]; then
    bash lio_build.sh --check
    (cd third_party && sha256sum -c --quiet sources.sha256 && cd dds && sha256sum -c --quiet SHA256SUMS)
    echo '源码和通信包校验通过。'
    exit 0
fi
[[ $# == 0 ]] || exit 2
bash lio_build.sh
bash deploy_dds.sh
bash deploy_tools.sh
