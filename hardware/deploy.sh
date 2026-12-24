#!/usr/bin/env bash
# The default remains first-time FAST-LIO and DDS installation.
set -euo pipefail
root=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
case "${1-}" in
    export|simulate|batch|update_model)
        python_bin=${GO2W_PYTHON:-"$HOME/.local/share/Go2W-Parkour/sim-py310/bin/python"}
        if [[ -z ${GO2W_PYTHON:-} && ! -x $python_bin ]]; then python_bin=python3; fi
        exec "$python_bin" -B "$root/inference/swap.py" "$@" ;;
    --help|-h)
        echo '用法：bash hardware/deploy.sh [--check | 脚本名 [参数...]]'
        echo '无参数时首次安装定位和 DDS。--check 只检查本地配置与源码。'
        echo 'loop 在交互终端申请 3 米循环待命，含本次会话零 CRC 授权提示。loop --version 仅查看本地版本。'
        echo '换 V3 Planner 依次用 export 权重.pt、simulate、update_model [--dry-run]。换包不会启动机器人。'
        echo 'batch 批量验证当前选定的模型，batch --dry-run 仅查看本地计划。'
        echo '可用脚本（省略 .sh）'
        for script in "$root"/scripts/*.sh; do basename "$script" .sh; done
        exit 0 ;;
    --check)
        [[ $# == 1 ]] || exit 2
        bash "$root/scripts/lio_build.sh" --check
        (cd "$root/third_party" && sha256sum -c --quiet sources.sha256 && cd dds && sha256sum -c --quiet SHA256SUMS)
        echo '源码和通信包校验通过。'
        exit 0 ;;
esac
if (( $# )); then
    # Preserve the caller's cwd for relative model paths.
    name=${1%.sh}
    shift
    [[ $name =~ ^[a-z][a-z0-9_]*$ && -f $root/scripts/$name.sh ]] || {
        echo '未知操作，请运行 bash hardware/deploy.sh --help' >&2
        exit 2
    }
    exec bash "$root/scripts/$name.sh" "$@"
fi
bash "$root/scripts/lio_build.sh"
bash "$root/scripts/deploy_dds.sh"
