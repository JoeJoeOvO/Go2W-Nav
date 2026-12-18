# Shared desktop checks. Keep deployment-specific values in the ignored device.local.
set -euo pipefail
cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
if [[ ! -f device.local ]]; then
    echo '请先按 hardware/README.md 创建本机 device.local' >&2
    exit 1
fi
source ./device.local
[[ $dev =~ ^[a-zA-Z0-9_.:-]+$ && $pin =~ ^SHA256:[A-Za-z0-9+/]{43}$ ]] || {
    echo '请核对网卡名称和 ED25519 指纹。' >&2
    exit 1
}
/usr/bin/python3 -IB -c 'import ipaddress,sys
for ip in sys.argv[1:]:
    if str(ipaddress.IPv4Address(ip)) != ip: sys.exit("IPv4 地址格式不正确")' "$host" "$src" "$lidar"
route=$(ip -4 route get "$host" | head -1)
if [[ " $route " != *" dev $dev "* || " $route " != *" src $src "* || " $route " == *" via "* ]]; then
    echo '请检查电脑的机器人直连网卡和地址。' >&2
    exit 1
fi
# Restrict ssh to the exact previously accepted key, including when known_hosts contains multiple entries.
known=$(mktemp)
trap 'rm -f -- "$known"' EXIT
ssh-keygen -F "$host" -f "$HOME/.ssh/known_hosts" | awk '$2=="ssh-ed25519"' > "$known" || true
if [[ $(wc -l < "$known") != 1 ]] || [[ $(ssh-keygen -lf "$known" -E sha256 | awk '{print $2}') != "$pin" ]]; then
    echo '本机未找到唯一匹配的 Orin 指纹，已停止。' >&2
    exit 1
fi
if [[ ${1:-} == --check ]]; then
    echo '本机路由和已保存指纹匹配。未连接机器人。'
    exit 0
fi
if [[ $# != 0 ]]; then echo '仅支持无参数或 --check' >&2; exit 2; fi
echo '如出现 password 提示，请在本机终端输入 Orin 登录密码。' >&2

orin_ssh() {
    ssh -4 -T -F /dev/null -b "$src" -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
        -o HostKeyAlgorithms=ssh-ed25519 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no \
        -o UserKnownHostsFile="$known" -o GlobalKnownHostsFile=/dev/null \
        -o ClearAllForwardings=yes -o ForwardAgent=no -o NumberOfPasswordPrompts=1 \
        "unitree@$host" "$@"
}

# Clean remote environment is created by the deployed entry point.
project_run() {
    orin_ssh "/bin/bash /home/unitree/Go2W-Parkour/standalone-v1/tools/onboard.bash $*"
}
