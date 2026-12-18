# Use only the short-lived connection opened explicitly by lio_session.sh.
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"
shopt -s nullglob
sessions=(/run/user/"$(id -u)"/go2w-lio-*.sock)
if [[ ${#sessions[@]} != 1 || ! -S ${sessions[0]} || ! -O ${sessions[0]} ]]; then
    echo '请先在本机终端开启一条 lio_session.sh 临时连接。' >&2
    exit 1
fi
lio_ssh() {
    # A vanished master must not trigger a separate SSH login.
    ssh -4 -T -F /dev/null -S "${sessions[0]}" -o BatchMode=yes -o ProxyCommand=false \
        -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$known" "unitree@$host" "$@"
}
