# The target builds from the original Orin paths. Keep the same filenames in
# both tar archives and checksum manifests, regardless of the workstation layout.
# Called from hardware/ with explicit, project-owned lists only.
bundle_source() {
    case "$1" in
        stand/*|damping/*|handoff/*) printf 'control/%s\n' "$1" ;;
        localization/*|occ_onboard/*)
            printf 'perception/%s\n' "$1" ;;
        control/*|safety/*|inference/*|perception/*|third_party/*) printf '%s\n' "$1" ;;
        *) printf 'Unknown bundle path: %s\n' "$1" >&2; return 2 ;;
    esac
}

bundle_sha256() {
    local name src digest
    for name in "$@"; do
        src=$(bundle_source "$name") || return
        [[ -f $src && ! -L $src ]] || {
            printf 'Missing file or symlink: %s\n' "$src" >&2
            return 1
        }
        digest=$(sha256sum < "$src") || return
        printf '%s  %s\n' "${digest%% *}" "$name"
    done
}

bundle_tar() {
    local name src
    local -a args=()
    for name in "$@"; do
        src=$(bundle_source "$name") || return
        if [[ $src == "$name" || $src == */"$name" ]]; then
            args+=(-C "$PWD/${src%"$name"}" "$name")
        else
            printf 'Unsupported path mapping: %s\n' "$src" >&2
            return 2
        fi
    done
    tar -cf - "${args[@]}"
}
