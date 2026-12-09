#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ $EUID -ne 0 ]]; then
    echo 'Run this installer with sudo.' >&2
    exit 1
fi

legacy=com.l3ia.lavery.nfrx-asr-worker
ocr=com.l3ia.lavery.nfrx-jobs-ocr
mixed=com.l3ia.lavery.nfrx-jobs-mixed
legacy_plist="/Library/LaunchDaemons/$legacy.plist"
started=""
restore_legacy=0

is_loaded() {
    /bin/launchctl print "system/$1" >/dev/null 2>&1
}

rollback() {
    local status=$?
    if (( status != 0 )); then
        local label
        for label in $started; do
            /bin/launchctl disable "system/$label" || true
            /bin/launchctl bootout "system/$label" 2>/dev/null || true
        done
        if (( restore_legacy )); then
            /bin/launchctl enable "system/$legacy" || true
            if ! is_loaded "$legacy"; then
                /bin/launchctl bootstrap system "$legacy_plist" || true
            fi
        fi
    fi
}
trap rollback EXIT

/usr/bin/curl -fsS --max-time 3 http://127.0.0.1:18121/health >/dev/null
[[ -f "$legacy_plist" ]]
for label in "$ocr" "$mixed"; do
    target="/Library/LaunchDaemons/$label.plist"
    /usr/bin/plutil -lint "$label.plist"
    if [[ -e "$target" ]] && ! /usr/bin/cmp -s "$label.plist" "$target"; then
        echo "Existing configuration differs: $target" >&2
        exit 1
    fi
done

start_and_check() {
    local label="$1" target="/Library/LaunchDaemons/$1.plist"
    local log="/Volumes/Data/logs/${1#com.l3ia.lavery.}/stderr.log"
    local before=0 size attempt
    if is_loaded "$label"; then
        return
    fi
    if [[ ! -e "$target" ]]; then
        /usr/bin/install -o root -g wheel -m 0644 "$label.plist" "$target"
    fi
    if [[ -f "$log" ]]; then
        before="$(/usr/bin/stat -f '%z' "$log")"
    fi
    started="$label $started"
    /bin/launchctl enable "system/$label"
    /bin/launchctl bootstrap system "$target"
    for (( attempt=0; attempt<90; attempt++ )); do
        if [[ -f "$log" ]]; then
            size="$(/usr/bin/stat -f '%z' "$log")"
            if (( size < before )); then before=0; fi
            if /usr/bin/tail -c "+$((before + 1))" "$log" |
               /usr/bin/grep -E 'POST https://nfrx\.l3ia\.ca/api/jobs/claim "HTTP/[^ ]+ 20[04] ' >/dev/null; then
                echo "$label authenticated to the Jobs API."
                return
            fi
        fi
        /bin/sleep 1
    done
    echo "$label did not complete an authenticated claim. See $log." >&2
    return 1
}

start_and_check "$ocr"
if is_loaded "$legacy"; then
    backup="$(/usr/bin/mktemp -d /Library/LaunchDaemons/nfrx-asr-backup.XXXXXX)"
    /bin/cp -p "$legacy_plist" "$backup/"
    echo "Legacy ASR configuration copied to $backup"
    restore_legacy=1
    /bin/launchctl disable "system/$legacy"
    /bin/launchctl bootout "system/$legacy"
    for (( attempt=0; attempt<30; attempt++ )); do
        if ! is_loaded "$legacy"; then break; fi
        /bin/sleep 1
    done
    if is_loaded "$legacy"; then
        echo 'Legacy ASR did not stop.' >&2
        exit 1
    fi
fi
start_and_check "$mixed"

echo 'Active slots: one ASR/OCR dispatcher and one OCR-only dispatcher.'
