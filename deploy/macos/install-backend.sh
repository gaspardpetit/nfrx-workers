#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ $EUID -ne 0 ]]; then
    echo 'Run this installer with sudo.' >&2
    exit 1
fi

labels=(com.l3ia.lavery.ocria-backend com.l3ia.lavery.ocr-api)
ports=(18120 18121)
added=""
started=""
rollback() {
    local status=$?
    if (( status != 0 )); then
        local label
        for label in $started; do
            /bin/launchctl bootout "system/$label" 2>/dev/null || true
        done
        for label in $added; do
            /bin/rm -f "/Library/LaunchDaemons/$label.plist"
        done
    fi
}
trap rollback EXIT

for index in "${!labels[@]}"; do
    label="${labels[$index]}"
    target="/Library/LaunchDaemons/$label.plist"
    /usr/bin/plutil -lint "$label.plist"
    if [[ -e "$target" ]] && ! /usr/bin/cmp -s "$label.plist" "$target"; then
        echo "Existing configuration differs: $target" >&2
        exit 1
    fi
    if ! /bin/launchctl print "system/$label" >/dev/null 2>&1 &&
       /usr/sbin/lsof -tiTCP:"${ports[$index]}" -sTCP:LISTEN >/dev/null; then
        echo "Port ${ports[$index]} is already in use." >&2
        exit 1
    fi
done

for label in "${labels[@]}"; do
    target="/Library/LaunchDaemons/$label.plist"
    if [[ ! -e "$target" ]]; then
        /usr/bin/install -o root -g wheel -m 0644 "$label.plist" "$target"
        added="$label $added"
    fi
    if ! /bin/launchctl print "system/$label" >/dev/null 2>&1; then
        /bin/launchctl bootstrap system "$target"
        started="$label $started"
    fi
done

for (( attempt=0; attempt<60; attempt++ )); do
    if /usr/bin/curl -fsS --max-time 2 http://127.0.0.1:18121/health >/dev/null 2>&1; then
        echo 'OCRia and the OCR API are running on loopback ports 18120 and 18121.'
        exit 0
    fi
    /bin/sleep 1
done
echo 'OCR API did not become ready. See /Volumes/Data/logs/ocr-api and /Volumes/Data/logs/ocria-backend.' >&2
exit 1
