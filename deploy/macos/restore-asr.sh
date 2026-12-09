#!/bin/bash
set -euo pipefail
if [[ $EUID -ne 0 ]]; then
    echo 'Run this rollback with sudo.' >&2
    exit 1
fi
legacy=com.l3ia.lavery.nfrx-asr-worker
legacy_plist="/Library/LaunchDaemons/$legacy.plist"
/usr/bin/plutil -lint "$legacy_plist"
for label in com.l3ia.lavery.nfrx-jobs-mixed com.l3ia.lavery.nfrx-jobs-ocr; do
    /bin/launchctl disable "system/$label"
    if /bin/launchctl print "system/$label" >/dev/null 2>&1; then
        /bin/launchctl bootout "system/$label"
    fi
done
/bin/launchctl enable "system/$legacy"
if ! /bin/launchctl print "system/$legacy" >/dev/null 2>&1; then
    /bin/launchctl bootstrap system "$legacy_plist"
fi
echo 'Legacy ASR dispatcher restored.'
