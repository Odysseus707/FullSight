#!/usr/bin/env bash
# Copy FullSight between this laptop and the Jetson Nano (run on the laptop).
#
#   ./deploy.sh push HOST [--force]        copy this folder to ~/fullsight on the Nano
#   ./deploy.sh pull-config HOST [--force] copy the Nano's config.json here (after calibrating on the Nano)
#   ./deploy.sh pull-logs HOST             copy the Nano's logs/ and recordings/ here
#
# HOST is user@address, e.g. vivek@192.168.1.42 or vivek@jetson.local
#
# To keep one config.json in sync, push refuses to overwrite a config.json that was changed on the Nano since
# the last push (e.g. by --calibrate there), and pull-config refuses to overwrite local edits not pushed yet.
# --force skips that check.
set -euo pipefail
cd "$(dirname "$0")"

REMOTE_DIR="fullsight"
LAST_PUSHED=".deploy_last_config.json"  # config.json as of the last push/pull

usage() {
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

[ $# -ge 2 ] || usage
cmd="$1"
host="$2"
force="${3:-}"

remote_config() {
    ssh "$host" "cat $REMOTE_DIR/config.json 2>/dev/null" || true
}

case "$cmd" in
    push)
        if [ "$force" != "--force" ] && [ -f "$LAST_PUSHED" ]; then
            remote="$(remote_config)"
            if [ -n "$remote" ] && [ "$remote" != "$(cat "$LAST_PUSHED")" ]; then
                echo "config.json on the Nano changed since the last push (calibrated there?)."
                echo "Copy it here first:   ./deploy.sh pull-config $host"
                echo "or overwrite it:      ./deploy.sh push $host --force"
                exit 1
            fi
        fi
        rsync -av --exclude '__pycache__/' --exclude 'logs/' --exclude 'recordings/' \
            --exclude "$LAST_PUSHED" --exclude '*.tmp' --exclude '.DS_Store' ./ "$host:$REMOTE_DIR/"
        cp config.json "$LAST_PUSHED"
        echo "Pushed to $host:~/$REMOTE_DIR"
        ;;
    pull-config)
        if [ "$force" != "--force" ] && [ -f "$LAST_PUSHED" ] && ! cmp -s config.json "$LAST_PUSHED"; then
            echo "Local config.json has edits that were never pushed; pulling would lose them."
            echo "Push them first, or overwrite them with: ./deploy.sh pull-config $host --force"
            exit 1
        fi
        rsync -av "$host:$REMOTE_DIR/config.json" ./config.json
        cp config.json "$LAST_PUSHED"
        ;;
    pull-logs)
        rsync -av "$host:$REMOTE_DIR/logs" ./ || echo "(no logs on the Nano yet)"
        rsync -av "$host:$REMOTE_DIR/recordings" ./ || echo "(no recordings on the Nano yet)"
        ;;
    *)
        usage
        ;;
esac
