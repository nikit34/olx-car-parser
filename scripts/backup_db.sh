#!/bin/bash
set -uo pipefail

BACKUP_HOST="${BACKUP_HOST:-permi@192.168.1.69}"
REMOTE_DIR="${REMOTE_DIR:-C:/olx-backup}"
LOCAL_DIR="${LOCAL_DIR:-$HOME/olx-backups}"
KEEP="${KEEP:-14}"
MIN_BYTES="${MIN_BYTES:-20000000}"
PGDUMP="${PGDUMP:-/opt/homebrew/opt/postgresql@17/bin/pg_dump}"
PGRESTORE="${PGRESTORE:-/opt/homebrew/opt/postgresql@17/bin/pg_restore}"
STATUS="$LOCAL_DIR/status.json"

: "${OLX_DB_URL:?OLX_DB_URL is not set}"

mkdir -p "$LOCAL_DIR"
stamp="$(date -u '+%Y%m%d-%H%M%S')"
log() { printf '%s %s\n' "$(date -u '+%F %T')" "$*"; }

write_status() {
    local state="$1" detail="$2" bytes="${3:-0}"
    local prev_ok="" prev_ok_bytes=""
    if [ -f "$STATUS" ]; then
        prev_ok="$(sed -n 's/.*"last_success": *"\([^"]*\)".*/\1/p' "$STATUS" | head -1)"
        prev_ok_bytes="$(sed -n 's/.*"last_success_bytes": *\([0-9]*\).*/\1/p' "$STATUS" | head -1)"
    fi
    local now; now="$(date -u '+%F %T')"
    if [ "$state" = "ok" ]; then prev_ok="$now"; prev_ok_bytes="$bytes"; fi
    {
        printf '{\n'
        printf '  "last_run": "%s",\n' "$now"
        printf '  "last_run_state": "%s",\n' "$state"
        printf '  "last_run_detail": "%s",\n' "$detail"
        printf '  "last_success": "%s",\n' "${prev_ok:-never}"
        printf '  "last_success_bytes": %s\n' "${prev_ok_bytes:-0}"
        printf '}\n'
    } > "$STATUS.tmp" && mv -f "$STATUS.tmp" "$STATUS"
}

fail() { log "FAIL: $*"; write_status failed "$*"; exit 1; }

tmp="$(mktemp -t olx_cars).dump"
trap 'rm -f "$tmp"' EXIT

log "dumping"
"$PGDUMP" -Fc --no-owner --no-privileges -f "$tmp" \
    "$(printf '%s' "$OLX_DB_URL" | sed 's|^postgresql+psycopg://|postgresql://|')" \
    || fail "pg_dump exited non-zero"

size="$(stat -f %z "$tmp")"
[ "$size" -ge "$MIN_BYTES" ] || fail "dump is $size bytes, below the $MIN_BYTES floor"

tables="$("$PGRESTORE" --list "$tmp" 2>/dev/null | grep -c 'TABLE DATA')" || true
[ "${tables:-0}" -gt 0 ] || fail "pg_restore --list found no table data, dump is not a valid archive"
log "dump ok: $size bytes, $tables tables verified"

local_copy="$LOCAL_DIR/olx_cars-$stamp.dump"
cp "$tmp" "$local_copy" || fail "could not write local copy $local_copy"
ls -1t "$LOCAL_DIR"/olx_cars-*.dump 2>/dev/null | tail -n +"$((KEEP+1))" | while read -r old; do rm -f "$old"; done
log "local copy kept: $local_copy"

ship_ok=1
if ssh -o BatchMode=yes -o ConnectTimeout=10 "$BACKUP_HOST" \
    "if not exist \"${REMOTE_DIR//\//\\}\" mkdir \"${REMOTE_DIR//\//\\}\"" 2>/dev/null; then
    if scp -q -o BatchMode=yes -o ConnectTimeout=10 "$tmp" "$BACKUP_HOST:$REMOTE_DIR/olx_cars-$stamp.dump.incoming" 2>/dev/null; then
        remote_size="$(ssh -o BatchMode=yes "$BACKUP_HOST" \
            "powershell -NoProfile -Command \"(Get-Item '$REMOTE_DIR/olx_cars-$stamp.dump.incoming').Length\"" 2>/dev/null | tr -d '\r')"
        if [ "$remote_size" = "$size" ]; then
            ssh -o BatchMode=yes "$BACKUP_HOST" "powershell -NoProfile -Command \"\
                Move-Item -Force '$REMOTE_DIR/olx_cars-$stamp.dump.incoming' '$REMOTE_DIR/olx_cars-$stamp.dump'; \
                Copy-Item -Force '$REMOTE_DIR/olx_cars-$stamp.dump' '$REMOTE_DIR/olx_cars.dump'; \
                Get-ChildItem '$REMOTE_DIR/olx_cars-*.dump' | Sort-Object LastWriteTime -Descending | Select-Object -Skip $KEEP | Remove-Item -Force\"" 2>/dev/null \
                && log "shipped to $BACKUP_HOST:$REMOTE_DIR/olx_cars-$stamp.dump" || ship_ok=0
        else
            ship_ok=0
            ssh -o BatchMode=yes "$BACKUP_HOST" "powershell -NoProfile -Command \"Remove-Item -Force '$REMOTE_DIR/olx_cars-$stamp.dump.incoming'\"" 2>/dev/null || true
            log "ship size mismatch: remote $remote_size vs $size"
        fi
    else ship_ok=0; log "scp to $BACKUP_HOST failed"; fi
else ship_ok=0; log "cannot reach $BACKUP_HOST"; fi

if [ "$ship_ok" = 1 ]; then
    write_status ok "local+remote" "$size"
    log "backup complete: local and remote"
else
    write_status degraded "local only, remote ship failed" "$size"
    log "backup complete: LOCAL ONLY, remote copy failed"
fi
