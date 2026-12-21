#!/bin/bash
# The image's /tini -- stays PID 1. Only exec the original command after both reads succeed.
set -eu
limit=${MILVUS_WAIT_SECONDS:-180}
if [[ ! $limit =~ ^[1-9][0-9]{0,4}$ ]]; then
    echo 'milvus-gate invalid MILVUS_WAIT_SECONDS (expected 1..99999)' >&2
    exit 64
fi
SECONDS=0
child=
log() { printf 'milvus-gate elapsed=%ss %s\n' "$SECONDS" "$*"; }
stop() {
    trap '' TERM INT
    if [[ -n $child ]]; then
        kill "$child" 2>/dev/null || :
        wait "$child" 2>/dev/null || :
    fi
    log "stopped signal=$1"
    exit "$2"
}
trap 'stop TERM 143' TERM
trap 'stop INT 130' INT

# The configured endpoints are single HTTP host:port pairs. Never log responses or URLs.
probe() {
    local remaining=$((limit - SECONDS)) reply
    (( remaining > 0 )) || return 1
    (( remaining <= 3 )) || remaining=3
    local -a http=(curl -q --silent --fail --noproxy '*' --connect-timeout 2 --max-time "$remaining")
    if [[ $1 == etcd ]]; then
        # Linearizable Range of a fixed key, keys only. A missing key is a valid response.
        reply=$("${http[@]}" -H 'Content-Type: application/json' \
            --data '{"key":"bWlsdnVzLXJlYWRpbmVzcw==","keys_only":true}' \
            "http://${ETCD_ENDPOINTS}/v3/kv/range") || return 1
        [[ $reply == *'"header":{'* && $reply == *'"revision":'* ]]
    else
        reply=$("${http[@]}" -o /dev/null -w '%{http_code}' \
            "http://${MINIO_ADDRESS}/minio/health/ready") || return 1
        [[ $reply == 200 ]]
    fi
}

delay=2
log "checking etcd Range and MinIO readiness timeout=${limit}s"
while :; do
    reason='etcd linearizable Range failed'
    if probe etcd; then
        reason='MinIO readiness failed'
        if probe minio; then
            if (( SECONDS < limit )); then
                log 'ready etcd and MinIO, starting Milvus'
                exec "$@"
            fi
            reason='deadline reached during final probe'
        fi
    fi
    remaining=$((limit - SECONDS))
    if (( remaining <= 0 )); then
        log "timeout: $reason" >&2
        exit 1
    fi
    (( delay <= remaining )) || delay=$remaining
    log "waiting: $reason, retry in ${delay}s"
    sleep "$delay" &
    child=$!
    wait "$child"
    child=
    (( delay >= 5 )) || delay=$((delay + 1))
done
