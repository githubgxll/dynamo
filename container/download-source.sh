#!/usr/bin/env bash
# Download one immutable source archive. Compatible with older manylinux curl.
set -euxo pipefail
url="$1"
output="$2"
expected_sha="${3:-}"
max_time="${SOURCE_DOWNLOAD_TIMEOUT:-1200}"
attempts="${SOURCE_DOWNLOAD_ATTEMPTS:-5}"
retry_delay="${SOURCE_DOWNLOAD_RETRY_DELAY:-3}"
[[ "$max_time" =~ ^[1-9][0-9]*$ && "$attempts" =~ ^[1-9][0-9]*$ ]]
[[ "$retry_delay" =~ ^[0-9]+$ ]]
[[ -z "$expected_sha" || "$expected_sha" =~ ^[[:xdigit:]]{64}$ ]]
verify() {
    xz -t "$1" && tar -tJf "$1" >/dev/null || return 1
    if [[ -n "$expected_sha" ]]; then
        printf '%s  %s\n' "$expected_sha" "$1" | sha256sum -c -
    fi
}
if [[ -f "$output" ]] && verify "$output"; then exit 0; fi
rm -f "$output"
part="${output}.part"
for ((attempt=1; attempt<=attempts; attempt++)); do
    curl_args=(--fail --location --connect-timeout 30 --max-time "$max_time")
    if [[ -s "$part" ]]; then curl_args+=(--continue-at -); fi
    code=0
    curl "${curl_args[@]}" --output "$part" "$url" || code=$?
    if [[ "$code" == 0 ]] || [[ "$code" == 33 ]] || [[ "$code" == 22 ]]; then
        # A completed partial file can produce HTTP 416 on a resumed request.
        if [[ -f "$part" ]] && verify "$part"; then
            mv "$part" "$output"
            exit 0
        fi
        # 33: range unsupported. 22: HTTP error (including range rejection).
        # Successful but invalid downloads must also restart from zero.
        rm -f "$part"
    fi
    if (( attempt < attempts )); then sleep "$((attempt * retry_delay))"; fi
done
printf 'Source download failed after %s attempts: %s\n' "$attempts" "$url" >&2
exit 1
