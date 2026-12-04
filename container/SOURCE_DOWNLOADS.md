# FFmpeg source downloads

The builder uses `download-source.sh`: a 1200-second limit per attempt, five
attempts, and retained `.part` files for byte-range resume. If a server rejects
ranges, the next attempt starts from zero. Downloads must pass both xz and tar
integrity checks before they are renamed and extracted. A supplied SHA256 must
also match. This uses older curl-compatible options.

## Internal source mirror

In `container/context.yaml`, set:

```yaml
ffmpeg_source_url: "https://YOUR-INTERNAL-ARTIFACT-HOST/sources/ffmpeg/9.0.1/ffmpeg-9.0.1.tar.xz"
ffmpeg_source_sha256: "TRUSTED_64_HEX_SHA256"
```

Acquire the upstream archive over a trusted channel and verify its provenance,
then calculate and independently record its SHA256. Publish that exact file to
an immutable internal HTTP(S) location accessible from the build container.
Do not use a checksum obtained from the same untrusted mirror as the only trust
anchor. Do not put credentials or signed URLs in this configuration: shell build
logs include the source URL. Prefer network-restricted anonymous read access or
separately designed BuildKit secret authentication.

An explicit source URL requires SHA256 and has NO external fallback. Docker ARGs
can override these settings for a one-off build; persistent CI settings belong in
context.yaml. The source configuration and downloader participate in the reusable
builder fingerprint, so changes invalidate the builder tag automatically.

Validation: render the Dockerfile, build reusable_builder_base, confirm the
internal host in logs, verify archive SHA256, then build the runtime image.
Risks: wrong checksum, unavailable mirror or missing trusted CA will fail the
build. Rollback: restore the previous source settings or previous commit; this
restores upstream downloads. These changes affect new builds only.

This mirrors FFmpeg only. Fully offline builders also require internal sources
for nv-codec-headers, libvpx, OS packages and other build dependencies.

## Local regression tests

```bash
set -euxo pipefail
python3 container/test_download_source.py
bash -n container/download-source.sh
```

Tests use a local HTTP server and real curl/xz/tar, covering normal download,
resume, interrupted transfers, ignored Range, completed partial files (416),
invalid archives, HTTP failures and SHA256 mismatch. No production configuration
is changed by these tests.
