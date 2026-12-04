"""Exercise the downloader against a local HTTP server, without external network."""
from __future__ import annotations
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest

SCRIPT = Path(__file__).with_name('download-source.sh').resolve()

class DownloadTests(unittest.TestCase):
    def run_case(self, mode: str, bad_hash: bool = False) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w:xz') as archive:
            data = os.urandom(8192)
            entry = tarfile.TarInfo('source/file')
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        payload = buf.getvalue()
        ranges: list[str | None] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass
            def do_GET(self) -> None:
                requested = self.headers.get('Range')
                ranges.append(requested)
                if mode == 'http_error':
                    self.send_error(503)
                    return
                if requested and mode == 'no_range':
                    self.send_response(200)
                    chunk = payload
                elif requested:
                    offset = int(requested.split('=')[1].split('-')[0])
                    if offset >= len(payload):
                        self.send_error(416)
                        return
                    self.send_response(206)
                    self.send_header('Content-Range', f'bytes {offset}-{len(payload)-1}/{len(payload)}')
                    chunk = payload[offset:]
                else:
                    self.send_response(200)
                    chunk = payload if mode != 'corrupt' else b'not an archive'
                self.send_header('Content-Length', str(len(chunk)))
                self.end_headers()
                if mode == 'interrupt' and len(ranges) == 1:
                    self.wfile.write(chunk[:1000])
                    self.close_connection = True
                else:
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'source.tar.xz'
                if mode in ('resume', 'no_range', 'complete_part'):
                    Path(str(output) + '.part').write_bytes(payload if mode == 'complete_part' else payload[:1000])
                sha = '0' * 64 if bad_hash else hashlib.sha256(payload).hexdigest()
                result = subprocess.run(['bash', str(SCRIPT), f'http://127.0.0.1:{server.server_port}/source', str(output), sha],
                    env={**os.environ, 'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1',
                         'SOURCE_DOWNLOAD_TIMEOUT': '5', 'SOURCE_DOWNLOAD_ATTEMPTS': '3', 'SOURCE_DOWNLOAD_RETRY_DELAY': '0'},
                    capture_output=True, text=True, timeout=20)
                if bad_hash or mode in ('corrupt', 'http_error'):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(output.exists())
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(output.read_bytes(), payload)
                    if mode == 'interrupt':
                        self.assertEqual(ranges[1], 'bytes=1000-')
                    if mode == 'no_range':
                        self.assertIsNone(ranges[-1])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_download_paths(self) -> None:
        for mode in ('normal', 'resume', 'interrupt', 'no_range', 'complete_part', 'corrupt', 'http_error'):
            with self.subTest(mode=mode):
                self.run_case(mode)
    def test_checksum_mismatch(self) -> None:
        self.run_case('normal', bad_hash=True)

if __name__ == '__main__':
    unittest.main()
