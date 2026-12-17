import pytest
from contextlib import ExitStack
import http.client
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

class TestFaultProxyTests:

    @pytest.fixture(autouse=True)
    def _cleanup(self):
        with ExitStack() as stack:
            self.cleanup = stack
            yield

    def test_disconnect_after_commit_is_recoverable(self, tmp_path):

        class Upstream(BaseHTTPRequestHandler):
            calls = 0
            tickets = 0

            def log_message(self, format, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', 0)))
                Upstream.calls += 1
                if Upstream.calls == 1:
                    Upstream.tickets += 1
                data = b'{"ticket_id":"T-test"}'
                self.send_response(201 if Upstream.calls == 1 else 200)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.cleanup.callback(server.server_close)
        self.cleanup.callback(server.shutdown)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            proxy_port = sock.getsockname()[1]
        temp = tmp_path
        marker = str(Path(temp) / 'dropped')
        process = subprocess.Popen([sys.executable, '-m', 'app.fault_proxy', '--port', str(proxy_port), '--target-port', str(server.server_port), '--marker', marker])
        try:
            for _ in range(100):
                try:
                    with socket.create_connection(('127.0.0.1', proxy_port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.02)
            first = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=5)
            first.request('POST', '/tickets', body=b'{}', headers={'Idempotency-Key': 'same'})
            with pytest.raises((ConnectionError, http.client.RemoteDisconnected)):
                first.getresponse()
            first.close()
            second = http.client.HTTPConnection('127.0.0.1', proxy_port, timeout=5)
            second.request('POST', '/tickets', body=b'{}', headers={'Idempotency-Key': 'same'})
            response = second.getresponse()
            assert response.status == 200
            assert response.read() == b'{"ticket_id":"T-test"}'
            second.close()
            assert Upstream.tickets == 1
            assert Path(marker).exists()
        finally:
            process.terminate()
            process.wait(timeout=5)
