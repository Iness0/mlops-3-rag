import argparse
import http.client
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--target-port", type=int, required=True)
    parser.add_argument("--marker", required=True)
    args = parser.parse_args()
    lock = threading.Lock()
    dropped = False

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def forward(self):
            nonlocal dropped
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            headers = {key: value for key, value in self.headers.items() if key.lower() not in ("host", "connection")}
            upstream = http.client.HTTPConnection("127.0.0.1", args.target_port, timeout=15)
            try:
                upstream.request(self.command, self.path, body=data or None, headers=headers)
                response = upstream.getresponse()
                payload = response.read()
                with lock:
                    should_drop = self.command == "POST" and self.path == "/tickets" and response.status == 201 and not dropped
                    if should_drop:
                        dropped = True
                        Path(args.marker).write_text("dropped after successful upstream response", encoding="utf-8")
                if should_drop:
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    self.close_connection = True
                    self.connection.close()
                    return
                self.send_response(response.status)
                for key, value in response.getheaders():
                    if key.lower() not in ("connection", "transfer-encoding", "content-length", "server", "date"):
                        self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            finally:
                upstream.close()

        do_GET = forward
        do_POST = forward

    ThreadingHTTPServer(("127.0.0.1", args.port), Proxy).serve_forever()


if __name__ == "__main__":
    main()
