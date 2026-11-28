"""Standard-library HTTP adapter binding :class:`VideoApp` to a socket.

Uses ``http.server`` so the server runs with no third-party dependency. The
``ThreadingHTTPServer`` accepts concurrent connections while the single job
worker serializes generation.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .app import Request, VideoApp


def make_handler(app: VideoApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002 - match stdlib signature
            return

        def _dispatch(self) -> None:
            parsed = urlparse(self.path)
            query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            request = Request(
                method=self.command,
                path=parsed.path,
                headers={key: value for key, value in self.headers.items()},
                body=body,
                query=query,
            )
            response = app.handle(request)
            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            for name, value in response.headers.items():
                self.send_header(name, value)
            self.end_headers()
            if response.body:
                self.wfile.write(response.body)

        do_GET = _dispatch
        do_POST = _dispatch
        do_DELETE = _dispatch

    return Handler


def make_server(app: VideoApp, *, host: str, port: int) -> ThreadingHTTPServer:
    """Build a configured (not yet serving) HTTP server."""

    return ThreadingHTTPServer((host, port), make_handler(app))


def serve(app: VideoApp, *, host: str, port: int) -> None:
    """Run the server until interrupted."""

    httpd = make_server(app, host=host, port=port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


__all__ = ["make_handler", "make_server", "serve"]