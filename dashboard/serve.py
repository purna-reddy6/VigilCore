#!/usr/bin/env python3
"""
VigilCore Dashboard Server
Serves the dashboard + proxies Databricks SQL API to bypass CORS.
Usage: python3 serve.py
"""
import http.server, json, urllib.request, urllib.error, os, sys

PORT = 8080
DBX_HOST = "https://dbc-a03e8d5f-ee70.cloud.databricks.com"
PAT = os.environ.get("DBX_PAT", "")

class ProxyHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        # Silently ignore favicon requests
        if self.path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self):
        if self.path == "/api/sql":
            content_len = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_len)
            try:
                req = urllib.request.Request(
                    f"{DBX_HOST}/api/2.0/sql/statements",
                    data=body,
                    headers={
                        "Authorization": f"Bearer {PAT}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(data)
            except urllib.error.HTTPError as e:
                self.send_response(e.code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(e.read())
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def log_message(self, format, *args):
        try:
            msg = str(args[0]) if args else ""
            if "/api/" in msg:
                print(f"  🔗 API Proxy: {msg}")
        except Exception:
            pass

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    server = http.server.HTTPServer(("", PORT), ProxyHandler)
    print(f"\n  ⚡ VigilCore Dashboard Server")
    print(f"  📡 http://localhost:{PORT}")
    print(f"  🔗 API Proxy → {DBX_HOST}")
    print(f"  🛡️  PAT: {'***' + PAT[-4:] if PAT else 'NOT SET'}")
    print(f"\n  Press Ctrl+C to stop\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server stopped.")
