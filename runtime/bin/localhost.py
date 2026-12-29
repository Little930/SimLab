"""Start the upstream server on loopback, keeping the repository unchanged."""
import logging
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "scripts"))
import serve_b1k as server

class LocalServer(server.MultiSessionPolicyServer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._host = "127.0.0.1"

if __name__ == "__main__":
    server.MultiSessionPolicyServer = LocalServer
    logging.basicConfig(level=logging.INFO, force=True)
    server.main(server.tyro.cli(server.Args))
