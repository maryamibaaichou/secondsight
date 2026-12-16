"""Keep a public link open in front of a SecondSight page on port 7860.

Run ``python app.py --public`` first. This prints an https address and stays
running. Closing it closes the public link. The page itself keeps running.
"""

from __future__ import annotations

import secrets
import subprocess
from pathlib import Path

import httpx

BINARY = Path.home() / ".cache/huggingface/gradio/frpc/frpc_darwin_arm64_v0.3"
CERTIFICATE = Path(".gradio/certificate.pem")


def main() -> None:
    if not BINARY.exists():
        raise SystemExit(f"The tunnel program was not found at {BINARY}.")
    payload = httpx.get("https://api.gradio.app/v3/tunnel-request", timeout=30).json()[0]
    CERTIFICATE.parent.mkdir(parents=True, exist_ok=True)
    CERTIFICATE.write_text(payload["root_ca"])
    command = [
        str(BINARY),
        "http",
        "-n",
        secrets.token_urlsafe(16),
        "-l",
        "7860",
        "-i",
        "127.0.0.1",
        "--uc",
        "--sd",
        "random",
        "--ue",
        "--server_addr",
        f"{payload['host']}:{int(payload['port'])}",
        "--disable_log_color",
        "--tls_enable",
        "--tls_trusted_ca_file",
        str(CERTIFICATE),
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert process.stdout is not None
    for line in process.stdout:
        print(line.rstrip(), flush=True)
        if "start proxy success:" in line:
            print(line.split("start proxy success:", 1)[1].strip(), flush=True)
    raise SystemExit(process.wait())


if __name__ == "__main__":
    main()
