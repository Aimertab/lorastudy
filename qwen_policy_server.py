"""Serve a local Qwen3.5-4B navigation policy with an optional LoRA."""
import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys

from qwen_common import QWEN, SUPPORT

PORT = 8002


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(SUPPORT))
    from qwen.score_server import TransformersBackend, make_handler

    backend = TransformersBackend(str(QWEN))
    if args.adapter:
        from peft import PeftModel
        backend.model = PeftModel.from_pretrained(backend.model, args.adapter).eval()
    server = ThreadingHTTPServer(('127.0.0.1', PORT), make_handler(backend, QWEN.name))
    print(f'Qwen navigation ready on 127.0.0.1:{PORT}', flush=True)
    with server:
        server.serve_forever()


if __name__ == '__main__':
    main()
