"""Manage the local Qwen GPU server while Habitat evaluates its policy."""
import argparse
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

from prepare import ROOT
from qwen_policy_server import PORT

QWEN_PYTHON = '/root/data1/venvs/qwen35/bin/python'
NAVILA_PYTHON = '/root/data1/envs/navila-eval/bin/python'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--first', type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    adapter = ['--adapter', str(args.adapter)] if args.adapter else []
    backend = [QWEN_PYTHON, '-u', str(ROOT / 'qwen_policy_server.py'), *adapter]
    rollout = [NAVILA_PYTHON, '-u', str(ROOT / 'evaluate.py'), str(args.out), '--qwen-policy', *adapter]
    if args.joint:
        rollout.append('--joint')
    if args.first:
        rollout.extend(['--first', str(args.first)])

    server = worker = None
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        if worker is not None and worker.poll() is None:
            worker.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with (args.out / 'server.log').open('a') as log:
            server = subprocess.Popen(backend, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 180
            while not interrupted:
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f'Qwen policy server failed to start, see {args.out / "server.log"}')
                try:
                    with opener.open(f'http://127.0.0.1:{PORT}/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(2)
            if interrupted:
                return 130
            worker = subprocess.Popen(rollout)
            return worker.wait()
    finally:
        for child in (worker, server):
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


if __name__ == '__main__':
    sys.exit(main())
