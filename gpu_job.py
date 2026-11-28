"""Run one experiment under the shared GPU lock, then restore the keeper."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

KEEPER = Path('/root/data1/cli/opencode-dist/keepalive.sh')
LOCK = Path('/root/data1/ew-ops/gpu.lock')
PYTHON = '/root/data1/envs/ew-m4/bin/python'


def keeper_groups():
    rows = subprocess.check_output(['ps', '-eo', 'pid=,pgid=,args='], text=True)
    exact = {f'{shell} {KEEPER}' for shell in ('bash', '/bin/bash', '/usr/bin/bash')}
    groups = set()
    for line in rows.splitlines():
        columns = line.strip().split(None, 2)
        if len(columns) == 3:
            pid, group, args = columns
            if pid == group and args in exact | {'bash ./keepalive.sh'}:
                groups.add(int(group))
    return groups


def memory():
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                                      '--format=csv,noheader,nounits'], text=True)
    return int(result.strip())


def wait_for_idle(seconds):
    deadline = time.monotonic() + seconds
    while memory() >= 128 and time.monotonic() < deadline:
        time.sleep(1)
    return memory() < 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    child = None
    interrupted = False

    def stop_and_restore(signum, frame):
        nonlocal interrupted
        interrupted = True
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop_and_restore)
    signal.signal(signal.SIGINT, stop_and_restore)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if interrupted:
            return 130
        groups = keeper_groups()
        if not groups and memory() >= 128:
            raise RuntimeError('GPU already occupied without a verified keepalive supervisor')
        try:
            for pgid in groups:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            if not wait_for_idle(60):
                raise RuntimeError('GPU did not clear')
            if interrupted:
                return 130
            child = subprocess.Popen(args.command, start_new_session=True)
            return child.wait()
        finally:
            if child and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            if not keeper_groups() and wait_for_idle(30):
                with (KEEPER.parent / 'keepalive_codex.out').open('a') as log:
                    keeper = subprocess.Popen(['bash', str(KEEPER)], cwd=KEEPER.parent,
                                              env=dict(os.environ, KEEPER_PYTHON=PYTHON),
                                              stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                              start_new_session=True)
                print('keepalive restored', keeper.pid, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
