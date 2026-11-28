"""Resume and supervise the approved NaVILA study on this server."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from prepare import ROOT, read, write

STAGES = ('render', 'rewrite', 'train', 'evaluate')
STATE = ROOT / 'formal_status.json'


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def seed_review():
    source = ROOT / 'review_render'
    dest = ROOT / 'train'
    dest.mkdir(exist_ok=True)
    ids = read(ROOT / 'review_cohort.json')['episodes']
    for eid in ids:
        target = dest / eid
        if not target.exists():
            temporary = dest / f'.approved-{eid}.copying'
            shutil.copytree(source / eid, temporary, dirs_exist_ok=True)
            temporary.rename(target)
    notes = source / 'spot_checks.json'
    target = dest / notes.name
    if target.exists():
        if read(target) != read(notes):
            raise ValueError('approved spot-check exclusions have changed')
    else:
        write(target, read(notes))


def run(args):
    os.chdir(ROOT)
    with (ROOT / 'formal.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (ROOT / 'pilot_adapter/adapter/adapter_model.safetensors').is_file():
            raise RuntimeError('LoRA smoke test has not finished successfully')
        state = read(STATE) if STATE.exists() else dict(started=now(), completed=[])
        state.update(pid=os.getpid(), status='running')
        state.pop('returncode', None)
        write(STATE, state)
        seed_review()
        active = None
        interrupted = False

        def stop(signum, frame):
            nonlocal interrupted
            interrupted = True
            if active is not None and active.poll() is None:
                try:
                    os.killpg(active.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        for stage in STAGES:
            if stage in state['completed']:
                continue
            state.update(stage=stage, stage_started=now(), updated=now())
            write(STATE, state)
            log_path = ROOT / f'formal-{stage}.log'
            for attempt in range(1, args.attempts+1):
                state.update(attempt=attempt, updated=now(), log=str(log_path))
                write(STATE, state)
                with log_path.open('a', buffering=1) as log:
                    print(f'[{now()}] {stage} attempt {attempt}', file=log, flush=True)
                    active = subprocess.Popen(['bash', str(ROOT / 'run_study.sh'), stage], stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                    rc = active.wait()
                    active = None
                if interrupted or rc == 0:
                    break
            if interrupted or rc != 0:
                state.update(status='interrupted' if interrupted else 'failed',
                             returncode=rc, updated=now())
                write(STATE, state)
                return 130 if interrupted else rc
            state['completed'].append(stage)
            write(STATE, state)
        if not (ROOT / 'eval/comparison.json').is_file():
            raise RuntimeError('all stages exited without producing the paired comparison')
        state.update(status='complete', stage='complete', updated=now(),
                     comparison=str(ROOT / 'eval/comparison.json'))
        write(STATE, state)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempts', type=int, default=2)
    options = parser.parse_args()
    if options.attempts < 1:
        parser.error('--attempts must be positive')
    return run(options)


if __name__ == '__main__':
    sys.exit(main())
