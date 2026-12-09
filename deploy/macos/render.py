"""Render Macbilly LaunchDaemons and stage the applicable installer."""

import argparse
from pathlib import Path
import plistlib
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DATA = Path('/Volumes/Data')
BACKEND = ROOT / 'backend'
LEGACY_ASR = Path('/Library/LaunchDaemons/com.l3ia.lavery.nfrx-asr-worker.plist')
ASR = ROOT.parent / 'nfrx-asr-worker'
PREFIX = 'com.l3ia.lavery.'
MODEL = DATA / 'models/ocria-1-mtp-q8'
LAYOUT = DATA / 'models/pp-doclayout-v4'
CACHE_ENV = {'HOME', 'PATH', 'HF_ASSETS_CACHE', 'HF_HUB_CACHE', 'HF_XET_CACHE',
             'HUGGINGFACE_HUB_CACHE', 'TORCH_HOME', 'UV_CACHE_DIR'}


def add_service(output, name, user, directory, rotator, env, command):
    logs = DATA / 'logs' / name
    label = PREFIX + name
    logs.mkdir(exist_ok=True)
    if not rotator.is_file() or not Path(command[0]).is_file():
        raise ValueError(f'Missing launcher dependency for {label}')
    config = {
        'Label': label, 'UserName': user, 'WorkingDirectory': str(directory),
        'ProgramArguments': [
            '/usr/bin/python3', str(rotator), '--stdout-log', str(logs / 'stdout.log'),
            '--stderr-log', str(logs / 'stderr.log'), '--max-bytes', '52428800',
            '--backups', '5', '--', *map(str, command),
        ],
        'EnvironmentVariables': env,
        'RunAtLoad': True, 'KeepAlive': {'PathState': {'/Volumes/Data': True}},
        'ThrottleInterval': 10,
    }
    (output / (label + '.plist')).write_bytes(plistlib.dumps(config))


def render_backend(output, user, key, rotator):
    for path in (MODEL / 'OCRia-1.Q8_0.gguf', MODEL / 'OCRia-1.mmproj-bf16.gguf',
                 LAYOUT / 'inference.json', LAYOUT / 'inference.pdiparams',
                 LAYOUT / 'inference.yml', BACKEND / 'pdfkit', key):
        if not path.is_file():
            raise ValueError(f'Missing backend dependency: {path}')
    env = {'PATH': '/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin',
           'PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK': 'True',
           'PADDLE_PDX_CACHE_HOME': str(DATA / 'cache/ocr-api-paddle'),
           'PYTHONUNBUFFERED': '1'}
    add_service(output, 'ocria-backend', user, BACKEND, rotator, env, [
        '/opt/homebrew/bin/llama-server', '--host', '127.0.0.1', '--port', '18120',
        '--api-key-file', key, '-m', MODEL / 'OCRia-1.Q8_0.gguf',
        '--mmproj', MODEL / 'OCRia-1.mmproj-bf16.gguf', '--jinja', '-c', '65536',
        '--parallel', '2', '-fa', 'on', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2',
    ])
    add_service(output, 'ocr-api', user, BACKEND, rotator, env, [
        BACKEND / '.venv/bin/python', BACKEND / 'server.py', '--layout-model', LAYOUT,
        '--ocria-key-file', key, '--port', '18121', '--ocria-port', '18120',
    ])
    shutil.copyfile(Path(__file__).with_name('install-backend.sh'), output / 'install.sh')


def render_dispatchers(output, user, key, rotator, legacy_path):
    if not key.is_file() or not (ASR / 'config.yaml').is_file():
        raise ValueError('The worker key file and ASR config must exist')
    legacy = plistlib.loads(legacy_path.read_bytes())
    if legacy['UserName'] != user:
        raise ValueError('Use the same service account as the legacy ASR worker')
    host = subprocess.check_output(['/usr/sbin/scutil', '--get', 'LocalHostName'],
                                   text=True).strip()
    common_env = {k: v for k, v in legacy.get('EnvironmentVariables', {}).items()
                  if k in CACHE_ENV}
    common_env['PYTHONUNBUFFERED'] = '1'
    asr_env = dict(common_env, ASR_BACKEND='verbatim', WHISPER_DEVICE='mps', VERBATIM_DEVICE='mps',
                   VERBATIM_TRANSCRIBER_BACKEND='qwen', VERBATIM_ASR_BACKEND='qwen',
                   VERBATIM_LANGUAGE_IDENTIFIER_BACKEND='mms', VERBATIM_LANGUAGE_BACKEND='mms',
                   VERBATIM_MMS_LID_MODEL_SIZE='facebook/mms-lid-126',
                   VERBATIM_LANGUAGE_MODEL='facebook/mms-lid-126',
                   DIARIZATION_STRATEGY='senko', VERBATIM_DIARIZE='senko',
                   DYLD_FALLBACK_LIBRARY_PATH='/opt/homebrew/opt/ffmpeg@7/lib')
    for kind, types, python, env in (
        ('ocr', 'ocr.extract', BACKEND / '.venv/bin/python', common_env),
        ('mixed', 'asr.transcribe,ocr.extract', ASR / '.venv/bin/python', asr_env),
    ):
        name = f'nfrx-jobs-{kind}'
        args = [python, ROOT / 'worker.py', '--jobs', types, '--concurrency', '1',
                '--worker-id', f'{host}-jobs-{kind}', '--broker', 'https://nfrx.l3ia.ca',
                '--ocr', 'http://127.0.0.1:18121', '--key-file', key]
        if kind == 'mixed':
            args += ['--asr-config', ASR / 'config.yaml']
        add_service(output, name, user, DATA / 'logs' / name, rotator, env, args)
    shutil.copyfile(Path(__file__).with_name('install-dispatchers.sh'), output / 'install.sh')
    shutil.copyfile(Path(__file__).with_name('restore-asr.sh'), output / 'restore.sh')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('profile', choices=['backend', 'dispatchers'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--legacy-asr-plist', type=Path, default=LEGACY_ASR)
    args = parser.parse_args()
    home = Path.home()
    rotator = home / '.codex/skills/macbilly-maintenance/scripts/run-with-rotating-logs.py'
    args.output.mkdir(parents=True, exist_ok=True)
    if args.profile == 'backend':
        render_backend(args.output, home.owner(), home / '.config/ocria-backend.key', rotator)
    else:
        render_dispatchers(args.output, home.owner(), home / '.config/nfrx.key',
                           rotator, args.legacy_asr_plist)
