"""Run synthetic and public PDF/image jobs against a disposable broker."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

import httpx

from jobs import checked
from workers.ocr.extract import JOB_TYPE

ROOT = Path(__file__).resolve().parent
PORT = 18345


async def submit(client, payload, metadata, expected_status="completed", *,
                 job_type=JOB_TYPE, submitted=None, worker_id=None, on_created=None):
    envelope = {'type': job_type, 'metadata': metadata}
    if worker_id is not None:
        envelope['worker_id'] = worker_id
    job = (await checked(client, 'POST', '/api/jobs', json=envelope)).json()
    job_id = job['job_id']
    if on_created is not None:
        on_created(job_id)
    if submitted is not None:
        submitted.set()
    output = None
    seen = set()

    async def transfer(kind, data):
        nonlocal output
        channel = data['channel_id']
        if channel in seen:
            return
        seen.add(channel)
        path = '/api/transfer/' + channel
        if kind == 'payload':
            await checked(client, 'POST', path, content=payload)
        else:
            result = await checked(client, 'GET', path)
            output = result.json() if job_type == JOB_TYPE else result.content

    async with client.stream('GET', f'/api/jobs/{job_id}/events') as response:
        response.raise_for_status()
        # The worker can open a channel between submission and SSE subscription.
        current = (await checked(client, 'GET', f'/api/jobs/{job_id}')).json()
        for kind in ('payload', 'result'):
            for info in (current.get(kind + 's') or {}).values():
                await transfer(kind, info)
        event = ''
        async for line in response.aiter_lines():
            if line.startswith('event: '):
                event = line[7:]
            if not line.startswith('data: '):
                continue
            data = json.loads(line[6:])
            if event in ('payload', 'result'):
                await transfer(event, data)
            elif event == 'status' and data['status'] == 'completed':
                assert output is not None
                return output
            elif event == 'status' and data['status'] == 'failed' and expected_status == 'failed':
                return data
            elif event == 'status' and data['status'] in ('failed', 'canceled'):
                raise RuntimeError(f'Job ended with {data["status"]}')
    raise RuntimeError('Job event stream ended unexpectedly')


async def cases(client, fixtures, audio_file=None, expected_transcript=None):
    for _ in range(50):
        try:
            await checked(client, 'GET', '/api/state')
            break
        except httpx.ConnectError:
            await asyncio.sleep(.1)
    if audio_file is not None:
        submitted = asyncio.Event()
        async with asyncio.TaskGroup() as group:
            asr = group.create_task(submit(client, audio_file.read_bytes(), {'filename': audio_file.name,
                'content_type': 'audio/wav'}, job_type='asr.transcribe', submitted=submitted))
            await submitted.wait()
            ocr = group.create_task(submit(client, (fixtures / 'scc-source.pdf').read_bytes(),
                {'content_type': 'application/pdf', 'pages': [61]}))
        assert asr.result()
        if expected_transcript:
            assert expected_transcript.lower().encode() in asr.result().lower()
        assert ocr.result()['pages'][0]['index'] == 61
        print('Combined dispatcher processed ASR and OCR jobs with one slot', flush=True)
        return

    # ASR jobs must stay queued because the OCR worker claims only OCR jobs.
    other = (await checked(client, 'POST', '/api/jobs',
                           json={'type': 'asr.transcribe'})).json()['job_id']
    invalid = await submit(client, b'invalid', {'content_type': 42}, expected_status='failed')
    assert invalid['status'] == 'failed'
    print('Invalid job failed cleanly', flush=True)
    digital = await submit(client, (fixtures / 'scc-source.pdf').read_bytes(),
                           {'content_type': 'application/pdf', 'pages': [60, 61]})
    assert [page['index'] for page in digital['pages']] == [60, 61]
    assert all(page['blocks'] and page['markdown'] for page in digital['pages'])
    print('Digital PDF page selection passed', flush=True)

    scan = await submit(client, (fixtures / 'dickason-source.pdf').read_bytes(),
                        {'content_type': 'application/pdf', 'pages': [6], 'page_indices': [106]})
    page, = scan['pages']
    assert page['index'] == 106 and page['blocks'] and 'Sopinka' in page['markdown']
    print('Scanned PDF and original page remapping passed', flush=True)

    styles = await submit(client, (fixtures / 'styles.pdf').read_bytes(),
                          {'content_type': 'application/pdf', 'pages': [0]})
    assert styles['pages'][0]['markdown'].count('~~') == 4
    print('Both strikethroughs preserved on the scanned PDF', flush=True)

    boundary = 'nfrx-ocr-smoke-' + secrets.token_hex(12)
    envelope = bytearray()
    for filename in ('styles.png', 'clean.png'):
        envelope.extend(f'--{boundary}\r\nContent-Type: image/png\r\n\r\n'.encode())
        envelope.extend((fixtures / filename).read_bytes())
        envelope.extend(b'\r\n')
    envelope.extend(f'--{boundary}--\r\n'.encode())
    images = await submit(client, bytes(envelope),
                          {'content_type': f'multipart/mixed; boundary={boundary}',
                           'page_indices': [4, 9]})
    assert [page['index'] for page in images['pages']] == [4, 9]
    assert 'Draft order' in images['pages'][0]['markdown']
    assert 'Notice' in images['pages'][1]['markdown']
    print('Ordered image array passed', flush=True)
    state = (await checked(client, 'GET', f'/api/jobs/{other}')).json()
    assert state['status'] == 'queued'
    print('ASR job remained queued', flush=True)


def run(config):
    with tempfile.TemporaryDirectory(prefix='ocr-jobs-smoke-') as directory:
        root = Path(directory)
        api, key = secrets.token_hex(24), secrets.token_hex(24)
        key_file = root / 'worker.key'
        key_file.touch(mode=0o600)
        key_file.write_text(key)
        url = f'http://127.0.0.1:{PORT}'
        jobs = [JOB_TYPE]
        args = []
        if config.asr_config is not None:
            jobs.append('asr.transcribe')
            args.extend(['--asr-config', str(config.asr_config.resolve())])
        log_path = config.log
        with log_path.open('w') as log:
            broker = subprocess.Popen([str(config.broker_binary.resolve())], stdout=log, stderr=log,
                env=dict(os.environ, PORT=str(PORT), METRICS_PORT='18346', API_KEY=api, CLIENT_KEY=key, PLUGINS='llm'))
            worker = subprocess.Popen([sys.executable, str(ROOT / 'worker.py'),
                '--broker', url, '--key-file', str(key_file), '--jobs', ','.join(jobs),
                '--ocr', config.ocr, *args],
                cwd=root, stdout=log, stderr=log)
            try:
                async def exercise():
                    async with httpx.AsyncClient(base_url=url, timeout=120, trust_env=False,
                        headers={'Authorization': f'Bearer {api}'}) as client:
                        await cases(client, config.fixtures.resolve(), config.audio, config.expected_transcript)
                asyncio.run(exercise())
            finally:
                for process in (worker, broker):
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--broker-binary', required=True, type=Path)
    parser.add_argument('--fixtures', required=True, type=Path)
    parser.add_argument('--ocr', default='http://127.0.0.1:18121')
    parser.add_argument('--asr-config', type=Path)
    parser.add_argument('--audio', type=Path, help='WAV fixture for the combined ASR/OCR test')
    parser.add_argument('--expected-transcript')
    parser.add_argument('--log', type=Path, default=Path('smoke.log'))
    args = parser.parse_args()
    if (args.asr_config is None) != (args.audio is None):
        parser.error('Provide both --asr-config and --audio for the combined test')
    run(args)
