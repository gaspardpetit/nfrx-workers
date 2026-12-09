"""Send one public court page to the temporary OCR worker on the real broker."""

import argparse
import asyncio
from datetime import datetime, timezone
import getpass
from io import BytesIO
import json
from pathlib import Path
import socket
import sys
import termios
import tempfile
import time
import warnings

import httpx
import pypdfium2 as pdfium

from jobs import checked
from smoke import submit

BROKER = 'https://nfrx.l3ia.ca'
CACHE = Path('/Volumes/Data/cache/ocr-fidelity')
DEFAULT_WORKER = socket.gethostname().split('.')[0] + '-jobs-ocr'


async def run(token, report, worker_id):
    async with httpx.AsyncClient(base_url=BROKER, timeout=75, trust_env=False,
                                 headers={'Authorization': f'Bearer {token}'}) as client:
        with pdfium.PdfDocument(CACHE / 'dickason-source.pdf') as document:
            with pdfium.PdfDocument.new() as shard:
                shard.import_pages(document, pages=[6])
                payload = BytesIO()
                shard.save(payload)
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(submit(
                client, payload.getvalue(), {'content_type': 'application/pdf', 'page_indices': [6]},
                worker_id=worker_id, on_created=lambda job_id: report.update(job_id=job_id),
            ), timeout=90)
            state = (await checked(client, 'GET', '/api/jobs/' + report['job_id'])).json()
            page, = result['pages']
            if (state.get('claimed_worker_id') != worker_id or state.get('status') != 'completed'
                    or page['index'] != 6 or not page['blocks'] or 'Sopinka' not in page['markdown']):
                raise ValueError('Unexpected worker, page index, or OCR output')
            report.update(status='passed', claimed_worker_id=state['claimed_worker_id'],
                          page_index=page['index'], blocks=len(page['blocks']), model=result['model'],
                          seconds=round(time.monotonic() - started, 2))
        except (Exception, asyncio.CancelledError):
            if 'job_id' in report:
                try:
                    await client.post('/api/jobs/' + report['job_id'] + '/cancel', timeout=5)
                except httpx.HTTPError:
                    pass
            raise


def read_token():
    # Disable canonical line buffering for long pasted tokens on macOS.
    with open("/dev/tty", "r") as terminal:
        fd = terminal.fileno()
        original = termios.tcgetattr(fd)
        settings = termios.tcgetattr(fd)
        settings[3] &= ~termios.ICANON
        settings[6][termios.VMIN] = 1
        settings[6][termios.VTIME] = 0
        try:
            termios.tcsetattr(fd, termios.TCSAFLUSH, settings)
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                return getpass.getpass("NFRX client API token: ").strip()
        finally:
            termios.tcsetattr(fd, termios.TCSAFLUSH, original)



if __name__ == '__main__':
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise SystemExit("Run from an interactive Terminal to enter the token privately")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-id', default=DEFAULT_WORKER)
    args = parser.parse_args()
    print('Get a client API token from https://auth.l3ia.ca/')
    token = read_token()
    if not token or any(character.isspace() for character in token):
        raise SystemExit('Enter a nonempty client token without whitespace')
    report = {'started_utc': datetime.now(timezone.utc).isoformat(), 'target_worker_id': args.worker_id}
    try:
        asyncio.run(run(token, report, args.worker_id))
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status='failed', error_type=type(exc).__name__)
        if isinstance(exc, httpx.HTTPStatusError):
            report['http_status'] = exc.response.status_code
    with tempfile.NamedTemporaryFile(mode='w', prefix='nfrx-ocr-live-', suffix='.json',
                                     dir=CACHE, delete=False) as receipt:
        json.dump(report, receipt, indent=2)
        print(f'{report["status"]}. Receipt: {receipt.name}')
    raise SystemExit(0 if report['status'] == 'passed' else 1)
