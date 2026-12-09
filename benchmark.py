"""Compare direct OCR with Jobs API dispatch on identical PDF page shards."""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from io import BytesIO
import json
import multiprocessing
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time

import httpx
import pypdfium2 as pdfium

from jobs import JobHandler, run_worker
from smoke import submit
from workers.ocr.extract import JOB_TYPE, recognize

ROOT = Path(__file__).resolve().parent
CACHE = Path('/Volumes/Data/cache/ocr-fidelity')
OCR = CACHE / 'local-ocr'
BROKER_PORT = 18345
OCRIA_PORT = 18245
LOCAL_PIPELINE = None


def initialize():
    global LOCAL_PIPELINE
    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
    sys.path.insert(0, str(OCR))
    import server
    server.OCRIA_PORT = OCRIA_PORT
    server.DETECTOR = server.LayoutDetection(
        model_name='PP-DocLayoutV4',
        model_dir=(CACHE / 'paddle-layout.path').read_text().strip(),
        device='cpu',
    )
    LOCAL_PIPELINE = server.recognize


def pipeline(request):
    return LOCAL_PIPELINE(request)


class LocalOCR:
    def __init__(self, pool):
        self.pool = pool

    async def post(self, path, json):
        result = await asyncio.get_running_loop().run_in_executor(self.pool, pipeline, json)
        return httpx.Response(200, json=result, request=httpx.Request('POST', 'http://localhost' + path))


def shards():
    with pdfium.PdfDocument(CACHE / 'dickason-source.pdf') as source:
        for index in range(12):
            with pdfium.PdfDocument.new() as page:
                page.import_pages(source, pages=[index])
                data = BytesIO()
                page.save(data)
            yield data.getvalue(), {'content_type': 'application/pdf', 'page_indices': [index]}


async def ready(url):
    async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
        for _ in range(60):
            try:
                response = await client.get(url)
                response.raise_for_status()
                return
            except httpx.HTTPError:
                await asyncio.sleep(.5)
    raise RuntimeError('Service failed to become ready')


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


async def bench(pool, output):
    ocr = LocalOCR(pool)
    inputs = list(shards())
    in_flight = peak = 0
    job_timings = []

    async def handler(job, payload):
        metadata = job['metadata']
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        started = time.monotonic()
        try:
            return await recognize(ocr, metadata, payload)
        finally:
            in_flight -= 1
            job_timings.append({'page': metadata['page_indices'][0],
                                'seconds': time.monotonic() - started})

    # Warm both Paddle processes and OCRia slots before timing.
    await asyncio.gather(*(handler({'metadata': metadata}, data) for data, metadata in inputs[:2]))
    job_timings.clear()
    start = time.monotonic()
    direct = await asyncio.gather(*(handler({'metadata': metadata}, data) for data, metadata in inputs))
    direct_seconds = time.monotonic() - start
    print(f'Direct: {direct_seconds:.2f} s', flush=True)

    api, key = secrets.token_hex(24), secrets.token_hex(24)
    url = f'http://127.0.0.1:{BROKER_PORT}'
    broker_env = dict(os.environ, PORT=str(BROKER_PORT), METRICS_PORT='18346',
                      API_KEY=api, CLIENT_KEY=key, PLUGINS='llm')
    in_flight = peak = 0
    job_timings.clear()
    with (output / 'broker.log').open('w') as log, ExitStack() as stack:
        child = subprocess.Popen([str(ROOT.parent / 'nfrx' / 'nfrx')], env=broker_env,
                                 stdout=log, stderr=log)
        stack.callback(stop, child)
        await ready(url + '/healthz')
        options = {'base_url': url, 'timeout': 180, 'trust_env': False}
        async with httpx.AsyncClient(**options, headers={'Authorization': f'Bearer {api}'}) as client, \
            httpx.AsyncClient(**options, headers={'Authorization': f'Bearer {key}'}) as worker_client:
            worker = asyncio.create_task(run_worker(worker_client, 'ocr-benchmark', {JOB_TYPE: JobHandler(handler)}, 2))
            try:
                start = time.monotonic()
                relayed = await asyncio.gather(*(submit(client, data, meta) for data, meta in inputs))
                relayed_seconds = time.monotonic() - start
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    original = [json.loads(result) for result in direct]
    assert [result['pages'][0]['index'] for result in relayed] == list(range(12))
    assert peak == 2
    summary = {'direct_seconds': direct_seconds, 'nfrx_seconds': relayed_seconds,
               'peak_ocr_jobs': peak, 'payload_bytes': sum(len(data) for data, _ in inputs),
               'nfrx_page_times': job_timings, 'direct': original, 'nfrx': relayed}
    (output / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'NFRX: {relayed_seconds:.2f} s, peak {peak} jobs, '
          f'{sum(a == b for a, b in zip(original, relayed))}/12 exact page responses', flush=True)


async def main():
    output = Path(tempfile.mkdtemp(prefix='nfrx-ocr-dispatch-', dir=CACHE))
    print(f'Output: {output}', flush=True)
    snapshot = Path((CACHE / 'ocria-mtp/snapshot.path').read_text().strip())
    command = ['llama-server', '--host', '127.0.0.1', '--port', str(OCRIA_PORT),
               '-m', str(snapshot / 'OCRia-1.Q8_0.gguf'),
               '--mmproj', str(snapshot / 'OCRia-1.mmproj-bf16.gguf'),
               '--jinja', '-c', '65536', '--parallel', '2', '-fa', 'on',
               '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']
    with (output / 'ocria.log').open('w') as log, ExitStack() as stack:
        child = subprocess.Popen(command, stdout=log, stderr=log)
        stack.callback(stop, child)
        await ready(f'http://127.0.0.1:{OCRIA_PORT}/health')
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=2,
            mp_context=multiprocessing.get_context('spawn'), initializer=initialize))
        await bench(pool, output)


if __name__ == '__main__':
    asyncio.run(main())
