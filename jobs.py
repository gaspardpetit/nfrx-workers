"""Worker-side NFRX Jobs lifecycle, independent of the processing handler."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging

import httpx

ProgressCallback = Callable[[dict], Awaitable[None]]


@dataclass(frozen=True)
class JobHandler:
    process: Callable[[dict, bytes, ProgressCallback], Awaitable[bytes]]
    max_payload_bytes: int | None = None


async def checked(client, method, path, **kwargs):
    response = await client.request(method, path, **kwargs)
    response.raise_for_status()
    return response


async def process_job(client, job, handler):
    job_id = job['job_id']
    path = f'/api/jobs/{job_id}'
    async def report_progress(payload):
        await checked(client, 'POST', path + '/status', json={**payload, 'state': 'running'})

    try:
        channel = (await checked(client, 'POST', path + '/payload')).json()['channel_id']
        payload = bytearray()
        async with client.stream('GET', f'/api/transfer/{channel}') as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                if (handler.max_payload_bytes is not None and
                        len(payload) + len(chunk) > handler.max_payload_bytes):
                    raise ValueError('Payload exceeds the worker limit')
                payload.extend(chunk)
        await checked(client, 'POST', path + '/status', json={'state': 'running'})
        result = await handler.process(job, bytes(payload), report_progress)
        channel = (await checked(client, 'POST', path + '/result')).json()['channel_id']
        await checked(client, 'POST', f'/api/transfer/{channel}', content=result)
        await checked(client, 'POST', path + '/status', json={'state': 'completed'})
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 409:
            logging.info('Job %s is no longer active', job_id)
            return
        logging.warning('Job %s failed (%s)', job_id, type(exc).__name__)
        try:
            await checked(client, 'POST', path + '/status', json={
                'state': 'failed', 'error': {'code': 'processing_failed',
                                             'message': 'Worker could not process the input'},
            })
        except httpx.HTTPError:
            logging.warning('Could not report failure for job %s', job_id)


async def claim_loop(client, worker_id, handlers):
    while True:
        try:
            response = await checked(client, 'POST', '/api/jobs/claim', json={
                'types': list(handlers), 'worker_id': worker_id, 'max_wait_seconds': 25,
            })
        except httpx.HTTPError as exc:
            logging.warning('Claim failed (%s)', type(exc).__name__)
            await asyncio.sleep(2)
            continue
        if response.status_code == 204:
            continue
        job = response.json()
        await process_job(client, job, handlers[job['type']])


async def run_worker(client, worker_id, handlers, concurrency=1):
    if concurrency < 1:
        raise ValueError('Concurrency must be at least one')
    async with asyncio.TaskGroup() as group:
        for _ in range(concurrency):
            group.create_task(claim_loop(client, worker_id, handlers))
