"""Host-side dispatcher for enabled NFRX job handlers."""

import argparse
import asyncio
from contextlib import AsyncExitStack
from importlib import import_module
import logging
from pathlib import Path
import re
import socket

import httpx

from jobs import run_worker

HANDLER_MODULES = {'private.filter': 'workers.privacy.filter'}

JOB_NAME = re.compile(r'[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*')


def parse_job_names(value):
    names = [part.strip() for part in value.split(',')]
    if any(not JOB_NAME.fullmatch(name) for name in names):
        raise argparse.ArgumentTypeError('Expected comma-separated namespace.handler job names')
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError('Duplicate job names')
    return names


async def main(args):
    key = args.key_file.read_text().strip()
    if not key:
        raise ValueError('Empty worker key')
    if args.concurrency < 1:
        raise ValueError('Concurrency must be at least one')
    logging.info('Configured job types: %s', ', '.join(args.jobs))
    async with AsyncExitStack() as stack:
        handlers = {}
        for name in args.jobs:
            module_name = HANDLER_MODULES.get(name, f'workers.{name}')
            try:
                module = import_module(module_name)
            except ModuleNotFoundError as exc:
                if exc.name == module_name or module_name.startswith(f'{exc.name}.'):
                    raise ValueError(f'Unknown job type: {name}') from exc
                raise
            handlers[name] = await stack.enter_async_context(module.open_handler(args))
            logging.info('Handler ready: %s', name)
        broker = await stack.enter_async_context(httpx.AsyncClient(
            base_url=args.broker, timeout=60, trust_env=False,
            headers={'Authorization': f'Bearer {key}'},
        ))
        logging.info('Claiming %s as %s with %s slots', ', '.join(handlers),
                     args.worker_id, args.concurrency)
        await run_worker(broker, args.worker_id, handlers, args.concurrency)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', required=True, type=parse_job_names,
                        help='Comma-separated job types, e.g. ocr.extract,asr.transcribe')
    parser.add_argument('--broker', required=True)
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--ocr', default='http://127.0.0.1:18121')
    parser.add_argument('--redacted', default='http://127.0.0.1:8000')
    parser.add_argument('--redacted-model', default='openai-privacy-filter')
    parser.add_argument('--asr-config', type=Path)
    parser.add_argument('--concurrency', type=int, default=1)
    parser.add_argument('--worker-id', default=socket.gethostname() + '-jobs')
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(main(parser.parse_args()))
    except (ValueError, ImportError, OSError, httpx.HTTPError) as exc:
        parser.exit(1, f'Dispatcher failed: {exc}\n')
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    cli()
