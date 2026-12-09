"""Load the existing ASR processor and its progress reporting."""

from contextlib import asynccontextmanager

from jobs import JobHandler


@asynccontextmanager
async def open_handler(args, key):
    if args.asr_config is None:
        raise ValueError('asr.transcribe requires --asr-config')
    from transcribe import worker as asr

    config = asr.build_parser().parse_args([
        '--config', str(args.asr_config), '--base-url', args.broker,
    ])
    config.client_key = key
    config.concurrency = args.concurrency
    async with asr.open_transcription_handler(config) as (process, _, _):
        async def handler(job, payload):
            result, error = await process(job, payload)
            if error:
                raise ValueError('ASR processing failed')
            return result

        yield JobHandler(handler)
