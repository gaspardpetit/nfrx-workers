"""Send UTF-8 privacy filtering jobs to a Redacted endpoint."""

from contextlib import asynccontextmanager
import json

import httpx

from jobs import JobHandler

METHODS = frozenset({'detect', 'mask', 'replace', 'remove', 'hash', 'shift_dates'})


async def filter_text(client, model, metadata, payload):
    method = metadata.get('method', 'detect')
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError('Unsupported privacy filtering method')
    language = metadata.get('language')
    if language is not None and (not isinstance(language, str) or not language.strip()):
        raise ValueError('language must be a nonempty string')
    request = {
        'model': model,
        'prompt': payload.decode('utf-8'),
        'method': method,
        'include_match_text': False,
        'stream': False,
    }
    if language is not None:
        request['openmed_language'] = language
    response = await client.post('/v1/completions', json=request)
    response.raise_for_status()
    result = response.json()['privacy_filter']
    output = {
        'method': result['method'],
        'offset_unit': 'utf16',
        'text_length': result['text_length'],
        'ranges': [
            {field: span[field] for field in ('start', 'end', 'label')}
            for span in result['ranges']
        ],
    }
    if method != 'detect':
        output['output_text'] = result['output_text']
    return json.dumps(output, ensure_ascii=False).encode('utf-8')


@asynccontextmanager
async def open_handler(args):
    async with httpx.AsyncClient(base_url=args.redacted, timeout=120, trust_env=False) as client:
        (await client.get('/health')).raise_for_status()

        async def handler(job, payload, _report_progress):
            return await filter_text(client, args.redacted_model, job.get('metadata') or {}, payload)

        yield JobHandler(handler, max_payload_bytes=1024 * 1024)
