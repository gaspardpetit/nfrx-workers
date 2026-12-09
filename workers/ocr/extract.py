"""OCR handler for PDF selections and ordered image arrays."""

import base64
from contextlib import asynccontextmanager
from email import policy
from email.parser import BytesParser
import json

import httpx

from jobs import JobHandler

IMAGES = {'image/png', 'image/jpeg', 'image/webp'}
OPTIONS = ('include_blocks', 'include_image_base64', 'extract_header', 'extract_footer')
JOB_TYPE = 'ocr.extract'


def split_input(content_type, payload):
    if not isinstance(content_type, str):
        raise ValueError('Expected a content type')
    media = content_type.split(';', 1)[0].strip().lower()
    if media in IMAGES or media == 'application/pdf':
        return [(media, payload)]
    if media != 'multipart/mixed' or '\n' in content_type or '\r' in content_type:
        raise ValueError('Expected a PDF, an image or multipart/mixed images')
    message = BytesParser(policy=policy.default).parsebytes(
        f'Content-Type: {content_type}\r\n\r\n'.encode('ascii') + payload)
    if not message.is_multipart() or message.defects:
        raise ValueError('Invalid multipart images')
    parts = [(part.get_content_type(), part.get_payload(decode=True))
             for part in message.iter_parts()]
    if not 1 <= len(parts) <= 100 or any(media not in IMAGES or not data for media, data in parts):
        raise ValueError('Expected 1–100 image parts')
    return parts


async def recognize(client, metadata, payload):
    parts = split_input(metadata.get('content_type', ''), payload)
    page_indices = metadata.get('page_indices')
    options = {key: metadata[key] for key in OPTIONS if key in metadata}
    options.setdefault('include_blocks', True)
    pages = []
    for media, data in parts:
        kind = 'document_url' if media == 'application/pdf' else 'image_url'
        url = f'data:{media};base64,' + base64.b64encode(data).decode('ascii')
        request = {'model': 'local-ocria-1', 'document': {'type': kind, kind: url}, **options}
        if 'pages' in metadata:
            if media != 'application/pdf':
                raise ValueError('Page selection requires PDF input')
            request['pages'] = metadata['pages']
        response = await client.post('/v1/ocr', json=request)
        response.raise_for_status()
        result = response.json()
        pages.extend(result['pages'])
    if page_indices is not None:
        if (not isinstance(page_indices, list) or len(page_indices) != len(pages)
                or any(type(index) is not int or index < 0 for index in page_indices)
                or len(set(page_indices)) != len(page_indices)):
            raise ValueError('Expected a distinct original index for each returned page')
    elif len(parts) > 1:
        page_indices = range(len(pages))
    if page_indices is not None:
        for index, page in zip(page_indices, pages, strict=True):
            page['index'] = index
    return json.dumps({'model': result['model'], 'pages': pages, 'document_annotation': None,
                       'usage_info': {'pages_processed': len(pages),
                                      'doc_size_bytes': len(payload)}},
                      ensure_ascii=False).encode()


@asynccontextmanager
async def open_handler(args):
    async with httpx.AsyncClient(base_url=args.ocr, timeout=900, trust_env=False) as client:
        (await client.get('/health')).raise_for_status()

        async def handler(job, payload, _report_progress):
            return await recognize(client, job.get('metadata') or {}, payload)

        yield JobHandler(handler, max_payload_bytes=23 * 1024 * 1024)
