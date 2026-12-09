"""Verify both resident services with public and synthetic fixture pages."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def get(url, headers=None, payload=None, timeout=60):
    data = json.dumps(payload).encode() if payload else None
    with urlopen(Request(url, data, headers or {}), timeout=timeout) as response:
        return json.load(response)


def check(base, model_base, key_file, fixtures):
    for _ in range(60):
        try:
            get(base + '/health', timeout=2)
            break
        except (URLError, TimeoutError):
            time.sleep(1)
    else:
        raise RuntimeError('OCR endpoint did not become ready')
    slots = get(model_base + '/slots',
                {'Authorization': 'Bearer ' + key_file.read_text().strip()})
    assert len(slots) == 2 and all(slot['n_ctx'] == 32768 for slot in slots)

    def recognize(file, index):
        data = base64.b64encode((fixtures / file).read_bytes()).decode()
        kind = 'document_url' if file.endswith('.pdf') else 'image_url'
        media = 'application/pdf' if kind == 'document_url' else 'image/png'
        request = {'model': 'mistral-ocr-latest', 'include_blocks': True,
                   'document': {'type': kind, kind: f'data:{media};base64,{data}'}}
        if index is not None:
            request['pages'] = [index]
        response = get(base + '/v1/ocr', {'Content-Type': 'application/json'}, request, timeout=180)
        page, = response['pages']
        assert page['blocks'] and page['markdown']
        return page

    with ThreadPoolExecutor(max_workers=2) as pool:
        court = pool.submit(recognize, 'dickason-source.pdf', 6)
        styles = pool.submit(recognize, 'styles.pdf', 0)
        assert court.result()['index'] == 6 and 'Sopinka' in court.result()['markdown']
        styled_page = styles.result()
        assert styled_page['markdown'].count('~~') == 4, styled_page['markdown']
    assert recognize('scc-source.pdf', 61)['index'] == 61
    print('OCRia: two 32,768-token slots; scanned court page, both strikethroughs, and digital PDF passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--api', default='http://127.0.0.1:18121')
    parser.add_argument('--model', default='http://127.0.0.1:18120')
    parser.add_argument('--key-file', type=Path, default=Path.home() / '.config/ocria-backend.key')
    parser.add_argument('--fixtures', type=Path, default=Path('/Volumes/Data/cache/ocr-fidelity'))
    args = parser.parse_args()
    check(args.api, args.model, args.key_file, args.fixtures)
