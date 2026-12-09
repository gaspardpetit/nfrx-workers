import argparse
import base64
import binascii
import json
import math
import multiprocessing
import re
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pypdfium2 as pdfium
from paddleocr import LayoutDetection
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL = 'local-ocria-1'
ALIASES = {MODEL, 'mistral-ocr-latest', 'mistral-ocr-4-1'}
OCRIA_PORT = 18120
OCRIA_KEY = ""
MAX_BODY = 32 * 1024 * 1024
MAX_PIXELS = 25_000_000
SCALE = 250 / 72
DATA_URL = re.compile(r'data:(application/pdf|image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=]+)')
PROMPT = (ROOT / 'prompt.txt').read_text() + (
    '\nThis image may be a crop. Transcribe only visible characters. '
    'Use [illegible] for unreadable spans and never guess missing text.'
)
TYPES = {
    'header': 'header', 'footer': 'footer', 'doc_title': 'title',
    'paragraph_title': 'title', 'table': 'table', 'image': 'image',
    'chart': 'image', 'figure': 'image',
}


class BadRequest(ValueError):
    pass


def parse_request(body):
    if not isinstance(body, dict):
        raise BadRequest('Expected a JSON object')
    supported = {'model', 'document', 'pages', 'include_blocks', 'include_image_base64',
                 'extract_header', 'extract_footer'}
    if body.keys() - supported:
        raise BadRequest('Unsupported fields: ' + ', '.join(sorted(body.keys() - supported)))
    model = body.get('model')
    if not isinstance(model, str) or model not in ALIASES:
        raise BadRequest('Unknown model')
    for name in supported - {'model', 'document', 'pages'}:
        if name in body and body[name] is not None and type(body[name]) is not bool:
            raise BadRequest(f'{name} must be a boolean')
    document = body.get('document')
    if not isinstance(document, dict):
        raise BadRequest('Expected a document object')
    kind = document.get('type')
    if kind not in ('document_url', 'image_url'):
        raise BadRequest('Expected document_url or image_url')
    url = document.get(kind)
    match = DATA_URL.fullmatch(url) if isinstance(url, str) else None
    if not match:
        raise BadRequest('Use an inline PDF or image base64 data URL')
    mime, encoded = match.groups()
    if (mime == 'application/pdf') != (kind == 'document_url'):
        raise BadRequest('Document type does not match the media type')
    try:
        data = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise BadRequest('Invalid base64') from exc
    pages = body.get('pages')
    if pages is not None and (not isinstance(pages, list) or not pages or
                              any(type(index) is not int or index < 0 for index in pages)):
        raise BadRequest('pages must be a nonempty list of zero-based indices')
    return mime, data, pages


def png(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def transcribe(image, label):
    prompt = PROMPT
    if label == "aside_text":
        prompt = ("Transcribe the visible marginal reference character exactly. "
                  "Return only the character or [illegible].")
    url = 'data:image/png;base64,' + png(image)
    payload = {
        'messages': [{'role': 'system', 'content': prompt},
                     {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}}]}],
        'temperature': 0, 'max_tokens': 8192,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    request = Request(f'http://127.0.0.1:{OCRIA_PORT}/v1/chat/completions',
                      json.dumps(payload).encode(), {'Content-Type': 'application/json',
                                                   'Authorization': f'Bearer {OCRIA_KEY}'})
    with urlopen(request, timeout=180) as response:
        answer = json.load(response)['choices'][0]
    if answer['finish_reason'] != 'stop':
        raise RuntimeError('OCRia returned an incomplete region')
    content = answer['message']['content'].strip()
    match = re.fullmatch(r'```(?:markdown|md)\s*\n(.*?)\n```', content, re.S)
    content = match[1].strip() if match else content
    if label not in ('doc_title', 'paragraph_title'):
        content = re.sub(r'^#{1,6}[ \t]+', '', content, flags=re.M)
    if label == 'aside_text' and not re.fullmatch(r'[A-Za-z0-9]|\[illegible\]', content):
        return '[illegible]'
    return content


def region_order(region):
    rank = region.get('order')
    label = region['label']
    x, y, _, _ = region['coordinate']
    if label == 'header':
        return (0, 0, x, y)
    if label == 'footer':
        return (3, 0, y, x)
    if label == 'number':
        return (0 if y < region['page_height'] / 2 else 3, 0, x, y)
    return (1 if rank is not None else 2, rank or 0, y, x)


def layout(image, source):
    image.save(source)
    results = next(iter(DETECTOR.predict(str(source), batch_size=1))).json['res']['boxes']
    regions = []
    for result in results:
        x, y, right, bottom = (int(value) for value in result['coordinate'])
        coords = (max(0, x), max(0, y), min(image.width, right), min(image.height, bottom))
        if coords[0] < coords[2] and coords[1] < coords[3]:
            regions.append({**result, 'coordinate': coords, 'lines': [], 'page_height': image.height})
    return sorted(regions, key=region_order)


def assign_lines(lines, regions, width, height):
    for line in lines:
        x, y, r, b = line['coordinate']
        rect = (max(0, round(x * width)), max(0, round(y * height)),
                min(width, round(r * width)), min(height, round(b * height)))
        if not line['text'].strip():
            continue
        x, y, r, b = rect
        if x >= r or y >= b:
            continue

        def overlap(region):
            a, c, d, e = region['coordinate']
            return max(0, min(r, d) - max(x, a)) * max(0, min(b, e) - max(y, c))

        best = max(regions, key=overlap, default=None)
        if best is not None and overlap(best):
            best['lines'].append((rect, line['text']))
        else:
            regions.append({'label': 'text', 'coordinate': rect, 'lines': [(rect, line['text'])]})


def recognize_page(index, image, lines, options, source, dpi):
    regions = layout(image, source)
    if not regions:
        regions = [{'label': 'text', 'coordinate': (0, 0, image.width, image.height), 'lines': []}]
    assign_lines(lines, regions, image.width, image.height)
    blocks, images, markdown, headers, footers = [], [], [], [], []
    has_text_layer = any(line['text'].strip() for line in lines)
    for region in regions:
        rect = region['coordinate']
        label = region['label']
        kind = TYPES.get(label, 'text')
        if label == 'number':
            kind = 'header' if rect[1] < image.height / 2 else 'footer'
        crop = image.crop(rect)
        coords = dict(zip(('top_left_x', 'top_left_y', 'bottom_right_x', 'bottom_right_y'), rect))
        if kind == 'image':
            name = f'img-{len(images)}.png'
            images.append({'id': name, **coords,
                           'image_base64': 'data:image/png;base64,' + png(crop)
                           if options.get('include_image_base64') else None})
            content = f'![{name}]({name})'
        elif region['lines']:
            line_rects = [bounds for bounds, _ in region['lines']]
            rect = (min(rect[0], min(bounds[0] for bounds in line_rects)),
                    min(rect[1], min(bounds[1] for bounds in line_rects)),
                    max(rect[2], max(bounds[2] for bounds in line_rects)),
                    max(rect[3], max(bounds[3] for bounds in line_rects)))
            coords.update(zip(coords, rect))
            content = '\n'.join(text for _, text in sorted(region['lines'], key=lambda line: (line[0][1], line[0][0])))
        elif has_text_layer and kind not in ('table',):
            continue
        else:
            content = transcribe(crop, label)
        if not content:
            continue
        blocks.append({'type': kind, 'content': content, **coords})
        if kind == 'header' and options.get('extract_header'):
            headers.append(content)
        elif kind == 'footer' and options.get('extract_footer'):
            footers.append(content)
        else:
            markdown.append(content)
    page = {'index': index, 'markdown': '\n\n'.join(markdown), 'images': images,
            'tables': [], 'hyperlinks': [], 'header': '\n'.join(headers) or None,
            'footer': '\n'.join(footers) or None,
            'dimensions': {'dpi': dpi, 'height': image.height, 'width': image.width}}
    if options.get('include_blocks'):
        page['blocks'] = blocks
    return page


def check_size(width, height):
    if width * height > MAX_PIXELS:
        raise BadRequest('Page exceeds 25 megapixels')


def recognize(options):
    mime, data, requested = parse_request(options)
    with tempfile.TemporaryDirectory(prefix='local-ocr-') as directory:
        root = Path(directory)
        output = []
        if mime == 'application/pdf':
            source = root / 'document.pdf'
            source.write_bytes(data)
            try:
                document = pdfium.PdfDocument(data)
            except pdfium.PdfiumError as exc:
                raise BadRequest('Unable to open PDF') from exc
            with document:
                pages = sorted(set(requested)) if requested is not None else list(range(len(document)))
                if not pages or pages[-1] >= len(document):
                    raise BadRequest('Requested page does not exist')
                if len(pages) > 100:
                    raise BadRequest('Select at most 100 pages per request')
                args = [str(ROOT / 'pdfkit'), str(source), *(str(index) for index in pages)]
                extracted = subprocess.run(args, capture_output=True, check=True, text=True, timeout=60)
                for index, line in zip(pages, extracted.stdout.splitlines(), strict=True):
                    page = document[index]
                    try:
                        width, height = page.get_size()
                        check_size(math.ceil(width * SCALE), math.ceil(height * SCALE))
                        image = page.render(scale=SCALE).to_pil().convert('RGB')
                    finally:
                        page.close()
                    output.append(recognize_page(index, image, json.loads(line), options,
                                                 root / 'layout.png', 250))
        else:
            if requested not in (None, [0]):
                raise BadRequest('The image has only page 0')
            try:
                with Image.open(BytesIO(data), formats=['PNG', 'JPEG', 'WEBP']) as source:
                    check_size(*source.size)
                    image = source.convert('RGB')
            except (OSError, Image.DecompressionBombError) as exc:
                raise BadRequest('Unable to open image') from exc
            output.append(recognize_page(0, image, [], options, root / 'layout.png', 72))
    return {'model': MODEL, 'pages': output, 'document_annotation': None,
            'usage_info': {'pages_processed': len(output), 'doc_size_bytes': len(data)}}


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/health':
            ready = backend_ready(self.server.ocria_port)
            self.send_json(200 if ready else 503, {'status': 'ok' if ready else 'loading'})
        else:
            self.send_json(404, {'message': 'Unknown endpoint'})

    def do_POST(self):
        if self.path != '/v1/ocr':
            self.send_json(404, {'message': 'Unknown endpoint'})
            return
        if self.headers.get_content_type() != 'application/json':
            self.send_json(415, {'message': 'Expected application/json'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length > MAX_BODY:
                self.send_json(413, {'message': 'Request exceeds 32 MiB'})
                return
            if length <= 0:
                raise BadRequest('Expected a JSON request body')
            self.connection.settimeout(30)
            payload = json.loads(self.rfile.read(length))
            self.connection.settimeout(None)
            result = self.server.pool.submit(recognize, payload).result()
        except (BadRequest, json.JSONDecodeError, UnicodeDecodeError, TimeoutError) as exc:
            self.send_json(400, {'message': str(exc)})
        except Exception as exc:
            print(f'OCR processing failed ({type(exc).__name__})', file=sys.stderr, flush=True)
            self.send_json(502, {'message': 'Local OCR processing failed'})
        else:
            self.send_json(200, result)


def initialize_detector(layout_model, ocria_port, key_file):
    global DETECTOR, OCRIA_PORT, OCRIA_KEY
    OCRIA_PORT = ocria_port
    OCRIA_KEY = key_file.read_text().strip()
    DETECTOR = LayoutDetection(model_name='PP-DocLayoutV4', model_dir=str(layout_model),
                               device='cpu')


def backend_ready(port):
    try:
        with urlopen(f'http://127.0.0.1:{port}/health', timeout=2):
            return True
    except (URLError, TimeoutError):
        return False


def main(args):
    if not args.ocria_key_file.read_text().strip():
        raise ValueError("Empty OCRia backend key")
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_detector,
                             initargs=(args.layout_model, args.ocria_port, args.ocria_key_file)) as pool:
        with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as http:
            http.pool = pool
            http.ocria_port = args.ocria_port
            print(f'Listening on http://127.0.0.1:{args.port}/v1/ocr', flush=True)
            http.serve_forever()


def stop(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layout-model', required=True, type=Path)
    parser.add_argument('--port', type=int, default=18121)
    parser.add_argument('--ocria-key-file', required=True, type=Path)
    parser.add_argument('--ocria-port', type=int, default=18120)
    signal.signal(signal.SIGTERM, stop)
    try:
        main(parser.parse_args())
    except KeyboardInterrupt:
        pass
