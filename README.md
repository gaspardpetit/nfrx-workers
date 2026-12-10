# NFRX Workers

`nfrx-job-worker` claims jobs from the NFRX Jobs API. It loads handlers for
the job types selected at startup and owns payload/result channels, progress,
status, and concurrency. A type named `namespace.action` loads
`workers/namespace/action.py`.

| Job type | Handler |
| --- | --- |
| `ocr.extract` | Sends a PDF or image to a separately running [OCR server](https://github.com/gaspardpetit/ocr-server). |
| `asr.transcribe` | Calls the Verbatim ASR engine directly, using in-memory audio input. |

## Install and run

Install the base worker with `pip install .`. For ASR, use
`pip install ".[asr]"` in a compatible Verbatim Python environment. The
ASR extra pins the upstream revisions used by the adapter. Provision
the audio and model dependencies for the platform where ASR runs.

```bash
nfrx-job-worker --broker https://broker.example --key-file /path/to/worker.key --jobs ocr.extract --ocr http://127.0.0.1:18121
```

Add `asr.transcribe` to the comma-separated `--jobs` list and supply
`--asr-config /path/to/config.yaml` to enable transcription. It uses the
existing Verbatim profile configuration and model environment settings.
Startup fails before claiming jobs if an enabled handler cannot open.
A worker claims one job at a time by default. Use `--concurrency` to let
it claim multiple jobs, possibly of different types.

## Job contracts

For `ocr.extract`, transfer bytes through the payload channel.

- A PDF uses `content_type: application/pdf`, with optional zero-based
  `pages` in job metadata.
- A single image uses `image/png`, `image/jpeg`, or `image/webp`.
- An image array uses `multipart/mixed; boundary=...` with one typed
  image per part, in order.
- Optional `page_indices` remaps returned pages to original indices.
  Supply one distinct index per returned page.
- `include_blocks`, `include_image_base64`, `extract_header` and
  `extract_footer` are forwarded to the OCR endpoint. Blocks default on.

The result is a JSON OCR response. Each payload is limited to 23 MiB to
fit the OCR API's JSON body limit after base64 encoding.

For `asr.transcribe`, transfer an audio file with its `filename` and
`content_type` in job metadata. The adapter preserves Verbatim job
overrides, JSON/JSONL/text/DOCX results, timestamps, speaker labels, and
rate-limited progress with a watchdog. It uses the shared runner's status
callback for progress. Standalone ASR transport and FastWhisper are outside
this adapter.

## Verification

`smoke.py --broker-binary /path/to/nfrx --fixtures /path/to/ocr-fixtures`
starts a disposable test broker and runner. The fixture directory must
contain `scc-source.pdf`, `dickason-source.pdf`, `styles.pdf`, `styles.png`, and
`clean.png`. Use `--ocr` to select the OCR API. Add
`--asr-config /path/to/config.yaml --audio /path/to/test.wav` to test
both handlers together instead.

### Privacy filtering with Redacted

Enable the `private.filter` job with `--jobs private.filter --redacted http://127.0.0.1:8000`.
The adapter is `workers/privacy/filter.py` and uses the standalone
[Redacted](https://github.com/gaspardpetit/redacted) API. Use `--redacted-model`
to select the response model alias when the server uses a custom alias.

Send UTF-8 text (up to 1 MiB) through the payload channel. Metadata may include
`language` and `method` (`detect`, `mask`, `replace`, `remove`, `hash`, or
`shift_dates`). The default is `detect`. Results contain labels and half-open
UTF-16 ranges into the input. Transformation methods also return `output_text`.
Matched substrings and provider metadata are omitted from range objects.
