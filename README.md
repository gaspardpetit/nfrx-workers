# NFRX Workers

`worker.py` loads the configured job types at startup and claims them from
the existing NFRX Jobs API. A type named `namespace.action` loads
`workers/namespace/action.py`. The module opens an asynchronous handler
context and returns a `JobHandler`. `jobs.py` owns claims, transfer channels,
status updates and concurrency.

- `ocr.extract` checks the resident local PDFKit/Paddle/OCRia endpoint and
  forwards OCR inputs to it.
- `asr.transcribe` opens the existing Verbatim ASR handler and uses its
  configuration, audio processing and progress reporting. It requires the
  updated `nfrx-asr-worker` checkout and its Python environment.

Startup fails before claiming jobs if an enabled handler cannot be opened.
The deployed standalone ASR worker can continue to use its existing entry point.

## Service layout

The Jobs dispatcher and the local OCR HTTP server are built from this
repository and have separate entry points. The dispatcher calls the OCR
API over loopback, and the API forwards scanned regions to a separately
installed llama-server. The ASR handler uses the sibling
`nfrx-asr-worker` checkout for its transcription implementation.

## OCR job contract

Submit type `ocr.extract`. Use metadata to describe the payload and send the
actual bytes when the broker emits the payload transfer event.

- PDF uses `content_type: application/pdf`. Optional `pages` lists
  zero-based page indices. The local OCR backend returns them in PDF order.
- A single image uses `image/png`, `image/jpeg` or `image/webp`.
- An image array uses `multipart/mixed; boundary=...`. Each part contains
  one image with its own Content-Type and parts are processed in order.
- Optional `page_indices` maps returned pages to original indices. Supply one
  distinct zero-based index for each returned page.
- Optional `include_blocks`, `include_image_base64`, `extract_header`
  and `extract_footer` are forwarded to the local endpoint. Blocks default on.

The result channel carries one JSON OCR response with a `pages` array.
The OCR handler bounds the input payload at 23 MiB to fit the downstream endpoint's JSON limit after base64 encoding.
A higher-level dispatcher can shard documents across workers.

## Run locally

Requires Python 3.11+ with httpx, a running NFRX broker and the local OCR
prototype listening at `http://127.0.0.1:18119`.

```bash
python worker.py --jobs ocr.extract --broker http://127.0.0.1:18345 --key-file /path/to/worker.key
```

Use `--ocr` to specify a different local OCR backend. For a combined
dispatcher, select `--jobs asr.transcribe,ocr.extract` and provide
`--asr-config /path/to/config.yaml`. Run it with the ASR virtualenv and the
same model-cache and backend environment as the ASR service. A test can be run with
`python smoke.py` on Macbilly 004 after building the local NFRX binary.
The smoke test starts a disposable broker and worker and uses the
existing local OCR service and benchmark fixtures. Temporary credentials
are generated independently of deployment keys. Pass `--asr-config` to
the smoke test to exercise a combined dispatcher with synthetic audio.

## Concurrent processing

The default concurrency is one across all enabled job types. With both
handlers enabled, that makes ASR and OCR take turns. Higher concurrency
allows different enabled job types to run together.

`--concurrency 2` runs two claim loops under the same worker ID. Each loop
claims again after its current job completes. The backend must be able to
process two requests at once for this to improve throughput. The original
local HTTP prototype processes requests serially.

`benchmark.py` uses two local Paddle processes and one two-slot OCRia MTP
server for both direct and NFRX runs. Run it in the Paddle environment on
Macbilly 004 after building NFRX and downloading the benchmark models.

## Resident backend on Macbilly 004

The staged system services run an OCRia-1 Q8 MTP server on loopback port
18120 and the OCR HTTP API on loopback port 18121. The model has two
32,768-token slots. The API uses two Paddle worker processes and PDFKit
for digital PDF text.

Point the Jobs dispatcher at this instance with
`--ocr http://127.0.0.1:18121`. The LaunchDaemons and installer are staged
in `/Volumes/Data/cache/ocr-backend-install` and activate only the two
OCR services. The OCRia bearer key lives in the service user's
`~/.config/ocria-backend.key`. The daemons log under
`/Volumes/Data/logs/ocria-backend` and `/Volumes/Data/logs/ocr-api`.

From the backend directory, run `.venv/bin/python verify.py` to check
slot capacity and scanned, styled, and digital test pages.

## Default for hosts with both capabilities

Run two dispatcher services with distinct worker IDs and
`--concurrency 1` each. The mixed service uses
`--jobs asr.transcribe,ocr.extract`. The reserved service uses
`--jobs ocr.extract`. Both point at the host's same resident OCR API.
This allows two OCR jobs or one ASR job and one OCR job. The two services
compete for OCR jobs from the same NFRX queue.

On Macbilly 004, the system-service plists and install and restore
scripts are staged in `/Volumes/Data/cache/nfrx-jobs-cutover`. The
installer verifies that the OCR-only service can claim before stopping
the legacy ASR service. It preserves the legacy plist and restores the
legacy service if the mixed dispatcher fails startup. It reads the
existing worker key by file path and does not modify the OCR backend.

### Reproduce the staged configuration

From the repository root, after provisioning the runtime and key files:

```bash
/usr/bin/python3 deploy/macos/render.py backend /Volumes/Data/cache/ocr-backend-install
/usr/bin/python3 deploy/macos/render.py dispatchers /Volumes/Data/cache/nfrx-jobs-cutover
```

The mixed service uses the ASR checkout's reusable handler from branch
`reusable-transcription-handler` at commit `14bebba`. The pool dispatch
improvement is in the broker branch `jobs-broadcast-wakeups`.
The live OCR smoke client defaults to the installed OCR-only worker and
accepts `--worker-id` to target another dispatcher.

The backend expects the model and detector files at the paths in
`deploy/macos/render.py`. Build the PDFKit helper with
`swiftc backend/pdfkit.swift -o backend/pdfkit`, and provision the backend
Python 3.12 environment from `backend/requirements-macos-arm64.txt`.
