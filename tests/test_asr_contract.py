import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from workers.asr import transcribe
from workers.asr.progress import progress_hook


class ASRContractTest(unittest.IsolatedAsyncioTestCase):
    async def test_transcript_formats(self):
        profile = SimpleNamespace(languages=['en'])
        segments = [{'start': 0.5, 'end': 2.5, 'text': 'An example.', 'speaker': 'SPEAKER_02'}]
        runtime = SimpleNamespace(
            _write_config=None,
            transcribe_bytes=Mock(return_value=('An example.', segments, [])),
        )
        progress = transcribe.ProgressConfig(False, False, 2, 1, 20)
        args = SimpleNamespace(asr_config=Path(__file__))

        async def report(_):
            self.fail('Progress was disabled')

        for output_format, selectors in (('json', {}), ('jsonl', {'backend': None, 'strategy': None})):
            with patch.object(transcribe, 'configuration', return_value=(
                runtime, SimpleNamespace(language=['en']), profile, [output_format],
                'verbatim', progress,
            )), patch.object(transcribe, 'verbatim_modules'), patch.object(
                transcribe, '_apply_job_config', return_value=(profile, None, None),
            ):
                async with transcribe.open_handler(args) as handler:
                    payload = await handler.process({'metadata': {
                        'filename': 'sample.wav', 'content_type': 'audio/wav', **selectors,
                    }}, b'audio', report)
            row = json.loads(payload)
            segment = row['segments'][0] if output_format == 'json' else row
            self.assertEqual(segment, {**segments[0], 'speaker': '2'})
        self.assertEqual(runtime.transcribe_bytes.call_args.args[:3], (b'audio', 'sample.wav', ['en']))

    async def test_progress_from_transcription_thread(self):
        received = asyncio.Event()
        updates = []
        config = transcribe.ProgressConfig(True, False, 2, 1, 0)

        async def report(update):
            updates.append(update)
            received.set()

        async with progress_hook(report, config) as hook:
            await asyncio.to_thread(hook, {'progress': {'current': 3, 'finish': 10},
                                           'utterance': {'text': 'private'}})
            await asyncio.wait_for(received.wait(), timeout=1)
        self.assertEqual(updates, [{'progress': {'current': 3, 'finish': 10}}])
