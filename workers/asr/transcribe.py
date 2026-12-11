"""Adapt ASR Jobs requests directly to Verbatim's in-memory runtime."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import os

from jobs import JobHandler

from .progress import progress_hook
from .verbatim_runtime import (
    DEFAULT_LANGUAGES, DiarizationConfig, TranscriptionConfig, VerbatimService,
    _apply_job_config, _cfg_get, _cfg_get_transcription, _format_docx_output,
    _format_jsonl_output, _format_text_output, _infer_suffix, _normalize_languages,
    _output_format_from_formats, _public_segments, _resolve_bool, _resolve_device,
    _resolve_float, _resolve_int, verbatim_modules,
)


@dataclass(frozen=True)
class ProgressConfig:
    enabled: bool
    include_utterance: bool
    interval: float
    min_progress: float
    watchdog: float


def configuration(path):
    mods = verbatim_modules()
    config = mods.load_config_file(str(path))
    if not isinstance(config, dict):
        raise ValueError('ASR configuration must be a mapping')

    def option(section, key, env, default=None):
        value = _cfg_get(config, section, key)
        return value if value is not None else os.environ.get(env, default)

    def transcription(key, env, default=None, *, profile_value=None):
        value = _cfg_get_transcription(config, key)
        if value is not None:
            return value
        return profile_value or os.environ.get(env, default)

    backend = str(option('worker', 'backend', 'ASR_BACKEND', 'verbatim')).lower()
    if backend not in ('auto', 'verbatim'):
        raise ValueError('The ASR handler requires the Verbatim backend')
    strategy = option('worker', 'strategy', 'ASR_STRATEGY', 'verbatim')
    defaults = mods.verbatim_args.build_parser(include_input=False).parse_args([])
    overrides = mods.select_profile(config, filename=None)
    options = argparse.Namespace(**vars(defaults))
    if not options.languages:
        options.languages = list(DEFAULT_LANGUAGES)
    diarize = option('diarization', 'strategy', 'DIARIZATION_STRATEGY')
    speakers = option('diarization', 'speakers', 'NFRX_DIARIZATION_SPEAKERS')
    if diarize:
        options.diarize = diarize
    if speakers is not None:
        options.speakers = _resolve_int(speakers)
    profile = mods.merge_args(defaults, overrides, options)
    config_language = _cfg_get_transcription(config, 'language') or profile.languages
    language = _normalize_languages(config_language or os.environ.get('WHISPER_LANGUAGE')
                                    or list(DEFAULT_LANGUAGES))
    device = _resolve_device(transcription('device', 'WHISPER_DEVICE', 'cpu' if profile.cpu else 'auto'))
    runtime_config = TranscriptionConfig(
        model=transcription('model', 'WHISPER_MODEL', 'large-v3'),
        device=device, language=language,
        transcriber_backend=transcription('transcriber_backend', 'VERBATIM_TRANSCRIBER_BACKEND',
                                          'auto', profile_value=getattr(profile, 'transcriber_backend', None)),
        language_identifier_backend=transcription('language_identifier_backend',
                                                  'VERBATIM_LANGUAGE_IDENTIFIER_BACKEND',
                                                  'transcriber',
                                                  profile_value=getattr(profile, 'language_identifier_backend', None)),
        mms_lid_model_size=transcription('mms_lid_model_size', 'VERBATIM_MMS_LID_MODEL_SIZE',
                                        'facebook/mms-lid-126', profile_value=getattr(profile, 'mms_lid_model_size', None)),
        beam_size=_resolve_int(transcription('beam_size', 'WHISPER_BEAM_SIZE', profile.nb_beams)),
        best_of=_resolve_int(transcription('best_of', 'WHISPER_BEST_OF')),
        patience=_resolve_float(transcription('patience', 'WHISPER_PATIENCE')),
    )
    progress = ProgressConfig(
        enabled=_resolve_bool(None, _cfg_get(config, 'worker', 'status_progress'),
                              os.environ.get('NFRX_STATUS_PROGRESS'), True),
        include_utterance=_resolve_bool(None, _cfg_get(config, 'worker', 'status_include_utterance'),
                                        os.environ.get('NFRX_STATUS_INCLUDE_UTTERANCE'), False),
        interval=_resolve_float(option('worker', 'status_interval_seconds', 'NFRX_STATUS_INTERVAL_SECONDS'), 2),
        min_progress=_resolve_float(option('worker', 'status_min_progress_seconds',
                                           'NFRX_STATUS_MIN_PROGRESS_SECONDS'), 1),
        watchdog=_resolve_float(option('worker', 'status_watchdog_seconds', 'NFRX_STATUS_WATCHDOG_SECONDS'), 20),
    )
    speakers = mods.verbatim_configure.resolve_speakers(profile)
    source = mods.verbatim_configure.make_source_config(profile, speakers)
    write = mods.verbatim_configure.make_write_config(profile, logging.getLogger().level)
    runtime = VerbatimService(runtime_config, DiarizationConfig(
        huggingface_token=option('diarization', 'huggingface_token', 'HUGGINGFACE_TOKEN'),
    ), source, write)
    formats = mods.verbatim_configure.build_output_formats(profile, default_stdout=False) or ['jsonl']
    return runtime, runtime_config, profile, formats, strategy, progress


@asynccontextmanager
async def open_handler(args):
    if args.asr_config is None or not args.asr_config.is_file():
        raise ValueError('asr.transcribe requires an existing --asr-config file')
    runtime, config, profile, formats, strategy, progress = configuration(args.asr_config)
    mods = verbatim_modules()

    async def handler(job, payload, report_progress):
        metadata = job.get('metadata') or {}
        backend = str(metadata.get('backend') or 'verbatim').lower()
        if backend not in ('auto', 'verbatim'):
            raise ValueError('Unsupported ASR backend')
        requested_strategy = metadata.get('strategy')
        if requested_strategy is None:
            requested_strategy = strategy
        if requested_strategy != 'verbatim':
            raise ValueError('Only the Verbatim strategy is available for audio jobs')
        overrides = metadata.get('config') or {}
        if not isinstance(overrides, dict):
            logging.warning('Ignoring ASR config override because it is not a mapping')
            overrides = {}
        options, output_formats, write = _apply_job_config(profile, overrides)
        output_format = _output_format_from_formats(output_formats if output_formats is not None else formats)
        write = write or runtime._write_config
        source = None
        if overrides:
            speakers = mods.verbatim_configure.resolve_speakers(options)
            source = mods.verbatim_configure.make_source_config(options, speakers)

        filename = metadata.get('filename') or metadata.get('name')
        content_type = metadata.get('content_type') or metadata.get('mime_type')
        suffix = _infer_suffix(filename, content_type)
        input_label = (os.path.splitext(os.path.basename(filename or 'payload'))[0] or 'payload') + suffix

        async with progress_hook(report_progress, progress) as hook:
            text, segments, utterances = await asyncio.to_thread(
                runtime.transcribe_bytes, payload, input_label,
                getattr(options, 'languages', None) or config.language, source, hook,
            )
        if output_format == 'text':
            return _format_text_output(utterances, write).encode('utf-8')
        if output_format == 'docx':
            return _format_docx_output(utterances, write)
        if output_format == 'jsonl':
            return _format_jsonl_output(segments)
        return json.dumps({'text': text, 'segments': _public_segments(segments)}).encode('utf-8')

    yield JobHandler(handler)
