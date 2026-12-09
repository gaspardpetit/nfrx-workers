"""Verbatim runtime, active ASR settings and transcript compatibility helpers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import os
import platform
import re
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional, Tuple

DEFAULT_LANGUAGES = ["en", "fr"]


@lru_cache(maxsize=1)
def verbatim_modules():
    from verbatim_audio.sources.factory import create_audio_sources
    from verbatim.config import Config as VerbatimConfig
    from verbatim.models import Models as VerbatimModels
    from verbatim.verbatim import Verbatim
    from verbatim_files.format.docx import DocxTranscriptWriter
    from verbatim_files.format.txt import COLORSCHEME_NONE, TextIOTranscriptWriter
    from verbatim_files.format.writer import (
        LanguageStyle,
        ProbabilityStyle,
        SpeakerStyle,
        TimestampStyle,
    )
    from verbatim_cli import args as verbatim_args
    from verbatim_cli import configure as verbatim_configure
    from verbatim_cli.config_file import load_config_file, merge_args, select_profile

    return SimpleNamespace(
        create_audio_sources=create_audio_sources,
        VerbatimConfig=VerbatimConfig,
        VerbatimModels=VerbatimModels,
        Verbatim=Verbatim,
        DocxTranscriptWriter=DocxTranscriptWriter,
        COLORSCHEME_NONE=COLORSCHEME_NONE,
        TextIOTranscriptWriter=TextIOTranscriptWriter,
        LanguageStyle=LanguageStyle,
        ProbabilityStyle=ProbabilityStyle,
        SpeakerStyle=SpeakerStyle,
        TimestampStyle=TimestampStyle,
        verbatim_args=verbatim_args,
        verbatim_configure=verbatim_configure,
        load_config_file=load_config_file,
        merge_args=merge_args,
        select_profile=select_profile,
    )


def _torch_cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _torch_mps_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is None:
        return False
    return bool(mps_backend.is_available())


@dataclass
class DiarizationConfig:
    huggingface_token: Optional[str] = None


@dataclass
class TranscriptionConfig:
    model: str = "large-v3"
    device: str = "auto"
    language: Optional[list[str]] = None
    transcriber_backend: str = "auto"
    language_identifier_backend: str = "transcriber"
    mms_lid_model_size: str = "facebook/mms-lid-126"
    beam_size: Optional[int] = None
    best_of: Optional[int] = None
    patience: Optional[float] = None


def _cfg_get(config: Dict[str, Any], *keys: str) -> Any:
    cursor: Any = config
    for key in keys:
        if not isinstance(cursor, dict) or key not in cursor:
            return None
        cursor = cursor[key]
    return cursor


def _cfg_get_transcription(config: Dict[str, Any], key: str) -> Any:
    value = _cfg_get(config, "transcription", key)
    if value is not None:
        return value
    value = _cfg_get(config, "verbatim", key)
    if value is not None:
        return value
    if key == "model":
        return _cfg_get(config, "whisper_model_size") or _cfg_get(config, "model")
    return _cfg_get(config, key)


def _normalize_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return str(value)


def _normalize_languages(value: Any) -> Optional[list[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        return [value.strip()]
    if isinstance(value, list):
        cleaned = [str(v).strip() for v in value if str(v).strip()]
        return cleaned or None
    return [str(value)]


def _normalize_string_list(value: Any) -> Optional[list[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        return [value.strip()]
    if isinstance(value, list):
        cleaned = [str(v).strip() for v in value if str(v).strip()]
        return cleaned or None
    return [str(value)]


def _coerce_enum(value: Any, enum_cls: Any) -> Optional[Any]:
    if value is None:
        return None
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if not key:
            return None
        for member in enum_cls:
            if member.name.lower() == key:
                return member
    return None


def _output_format_from_formats(output_formats: list[str]) -> str:
    if "txt" in output_formats or "stdout" in output_formats or "stdout-nocolor" in output_formats:
        return "text"
    if "docx" in output_formats:
        return "docx"
    if "jsonl" in output_formats:
        return "jsonl"
    return "json"


def _apply_job_config(
    base_args: argparse.Namespace, job_cfg: Dict[str, Any]
) -> tuple[argparse.Namespace, list[str] | None, Any]:
    if not job_cfg:
        return base_args, None, None

    mods = verbatim_modules()

    args = argparse.Namespace(**vars(base_args))
    languages = _normalize_languages(job_cfg.get("languages"))
    if languages is not None:
        args.languages = languages

    diarize = _normalize_optional_str(job_cfg.get("diarize"))
    if diarize is not None:
        if diarize.strip().lower() in ("none", "off", "false", "0", "disable", "disabled"):
            args.diarize = None
            args.diarize_policy = None
            args.diarization = None
        else:
            args.diarize = diarize

    output_cfg = job_cfg.get("output") if isinstance(job_cfg.get("output"), dict) else {}
    output_files = _normalize_string_list(output_cfg.get("files"))
    if output_files is not None:
        for name in ("ass", "docx", "txt", "md", "jsonl", "json"):
            setattr(args, name, False)
        for item in output_files:
            key = item.strip().lower()
            if key in ("ass", "docx", "txt", "md", "jsonl", "json"):
                setattr(args, key, True)

    fmt_cfg = output_cfg.get("format") if isinstance(output_cfg.get("format"), dict) else {}
    ts_style = _coerce_enum(fmt_cfg.get("timestamp"), mods.TimestampStyle)
    if ts_style is not None:
        args.format_timestamp = ts_style
    sp_style = _coerce_enum(fmt_cfg.get("speaker"), mods.SpeakerStyle)
    if sp_style is not None:
        args.format_speaker = sp_style
    prob_style = _coerce_enum(fmt_cfg.get("probability"), mods.ProbabilityStyle)
    if prob_style is not None:
        args.format_probability = prob_style
    lang_style = _coerce_enum(fmt_cfg.get("language"), mods.LanguageStyle)
    if lang_style is not None:
        args.format_language = lang_style

    write_config = mods.verbatim_configure.make_write_config(args, logging.getLogger().level)
    output_formats = (
        mods.verbatim_configure.build_output_formats(args, default_stdout=False)
        if output_files is not None
        else None
    )
    return args, output_formats, write_config


def _resolve_device(device: str) -> str:
    if device == "auto":
        if platform.system() == "Darwin" and _torch_mps_available():
            return "mps"
        return "cuda" if _torch_cuda_available() else "cpu"
    return device


def _resolve_bool(cli: Optional[bool], cfg: Any, env: Optional[str], default: bool) -> bool:
    if cli is not None:
        return bool(cli)
    if cfg is not None:
        return bool(cfg)
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "y")
    return default


def _resolve_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _infer_suffix(filename: Optional[str], content_type: Optional[str]) -> str:
    if filename:
        _, ext = os.path.splitext(filename)
        if ext:
            return ext
    if content_type:
        ct = content_type.lower().strip()
        if ct in ("audio/wav", "audio/x-wav"):
            return ".wav"
        if ct in ("audio/mpeg", "audio/mp3"):
            return ".mp3"
        if ct in ("audio/mp4", "audio/m4a", "video/mp4"):
            return ".m4a"
        if ct in ("audio/ogg", "application/ogg"):
            return ".ogg"
        if ct in ("audio/flac",):
            return ".flac"
    return ".bin"


def _format_text_output(utterances: list[Any], write_config: Optional[Any]) -> str:
    mods = verbatim_modules()
    if write_config is None:
        segments: list[Dict[str, Any]] = []
        for utt in utterances:
            segments.append(
                {
                    "start": float(utt.get_start()) if hasattr(utt, "get_start") else 0.0,
                    "end": float(utt.get_end()) if hasattr(utt, "get_end") else 0.0,
                    "text": getattr(utt, "text", ""),
                    "speaker": getattr(utt, "speaker", None),
                }
            )
        return _format_text_from_segments(segments)
    writer = mods.TextIOTranscriptWriter(
        config=write_config,
        acknowledged_colours=mods.COLORSCHEME_NONE,
        unacknowledged_colours=mods.COLORSCHEME_NONE,
        unconfirmed_colors=mods.COLORSCHEME_NONE,
    )
    chunks: list[bytes] = [writer.format_start()]
    for utt in utterances:
        chunks.append(writer.format_utterance(utt))
    chunks.append(writer.format_end())
    return b"".join(chunks).decode("utf-8").strip()


def _format_docx_output(utterances: list[Any], write_config: Optional[Any]) -> bytes:
    mods = verbatim_modules()
    if write_config is None:
        raise RuntimeError("docx output requires the optional 'verbatim' dependencies.")
    writer = mods.DocxTranscriptWriter(config=write_config)
    for utt in utterances:
        writer.format_utterance(utt)
    return writer.flush()


def _format_text_from_segments(segments: list[Dict[str, Any]]) -> str:
    lines: list[str] = []
    current_minute: Optional[int] = None
    for seg in segments:
        start = float(seg.get("start", 0.0))
        minute = int(start // 60)
        if current_minute is None or minute != current_minute:
            current_minute = minute
            lines.append(f"[{minute:02d}:00]")
        speaker = _public_segment_speaker(seg) or "SPEAKER"
        text = (seg.get("text") or "").strip()
        if text:
            lines.append(f"[{speaker}] {text}")
    return "\n".join(lines).strip()


def _public_speaker_label(speaker: Any) -> Optional[str]:
    if speaker is None:
        return None
    label = str(speaker).strip()
    if not label:
        return None
    upper = label.upper()
    if upper == "UNKNOWN":
        return None
    match = re.fullmatch(r"SPEAKER_(\d+)", upper)
    if match:
        return str(int(match.group(1)))
    if re.fullmatch(r"\d+", label):
        return str(int(label))
    return None


def _public_segment_speaker(segment: Dict[str, Any]) -> Optional[str]:
    speaker = segment.get("speaker")
    if "_chunk_index" in segment or "_local_speaker" in segment:
        label = str(speaker or "").strip()
        if not re.fullmatch(r"SPEAKER_\d+", label, re.IGNORECASE):
            return None
    return _public_speaker_label(speaker)


def _format_jsonl_output(segments: list[Dict[str, Any]]) -> bytes:
    lines: list[str] = []
    for seg in segments:
        payload = {
            "speaker": _public_segment_speaker(seg),
            "start": float(seg.get("start", 0.0)),
            "end": float(seg.get("end", seg.get("start", 0.0))),
            "text": (seg.get("text") or "").strip(),
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    text = "\n".join(lines)
    if text:
        text += "\n"
    return text.encode("utf-8")


def _public_segments(segments: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    public_segments: list[Dict[str, Any]] = []
    for seg in segments:
        updated = dict(seg)
        updated["speaker"] = _public_segment_speaker(seg)
        public_segments.append(updated)
    return public_segments


class VerbatimService:
    def __init__(
        self,
        config: TranscriptionConfig,
        diarization: DiarizationConfig,
        source_config: Any,
        write_config: Optional[Any],
    ) -> None:
        mods = verbatim_modules()
        self._base_config = config
        self._diarization = diarization
        self._source_config = source_config
        self._write_config = write_config
        self._mods = mods
        self._models = mods.VerbatimModels(
            device=config.device,
            whisper_model_size=config.model,
            stream=False,
            transcriber=None,
            transcriber_backend=config.transcriber_backend,
        )

    def _build_config(
        self, language: Optional[list[str]], input_label: str
    ) -> Tuple[Any, str, str]:
        cfg = self._mods.VerbatimConfig(
            device=self._base_config.device,
            whisper_model_size=self._base_config.model,
            stream=False,
            working_dir=None,
        )
        cfg.transcriber_backend = self._base_config.transcriber_backend
        cfg.language_identifier_backend = self._base_config.language_identifier_backend
        cfg.mms_lid_model_size = self._base_config.mms_lid_model_size
        if language:
            cfg.lang = language
        if self._base_config.beam_size is not None:
            cfg.whisper_beam_size = self._base_config.beam_size
        if self._base_config.best_of is not None:
            cfg.whisper_best_of = self._base_config.best_of
        if self._base_config.patience is not None:
            cfg.whisper_patience = self._base_config.patience

        if self._diarization.huggingface_token:
            os.environ["HUGGINGFACE_TOKEN"] = self._diarization.huggingface_token

        basename = os.path.splitext(os.path.basename(input_label))[0] or "verbatim"
        output_prefix = os.path.join(cfg.output_dir, basename)
        working_prefix = basename if cfg.working_dir is None else os.path.join(cfg.working_dir, basename)
        return cfg, output_prefix, working_prefix

    def transcribe_bytes(
        self,
        payload: bytes,
        input_label: str,
        language: Optional[list[str]],
        source_config: Optional[Any] = None,
        status_hook: Optional[Callable[[Any], None]] = None,
    ) -> Tuple[str, list[Dict[str, Any]], list[Any]]:
        cfg, output_prefix, working_prefix = self._build_config(language, input_label)
        cfg.cache.set_bytes(input_label, payload)
        use_source_config = source_config or self._source_config

        transcriber = self._mods.Verbatim(cfg, models=self._models, status_hook=status_hook)
        utterances: list[Any] = []
        for audio_source in self._mods.create_audio_sources(
            source_config=use_source_config,
            device=cfg.device,
            cache=cfg.cache,
            input_source=input_label,
            start_time="00:00.000",
            stop_time="",
            working_prefix_no_ext=working_prefix,
            output_prefix_no_ext=output_prefix,
            stream=False,
        ):
            with audio_source.open() as audio_stream:
                for utterance, _unack, _unconfirmed in transcriber.transcribe(
                    audio_stream=audio_stream, working_prefix_no_ext=working_prefix
                ):
                    utterances.append(utterance)

        segments: list[Dict[str, Any]] = []
        text_parts: list[str] = []
        for utt in utterances:
            segments.append(
                {
                    "start": float(utt.get_start()),
                    "end": float(utt.get_end()),
                    "text": utt.text,
                    "speaker": utt.speaker,
                }
            )
            text_parts.append(utt.text)
        return "".join(text_parts).strip(), segments, utterances
