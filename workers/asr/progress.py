"""Translate Verbatim events into the ASR Jobs progress format."""

import asyncio
from contextlib import asynccontextmanager
import logging
import time
from typing import Any, Dict, Optional

import httpx

from .verbatim_runtime import _public_speaker_label

StatusPayload = Dict[str, Any]

def _status_update_to_payload(update: Any, include_utterance: bool) -> Optional[StatusPayload]:
    if update is None:
        return None
    if isinstance(update, dict):
        payload = dict(update)
        if not include_utterance:
            payload.pop("utterance", None)
        return payload if payload else None
    payload: StatusPayload = {}
    state = getattr(update, "state", None)
    if isinstance(state, str) and state.strip():
        payload["phase"] = state
    progress = getattr(update, "progress", None)
    if progress is not None:
        progress_payload: Dict[str, Any] = {}
        for key in ("current", "start", "finish", "units"):
            value = getattr(progress, key, None)
            if value is None:
                continue
            progress_payload[key] = float(value) if isinstance(value, (int, float)) else value
        if progress_payload:
            payload["progress"] = progress_payload
    if include_utterance:
        utterance = getattr(update, "utterance", None)
        if utterance is not None:
            utterance_payload: Dict[str, Any] = {
                "text": getattr(utterance, "text", None),
                "speaker": _public_speaker_label(getattr(utterance, "speaker", None)),
            }
            if hasattr(utterance, "get_start"):
                utterance_payload["start"] = float(utterance.get_start())
            if hasattr(utterance, "get_end"):
                utterance_payload["end"] = float(utterance.get_end())
            payload["utterance"] = utterance_payload
    if "progress" not in payload and "utterance" not in payload:
        return None
    return payload


@asynccontextmanager
async def progress_hook(report, config):
    if not config.enabled:
        yield None
        return

    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    closed = False

    def enqueue(payload):
        if not closed:
            queue.put_nowait(payload)

    def hook(update):
        payload = _status_update_to_payload(update, config.include_utterance)
        if payload is not None:
            loop.call_soon_threadsafe(enqueue, payload)

    async def send():
        last_progress = last_time = None
        while True:
            try:
                if config.watchdog > 0:
                    payload = await asyncio.wait_for(queue.get(), config.watchdog)
                else:
                    payload = await queue.get()
            except asyncio.TimeoutError:
                payload = {"message": "working"}
            progress = payload.get("progress")
            if isinstance(progress, dict) and "current" in progress:
                try:
                    current = float(progress["current"])
                except (TypeError, ValueError):
                    current = None
                now = time.monotonic()
                if current is not None:
                    if (last_progress is not None and current - last_progress < config.min_progress
                            and now - last_time < config.interval):
                        continue
                    last_progress, last_time = current, now
            try:
                await report(payload)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 409:
                    return
                logging.warning("ASR progress update failed (%s)", exc.response.status_code)
            except httpx.HTTPError as exc:
                logging.warning("ASR progress update failed (%s)", type(exc).__name__)

    task = asyncio.create_task(send())
    try:
        yield hook
    finally:
        closed = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
