"""Local IDE voice input: backend discovery, validation and transcription jobs."""

from __future__ import annotations

import base64
import json
import os

import pytest

from mariana.studio import voice as voice_module
from mariana.studio.errors import BadRequestError, UnavailableError
from mariana.studio.jobs import JobRegistry
from mariana.studio.voice import VoiceService
from tests.helpers import mock_provider, serving, wait_for


def no_backend(service, monkeypatch):
    monkeypatch.setattr(service, "_has_faster_whisper", lambda: False)
    monkeypatch.setattr(voice_module.shutil, "which", lambda name: None)
    monkeypatch.delenv("MARIANA_WHISPER_CPP", raising=False)
    monkeypatch.delenv("MARIANA_WHISPER_CPP_MODEL", raising=False)


def audio() -> str:
    return base64.b64encode(b"RIFF" * 100).decode()


def test_voice_status_explains_how_to_enable_local_transcription(tmp_path, monkeypatch):
    registry = JobRegistry()
    service = VoiceService(tmp_path, registry)
    no_backend(service, monkeypatch)
    status = service.status()
    assert status["available"] is False
    assert "pip install faster-whisper" in status["install"]
    assert status["machine_local"] is False
    assert status["max_bytes"] > 0 and status["models"]
    with pytest.raises(UnavailableError):
        service.transcribe({"audio": audio(), "format": "webm"})
    service.close()
    registry.close()


def test_voice_transcription_rejects_bad_recordings(tmp_path, monkeypatch):
    registry = JobRegistry()
    service = VoiceService(tmp_path, registry)
    monkeypatch.setattr(service, "_backend", lambda: {
        "id": "test", "label": "Test", "kind": "openai_whisper", "command": "/bin/true",
    })
    with pytest.raises(BadRequestError):
        service.transcribe({})
    with pytest.raises(BadRequestError):
        service.transcribe({"audio": "not base64", "format": "webm"})
    with pytest.raises(BadRequestError):
        service.transcribe({"audio": audio(), "format": "exe"})
    with pytest.raises(BadRequestError):
        service.transcribe({"audio": audio(), "format": "webm", "model": "huge"})
    with pytest.raises(BadRequestError):
        service.transcribe({"audio": audio(), "format": "webm", "language": "english!"})
    service.close()
    registry.close()


@pytest.mark.skipif(os.name != "posix", reason="the fake backend is a POSIX executable")
def test_voice_transcription_runs_a_local_backend_as_a_job(tmp_path, monkeypatch):
    fake = tmp_path / "whisper"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "folder = pathlib.Path(args[args.index('--output_dir') + 1])\n"
        "(folder / 'voice.txt').write_text('hello from a fake whisper\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    registry = JobRegistry()
    service = VoiceService(tmp_path, registry)
    monkeypatch.setattr(service, "_has_faster_whisper", lambda: False)
    monkeypatch.setattr(voice_module.shutil, "which",
                        lambda name: str(fake) if name == "whisper" else None)
    monkeypatch.delenv("MARIANA_WHISPER_CPP", raising=False)
    monkeypatch.delenv("MARIANA_WHISPER_CPP_MODEL", raising=False)

    started = service.transcribe({"audio": audio(), "format": "webm", "language": "en-US"})
    assert started["started"] is True
    job = wait_for(lambda: (lambda snapshot: snapshot if snapshot["status"] in {
        "completed", "failed", "cancelled",
    } else None)(registry.get(started["job"]["id"])), timeout=10)
    assert job["status"] == "completed", job.get("error")
    assert job["result"]["text"] == "hello from a fake whisper"
    assert job["result"]["backend"] == "whisper-cli"
    assert job["result"]["language"] == "en"
    assert list((tmp_path / "agent-workspace" / "voice").iterdir()) == []
    service.close()
    registry.close()


class _EndpointStore:
    def __init__(self, entries):
        self.entries = entries

    def load(self):
        return [dict(entry) for entry in self.entries]

    def get(self, entry_id):
        for entry in self.entries:
            if entry.get("id") == entry_id:
                return dict(entry)
        raise KeyError(entry_id)


class _EndpointGateway:
    def __init__(self, entries, chat=None):
        self.endpoints = _EndpointStore(entries)
        self._chat = chat
        self.chat_calls = []

    def chat(self, config):
        self.chat_calls.append(config)
        if self._chat is not None:
            return self._chat(config)
        return {"reply": "hello"}


def completed(registry, job_id):
    return wait_for(lambda: (lambda snapshot: snapshot if snapshot["status"] in {
        "completed", "failed", "cancelled",
    } else None)(registry.get(job_id)), timeout=10)


def test_voice_transcribes_through_a_saved_openai_compatible_endpoint(tmp_path, monkeypatch):
    provider = mock_provider({
        ("POST", "/v1/audio/transcriptions"): lambda handler, payload: (
            200, {"text": "hello from the endpoint"}),
    })
    registry = JobRegistry()
    with serving(provider) as base:
        gateway = _EndpointGateway([{
            "id": "endpoint:groq", "kind": "openai", "name": "Groq", "provider": "groq",
            "base_url": base + "/v1", "model": "llama-3.3-70b-versatile",
            "api_key": "test-secret-key", "capabilities": {},
        }])
        service = VoiceService(tmp_path, registry, gateway=gateway)
        no_backend(service, monkeypatch)
        status = service.status()
        assert status["available"] is True
        assert status["backend"] == "endpoint" and status["remote"] is False
        assert status["machine_local"] is True and status["remote_kind"] == "endpoint"
        assert "Local transcription" in status["label"] and "Groq" in status["label"]
        assert status["prefer_wav"] is False
        assert status["privacy"] and "on this machine" in status["privacy"]
        assert "test-secret-key" not in json.dumps(status)
        started = service.transcribe({"audio": audio(), "format": "webm", "language": "en-US"})
        job = completed(registry, started["job"]["id"])
        assert job["status"] == "completed", job.get("error")
        assert job["result"]["text"] == "hello from the endpoint"
        assert job["result"]["backend"] == "endpoint"
        assert job["result"]["model"] == "whisper-large-v3-turbo"
        assert job["result"]["language"] == "en"
        assert "test-secret-key" not in json.dumps(job)
        assert len(provider.calls) == 1
        call = provider.calls[0]
        assert call["path"] == "/v1/audio/transcriptions"
        assert call["headers"]["authorization"] == "Bearer test-secret-key"
        assert call["headers"]["content-type"].startswith("multipart/form-data; boundary=")
        raw = call["payload"]["_raw"]
        assert 'name="model"' in raw and "whisper-large-v3-turbo" in raw
        assert 'name="language"' in raw and "\r\n\r\nen\r\n" in raw
        assert 'name="file"; filename="voice.webm"' in raw
        assert 'name="response_format"' in raw and "json" in raw
        service.close()
    registry.close()


def test_voice_status_describes_a_remote_endpoint_without_exposing_its_key(tmp_path, monkeypatch):
    registry = JobRegistry()
    gateway = _EndpointGateway([{
        "id": "endpoint:groq", "kind": "openai", "name": "Groq", "provider": "groq",
        "base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile",
        "api_key": "remote-secret", "capabilities": {},
    }])
    service = VoiceService(tmp_path, registry, gateway=gateway)
    no_backend(service, monkeypatch)
    status = service.status()
    assert status["available"] is True and status["backend"] == "endpoint"
    assert status["machine_local"] is False and status["remote"] is True
    assert status["remote_kind"] == "endpoint"
    assert "Remote transcription" in status["label"] and "Groq" in status["label"]
    assert "sent to the configured endpoint Groq" in status["privacy"]
    assert status["endpoints"] == [{
        "id": "endpoint:groq", "name": "Groq", "model": "whisper-large-v3-turbo",
        "kind": "endpoint", "local": False,
    }]
    assert "remote-secret" not in json.dumps(status)
    service.close()
    registry.close()


def test_voice_uses_a_saved_transcription_model_on_a_local_endpoint(tmp_path, monkeypatch):
    provider = mock_provider({
        ("POST", "/v1/audio/transcriptions"): lambda handler, payload: (
            200, {"text": "local server transcript"}),
    })
    registry = JobRegistry()
    with serving(provider) as base:
        gateway = _EndpointGateway([{
            "id": "endpoint:local-whisper", "kind": "openai", "name": "Local Whisper",
            "base_url": base + "/v1", "model": "whisper-1",
        }])
        service = VoiceService(tmp_path, registry, gateway=gateway)
        no_backend(service, monkeypatch)
        status = service.status()
        assert status["available"] is True and status["machine_local"] is True
        assert status["remote"] is False
        assert status["endpoint"] == "endpoint:local-whisper"
        started = service.transcribe({"audio": audio(), "format": "wav"})
        job = completed(registry, started["job"]["id"])
        assert job["status"] == "completed", job.get("error")
        assert job["result"]["text"] == "local server transcript"
        assert job["result"]["model"] == "whisper-1"
        assert "authorization" not in provider.calls[0]["headers"]
        assert 'name="file"; filename="voice.wav"' in provider.calls[0]["payload"]["_raw"]
        service.close()
    registry.close()


@pytest.mark.skipif(os.name != "posix", reason="the fake backend is a POSIX executable")
def test_voice_falls_back_to_an_endpoint_when_the_local_backend_fails(tmp_path, monkeypatch):
    fake = tmp_path / "whisper"
    fake.write_text("#!/bin/sh\necho 'local boom' >&2\nexit 2\n", encoding="utf-8")
    fake.chmod(0o755)
    provider = mock_provider({
        ("POST", "/v1/audio/transcriptions"): lambda handler, payload: (
            200, {"text": "fallback transcript"}),
    })
    registry = JobRegistry()
    with serving(provider) as base:
        gateway = _EndpointGateway([{
            "id": "endpoint:whisper-server", "kind": "openai", "name": "Whisper server",
            "base_url": base + "/v1", "model": "whisper-1", "api_key": "k",
        }])
        service = VoiceService(tmp_path, registry, gateway=gateway)
        monkeypatch.setattr(service, "_has_faster_whisper", lambda: False)
        monkeypatch.setattr(voice_module.shutil, "which",
                            lambda name: str(fake) if name == "whisper" else None)
        monkeypatch.delenv("MARIANA_WHISPER_CPP", raising=False)
        monkeypatch.delenv("MARIANA_WHISPER_CPP_MODEL", raising=False)
        started = service.transcribe({"audio": audio(), "format": "wav"})
        job = completed(registry, started["job"]["id"])
        assert job["status"] == "completed", job.get("error")
        assert job["result"]["text"] == "fallback transcript"
        assert job["result"]["backend"] == "endpoint"
        assert job["meta"]["backend"] == "endpoint"
        assert any("OpenAI Whisper CLI failed" in line for line in job.get("logs", []))
        service.close()
        registry.close()


def test_voice_can_transcribe_with_an_audio_capable_chat_model(tmp_path, monkeypatch):
    registry = JobRegistry()
    gateway = _EndpointGateway([{
        "id": "endpoint:audio", "kind": "openai", "name": "Audio model",
        "base_url": "http://127.0.0.1:9/v1", "model": "gpt-4o-audio-preview",
        "api_key": "audio-secret",
    }], chat=lambda config: {"reply": "```\nTranscript: hello from the audio model\n```"})
    service = VoiceService(tmp_path, registry, gateway=gateway)
    no_backend(service, monkeypatch)
    status = service.status()
    assert status["available"] is True and status["backend"] == "audio-model"
    assert status["remote_kind"] == "model" and status["prefer_wav"] is True
    assert "audio-secret" not in json.dumps(status)
    started = service.transcribe({"audio": audio(), "format": "wav", "language": "en"})
    job = completed(registry, started["job"]["id"])
    assert job["status"] == "completed", job.get("error")
    assert job["result"]["text"] == "hello from the audio model"
    assert job["result"]["backend"] == "audio-model"
    assert job["result"]["model"] == "gpt-4o-audio-preview"
    assert "audio-secret" not in json.dumps(job)
    assert len(gateway.chat_calls) == 1
    call = gateway.chat_calls[0]
    assert call["model"] == "endpoint:audio"
    content = call["messages"][-1]["content"]
    part = next(item for item in content if item["type"] == "input_audio")
    assert part["input_audio"]["format"] == "wav"
    assert base64.b64decode(part["input_audio"]["data"]) == b"RIFF" * 100

    started = service.transcribe({"audio": audio(), "format": "webm"})
    failed = completed(registry, started["job"]["id"])
    assert failed["status"] == "failed"
    assert "accepts WAV or MP3" in failed["error"]
    service.close()
    registry.close()


def test_voice_transcription_url_replaces_a_full_chat_completions_base():
    assert VoiceService._transcription_url({
        "base_url": "https://api.example.test/v1/chat/completions",
        "api_path": "/v1/chat/completions",
    }) == "https://api.example.test/v1/audio/transcriptions"
    assert VoiceService._transcription_url({
        "base_url": "https://api.example.test/v1",
        "api_path": "/api/chat/completions",
    }) == "https://api.example.test/v1/api/audio/transcriptions"


def test_voice_endpoint_headers_ignore_a_malformed_saved_headers_value(tmp_path):
    registry = JobRegistry()
    service = VoiceService(tmp_path, registry)
    try:
        assert "Authorization" not in service._endpoint_headers({"headers": "not-a-dict"})
        assert "Authorization" not in service._endpoint_headers({"headers": ["x"]})
    finally:
        service.close()
        registry.close()


def test_voice_skips_an_audio_model_when_its_capability_is_disabled(tmp_path, monkeypatch):
    registry = JobRegistry()
    gateway = _EndpointGateway([{
        "id": "endpoint:audio", "kind": "openai", "name": "Audio model",
        "base_url": "http://127.0.0.1:9/v1", "model": "gpt-4o-audio-preview",
        "api_key": "audio-secret",
        "capabilities": {"audio_input": False, "transcription": False},
    }])
    service = VoiceService(tmp_path, registry, gateway=gateway)
    no_backend(service, monkeypatch)
    try:
        status = service.status()
        assert status["available"] is False
        assert status["backend"] == ""
    finally:
        service.close()
        registry.close()


def test_voice_endpoint_redirect_is_refused_without_leaking_the_key(tmp_path, monkeypatch):
    provider = mock_provider({
        ("POST", "/v1/audio/transcriptions"): lambda handler, payload: (
            302, {}, {"Location": "https://example.com/other"}),
    })
    registry = JobRegistry()
    with serving(provider) as base:
        gateway = _EndpointGateway([{
            "id": "endpoint:redirect", "kind": "openai", "name": "Redirecting endpoint",
            "base_url": base + "/v1", "model": "whisper-1", "api_key": "redirect-secret",
        }])
        service = VoiceService(tmp_path, registry, gateway=gateway)
        no_backend(service, monkeypatch)
        started = service.transcribe({"audio": audio(), "format": "wav"})
        job = completed(registry, started["job"]["id"])
        assert job["status"] == "failed"
        assert "HTTP 302" in job["error"]
        assert "redirect-secret" not in json.dumps(job)
        assert len(provider.calls) == 1
        service.close()
    registry.close()
