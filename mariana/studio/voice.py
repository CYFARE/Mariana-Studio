"""Speech-to-text for Studio dictation, with local and endpoint fallbacks.

Studio records in the browser and transcribes through the first available
backend: a local Whisper runtime (faster-whisper, whisper.cpp or the OpenAI
Whisper CLI), an OpenAI-compatible /audio/transcriptions endpoint saved in
Models, or an audio-capable chat model endpoint.  Browser speech recognition
stays available as a client-side fallback when no backend is configured.
Recordings are decoded and bounded in memory; temporary files are deleted with
the job, and API keys never appear in status or errors.
"""

from __future__ import annotations

import base64
import binascii
import importlib.util
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from .errors import BadRequestError, ConflictError, UnavailableError, UpstreamError
from .jobs import JobCancelled, JobRegistry
from .models.endpoints import resolve_key

MAX_AUDIO_BYTES = 8_000_000
MAX_TRANSCRIPT_CHARS = 20_000
MAX_RECORDING_SECONDS = 180
MAX_RESPONSE_BYTES = 512_000
MODEL_CHOICES = ("tiny", "base", "small")
DEFAULT_MODEL = "base"
ALLOWED_FORMATS = frozenset({"webm", "ogg", "oga", "wav", "mp3", "m4a", "mp4", "flac"})
_FORMAT_MIME = {
    "webm": "audio/webm", "ogg": "audio/ogg", "oga": "audio/ogg", "wav": "audio/wav",
    "mp3": "audio/mpeg", "m4a": "audio/mp4", "mp4": "audio/mp4", "flac": "audio/flac",
}
AUDIO_INPUT_FORMATS = frozenset({"wav", "mp3"})
TRANSCRIPTION_PROVIDER_MODELS = {
    "openai": "whisper-1",
    "groq": "whisper-large-v3-turbo",
    "mistral": "voxtral-mini-latest",
}
TRANSCRIPTION_HOST_MODELS = {
    "api.openai.com": "whisper-1",
    "api.groq.com": "whisper-large-v3-turbo",
    "api.mistral.ai": "voxtral-mini-latest",
}
_TRANSCRIPTION_MARKERS = (
    "whisper", "transcribe", "speech-to-text", "speech_to_text", "voxtral-mini", "stt-",
)
_AUDIO_INPUT_MARKERS = (
    "gpt-4o-audio", "gpt-4o-mini-audio", "audio-preview",
    "qwen2-audio", "qwen2.5-audio", "qwen3-audio", "qwen-omni", "qwen2.5-omni",
    "qwen3-omni", "phi-4-multimodal", "voxtral-small",
)
_LANGUAGE = re.compile(r"^[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})?$")
_ENV_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,119}$")
_FASTER_WHISPER = """import sys
from faster_whisper import WhisperModel
audio, model_name, language, destination = sys.argv[1:5]
model = WhisperModel(model_name, device="cpu", compute_type="int8")
segments, _info = model.transcribe(audio, language=language or None, vad_filter=True)
text = " ".join(segment.text.strip() for segment in segments).strip()
with open(destination, "w", encoding="utf-8") as handle:
    handle.write(text)
"""


def _looks_transcription_model(model: str) -> bool:
    lower = str(model or "").strip().lower()
    return bool(lower) and any(marker in lower for marker in _TRANSCRIPTION_MARKERS)


def _looks_audio_input_model(model: str) -> bool:
    if _looks_transcription_model(model):
        return False
    lower = str(model or "").strip().lower()
    return bool(lower) and any(marker in lower for marker in _AUDIO_INPUT_MARKERS)


def _local_url(base_url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(str(base_url or "")).hostname or "").lower()
    except ValueError:
        return False
    return host in {"127.0.0.1", "localhost", "::1"} or host.endswith(".local")


def _multipart_body(fields: list[tuple[str, str]], filename: str, content_type: str,
                    audio: bytes, boundary: str) -> bytes:
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
            f"{value}\r\n".encode("utf-8"))
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n".encode("utf-8"))
    chunks.append(audio)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never forward a transcription request and its key to another origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _endpoint_error_text(body: str) -> str:
    try:
        value = json.loads(body)
    except ValueError:
        return body.strip()[:400] or "no details"
    error = value.get("error") if isinstance(value, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)[:400]
    if isinstance(error, str):
        return error[:400]
    if isinstance(value, dict) and value.get("message"):
        return str(value["message"])[:400]
    return body.strip()[:400] or "no details"


def _response_text(raw: bytes) -> str:
    try:
        value = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return raw.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return str(value.get("text") or value.get("transcript") or "")
    if isinstance(value, str):
        return value
    return ""


def _clean_model_transcript(text: str) -> str:
    value = str(text or "").strip()
    value = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", value)
    value = re.sub(r"\n?```$", "", value).strip()
    value = re.sub(r"^(?:transcript|transcription)\s*:\s*", "", value, flags=re.IGNORECASE)
    return " ".join(value.split())[:MAX_TRANSCRIPT_CHARS]


class VoiceService:
    """Discover local and endpoint transcription backends and transcribe as jobs."""

    def __init__(self, root: Path, registry: JobRegistry, gateway=None, settings=None):
        self.root = Path(root).resolve()
        self.registry = registry
        self.gateway = gateway
        self._settings = settings or (lambda: {})
        self._lock = threading.Lock()
        self._closed = False

    # -- discovery --------------------------------------------------------
    def _model_name(self) -> str:
        requested = os.environ.get("MARIANA_WHISPER_MODEL", DEFAULT_MODEL).strip().lower()
        return requested if requested in MODEL_CHOICES else DEFAULT_MODEL

    def _install_hint(self) -> str:
        return (
            "Install a local transcriber with `pip install faster-whisper` (or the "
            "Voice input group in Dependencies), point MARIANA_WHISPER_CPP and "
            "MARIANA_WHISPER_CPP_MODEL at a whisper.cpp binary and model, or add a "
            "transcription model such as whisper-1 or whisper-large-v3 to Models. "
            "Browser dictation still works where the browser supports it."
        )

    def _whisper_cpp(self) -> dict | None:
        binary = os.environ.get("MARIANA_WHISPER_CPP", "").strip()
        model = os.environ.get("MARIANA_WHISPER_CPP_MODEL", "").strip()
        if not binary:
            binary = shutil.which("whisper-cli") or shutil.which("whisper-cpp") or ""
        if not binary or not model:
            return None
        if not Path(binary).is_file():
            binary = shutil.which(binary) or ""
        if not binary or not Path(model).is_file():
            return None
        return {
            "id": "whisper-cpp", "label": "whisper.cpp", "kind": "whisper_cpp",
            "command": binary, "model": model,
        }

    def _has_faster_whisper(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def _local_backend(self) -> dict | None:
        if self._has_faster_whisper():
            backend = {
                "id": "faster-whisper", "label": "faster-whisper (CPU)", "kind": "faster_whisper",
            }
        else:
            cpp = self._whisper_cpp()
            if cpp is not None:
                backend = cpp
            else:
                binary = shutil.which("whisper")
                if not binary:
                    return None
                backend = {
                    "id": "whisper-cli", "label": "OpenAI Whisper CLI", "kind": "openai_whisper",
                    "command": binary,
                }
        return {
            **backend, "local": True, "source": "local",
            "endpoint_id": "", "endpoint_name": "",
        }

    def _backend(self) -> dict | None:
        """The primary backend (kept for callers that ask for one)."""
        found = self._discover_backends()
        return found[0] if found else None

    def _backends(self) -> list[dict]:
        found = self._discover_backends()
        if found:
            return found
        # A test or plugin may replace ``_backend`` directly with one descriptor.
        override = self._backend()
        return [override] if override is not None else []

    def _discover_backends(self) -> list[dict]:
        found: list[dict] = []
        local = self._local_backend()
        if local is not None:
            found.append(local)
        found.extend(self._remote_backends())
        return found

    def _saved_endpoints(self) -> list[dict]:
        store = getattr(self.gateway, "endpoints", None)
        load = getattr(store, "load", None)
        if not callable(load):
            return []
        try:
            entries = load()
        except Exception:  # noqa: BLE001 - a broken endpoint store must not hide local backends
            return []
        return [dict(entry) for entry in entries if isinstance(entry, dict)]

    def _provider_transcription_model(self, endpoint: dict) -> str:
        provider = str(endpoint.get("provider") or endpoint.get("auth_provider") or "").strip().lower()
        if provider in TRANSCRIPTION_PROVIDER_MODELS:
            return TRANSCRIPTION_PROVIDER_MODELS[provider]
        try:
            host = (urllib.parse.urlparse(str(endpoint.get("base_url") or "")).hostname or "").lower()
        except ValueError:
            host = ""
        return TRANSCRIPTION_HOST_MODELS.get(host, "")

    def _model_override(self) -> str:
        value = os.environ.get("MARIANA_TRANSCRIBE_MODEL", "").strip()
        return value if _ENV_MODEL.match(value) else ""

    def _endpoint_ready(self, endpoint: dict) -> bool:
        if str(endpoint.get("kind") or "").lower() != "openai":
            return False
        base_url = str(endpoint.get("base_url") or "").strip()
        try:
            parsed = urllib.parse.urlparse(base_url)
        except ValueError:
            return False
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return False
        if endpoint.get("auth") == "oauth":
            return callable(getattr(self.gateway, "_oauth_token", None))
        if resolve_key(endpoint):
            return True
        if _local_url(base_url):
            return True
        provider = str(endpoint.get("provider") or "").strip().lower()
        if provider in TRANSCRIPTION_PROVIDER_MODELS or self._provider_transcription_model(endpoint):
            return False
        if endpoint.get("api_key_env"):
            return False
        return True

    def _remote_backends(self) -> list[dict]:
        wanted = os.environ.get("MARIANA_TRANSCRIBE_ENDPOINT", "").strip().lower()
        override_model = self._model_override()
        found: list[dict] = []
        for endpoint in self._saved_endpoints():
            entry_id = str(endpoint.get("id") or "").strip()
            name = str(endpoint.get("name") or endpoint.get("model") or entry_id or "Endpoint").strip()
            if wanted and wanted not in {entry_id.lower(), name.lower(), str(endpoint.get("model") or "").strip().lower()}:
                continue
            if not self._endpoint_ready(endpoint):
                continue
            model = str(endpoint.get("model") or "").strip()
            capabilities = endpoint.get("capabilities") if isinstance(
                endpoint.get("capabilities"), dict) else {}
            base_url = str(endpoint.get("base_url") or "")
            local = _local_url(base_url)
            provider_default = self._provider_transcription_model(endpoint)
            transcription_model = ""
            if override_model:
                transcription_model = override_model
            elif _looks_transcription_model(model):
                transcription_model = model
            elif capabilities.get("transcription") is True:
                transcription_model = provider_default or model
            elif provider_default:
                transcription_model = provider_default
            if transcription_model:
                explicit = _looks_transcription_model(model) or capabilities.get("transcription") is True
                found.append({
                    "id": "endpoint",
                    "label": (f"{'Local' if local else 'Remote'} transcription "
                              f"({name} · {transcription_model})"),
                    "kind": "endpoint", "local": local, "source": "endpoint",
                    "endpoint_id": entry_id, "endpoint_name": name,
                    "model": transcription_model, "base_url": base_url,
                    "_order": (0 if local else 1, 0 if explicit else 1, name.lower()),
                })
                continue
            audio_input = capabilities.get("audio_input")
            if audio_input is True or (
                    audio_input is None and _looks_audio_input_model(model)):
                if not model:
                    continue
                found.append({
                    "id": "audio-model",
                    "label": f"{'Local' if local else ''} Audio model ({name} · {model})".strip(),
                    "kind": "audio_model", "local": local, "source": "model",
                    "endpoint_id": entry_id, "endpoint_name": name,
                    "model": model, "base_url": base_url,
                    "_order": (0 if local else 1, 0 if audio_input is True else 1,
                               name.lower()),
                })
        found.sort(key=lambda item: item.get("_order", (9, 9, "")))
        return found

    def _privacy(self, backend: dict | None) -> str:
        if backend is None:
            return (
                "Install a local backend to keep recordings on this machine; a saved "
                "transcription endpoint or audio model can also transcribe them, and "
                "browser dictation works where the browser supports it."
            )
        if backend.get("local"):
            if backend.get("kind") == "endpoint":
                return (
                    "Recordings are transcribed by the configured endpoint on this machine "
                    "and deleted when the job finishes."
                )
            if backend.get("kind") == "audio_model":
                return (
                    "Recordings are transcribed by the configured local model endpoint and "
                    "deleted when the job finishes."
                )
            return (
                "Recordings are transcribed by a process on this machine and deleted "
                "when the job finishes."
            )
        name = backend.get("endpoint_name") or "configured endpoint"
        if backend.get("kind") == "audio_model":
            return (
                f"Recordings are sent to the configured model endpoint {name} for "
                "transcription and deleted after the job."
            )
        return (
            f"Recordings are sent to the configured endpoint {name} for transcription "
            "and deleted after the job."
        )

    def status(self) -> dict:
        """The available backend, fallbacks, install hint and accepted recording limits."""
        backends = self._backends()
        primary = backends[0] if backends else None
        active = self.registry.active("voice")
        return {
            "available": primary is not None,
            "backend": primary["id"] if primary else "",
            "label": primary["label"] if primary else "",
            "reason": "" if primary else "No speech-to-text backend is available.",
            "install": "" if primary else self._install_hint(),
            "machine_local": bool(primary and primary.get("local")),
            "remote": bool(primary and not primary.get("local")),
            "remote_kind": primary.get("source", "local") if primary else "",
            "endpoint": primary.get("endpoint_id", "") if primary else "",
            "endpoints": [
                {
                    "id": item.get("endpoint_id", ""), "name": item.get("endpoint_name", ""),
                    "model": item.get("model", ""), "kind": item.get("source", ""),
                    "local": bool(item.get("local")),
                }
                for item in backends if item.get("endpoint_id")
            ],
            "prefer_wav": any(item.get("kind") == "audio_model" for item in backends),
            "requirement_group": "voice",
            "busy": bool(active),
            "max_bytes": MAX_AUDIO_BYTES,
            "max_seconds": MAX_RECORDING_SECONDS,
            "formats": sorted(ALLOWED_FORMATS),
            "models": list(MODEL_CHOICES),
            "default_model": self._model_name(),
            "privacy": self._privacy(primary),
        }

    # -- transcription ----------------------------------------------------
    def _decode(self, payload: dict) -> tuple[bytes, str, str, str]:
        raw = payload.get("audio")
        if not isinstance(raw, str) or not raw.strip():
            raise BadRequestError("Record a short voice message first, then try again")
        if raw.startswith("data:"):
            raw = raw.split(",", 1)[-1]
        try:
            audio = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError):
            raise BadRequestError("The recording was not valid base64; record it again") from None
        if not audio:
            raise BadRequestError("The recording was empty; hold the microphone a little longer")
        if len(audio) > MAX_AUDIO_BYTES:
            raise BadRequestError("The recording is too large; keep voice input under three minutes")
        value = str(payload.get("format") or "webm").strip().lower().lstrip(".")
        if value not in ALLOWED_FORMATS:
            raise BadRequestError(
                "Unsupported recording format; use webm, ogg, wav, mp3, m4a, mp4 or flac"
            )
        model = str(payload.get("model") or self._model_name()).strip().lower()
        if model not in MODEL_CHOICES:
            raise BadRequestError("Choose a Whisper model from tiny, base or small")
        language = str(payload.get("language") or "").strip()
        if language and not _LANGUAGE.match(language):
            raise BadRequestError("Language must look like en, en-US or pt-BR")
        return audio, value, model, language

    def transcribe(self, payload: dict | None = None) -> dict:
        """Validate a recording and start one background transcription job."""
        if self._closed:
            raise UnavailableError("Studio is shutting down; voice input is unavailable")
        payload = payload if isinstance(payload, dict) else {}
        backends = self._backends()
        if not backends:
            raise UnavailableError("No speech-to-text backend is available. " + self._install_hint())
        audio, fmt, model, language = self._decode(payload)
        with self._lock:
            active = self.registry.active("voice")
            if active:
                raise ConflictError("A voice transcription is already running; wait for it to finish")
            job = self.registry.create(
                "voice", "Transcribe voice input",
                meta={"view": "ide", "backend": backends[0]["id"], "model": model, "format": fmt},
            )
            self.registry.start(job, lambda current: self._run_job(
                current, backends, audio, fmt, model, language,
            ))
        return {"job": job.snapshot(), "started": True}

    def _temp_root(self) -> Path:
        path = self.root / "agent-workspace" / "voice"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _run_job(self, job, backends: list[dict], audio: bytes, fmt: str, model: str,
                 language: str) -> dict:
        started = time.time()
        language_code = language.split("-", 1)[0] if language else ""
        for index, backend in enumerate(backends):
            job.check_cancelled()
            job.update(backend=backend["id"], stage=f"Transcribing with {backend['label']}")
            try:
                return self._run_backend(job, backend, audio, fmt, model, language_code, started)
            except JobCancelled:
                raise
            except Exception as error:  # noqa: BLE001 - try the next configured backend
                if index >= len(backends) - 1:
                    raise
                upcoming = backends[index + 1]
                job.log(f"{backend['label']} failed: {error}")
                job.update(stage=f"Trying {upcoming['label']}")
        raise RuntimeError("No transcription backend could process the recording")

    def _run_backend(self, job, backend: dict, audio: bytes, fmt: str, model: str,
                     language_code: str, started: float) -> dict:
        kind = backend.get("kind")
        if kind in {"faster_whisper", "whisper_cpp", "openai_whisper"}:
            return self._run_local(job, backend, audio, fmt, model, language_code, started)
        if kind == "endpoint":
            return self._run_endpoint(job, backend, audio, fmt, language_code, started)
        if kind == "audio_model":
            return self._run_audio_model(job, backend, audio, fmt, language_code, started)
        raise RuntimeError(f"Unsupported voice backend: {backend.get('id')}")

    def _run_local(self, job, backend: dict, audio: bytes, fmt: str, model: str,
                   language_code: str, started: float) -> dict:
        with tempfile.TemporaryDirectory(dir=self._temp_root(), prefix="record-") as folder:
            folder_path = Path(folder)
            audio_path = folder_path / f"voice.{fmt}"
            audio_path.write_bytes(audio)
            if backend["kind"] == "faster_whisper":
                script = folder_path / "transcribe.py"
                script.write_text(_FASTER_WHISPER, encoding="utf-8")
                destination = folder_path / "transcript.txt"
                command = [
                    sys.executable, str(script), str(audio_path), model, language_code,
                    str(destination),
                ]
            elif backend["kind"] == "whisper_cpp":
                destination = folder_path / "transcript.txt"
                command = [
                    backend["command"], "-m", backend["model"], "-f", str(audio_path),
                    "-otxt", "-of", str(folder_path / "transcript"),
                    "-l", language_code or "auto",
                ]
            else:
                destination = folder_path / "voice.txt"
                command = [
                    backend["command"], str(audio_path), "--model", model,
                    "--output_format", "txt", "--output_dir", folder,
                ]
                if language_code:
                    command.extend(["--language", language_code])
            code = self.registry.run_process(job, command, cwd=folder_path)
            job.check_cancelled()
            if code != 0:
                raise RuntimeError(
                    f"{backend['label']} failed with exit code {code}. "
                    "Read the job log, or try the tiny model for a faster run."
                )
            try:
                text = destination.read_text(encoding="utf-8", errors="replace")
            except OSError:
                raise RuntimeError(
                    "The transcriber finished but wrote no transcript. "
                    "Try a shorter recording or reinstall the local backend."
                ) from None
        text = " ".join(text.split()).strip()[:MAX_TRANSCRIPT_CHARS]
        if not text:
            raise RuntimeError(
                "No speech was recognised. Move closer to the microphone and record again."
            )
        job.update(stage="Transcript ready")
        return {
            "text": text,
            "backend": backend["id"],
            "model": model,
            "language": language_code,
            "seconds": round(time.time() - started, 2),
        }

    def _endpoint_by_id(self, entry_id: str) -> dict | None:
        for endpoint in self._saved_endpoints():
            if str(endpoint.get("id") or "") == entry_id:
                return endpoint
        return None

    def _endpoint_headers(self, endpoint: dict) -> dict:
        configured = endpoint.get("headers")
        configured = configured if isinstance(configured, dict) else {}
        headers = {str(key): str(value) for key, value in configured.items()}
        if endpoint.get("auth") == "oauth":
            resolver = getattr(self.gateway, "_oauth_token", None)
            if not callable(resolver):
                raise UnavailableError(
                    "This endpoint uses a provider sign-in that Studio cannot refresh; "
                    "store an API key on the endpoint or install a local transcriber")
            token = resolver(endpoint)
            if token:
                headers.setdefault("Authorization", f"Bearer {token}")
        else:
            key = resolve_key(endpoint)
            if key:
                headers.setdefault("Authorization", f"Bearer {key}")
        return headers

    @staticmethod
    def _transcription_url(endpoint: dict) -> str:
        base = str(endpoint.get("base_url") or "").strip().rstrip("/")
        api_path = str(endpoint.get("api_path") or "").strip()
        path = "/audio/transcriptions"
        if base.endswith("/chat/completions"):
            # The chat URL itself is the endpoint: replace its final segment and
            # ignore api_path, matching the OpenAI adapter's precedence.
            base = base[: -len("/chat/completions")].rstrip("/")
        elif api_path:
            cleaned = api_path.rstrip("/")
            if cleaned.endswith("/chat/completions"):
                prefix = cleaned[: -len("/chat/completions")].rstrip("/")
                path = f"{prefix}/audio/transcriptions" if prefix else "/audio/transcriptions"
                if not path.startswith("/"):
                    path = "/" + path
        if base.endswith("/audio/transcriptions"):
            url = base
        else:
            url = base + path
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise UnavailableError("The saved endpoint has no valid base URL; edit it in Models")
        return url

    def _run_endpoint(self, job, backend: dict, audio: bytes, fmt: str,
                      language_code: str, started: float) -> dict:
        endpoint = self._endpoint_by_id(backend.get("endpoint_id", ""))
        if endpoint is None:
            raise UnavailableError(
                "The saved transcription endpoint is gone; edit Models or install a local transcriber")
        url = self._transcription_url(endpoint)
        headers = self._endpoint_headers(endpoint)
        model = str(backend.get("model") or "")
        fields = [("model", model), ("response_format", "json")]
        if language_code:
            fields.append(("language", language_code))
        boundary = f"----mariana-{uuid.uuid4().hex}"
        body = _multipart_body(
            fields, f"voice.{fmt}", _FORMAT_MIME.get(fmt, "application/octet-stream"),
            audio, boundary)
        headers.update({
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        })
        headers.setdefault(
            "User-Agent", f"Python-urllib/{sys.version_info.major}.{sys.version_info.minor}")
        request = urllib.request.Request(url, data=body, method="POST", headers=headers)
        job.check_cancelled()
        try:
            with _NO_REDIRECT_OPENER.open(request, timeout=180) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            try:
                detail = error.read(2048).decode("utf-8", errors="replace")
            except OSError:
                detail = ""
            raise UpstreamError(
                f"{backend['label']} returned HTTP {error.code}: {_endpoint_error_text(detail)}"
            ) from None
        except urllib.error.URLError as error:
            raise UnavailableError(
                f"Cannot reach {backend.get('endpoint_name') or 'the transcription endpoint'}: "
                f"{error.reason}") from None
        except (TimeoutError, socket.timeout):
            raise UpstreamError(
                "The transcription endpoint timed out; try a shorter recording or another backend"
            ) from None
        except OSError as error:
            raise UnavailableError(f"Cannot reach the transcription endpoint: {error}") from None
        job.check_cancelled()
        if len(raw) > MAX_RESPONSE_BYTES:
            raise UpstreamError("The transcription endpoint returned an oversized response")
        text = " ".join(_response_text(raw).split()).strip()[:MAX_TRANSCRIPT_CHARS]
        if not text:
            raise RuntimeError(
                "No speech was recognised. Move closer to the microphone and record again."
            )
        job.update(stage="Transcript ready")
        return {
            "text": text,
            "backend": "endpoint",
            "model": model,
            "language": language_code,
            "seconds": round(time.time() - started, 2),
            "endpoint": backend.get("endpoint_id", ""),
        }

    def _run_audio_model(self, job, backend: dict, audio: bytes, fmt: str,
                         language_code: str, started: float) -> dict:
        chat = getattr(self.gateway, "chat", None)
        if not callable(chat):
            raise UnavailableError(
                "The configured model endpoint cannot be called; connect a model in Models "
                "or install a local transcriber")
        if fmt not in AUDIO_INPUT_FORMATS:
            raise RuntimeError(
                f"{backend['label']} accepts WAV or MP3 recordings, not {fmt}. "
                "Use a local Whisper backend or a transcription endpoint for this browser.")
        encoded = base64.b64encode(audio).decode("ascii")
        prompt = (
            "Transcribe the speech in this audio clip verbatim. Keep the speaker's words, "
            "punctuation and language. Return only the transcript text, with no commentary, "
            "labels or markdown."
        )
        if language_code:
            prompt += f" The expected language is {language_code}."
        messages = [
            {"role": "system", "content": "You are a precise speech-to-text transcriber. "
                                           "Return only the transcript."},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": encoded, "format": fmt}},
            ]},
        ]
        job.check_cancelled()
        result = chat({
            "model": backend.get("endpoint_id") or "",
            "messages": messages,
            "max_tokens": 2048,
            "temperature": 0.0,
            "disable_failover": True,
        })
        job.check_cancelled()
        text = _clean_model_transcript(str((result or {}).get("reply") or ""))
        if not text:
            raise RuntimeError(
                "The audio model returned no transcript. Try again or configure a "
                "transcription endpoint.")
        job.update(stage="Transcript ready")
        return {
            "text": text,
            "backend": "audio-model",
            "model": backend.get("model", ""),
            "language": language_code,
            "seconds": round(time.time() - started, 2),
            "endpoint": backend.get("endpoint_id", ""),
        }

    def close(self) -> None:
        """Refuse new work. Active transcription processes belong to the shared job registry."""
        self._closed = True
