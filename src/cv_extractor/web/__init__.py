"""Serve the local, single-user CV workspace and its in-memory extraction endpoint."""

from collections.abc import Callable
from functools import wraps
from pathlib import Path
from socket import create_server
from time import perf_counter

from flask import Flask, Response, jsonify, render_template, request
from waitress import serve as run_server
from werkzeug.exceptions import RequestEntityTooLarge

from cv_extractor.documents import DocumentError
from cv_extractor.documents.reader import MAX_FILE_BYTES, read_bytes
from cv_extractor.gpu.backend import Device, gpu_available
from cv_extractor.model.checkpoints import Checkpoint
from cv_extractor.model.session import ModelSession
from cv_extractor.services.extraction import extract

Action = Callable[[Device], tuple[Response, int]]


def create_app(checkpoint: Checkpoint, model_dir: Path, device: Device = "cpu") -> Flask:
    """Configure a loopback-only application without loading weights or saving uploads."""
    app = Flask(__name__)
    app.json.sort_keys = False
    app.config.update(MAX_CONTENT_LENGTH=MAX_FILE_BYTES, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    session = ModelSession(checkpoint, model_dir)
    app.extensions["model_session"] = session
    try:
        gpu = gpu_available()
        runtime = True
    except (ImportError, OSError, RuntimeError):
        gpu = runtime = False

    @app.after_request
    def secure(response: Response) -> Response:
        """Restrict browser resources to this origin and prevent caching of CV responses."""
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/")
    def index() -> str:
        """Display the selected model and the available local processing options."""
        return render_template(
            "index.html", gpu=gpu, device=session.device or (device if gpu else "cpu"),
            loaded=session.device, cached_tokens=session.cached_tokens, quant=checkpoint.quantization,
            max_bytes=MAX_FILE_BYTES, runtime=runtime,
            installed=(model_dir / checkpoint.filename).is_file(),
        )

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error: RequestEntityTooLarge) -> tuple[Response, int]:
        """Report the input limit without reflecting file data."""
        return jsonify(error="Choose a file up to 20 MiB."), 413

    def exclusive(action: Action) -> Callable[[], tuple[Response, int]]:
        """Guard model operations against concurrent requests and sanitize native errors."""
        @wraps(action)
        def handle() -> tuple[Response, int]:
            """Validate the device header before acquiring exclusive access to model memory."""
            selected = request.headers.get("X-CV-Device")
            if selected is None:
                return jsonify(error="A processing device header is required."), 415
            if selected not in ("cpu", "gpu") or (selected == "gpu" and not gpu):
                return jsonify(error="This device is unavailable. Select CPU and try again."), 400
            if not session.lock.acquire(blocking=False):
                return jsonify(error="The model is busy. Try again when it finishes."), 409
            try:
                return action(selected)
            except RequestEntityTooLarge:
                raise
            except DocumentError as exc:
                return jsonify(error=str(exc)), 422
            except FileNotFoundError:
                return jsonify(error="Model weights are missing. Run the CLI download command first."), 503
            except ImportError:
                return jsonify(error="Install the inference dependencies and restart the website."), 503
            except ValueError:
                if request.endpoint == "preload":
                    return jsonify(error="Check the selected model file and its integrity."), 422
                return jsonify(error="Check the model weights and try a shorter CV."), 422
            except Exception:
                # Native runtime and parser exceptions may contain private document fragments.
                return jsonify(error="Model operation failed. Check the local model and device."), 500
            finally:
                session.lock.release()

        return handle

    @app.get("/api/model")
    def status() -> tuple[Response, int]:
        """Report the loaded device and shared prompt size without opening the model."""
        return jsonify(device=session.device, cached_tokens=session.cached_tokens), 200

    @app.post("/api/model")
    @exclusive
    def preload(selected: Device) -> tuple[Response, int]:
        """Load the selected device once without sending a CV to the model."""
        session.load(selected)
        return status()

    @app.delete("/api/model")
    @exclusive
    def unload(selected: Device) -> tuple[Response, int]:
        """Free the selected model without unloading a different tab's replacement."""
        if session.device == selected:
            session.unload()
        return status()

    @app.post("/api/extract")
    @exclusive
    def submit(selected: Device) -> tuple[Response, int]:
        """Process one file, loading weights only when needed for readable text."""
        kind = request.headers.get("X-CV-Format", "")
        if request.mimetype != "application/octet-stream" or kind not in ("pdf", "docx", "txt"):
            return jsonify(error="Choose a PDF, DOCX or TXT file."), 415
        started = perf_counter()
        document = read_bytes(request.get_data(cache=False), kind)
        result = extract(
            document, checkpoint, selected, started=started,
            predict=lambda text: session.predict(text, selected),
        )
        return jsonify(result.model_dump(mode="json")), 200

    return app


def serve(checkpoint: Checkpoint, model_dir: Path, device: Device, port: int) -> None:
    """Run the website on IPv4 loopback with upload buffering kept in memory."""
    if not 1 <= port <= 65535:
        raise ValueError("Choose a port between 1 and 65535.")
    app = create_app(checkpoint, model_dir, device)
    # Avoid Waitress enabling address reuse on Windows and sharing a port with a stale process.
    try:
        listener = create_server(("127.0.0.1", port))
    except OSError as exc:
        raise RuntimeError(f"Port {port} is unavailable. Stop the existing server or use --port.") from exc
    try:
        with listener:
            print(f"Open CV Extractor at http://127.0.0.1:{port}", flush=True)
            run_server(
                app, sockets=[listener], max_request_body_size=MAX_FILE_BYTES + 1,
                inbuf_overflow=MAX_FILE_BYTES + 1, outbuf_overflow=MAX_FILE_BYTES + 1,
            )
    finally:
        session = app.extensions["model_session"]
        with session.lock:
            session.unload()
