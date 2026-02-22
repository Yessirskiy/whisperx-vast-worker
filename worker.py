import os
import random
import base64
import io
import wave

from vastai import (
    Worker,
    WorkerConfig,
    HandlerConfig,
    LogActionConfig,
    BenchmarkConfig,
)

from urllib.request import urlopen

# --- Constants ----------------------------------------------------------------

BENCHMARK_DIR = "benchmarks"
PAYLOAD_DICT = {}


# --- Model configuration ------------------------------------------------------

MODEL_SERVER_URL = "http://127.0.0.1"
MODEL_SERVER_PORT = 8000
MODEL_LOG_FILE = "/var/log/model.log"
MODEL_HEALTHCHECK_ENDPOINT = "/health"

MODEL_LOAD_LOG_MSG = [
    "Application startup complete.",
]

MODEL_ERROR_LOG_MSGS = [
    "Transcription Error:",
    "Request Error",
    "Traceback (most recent call last):",
]

MODEL_INFO_LOG_MSGS = [
    "Logging into Hugging Face...",
    "Hugging Face login successful.",
    "Loading WhisperX",
    "INFO-whisperx",
]


# --- Benchmark data generation -----------------------------------------------


def whisperx_benchmark_generator() -> dict:
    wav_files = [f for f in os.listdir(BENCHMARK_DIR) if f.lower().endswith(".wav")]

    if not wav_files:
        raise RuntimeError("No WAV files found in benchmarks/")

    chosen = random.choice(wav_files)
    path = os.path.join(BENCHMARK_DIR, chosen)

    with open(path, "rb") as f:
        audio_bytes = f.read()

    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    return {"audio": audio_b64}


# --- Workload computation ----------------------------------------------------


def compute_workload(json_payload: dict) -> float:
    audio_url = json_payload.get("audio_url")

    if not audio_url:
        return 0

    return PAYLOAD_DICT.get(audio_url, 100)


# --- Request Parser -----------------------------------------------------------


def processRequest(json_payload: dict) -> dict:
    audio_url = json_payload.get("audio_url")

    if not audio_url:
        raise ValueError("No audio_url provided")

    with urlopen(audio_url) as response:
        wav_bytes = response.read()

    b64_content = base64.b64encode(wav_bytes).decode("utf-8")

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        frames = wav_file.getnframes()
        framerate = wav_file.getframerate()
        duration_seconds = frames / float(framerate) if framerate else 0.0

    PAYLOAD_DICT[audio_url] = duration_seconds
    return {"audio": b64_content}


# --- Worker configuration -----------------------------------------------------

worker_config = WorkerConfig(
    model_server_url=MODEL_SERVER_URL,
    model_server_port=MODEL_SERVER_PORT,
    model_log_file=MODEL_LOG_FILE,
    model_healthcheck_url=MODEL_HEALTHCHECK_ENDPOINT,
    handlers=[
        HandlerConfig(
            route="/transcribe",
            allow_parallel_requests=False,
            max_queue_time=60.0,
            workload_calculator=compute_workload,
            request_parser=processRequest,
            benchmark_config=BenchmarkConfig(
                generator=whisperx_benchmark_generator,
                runs=5,
                concurrency=10,
            ),
        ),
    ],
    log_action_config=LogActionConfig(
        on_load=MODEL_LOAD_LOG_MSG,
        on_error=MODEL_ERROR_LOG_MSGS,
        on_info=MODEL_INFO_LOG_MSGS,
    ),
)

Worker(worker_config).run()
