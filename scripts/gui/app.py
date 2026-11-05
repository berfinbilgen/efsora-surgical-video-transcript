#!/usr/bin/env python3
"""
Local web GUI for run_pipeline_e2e.py.

Edits config/pipeline_config.yaml (round-trip via ruamel.yaml, so your comments
survive a save), and runs the pipeline as a subprocess so a crash in the
pipeline can never take the GUI down with it. Progress streams to the browser
over Server-Sent Events by tailing the subprocess's stdout.

Usage:
    python scripts/gui/app.py
    -> opens http://127.0.0.1:5000
"""

import json
import os
import subprocess
import sys
import threading
import time
import webbrowser

from flask import Flask, Response, jsonify, render_template, request
from ruamel.yaml import YAML

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Overridable so a second GUI instance can point at a different config/port to
# run a comparison pipeline side by side with the main one.
DEFAULT_CONFIG = os.environ.get("PIPELINE_GUI_CONFIG",
                                 os.path.join(ROOT, "config", "pipeline_config.yaml"))
PIPELINE_SCRIPT = os.path.join(ROOT, "scripts", "run_pipeline_e2e.py")
GUI_PORT = int(os.environ.get("PIPELINE_GUI_PORT", "5000"))

yaml = YAML()
yaml.preserve_quotes = True
yaml.indent(mapping=2, sequence=2, offset=0)

app = Flask(__name__)

# Every field the pipeline actually reads, grouped for the form. Keeping this
# list in sync with config/pipeline_config.yaml is deliberate -- the GUI must
# never expose a setting the script doesn't use, or hide one it does.
FIELD_SCHEMA = [
    ("Run", [
        ("run_id", "Run ID (drives output filenames)", "str"),
    ]),
    ("Paths", [
        ("paths.frames_dir", "Frames folder", "str"),
        ("paths.batch_summaries_json", "Stage 1 output JSON", "str"),
        ("paths.segments_json", "Stage 2 intermediate JSON", "str"),
        ("paths.transcript_json", "Stage 2 output JSON", "str"),
        ("paths.transcript_md", "Stage 2 output Markdown", "str"),
        ("paths.cost_report_md", "Cost report Markdown", "str"),
    ]),
    ("API keys", [
        ("api_keys.gemini_key_file", "Gemini key file", "str"),
        ("api_keys.openrouter_key_file", "OpenRouter key file", "str"),
    ]),
    ("Video", [
        ("video.fps", "FPS (confirm before every new video)", "float"),
    ]),
    ("Stage 0 — video frame extraction & classification", [
        ("stage0_frame_extraction.video_path",
         "Video file location on this computer (leave blank to skip Stage 0)", "str"),
        ("stage0_frame_extraction.frames_per_minute", "Frames sampled per minute", "int"),
        ("stage0_frame_extraction.sample_seed", "Sampling seed", "int"),
        ("stage0_frame_extraction.extract_external", "Also save external (OR-room) frames", "bool"),
        ("stage0_frame_extraction.external_frames_dir", "External frames folder", "str"),
        ("stage0_frame_extraction.classification_json", "Classification results JSON", "str"),
    ]),
    ("Stage 1 — Gemini captioning", [
        ("stage1_captioning.model", "Model", "str"),
        ("stage1_captioning.batch_size", "Batch size (frames)", "int"),
        ("stage1_captioning.stride", "Stride", "int"),
        ("stage1_captioning.delay_seconds", "Delay between requests (s)", "float"),
        ("stage1_captioning.max_dim_px", "Max image dimension (px, 0=original)", "int"),
        ("stage1_captioning.request_timeout_seconds", "Request timeout (s)", "int"),
        ("stage1_captioning.max_retries", "Max retries per batch", "int"),
        ("stage1_captioning.max_tokens", "Max output tokens", "int"),
        ("stage1_captioning.temperature", "Temperature", "float"),
        ("stage1_captioning.gap_seconds", "Sampling-gap threshold (s)", "float"),
        ("stage1_captioning.split_batches_on_gaps", "Split batches on gaps", "bool"),
        ("stage1_captioning.duplicate_window", "Duplicate-check window (batches)", "int"),
        ("stage1_captioning.duplicate_similarity_threshold", "Duplicate similarity threshold", "float"),
        ("stage1_captioning.min_summary_chars", "Minimum summary length (chars)", "int"),
        ("stage1_captioning.preview_batches", "Preview batches before auto-continue", "int"),
    ]),
    ("Stage 2 — Qwen synthesis", [
        ("stage2_synthesis.model", "Model", "str"),
        ("stage2_synthesis.fallback_model", "Fallback model", "str"),
        ("stage2_synthesis.max_batches_per_segment", "Max batches per segment", "int"),
        ("stage2_synthesis.max_minutes_per_segment", "Max minutes per segment", "float"),
        ("stage2_synthesis.long_segment_flag_minutes", "Flag segments longer than (min)", "float"),
        ("stage2_synthesis.repetitive_source_threshold", "Repetitive-source flag threshold", "float"),
        ("stage2_synthesis.min_narrative_words", "Minimum narrative length (words)", "int"),
        ("stage2_synthesis.max_verbatim_overlap", "Max verbatim overlap with source", "float"),
        ("stage2_synthesis.max_tokens", "Max output tokens", "int"),
        ("stage2_synthesis.temperature", "Temperature", "float"),
        ("stage2_synthesis.attempts_per_segment", "Validator retry attempts per segment", "int"),
        ("stage2_synthesis.http_retries", "HTTP retries", "int"),
        ("stage2_synthesis.request_timeout_seconds", "Request timeout (s)", "int"),
        ("stage2_synthesis.delay_seconds", "Delay between requests (s)", "float"),
        ("stage2_synthesis.preview_segments", "Preview segments before auto-continue", "int"),
    ]),
]


def get_path(data, dotted):
    node = data
    for key in dotted.split("."):
        node = node[key]
    return node


def set_path(data, dotted, value):
    keys = dotted.split(".")
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


def load_yaml_raw(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.load(fh)


def save_yaml_raw(path, data):
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)


def cast_value(raw, kind):
    if kind == "bool":
        return raw in ("on", "true", "True", "1", True)
    if kind == "int":
        return int(raw)
    if kind == "float":
        return float(raw)
    return raw


# ---------------------------------------------------------------------------
# Run state -- one pipeline run at a time, tailed over SSE.
# ---------------------------------------------------------------------------

class RunState:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.thread = None
        self.log_lines = []
        self.running = False
        self.return_code = None
        self.mode = None
        self.started_at = None

    def start(self, args, mode):
        with self.lock:
            if self.running:
                return False
            self.log_lines = []
            self.running = True
            self.return_code = None
            self.mode = mode
            self.started_at = time.time()
        # -u is essential: Python fully block-buffers stdout when it isn't a
        # terminal (i.e. when piped from a subprocess like this one), so
        # without it every print() in the pipeline script queues up and only
        # reaches the GUI in one dump when the process exits -- the log panel
        # would sit empty for the whole run and look like nothing happened.
        cmd = [sys.executable, "-u", PIPELINE_SCRIPT] + args
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.process = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, encoding="utf-8", errors="replace", env=env,
        )
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()
        return True

    def _pump(self):
        for line in self.process.stdout:
            with self.lock:
                self.log_lines.append(line.rstrip("\n"))
        code = self.process.wait()
        with self.lock:
            self.running = False
            self.return_code = code

    def stop(self):
        with self.lock:
            proc = self.process
            was_running = self.running
        if proc and was_running:
            proc.terminate()
            with self.lock:
                self.log_lines.append("--- STOPPED BY USER ---")
            return True
        return False

    def snapshot(self, since=0):
        with self.lock:
            return (list(self.log_lines[since:]), self.running, self.return_code, self.mode)


STATE = RunState()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    data = load_yaml_raw(DEFAULT_CONFIG)
    values = {}
    for _section, fields in FIELD_SCHEMA:
        for path, _label, _kind in fields:
            values[path] = get_path(data, path)
    return render_template("index.html", schema=FIELD_SCHEMA, values=values,
                           config_path=os.path.relpath(DEFAULT_CONFIG, ROOT))


@app.route("/save", methods=["POST"])
def save():
    data = load_yaml_raw(DEFAULT_CONFIG)
    form = request.get_json(force=True)
    for _section, fields in FIELD_SCHEMA:
        for path, _label, kind in fields:
            if path not in form:
                continue
            set_path(data, path, cast_value(form[path], kind))
    save_yaml_raw(DEFAULT_CONFIG, data)
    return jsonify({"ok": True})


@app.route("/run", methods=["POST"])
def run():
    mode = request.get_json(force=True).get("mode", "full")
    args = ["--config", DEFAULT_CONFIG]
    if mode == "stage0":
        args.append("--stage0-only")
    elif mode == "stage1":
        args.append("--stage1-only")
    elif mode == "stage2":
        args.append("--stage2-only")
    started = STATE.start(args, mode)
    if not started:
        return jsonify({"ok": False, "error": "A run is already in progress."}), 409
    return jsonify({"ok": True, "mode": mode})


@app.route("/stop", methods=["POST"])
def stop():
    stopped = STATE.stop()
    return jsonify({"ok": stopped})


@app.route("/status")
def status():
    lines, running, code, mode = STATE.snapshot()
    # Include the full log too: a page load/refresh after the run already
    # finished has no other way to learn what happened, since /stream only
    # ever replays for a connection that was open while it was running.
    return jsonify({"running": running, "return_code": code, "mode": mode,
                    "line_count": len(lines), "log": lines,
                    "has_run": bool(lines)})


@app.route("/stream")
def stream():
    def gen():
        sent = 0
        while True:
            lines, running, code, _mode = STATE.snapshot(since=sent)
            for line in lines:
                sent += 1
                yield f"data: {json.dumps(line)}\n\n"
            if not running and sent >= len(STATE.log_lines):
                yield f"event: done\ndata: {json.dumps({'return_code': code})}\n\n"
                break
            time.sleep(0.3)
    return Response(gen(), mimetype="text/event-stream")


if __name__ == "__main__":
    url = f"http://127.0.0.1:{GUI_PORT}"
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    print(f"Pipeline GUI running at {url}  (config: {DEFAULT_CONFIG})")
    app.run(host="127.0.0.1", port=GUI_PORT, debug=False, threaded=True)
