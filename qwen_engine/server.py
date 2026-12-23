"""Minimal loopback completions service. One greedy stream per request."""

import json
import os
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Full
from threading import Thread

from tokenizers.decoders import DecodeStream

from .scheduler import Dispatch, Request, Scheduler
from .startup import dispatch_cpus


def parse(payload, tokenizer, model, name):
    if not isinstance(payload, dict) or payload.get("model") != name:
        raise ValueError("Invalid model name")
    if (
        payload.get("temperature", 0) != 0
        or payload.get("repetition_penalty", 1) != 1
        or payload.get("n", 1) != 1
    ):
        raise ValueError("Only single greedy completion is supported")
    unsupported = set(payload) - {
        "model",
        "prompt",
        "max_tokens",
        "temperature",
        "ignore_eos",
        "seed",
        "stream",
        "n",
        "stream_options",
        "return_token_ids",
        "repetition_penalty",
    }
    if unsupported:
        raise ValueError(f"Unsupported options {sorted(unsupported)}")
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        prompt = tokenizer.encode(prompt, add_special_tokens=False).ids
    if (
        not isinstance(prompt, list)
        or not prompt
        or any(type(t) is not int or not 0 <= t < model.cfg.vocab_size for t in prompt)
    ):
        raise ValueError("Expected text or nonempty valid token IDs")
    limit = payload.get("max_tokens", 16)
    if type(limit) is not int or limit < 1 or len(prompt) + limit > model.max_length:
        raise ValueError("Invalid max_tokens or context overflow")
    if (
        type(payload.get("ignore_eos", False)) is not bool
        or type(payload.get("stream", False)) is not bool
    ):
        raise ValueError("Expected boolean stream and ignore_eos")
    return Request(prompt, limit, payload.get("ignore_eos", False))


def handler(scheduler, tokenizer, name):
    class Completions(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self.reply(200, {"data": [{"id": name, "object": "model"}]})
            else:
                self.reply(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            reset = self.path == "/reset_prefix_cache"
            if not reset and self.path != "/v1/completions":
                self.reply(404, {"error": "Unknown endpoint"})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 <= size <= 16 * 1024 * 1024 or (not size and not reset):
                    raise ValueError("Invalid content length")
                # Even a reset can carry a body. Closing with unread bytes can reset TCP.
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("Incomplete request body")
                if reset:
                    # There is no cross-request prefix cache. Only tracing needs resetting.
                    if hasattr(scheduler, "reset_trace"):
                        scheduler.reset_trace()
                    self.reply(200, {"success": True, "prefix_cache": False})
                    return
                payload = json.loads(body)
                del body
                job = parse(payload, tokenizer, scheduler.dispatch.model, name)
                scheduler.incoming.put_nowait(job)
            except (ValueError, TypeError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            except Full:
                self.reply(429, {"error": "Queue full"})
                return
            try:
                self.complete(job, payload.get("stream", False))
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                job.cancel.set()

        def event(self, data):
            self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")

        def complete(self, job, stream):
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                decoder = DecodeStream(skip_special_tokens=True)
            all_ids = []
            while True:
                item = job.events.get()
                if isinstance(item, Exception):
                    if stream:
                        self.event({"error": "Inference failed"})
                    else:
                        self.reply(500, {"error": "Inference failed"})
                    return
                ids, finish = item
                all_ids.extend(ids)
                if stream:
                    text = "".join(decoder.step(tokenizer, t) or "" for t in ids)
                    self.event(
                        {
                            "model": name,
                            "choices": [
                                {
                                    "index": 0,
                                    "token_ids": ids,
                                    "text": text,
                                    "finish_reason": finish,
                                }
                            ],
                        }
                    )
                if finish:
                    break
            usage = {
                "prompt_tokens": len(job.prompt),
                "completion_tokens": len(all_ids),
                "total_tokens": len(job.prompt) + len(all_ids),
            }
            if stream:
                self.event({"choices": [], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.reply(
                    200,
                    {
                        "model": name,
                        "usage": usage,
                        "choices": [
                            {
                                "index": 0,
                                "token_ids": all_ids,
                                "text": tokenizer.decode(all_ids),
                                "finish_reason": finish,
                            }
                        ],
                    },
                )

    return Completions


def http_scheduler(dispatch, chunk):
    trace = os.getenv("QWEN_HTTP_TRACE")
    if trace:
        from .http_trace import observe

        return observe(dispatch, chunk, trace, int(os.getenv("QWEN_HTTP_TRACE_REQUESTS", "0")))
    return nullcontext(Scheduler(dispatch, chunk))


def serve(runner, tokenizer, args):
    dispatch = Dispatch(runner)
    if runner.model.rank:
        with dispatch_cpus(runner.model):
            dispatch.follow()
        return
    with http_scheduler(dispatch, args.chunk) as scheduler:
        _serve(scheduler, dispatch, tokenizer, args)


def _serve(scheduler, dispatch, tokenizer, args):
    httpd = ThreadingHTTPServer((args.host, args.port), handler(scheduler, tokenizer, args.name))
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with dispatch_cpus(dispatch.model):
            print(f"Listening at http://{args.host}:{args.port}", flush=True)
            while True:
                scheduler.step(block=True)
    except KeyboardInterrupt:
        dispatch.stop()
    except Exception as exc:
        scheduler.fail(exc)
        raise
    finally:
        httpd.shutdown()
        httpd.server_close()
