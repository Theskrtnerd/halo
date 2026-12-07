import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from skillgym import desk
from skillgym.desk.score import main
from skillgym.desk_eval import read_slice


def test_desk_eval_requires_both_twins_per_seed_and_family(tmp_path):
    rows = [
        {
            "seed": 5100,
            "family": family,
            "flipped": flipped,
            "split": "dev",
            "condition": "shelf",
            "termination": "stop",
        }
        for family in desk.FAMILIES
        for flipped in (True, False)
    ]
    path = tmp_path / "shelf/episodes.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(read_slice(tmp_path, "shelf", 1)) == len(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[1:]))
    with pytest.raises(ValueError, match="Incomplete"):
        read_slice(tmp_path, "shelf", 1)


def test_keyless_command_counts_endpoint_failures_as_model_outcomes(monkeypatch, capsys):
    requests = []

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            assert self.path == "/v1/models"
            self.reply({"data": [{"id": "local-checkpoint"}]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((payload["model"], self.headers.get("Authorization"), len(payload["tools"])))
            self.reply(
                {"choices": [{"message": {"role": "assistant", "content": "STATUS: done"}, "finish_reason": "stop"}]}
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "score",
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "--pairs",
                    "1",
                    "--fresh-seed",
                    "7200",
                ],
            )
            main()
        finally:
            server.shutdown()
            worker.join()
    assert requests == [("local-checkpoint", None, 9)] * (4 * len(desk.FAMILIES) + 2)
    output = capsys.readouterr().out
    assert "held_out strict macro 0.00%" in output and "dev seed 7200" in output
