import json
from dataclasses import asdict
from pathlib import Path


class TraceWriter:

    def __init__(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.file = path.open("w", encoding="utf-8")
        self.step = 0

    def __call__(self, record):
        data = asdict(record)

        data["step"] = self.step
        data["gpu_busy"] = record.gpu_busy

        self.file.write(
            json.dumps(data, ensure_ascii=False) + "\n"
        )

        self.step += 1

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()