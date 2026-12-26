"""Pinned CPU models. No hosted inference or executable model code."""
import os
import tempfile
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
from tokenizers import Tokenizer

ENCODER = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
RANKER = ("cross-encoder/ms-marco-MiniLM-L2-v2", "1b5cd67b15209f24824c50370e0397743aa9b787")


def artifact(model, name):
    repo, revision = model
    root = Path(tempfile.gettempdir()) / "folio-models" if os.getenv("VERCEL") else Path(".models")
    directory = root / revision
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(name).name
    if not path.exists():
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
            tmp = Path(out.name)
            try:
                with requests.get(url, stream=True, timeout=(10, 90)) as response:
                    response.raise_for_status()
                    for block in response.iter_content(262144):
                        out.write(block)
            except Exception:
                out.close()
                tmp.unlink(missing_ok=True)
                raise
        os.replace(tmp, path)
    return str(path)


class Model:
    def __init__(self, spec):
        self.lock = threading.Lock()
        self.tok = Tokenizer.from_file(artifact(spec, "tokenizer.json"))
        self.tok.enable_truncation(max_length=256 if spec == ENCODER else 512)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(artifact(spec, "onnx/model_quint8_avx2.onnx"),
                                            opts, providers=["CPUExecutionProvider"])

    def infer(self, texts, on_batch=None):
        batches = []
        with self.lock:
            for start in range(0, len(texts), 8):
                tokens = self.tok.encode_batch(texts[start:start+8])
                inputs = {key: np.array([getattr(t, attr) for t in tokens], np.int64)
                          for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                            ("token_type_ids", "type_ids"))}
                values = self.session.run(None, {i.name: inputs[i.name] for i in self.session.get_inputs()})[0]
                if values.ndim == 3:
                    mask = inputs["attention_mask"][:, :, None].astype(np.float32)
                    values = (values * mask).sum(1) / mask.sum(1)
                    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-9)
                batches.append(values)
                if on_batch:
                    on_batch(start + len(tokens), len(texts))
        return np.concatenate(batches)


if __name__ == "__main__":
    print(Model(ENCODER).infer(["hello"]).shape)
    print(Model(RANKER).infer([("hello", "hello world")]))
