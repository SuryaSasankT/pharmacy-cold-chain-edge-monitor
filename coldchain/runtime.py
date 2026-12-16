"""Minimal inference wrappers used on the device: ONNX Runtime for the trees, LiteRT for the CNN.

Both take the raw 120-minute window plus the fridge's context buffer and return class probabilities
in the order of config.CLASSES. Nothing here needs scikit-learn, TensorFlow or pandas.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from coldchain import features as F


class GbmModel:
    """Gradient-boosted trees exported to ONNX; uses the 21 window and personal features."""

    def __init__(self, path: Path, threads: int = 1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.context = F.ContextBuffer()

    def predict(self, window: np.ndarray) -> np.ndarray:
        base = F.compute(window[None, :])[0]
        feats = self.context.push(base)[None, :].astype(np.float32)
        return self.sess.run(None, {self.input: feats})[1][0]

    def predict_batch(self, feats: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input: feats.astype(np.float32)})[1]


class CnnModel:
    """Small 1-D CNN exported to TensorFlow Lite (float32 or int8), run with LiteRT."""

    def __init__(self, path: Path, threads: int = 1):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:                                 # older runtime package name
            from tflite_runtime.interpreter import Interpreter
        self.interp = Interpreter(model_path=str(path), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def predict(self, window: np.ndarray) -> np.ndarray:
        x = F.cnn_input(window[None, :])
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        return self.interp.get_tensor(self.out["index"])[0]

    def predict_batch(self, x: np.ndarray, batch: int = 1) -> np.ndarray:
        outs = []
        for i in range(0, len(x), batch):
            chunk = x[i:i + batch]
            if chunk.shape[0] != self.inp["shape"][0]:
                self.interp.resize_tensor_input(self.inp["index"], chunk.shape)
                self.interp.allocate_tensors()
                self.inp = self.interp.get_input_details()[0]
            self.interp.set_tensor(self.inp["index"], chunk)
            self.interp.invoke()
            outs.append(self.interp.get_tensor(self.out["index"]).copy())
        return np.concatenate(outs)
