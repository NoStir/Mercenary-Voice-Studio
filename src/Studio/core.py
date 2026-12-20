"""Local CPU runtime shared by the offline studio and profile trainer."""
from pathlib import Path
import os
import sys
import ctypes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = HERE / "model"
PROFILES = HERE / "profiles"
RATE = 24000
START = 6561
STOP = 6562
SILENCE = 4299
sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,str(HERE/"runtime"))
if sys.platform=="win32":
    # Only lower the priority of the current Python process.
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

def session(file, threads=2):
    options=ort.SessionOptions()
    options.intra_op_num_threads=max(1,min(4,threads))
    options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    for k in ("inter","intra"):
        options.add_session_config_entry(f"session.{k}_op.allow_spinning","0")
    options.log_severity_level=3
    return ort.InferenceSession(str(file),options,providers=["CPUExecutionProvider"])

def graph(name, threads=2):
    # On this AVX2 machine the stock block-8 LM graph takes the slow fallback.
    # Only the language graph selects the ORT INT8 CPU kernel. Same weight data.
    suffix = "_quantized_cpu.onnx" if name=="language_model" else "_quantized.onnx"
    return session(MODEL/"onnx"/(name+suffix), threads)

def tokenizer():
    return Tokenizer.from_file(str(MODEL/"tokenizer.json")).compile()

def unit(x,axis=-1):
    return x / np.maximum(np.linalg.norm(x,axis=axis,keepdims=True),1e-8)

def encode(encoder,x):
    if x.ndim!=1 or not (RATE*.48 <= len(x) <= RATE*11) or not np.isfinite(x).all():
        raise ValueError("Expected 0.48–11 seconds of mono speech at 24 kHz.")
    features,tokens,vector,mel=encoder.run(None,{"audio_values":x[None].astype("float32")})
    if tokens.max()>=START or vector.shape!=(1,192) or mel.shape[2]!=80 or not all(np.isfinite(a).all() for a in (features,vector,mel)):
        raise RuntimeError("Invalid speech conditioning from the encoder.")
    # The acoustic decoder aligns two mel frames per token.
    n=min(tokens.shape[1],mel.shape[1]//2)
    return {"features":features,"tokens":tokens[:,:n],"vector":vector,
            "mel":mel[:,:2*n]}
