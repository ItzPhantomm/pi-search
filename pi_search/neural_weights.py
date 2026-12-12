"""
neural_weights.py — Compact ~150K-parameter trainable neural ranker for pi-SEARCH.

Architecture (~150,305 float32 parameters, ~587 KB raw / ~300 KB compressed .npz):
  - entity_emb      : (256, 128)  = 32,768   Canonical 256-concept embeddings
  - ngram_emb       : (440, 128)  = 56,320   Char 3-gram embeddings for open-world entities
  - rel_emb         : (16,  128)  =  2,048   Relation predicate embeddings
  - intent_emb      : (10,  128)  =  1,280   Query intent embeddings
  - W1, b1          : (384, 128) + (128,) = 49,280  Hidden layer 1 (LeakyReLU)
  - W2, b2          : (128, 64)  + (64,)  =  8,256  Hidden layer 2 (LeakyReLU)
  - W3, b3          : (64,  1)   + (1,)   =     65  Output logit -> Sigmoid
  - chan_op_weights : (48,  6)   =    288   Channel x operator attention weights
  ---------------------------------------------------------------------------
  Total trainable parameters      = 150,305 (~150K)

Trained via analytical backpropagation + Adam on:
  1) Verified offline facts + pi_16 hard negatives
  2) Accumulated query replay buffer (experiences from user queries)
  3) Live Wikipedia knowledge extraction triggered manually via `pi-search train`
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .lexicon import CONCEPT_BY_ID, RELATIONS, REL_TO_ID


_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_NN_C_SRC = _NATIVE_DIR / "pi_nn.c"
_NN_SO_PATH = _NATIVE_DIR / "libpi_nn.so"


_PROGRESS_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int32, ctypes.c_float, ctypes.c_float)


def _load_nn_lib() -> Optional[ctypes.CDLL]:
    if not _NN_SO_PATH.exists() and _NN_C_SRC.exists():
        try:
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", str(_NN_C_SRC), "-lm", "-o", str(_NN_SO_PATH)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None
    if not _NN_SO_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_NN_SO_PATH))
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_ip = ctypes.POINTER(ctypes.c_int32)
        lib.pi_nn_score_batch.argtypes = [
            ctypes.c_int32,
            c_fp, c_fp, c_fp, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
            c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
            c_fp,
        ]
        lib.pi_nn_score_batch.restype = ctypes.c_int
        lib.pi_nn_train.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            c_fp, c_ip, c_fp, c_fp, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
            c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
            c_fp, c_fp, c_fp, c_ip, _PROGRESS_CB_TYPE,
        ]
        lib.pi_nn_train.restype = ctypes.c_int
        lib.pi_nn_train_lm.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            c_ip, c_ip, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp,
            c_fp, c_fp,
        ]
        lib.pi_nn_train_lm.restype = ctypes.c_int
        lib.pi_nn_generate_text.argtypes = [
            c_ip, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp,
            ctypes.c_int32, ctypes.c_char_p,
        ]
        lib.pi_nn_generate_text.restype = ctypes.c_int
        lib.pi_nn_score_batch_brain.argtypes = [
            ctypes.c_int32,
            c_fp, c_fp, c_fp, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp, ctypes.c_float,
            c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
            c_fp,
        ]
        lib.pi_nn_score_batch_brain.restype = ctypes.c_int
        lib.pi_nn_plastic_adapt.argtypes = [
            ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            c_fp, c_fp, c_fp, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
            c_fp, c_fp, c_fp, c_fp, c_fp,
            c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip, c_ip,
            c_fp, c_fp,
        ]
        lib.pi_nn_plastic_adapt.restype = ctypes.c_int
        lib.pi_nn_request_stop.argtypes = []
        lib.pi_nn_request_stop.restype = None
        lib.pi_nn_clear_stop.argtypes = []
        lib.pi_nn_clear_stop.restype = None
        return lib
    except Exception:
        return None


_NN_LIB = _load_nn_lib()


def has_native_nn() -> bool:
    return _NN_LIB is not None


def request_stop() -> None:
    if _NN_LIB is not None:
        _NN_LIB.pi_nn_request_stop()


def clear_stop() -> None:
    if _NN_LIB is not None:
        _NN_LIB.pi_nn_clear_stop()


DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
DEFAULT_WEIGHTS_PATH = DEFAULT_WEIGHTS_DIR / "pi_model_700k.npz"
DEFAULT_REPLAY_PATH = DEFAULT_WEIGHTS_DIR / "replay_buffer.jsonl"

INTENT_TO_IDX: Dict[str, int] = {
    "LOCATION": 0,
    "CAPITAL": 1,
    "CREATOR": 2,
    "TIME": 3,
    "PROPERTY": 4,
    "DEFINITION": 5,
    "EXPLANATION": 6,
    "RELATION": 7,
    "GENERAL": 8,
    "OTHER": 9,
}


@dataclass
class TrainingSample:
    intent: str
    subject: str
    relation: str
    obj: str
    label: float  # 1.0 positive, 0.0 negative
    source: str = "replay"
    topic: str = "Offline KB"


@dataclass
class TopicImprovement:
    topic: str
    samples: int
    before_acc: float
    after_acc: float
    before_loss: float
    after_loss: float


@dataclass
class TrainingReport:
    total_params: int
    slow_params: int
    plastic_params: int
    samples_used: int
    positives: int
    negatives: int
    epochs: int
    initial_loss: float
    final_loss: float
    initial_acc: float
    final_acc: float
    elapsed_ms: float
    train_compute_ms: float
    native_c_accel: bool
    weights_path: str
    weights_size_kb: float
    lm_windows: int = 0
    lm_before_ppl: float = 0.0
    lm_after_ppl: float = 0.0
    epoch_losses: List[float] = field(default_factory=list)
    epoch_accs: List[float] = field(default_factory=list)
    wiki_topics_fetched: List[str] = field(default_factory=list)
    topic_improvements: List[TopicImprovement] = field(default_factory=list)
    mastery_pct: float = 0.0
    eta_sessions: int = 0


def _char_ngrams(text: str, num_buckets: int = 440) -> List[int]:
    s = f"^{text.lower()}$"
    if len(s) < 3:
        h = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")
        return [h % num_buckets]
    idxs = []
    for i in range(len(s) - 2):
        gram = s[i : i + 3].encode("utf-8")
        h = int.from_bytes(hashlib.blake2b(gram, digest_size=4).digest(), "little")
        idxs.append(h % num_buckets)
    return idxs


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class PiNeuralRanker:
    """
    ~700K-parameter brain (502,337 slow + 198,644 talking plastic = 700,981 params):
      - Slow Ranking Core : 479,393 params (N_NGRAM=1920 sparse + H1=384, H2=128)
      - English LM Head   :  22,944 params (LM_H=64)
      - Talking Plastic   : 198,644 params (P_DIM=212, k-WTA K_ACTIVE=48, 2-round talk)
      - Total             : 700,981 params (~700K)
    """

    D = 128
    H1 = 384
    H2 = 128
    P_DIM = 212
    P_TAG_H = 128
    N_ENT = 256
    N_NGRAM = 1920
    N_REL = 16
    N_INTENT = 10
    LM_VOCAB = 96
    LM_CHAR_D = 24
    LM_CTX = 4
    LM_H = 64

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        scale_emb = 0.08
        lm_in = self.LM_CTX * self.LM_CHAR_D + self.D  # 224
        self.params: Dict[str, np.ndarray] = {
            "entity_emb": (rng.standard_normal((self.N_ENT, self.D)) * scale_emb).astype(np.float32),
            "ngram_emb": (rng.standard_normal((self.N_NGRAM, self.D)) * scale_emb).astype(np.float32),
            "rel_emb": (rng.standard_normal((self.N_REL, self.D)) * scale_emb).astype(np.float32),
            "intent_emb": (rng.standard_normal((self.N_INTENT, self.D)) * scale_emb).astype(np.float32),
            "W1": (rng.standard_normal((3 * self.D, self.H1)) * np.sqrt(2.0 / (3 * self.D))).astype(np.float32),
            "b1": np.zeros(self.H1, dtype=np.float32),
            "W2": (rng.standard_normal((self.H1, self.H2)) * np.sqrt(2.0 / self.H1)).astype(np.float32),
            "b2": np.zeros(self.H2, dtype=np.float32),
            "W3": (rng.standard_normal((self.H2, 1)) * np.sqrt(2.0 / self.H2)).astype(np.float32),
            "b3": np.zeros(1, dtype=np.float32),
            "chan_op_weights": np.zeros((48, 6), dtype=np.float32),
            # English character LM head (22,944 params)
            "char_emb": (rng.standard_normal((self.LM_VOCAB, self.LM_CHAR_D)) * 0.08).astype(np.float32),
            "lm_W1": (rng.standard_normal((lm_in, self.LM_H)) * np.sqrt(2.0 / lm_in)).astype(np.float32),
            "lm_b1": np.zeros(self.LM_H, dtype=np.float32),
            "lm_W2": (rng.standard_normal((self.LM_H, self.LM_VOCAB)) * np.sqrt(2.0 / self.LM_H)).astype(np.float32),
            "lm_b2": np.zeros(self.LM_VOCAB, dtype=np.float32),
            # ~200K Talking Plastic Module (198,644 params: 212 neurons, k-WTA, 2-round talk)
            "hebb_W": (rng.standard_normal((3 * self.D, self.P_DIM)) * 0.04).astype(np.float32),
            "hebb_proj": (0.35 * np.eye(self.P_DIM, dtype=np.float32) + rng.standard_normal((self.P_DIM, self.P_DIM)).astype(np.float32) * 0.03),
            "neuro_mod": (rng.standard_normal((self.P_DIM, self.P_DIM)) * 0.04).astype(np.float32),
            "synaptic_tag": (rng.standard_normal((self.P_TAG_H, self.P_DIM)) * 0.04).astype(np.float32),
            "homeostasis": np.zeros(self.P_DIM, dtype=np.float32),
        }
        self.train_steps: int = 0
        self.plastic_adaptations: int = 0
        self.last_plastic_delta: float = 0.0
        self.last_loss: Optional[float] = None
        self.last_acc: Optional[float] = None

    _PLASTIC_KEYS = ("hebb_W", "hebb_proj", "neuro_mod", "synaptic_tag", "homeostasis")

    @property
    def plastic_params(self) -> int:
        return int(sum(self.params[k].size for k in self._PLASTIC_KEYS))

    @property
    def slow_params(self) -> int:
        return int(sum(v.size for k, v in self.params.items() if k not in self._PLASTIC_KEYS))

    @property
    def total_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def _encode_entity_vec(self, name: str) -> Tuple[np.ndarray, Optional[int], List[int]]:
        entry = CONCEPT_BY_ID.get(name)
        grams = _char_ngrams(name, self.N_NGRAM)
        g_vec = self.params["ngram_emb"][grams].mean(axis=0)
        if entry is not None:
            e_idx = entry.code
            vec = 0.65 * self.params["entity_emb"][e_idx] + 0.35 * g_vec
            return vec, e_idx, grams
        return g_vec, None, grams

    def _pack_csr_batch(
        self,
        intents: Sequence[str],
        subjects: Sequence[str],
        relations: Sequence[str],
        objs: Sequence[str],
    ):
        n = len(subjects)
        s_eid = np.empty(n, dtype=np.int32)
        o_eid = np.empty(n, dtype=np.int32)
        r_idx = np.empty(n, dtype=np.int32)
        in_idx = np.empty(n, dtype=np.int32)
        s_off = np.empty(n + 1, dtype=np.int32)
        o_off = np.empty(n + 1, dtype=np.int32)
        s_grams_list: List[int] = []
        o_grams_list: List[int] = []
        s_off[0] = 0
        o_off[0] = 0

        for i in range(n):
            se = CONCEPT_BY_ID.get(subjects[i])
            oe = CONCEPT_BY_ID.get(objs[i])
            s_eid[i] = se.code if se is not None else -1
            o_eid[i] = oe.code if oe is not None else -1
            r_idx[i] = REL_TO_ID.get(relations[i], 15)
            in_idx[i] = INTENT_TO_IDX.get(intents[i], 8)
            sg = _char_ngrams(subjects[i], self.N_NGRAM)
            og = _char_ngrams(objs[i], self.N_NGRAM)
            s_grams_list.extend(sg)
            o_grams_list.extend(og)
            s_off[i + 1] = len(s_grams_list)
            o_off[i + 1] = len(o_grams_list)

        s_grams = np.array(s_grams_list, dtype=np.int32)
        o_grams = np.array(o_grams_list, dtype=np.int32)
        return s_eid, s_grams, s_off, o_eid, o_grams, o_off, r_idx, in_idx

    def score_batch(
        self,
        intents: Sequence[str],
        subjects: Sequence[str],
        relations: Sequence[str],
        objs: Sequence[str],
    ) -> np.ndarray:
        """Fast vectorized inference (raw C99 native path when available, NumPy fallback)."""
        n = len(subjects)
        if n == 0:
            return np.empty(0, dtype=np.float32)

        p = self.params
        if _NN_LIB is not None:
            s_eid, s_grams, s_off, o_eid, o_grams, o_off, r_idx, in_idx = self._pack_csr_batch(
                intents, subjects, relations, objs
            )
            out_probs = np.empty(n, dtype=np.float32)
            c_fp = lambda arr: np.ascontiguousarray(arr, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            c_ip = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            rc = _NN_LIB.pi_nn_score_batch_brain(
                ctypes.c_int32(n),
                c_fp(p["entity_emb"]), c_fp(p["ngram_emb"]), c_fp(p["rel_emb"]), c_fp(p["intent_emb"]),
                c_fp(p["W1"]), c_fp(p["b1"]), c_fp(p["W2"]), c_fp(p["b2"]), c_fp(p["W3"]), c_fp(p["b3"]),
                c_fp(p["hebb_W"]), c_fp(p["hebb_proj"]), c_fp(p["neuro_mod"]), c_fp(p["synaptic_tag"]), c_fp(p["homeostasis"]),
                ctypes.c_float(0.45),
                c_ip(s_eid), c_ip(s_grams), c_ip(s_off),
                c_ip(o_eid), c_ip(o_grams), c_ip(o_off),
                c_ip(r_idx), c_ip(in_idx),
                out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc == 0:
                return out_probs

        X = np.empty((n, 3 * self.D), dtype=np.float32)
        for i in range(n):
            s_vec, _, _ = self._encode_entity_vec(subjects[i])
            o_vec, _, _ = self._encode_entity_vec(objs[i])
            r_idx = REL_TO_ID.get(relations[i], 15)
            in_idx = INTENT_TO_IDX.get(intents[i], 8)
            ctx_vec = p["rel_emb"][r_idx] + 0.5 * p["intent_emb"][in_idx]
            X[i, : self.D] = s_vec
            X[i, self.D : 2 * self.D] = ctx_vec
            X[i, 2 * self.D :] = o_vec

        z1 = X @ p["W1"] + p["b1"]
        h1 = np.where(z1 > 0, z1, 0.1 * z1)
        z2 = h1 @ p["W2"] + p["b2"]
        h2 = np.where(z2 > 0, z2, 0.1 * z2)
        logits = (h2 @ p["W3"] + p["b3"]).reshape(-1)
        return _sigmoid(logits)

    def train_on_samples(
        self,
        samples: Sequence[TrainingSample],
        epochs: int = 25,
        lr: float = 0.008,
        l2_reg: float = 1e-4,
        batch_size: int = 64,
        on_epoch: Optional[Callable[[int, float, float], None]] = None,
    ) -> Tuple[float, float, float, float, List[float], List[float]]:
        """Train all 150K weights with analytical backpropagation + Adam (C99 native path)."""
        if not samples:
            return 0.0, 0.0, 0.0, 0.0, [], []

        y_all = np.array([s.label for s in samples], dtype=np.float32)
        y_smooth = np.where(y_all >= 0.5, 0.95, 0.05).astype(np.float32)
        intents = [s.intent for s in samples]
        subjects = [s.subject for s in samples]
        relations = [s.relation for s in samples]
        objs = [s.obj for s in samples]

        init_probs = self.score_batch(intents, subjects, relations, objs)
        init_loss = float(
            -np.mean(y_smooth * np.log(np.clip(init_probs, 1e-6, 1.0)) + (1.0 - y_smooth) * np.log(np.clip(1.0 - init_probs, 1e-6, 1.0)))
        )
        init_acc = float(np.mean((init_probs >= 0.5) == (y_all >= 0.5)))

        p = self.params
        if _NN_LIB is not None:
            s_eid, s_grams, s_off, o_eid, o_grams, o_off, r_idx, in_idx = self._pack_csr_batch(
                intents, subjects, relations, objs
            )
            for k in ("entity_emb", "ngram_emb", "rel_emb", "intent_emb", "W1", "b1", "W2", "b2", "W3", "b3"):
                p[k] = np.ascontiguousarray(p[k], dtype=np.float32)
            ep_losses = np.empty(epochs, dtype=np.float32)
            ep_accs = np.empty(epochs, dtype=np.float32)
            c_steps = ctypes.c_int32(0)
            c_fp = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            c_ip = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            cb_c = (
                _PROGRESS_CB_TYPE(lambda ep, loss, acc: on_epoch(int(ep), float(loss), float(acc)))
                if on_epoch is not None
                else _PROGRESS_CB_TYPE()
            )
            rc = _NN_LIB.pi_nn_train(
                ctypes.c_int32(len(samples)),
                ctypes.c_int32(epochs),
                ctypes.c_int32(batch_size),
                ctypes.c_float(lr),
                ctypes.c_float(l2_reg),
                c_fp(p["entity_emb"]), ctypes.POINTER(ctypes.c_int32)(),
                c_fp(p["ngram_emb"]), c_fp(p["rel_emb"]), c_fp(p["intent_emb"]),
                c_fp(p["W1"]), c_fp(p["b1"]), c_fp(p["W2"]), c_fp(p["b2"]), c_fp(p["W3"]), c_fp(p["b3"]),
                c_ip(s_eid), c_ip(s_grams), c_ip(s_off),
                c_ip(o_eid), c_ip(o_grams), c_ip(o_off),
                c_ip(r_idx), c_ip(in_idx),
                c_fp(y_smooth),
                c_fp(ep_losses), c_fp(ep_accs), ctypes.byref(c_steps), cb_c,
            )
            if rc == 0:
                self.train_steps += int(c_steps.value)
                final_loss = float(ep_losses[-1])
                final_acc = float(ep_accs[-1])
                self.last_loss = final_loss
                self.last_acc = final_acc
                return init_loss, final_loss, init_acc, final_acc, ep_losses.tolist(), ep_accs.tolist()

        # Pure-NumPy fallback
        m_adam = {k: np.zeros_like(v) for k, v in p.items()}
        v_adam = {k: np.zeros_like(v) for k, v in p.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        rng = np.random.default_rng(123)
        n = len(samples)
        ep_losses_py: List[float] = []
        ep_accs_py: List[float] = []

        for ep_idx in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx_batch = perm[start : start + batch_size]
                bs = len(idx_batch)
                step += 1

                X = np.empty((bs, 3 * self.D), dtype=np.float32)
                s_meta = []
                o_meta = []
                r_idxs = np.empty(bs, dtype=np.int64)
                in_idxs = np.empty(bs, dtype=np.int64)
                yb = y_all[idx_batch]

                for bi, si in enumerate(idx_batch):
                    s_vec, s_eid, s_grams = self._encode_entity_vec(subjects[si])
                    o_vec, o_eid, o_grams = self._encode_entity_vec(objs[si])
                    r_idx = REL_TO_ID.get(relations[si], 15)
                    in_idx = INTENT_TO_IDX.get(intents[si], 8)
                    X[bi, : self.D] = s_vec
                    X[bi, self.D : 2 * self.D] = p["rel_emb"][r_idx] + 0.5 * p["intent_emb"][in_idx]
                    X[bi, 2 * self.D :] = o_vec
                    s_meta.append((s_eid, s_grams))
                    o_meta.append((o_eid, o_grams))
                    r_idxs[bi] = r_idx
                    in_idxs[bi] = in_idx

                # Forward
                z1 = X @ p["W1"] + p["b1"]
                h1 = np.where(z1 > 0, z1, 0.1 * z1)
                z2 = h1 @ p["W2"] + p["b2"]
                h2 = np.where(z2 > 0, z2, 0.1 * z2)
                logits = (h2 @ p["W3"] + p["b3"]).reshape(-1)
                probs = _sigmoid(logits)

                # Backward BCE + L2
                d_logits = ((probs - yb) / bs).reshape(-1, 1)
                g_W3 = h2.T @ d_logits + l2_reg * p["W3"]
                g_b3 = d_logits.sum(axis=0)

                d_h2 = d_logits @ p["W3"].T
                d_z2 = d_h2 * np.where(z2 > 0, 1.0, 0.1)
                g_W2 = h1.T @ d_z2 + l2_reg * p["W2"]
                g_b2 = d_z2.sum(axis=0)

                d_h1 = d_z2 @ p["W2"].T
                d_z1 = d_h1 * np.where(z1 > 0, 1.0, 0.1)
                g_W1 = X.T @ d_z1 + l2_reg * p["W1"]
                g_b1 = d_z1.sum(axis=0)

                d_X = d_z1 @ p["W1"].T

                # Scatter embedding gradients
                g_entity = np.zeros_like(p["entity_emb"])
                g_ngram = np.zeros_like(p["ngram_emb"])
                g_rel = np.zeros_like(p["rel_emb"])
                g_intent = np.zeros_like(p["intent_emb"])

                d_s = d_X[:, : self.D]
                d_ctx = d_X[:, self.D : 2 * self.D]
                d_o = d_X[:, 2 * self.D :]

                np.add.at(g_rel, r_idxs, d_ctx)
                np.add.at(g_intent, in_idxs, 0.5 * d_ctx)

                for bi in range(bs):
                    s_eid, s_grams = s_meta[bi]
                    if s_eid is not None:
                        g_entity[s_eid] += 0.65 * d_s[bi]
                        w_g = 0.35 / len(s_grams)
                    else:
                        w_g = 1.0 / len(s_grams)
                    np.add.at(g_ngram, s_grams, w_g * d_s[bi])

                    o_eid, o_grams = o_meta[bi]
                    if o_eid is not None:
                        g_entity[o_eid] += 0.65 * d_o[bi]
                        w_go = 0.35 / len(o_grams)
                    else:
                        w_go = 1.0 / len(o_grams)
                    np.add.at(g_ngram, o_grams, w_go * d_o[bi])

                grads = {
                    "W1": g_W1,
                    "b1": g_b1,
                    "W2": g_W2,
                    "b2": g_b2,
                    "W3": g_W3,
                    "b3": g_b3,
                    "entity_emb": g_entity + l2_reg * p["entity_emb"],
                    "ngram_emb": g_ngram + l2_reg * p["ngram_emb"],
                    "rel_emb": g_rel + l2_reg * p["rel_emb"],
                    "intent_emb": g_intent + l2_reg * p["intent_emb"],
                }

                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)
                for k, g in grads.items():
                    m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g
                    v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g * g)
                    m_hat = m_adam[k] / bc1
                    v_hat = v_adam[k] / bc2
                    p[k] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

            ep_probs = self.score_batch(intents, subjects, relations, objs)
            ep_loss = float(
                -np.mean(y_all * np.log(np.clip(ep_probs, 1e-6, 1.0)) + (1.0 - y_all) * np.log(np.clip(1.0 - ep_probs, 1e-6, 1.0)))
            )
            ep_acc = float(np.mean((ep_probs >= 0.5) == (y_all >= 0.5)))
            ep_losses_py.append(ep_loss)
            ep_accs_py.append(ep_acc)
            if on_epoch is not None:
                on_epoch(ep_idx + 1, ep_loss, ep_acc)

        self.train_steps += step
        final_loss = ep_losses_py[-1]
        final_acc = ep_accs_py[-1]
        self.last_loss = final_loss
        self.last_acc = final_acc
        return init_loss, final_loss, init_acc, final_acc, ep_losses_py, ep_accs_py

    def train_english_lm(
        self,
        corpus: Sequence[Tuple[str, str]],
        epochs: int = 25,
        lr: float = 0.01,
        batch_size: int = 64,
    ) -> Tuple[int, float, float]:
        """Train the 15.2K-param English character LM head on (subject, sentence) pairs."""
        if not corpus:
            return 0, 0.0, 0.0
        ctx_list: List[List[int]] = []
        tgt_list: List[int] = []
        cond_list: List[np.ndarray] = []

        for subj, text in corpus:
            clean = re.sub(r"\s+", " ", text).strip()
            if len(clean) < 6:
                continue
            cond_vec, _, _ = self._encode_entity_vec(subj)
            # Encode printable ASCII -> 0..94, EOS -> 95
            ids = [min(94, max(0, ord(ch) - 32)) for ch in clean if 32 <= ord(ch) < 127] + [95]
            padded = [0, 0, 0, 0] + ids
            for t_i in range(4, len(padded)):
                ctx_list.append(padded[t_i - 4 : t_i])
                tgt_list.append(padded[t_i])
                cond_list.append(cond_vec)

        if not ctx_list:
            return 0, 0.0, 0.0

        ctx_arr = np.array(ctx_list, dtype=np.int32)
        tgt_arr = np.array(tgt_list, dtype=np.int32)
        cond_arr = np.ascontiguousarray(np.stack(cond_list, axis=0), dtype=np.float32)
        n_win = len(tgt_arr)

        p = self.params
        if _NN_LIB is not None:
            for k in ("char_emb", "lm_W1", "lm_b1", "lm_W2", "lm_b2"):
                p[k] = np.ascontiguousarray(p[k], dtype=np.float32)
            init_l = ctypes.c_float(0.0)
            final_l = ctypes.c_float(0.0)
            c_fp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            c_ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            rc = _NN_LIB.pi_nn_train_lm(
                ctypes.c_int32(n_win),
                ctypes.c_int32(epochs),
                ctypes.c_int32(batch_size),
                ctypes.c_float(lr),
                c_ip(ctx_arr),
                c_ip(tgt_arr),
                c_fp(cond_arr),
                c_fp(p["char_emb"]),
                c_fp(p["lm_W1"]),
                c_fp(p["lm_b1"]),
                c_fp(p["lm_W2"]),
                c_fp(p["lm_b2"]),
                ctypes.byref(init_l),
                ctypes.byref(final_l),
            )
            if rc == 0:
                return n_win, float(np.exp(min(10.0, init_l.value))), float(np.exp(min(10.0, final_l.value)))

        return n_win, 96.0, 96.0

    def generate_english(self, subject: str, prompt: str = "", max_chars: int = 110) -> str:
        """Generate an English sentence from the 150K weights conditioned on `subject`."""
        cond_vec, _, _ = self._encode_entity_vec(subject)
        seed_str = prompt if prompt else ""
        tail = seed_str[-4:].rjust(4, " ")
        ctx4 = [min(94, max(0, ord(ch) - 32)) if 32 <= ord(ch) < 127 else 0 for ch in tail]
        p = self.params

        if _NN_LIB is not None:
            ctx_arr = np.array(ctx4, dtype=np.int32)
            cond_arr = np.ascontiguousarray(cond_vec, dtype=np.float32)
            out_buf = ctypes.create_string_buffer(max_chars + 1)
            c_fp = lambda a: np.ascontiguousarray(a, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = _NN_LIB.pi_nn_generate_text(
                ctx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                cond_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_fp(p["char_emb"]),
                c_fp(p["lm_W1"]),
                c_fp(p["lm_b1"]),
                c_fp(p["lm_W2"]),
                c_fp(p["lm_b2"]),
                ctypes.c_int32(max_chars),
                out_buf,
            )
            if rc >= 0:
                return (seed_str + out_buf.value.decode("ascii", errors="ignore")).strip()
        return seed_str.strip()

    def plastic_adapt(
        self,
        samples: Sequence[TrainingSample],
        eta_fast: float = 0.03,
        decay: float = 0.002,
    ) -> float:
        """
        Brain-like online three-factor Hebbian plasticity (< 1 ms in C99).
        Slightly adjusts the 90K plastic weights after learning or answering.
        """
        if not samples:
            return 0.0
        p = self.params
        if _NN_LIB is not None:
            s_eid, s_grams, s_off, o_eid, o_grams, o_off, r_idx, in_idx = self._pack_csr_batch(
                [s.intent for s in samples],
                [s.subject for s in samples],
                [s.relation for s in samples],
                [s.obj for s in samples],
            )
            for k in (
                "entity_emb", "ngram_emb", "rel_emb", "intent_emb",
                "W1", "b1", "W2", "b2", "W3", "b3",
                "hebb_W", "hebb_proj", "neuro_mod", "synaptic_tag", "homeostasis",
            ):
                p[k] = np.ascontiguousarray(p[k], dtype=np.float32)
            targets = np.array([s.label for s in samples], dtype=np.float32)
            out_delta = ctypes.c_float(0.0)
            c_fp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            c_ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            rc = _NN_LIB.pi_nn_plastic_adapt(
                ctypes.c_int32(len(samples)),
                ctypes.c_float(eta_fast),
                ctypes.c_float(decay),
                ctypes.c_float(0.45),
                c_fp(p["entity_emb"]), c_fp(p["ngram_emb"]), c_fp(p["rel_emb"]), c_fp(p["intent_emb"]),
                c_fp(p["W1"]), c_fp(p["b1"]), c_fp(p["W2"]), c_fp(p["b2"]), c_fp(p["W3"]), c_fp(p["b3"]),
                c_fp(p["hebb_W"]), c_fp(p["hebb_proj"]), c_fp(p["neuro_mod"]), c_fp(p["synaptic_tag"]), c_fp(p["homeostasis"]),
                c_ip(s_eid), c_ip(s_grams), c_ip(s_off),
                c_ip(o_eid), c_ip(o_grams), c_ip(o_off),
                c_ip(r_idx), c_ip(in_idx),
                c_fp(targets),
                ctypes.byref(out_delta),
            )
            if rc == 0:
                self.plastic_adaptations += 1
                self.last_plastic_delta = float(out_delta.value)
                return self.last_plastic_delta
        return 0.0

    def save(self, path: Path = DEFAULT_WEIGHTS_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = np.array(
            [
                self.train_steps,
                self.last_loss or -1.0,
                self.last_acc or -1.0,
                self.plastic_adaptations,
                self.last_plastic_delta,
            ],
            dtype=np.float64,
        )
        np.savez_compressed(path, meta=meta, **self.params)
        return path

    @classmethod
    def load_or_init(cls, path: Path = DEFAULT_WEIGHTS_PATH) -> "PiNeuralRanker":
        model = cls()
        if path.exists():
            try:
                data = np.load(path)
                for k in list(model.params.keys()):
                    if k in data and data[k].shape == model.params[k].shape:
                        model.params[k] = data[k].astype(np.float32)
                if "meta" in data and len(data["meta"]) >= 3:
                    model.train_steps = int(data["meta"][0])
                    if data["meta"][1] >= 0:
                        model.last_loss = float(data["meta"][1])
                    if data["meta"][2] >= 0:
                        model.last_acc = float(data["meta"][2])
                    if len(data["meta"]) >= 5:
                        model.plastic_adaptations = int(data["meta"][3])
                        model.last_plastic_delta = float(data["meta"][4])
            except Exception:
                pass
        return model


def append_replay_samples(samples: Sequence[TrainingSample], path: Path = DEFAULT_REPLAY_PATH) -> None:
    if not samples:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for s in samples:
            fh.write(
                json.dumps(
                    {
                        "intent": s.intent,
                        "subject": s.subject,
                        "relation": s.relation,
                        "obj": s.obj,
                        "label": s.label,
                        "source": s.source,
                    }
                )
                + "\n"
            )


def load_replay_samples(path: Path = DEFAULT_REPLAY_PATH, limit: int = 4000) -> List[TrainingSample]:
    if not path.exists():
        return []
    out: List[TrainingSample] = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                out.append(
                    TrainingSample(
                        intent=d["intent"],
                        subject=d["subject"],
                        relation=d["relation"],
                        obj=d["obj"],
                        label=float(d["label"]),
                        source=d.get("source", "replay"),
                    )
                )
    except Exception:
        return []
    return out[-limit:]


def _normalize_topic_candidates(raw_topic: str) -> List[str]:
    """Normalize a user topic like 'What are Fishes' into clean Wikipedia search candidates."""
    t = raw_topic.strip().rstrip("?!.").strip()
    t = re.sub(
        r"^(?:what|who|where|when|why|how)\s+(?:is|are|was|were|does|do|did)\s+(?:a|an|the\s+)?",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"^(?:define|explain|tell\s+me\s+about)\s+", "", t, flags=re.IGNORECASE).strip()
    cands: List[str] = []
    if t:
        cands.append(t)
        low = t.lower()
        if low.endswith(("ches", "shes", "sses", "xes", "zes")) and len(t) > 4:
            cands.append(t[:-2])
        elif low.endswith("ies") and len(t) > 4:
            cands.append(t[:-3] + "y")
        elif low.endswith("s") and not low.endswith("ss") and len(t) > 3:
            cands.append(t[:-1])
    if raw_topic.strip() and raw_topic.strip() not in cands:
        cands.append(raw_topic.strip())
    return cands


def _clean_lm_sentence(text: str) -> str:
    """Sanitize a prose sentence so the char LM learns clean English without numeric/wiki clutter."""
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)
    s = re.sub(r"\d+(?:[.,:/-]\d+)*", " ", s)
    s = re.sub(r"[^A-Za-z ,.'-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s and not s.endswith("."):
        s += "."
    return s


def build_training_dataset(
    topics: Sequence[str] = (),
    use_wiki: bool = True,
    replay_path: Path = DEFAULT_REPLAY_PATH,
) -> Tuple[List[TrainingSample], List[str], List[Tuple[str, str]]]:
    """
    Build a balanced training dataset + English LM corpus from:
      1. Offline authoritative facts + cross-intent alignment + hard negatives
      2. Accumulated query replay buffer (from previous user queries)
      3. Live Wikipedia topic summaries (when use_wiki=True and topics provided)
    """
    from .query import QueryParser
    from .verifier import _AUTHORITATIVE_FACTS, IndependentVerifier

    samples: List[TrainingSample] = []
    lm_corpus: List[Tuple[str, str]] = []
    rng = np.random.default_rng(7)
    all_concept_ids = list(CONCEPT_BY_ID.keys())

    rel_to_intent = {
        "LOCATED_IN": "LOCATION",
        "BORDERS": "LOCATION",
        "PART_OF": "LOCATION",
        "CAPITAL_OF": "CAPITAL",
        "CREATED_BY": "CREATOR",
        "AUTHOR_OF": "CREATOR",
        "DISCOVERED_BY": "CREATOR",
        "OCCURRED_IN": "TIME",
        "HAS_PROPERTY": "PROPERTY",
        "DEFINED_AS": "DEFINITION",
        "COMPOSED_OF": "DEFINITION",
        "KNOWN_FOR": "DEFINITION",
        "CAUSED_BY": "EXPLANATION",
    }

    # Build English LM sentences from KB facts grouped by subject
    kb_by_subj: Dict[str, List[Tuple[str, str]]] = {}
    for subj, rel, _obj, obj_label, _src in _AUTHORITATIVE_FACTS:
        kb_by_subj.setdefault(subj, []).append((rel, obj_label))

    for subj, pairs in kb_by_subj.items():
        disp = CONCEPT_BY_ID[subj].label if subj in CONCEPT_BY_ID else subj
        parts = []
        for rel, olbl in pairs[:3]:
            if rel == "CAPITAL_OF":
                parts.append(f"is the capital of {olbl}")
            elif rel == "LOCATED_IN":
                parts.append(f"is located in {olbl}")
            elif rel == "BORDERS":
                parts.append(f"borders {olbl}")
            elif rel == "CREATED_BY":
                parts.append(f"was created by {olbl}")
            elif rel == "AUTHOR_OF":
                parts.append(f"was written by {olbl}")
            elif rel == "KNOWN_FOR":
                parts.append(f"is known for {olbl}")
            elif rel == "DEFINED_AS":
                parts.append(f"is {olbl}")
            elif rel == "HAS_PROPERTY":
                parts.append(f"has {olbl}")
        if parts:
            lm_corpus.append((subj, f"{disp} " + " and ".join(parts) + "."))

    kb_fact_set = {(subj, rel, obj) for subj, rel, obj, _lbl, _src in _AUTHORITATIVE_FACTS}
    unseen_distractors = [
        "Fishes", "Lions", "Ocean", "Tiger", "Tree", "Water", "Music", "Planet", "River", "Desert", "Star", "Flower"
    ]
    subj_pool = all_concept_ids + unseen_distractors

    for subj, rel, obj, _lbl, _src in _AUTHORITATIVE_FACTS:
        intent = rel_to_intent.get(rel, "GENERAL")
        topic_name = CONCEPT_BY_ID[subj].label if subj in CONCEPT_BY_ID else subj
        # Train positive across primary intent + DEFINITION + LOCATION + GENERAL so cross-intent queries work
        for pos_intent in {intent, "DEFINITION", "LOCATION", "GENERAL"}:
            samples.append(
                TrainingSample(intent=pos_intent, subject=subj, relation=rel, obj=obj, label=1.0, source="kb", topic=topic_name)
            )
        # Generate hard negative distractors per positive fact (object, relation, AND subject perturbations)
        for _ in range(3):
            bad_obj = all_concept_ids[int(rng.integers(0, len(all_concept_ids)))]
            if bad_obj != obj and (subj, rel, bad_obj) not in kb_fact_set:
                samples.append(
                    TrainingSample(intent=intent, subject=subj, relation=rel, obj=bad_obj, label=0.0, source="kb_neg", topic=topic_name)
                )
            bad_rel = RELATIONS[int(rng.integers(0, len(RELATIONS)))]
            if bad_rel != rel and (subj, bad_rel, obj) not in kb_fact_set:
                samples.append(
                    TrainingSample(intent=intent, subject=subj, relation=bad_rel, obj=obj, label=0.0, source="kb_neg", topic=topic_name)
                )
        for _ in range(2):
            bad_subj = subj_pool[int(rng.integers(0, len(subj_pool)))]
            if bad_subj != subj and (bad_subj, rel, obj) not in kb_fact_set:
                samples.append(
                    TrainingSample(intent=intent, subject=bad_subj, relation=rel, obj=obj, label=0.0, source="kb_subj_neg", topic=topic_name)
                )

    # 2. Replay buffer from user queries
    replay = load_replay_samples(replay_path)
    samples.extend(replay)

    # 3. Live Wikipedia extraction for manually requested training topics
    fetched_topics: List[str] = []
    if use_wiki and topics:
        parser = QueryParser()
        for raw_topic in topics:
            wiki = None
            resolved_topic = raw_topic.strip()
            for cand in _normalize_topic_candidates(raw_topic):
                wiki = IndependentVerifier._fetch_wikipedia_summary(cand)
                if wiki is not None:
                    resolved_topic = cand
                    break
            if wiki is None:
                continue
            extract, _url = wiki
            fetched_topics.append(resolved_topic)
            sq = parser.parse(f"What is {resolved_topic}?")
            first_sent = _clean_lm_sentence(re.split(r"(?<=[.!?])\s+", extract.strip())[0][:140])
            if len(first_sent) >= 16:
                lm_corpus.append((sq.entity, first_sent))
            low = extract.lower()
            wiki_pos_count = 0
            for cid, entry in CONCEPT_BY_ID.items():
                if len(entry.label) < 3 or cid == sq.entity:
                    continue
                obj_pat = re.escape(entry.label.lower())
                matched_rel: Optional[str] = None
                if re.search(rf"capital(?:\s+and\s+largest\s+city)?\s+of\s+(?:the\s+)?{obj_pat}\b", low):
                    matched_rel = "CAPITAL_OF"
                elif re.search(rf"(?:located|situated|born|based|found|live|native)\s+(?:in|on|at|to)\s+(?:the\s+)?{obj_pat}\b", low):
                    matched_rel = "LOCATED_IN"
                elif re.search(rf"\b(?:is|are|was|were)\s+(?:a|an|the)\s+(?:[a-z\-]+\s+){{0,4}}{obj_pat}\b", low):
                    matched_rel = "DEFINED_AS"
                elif re.search(rf"\b(?:ceo|founder|shareholder|creator|known|famous|notable)\s+(?:of|for)\s+(?:[a-z0-9\s,&]+?\s+)?{obj_pat}\b", low):
                    matched_rel = "KNOWN_FOR"
                if matched_rel is not None:
                    wiki_pos_count += 1
                    for pos_intent in ("DEFINITION", "LOCATION", "GENERAL"):
                        samples.append(
                            TrainingSample(
                                intent=pos_intent,
                                subject=sq.entity,
                                relation=matched_rel,
                                obj=cid,
                                label=1.0,
                                source="wiki",
                                topic=resolved_topic,
                            )
                        )
                    for _ in range(2):
                        neg_obj = all_concept_ids[int(rng.integers(0, len(all_concept_ids)))]
                        if neg_obj != cid:
                            samples.append(
                                TrainingSample(
                                    intent="DEFINITION",
                                    subject=sq.entity,
                                    relation=matched_rel,
                                    obj=neg_obj,
                                    label=0.0,
                                    source="wiki_neg",
                                    topic=resolved_topic,
                                )
                            )
            # If Wikipedia topic had no CONCEPT_BY_ID overlap, extract direct predicate phrases
            if wiki_pos_count == 0:
                m_def = re.search(r"\b(?:is|are)\s+(?:an?|the)\s+([a-z][a-z\s-]{3,35}?)(?:[.,;]| that | which | with )", low)
                if m_def:
                    phrase = m_def.group(1).strip().title()
                    for pos_intent in ("DEFINITION", "GENERAL"):
                        samples.append(
                            TrainingSample(
                                intent=pos_intent,
                                subject=sq.entity,
                                relation="DEFINED_AS",
                                obj=phrase,
                                label=1.0,
                                source="wiki",
                                topic=resolved_topic,
                            )
                        )
                    for _ in range(2):
                        neg_obj = all_concept_ids[int(rng.integers(0, len(all_concept_ids)))]
                        samples.append(
                            TrainingSample(
                                intent="DEFINITION",
                                subject=sq.entity,
                                relation="LOCATED_IN",
                                obj=neg_obj,
                                label=0.0,
                                source="wiki_neg",
                                topic=resolved_topic,
                            )
                        )

    return samples, fetched_topics, lm_corpus


def _eval_by_topic(
    model: PiNeuralRanker,
    samples: Sequence[TrainingSample],
    topic_names: Sequence[str],
) -> Dict[str, Tuple[int, float, float]]:
    if not samples:
        return {}
    probs = model.score_batch(
        [s.intent for s in samples],
        [s.subject for s in samples],
        [s.relation for s in samples],
        [s.obj for s in samples],
    )
    grouped: Dict[str, List[int]] = {}
    for idx, s in enumerate(samples):
        key = s.topic if s.topic in topic_names else "Offline KB"
        grouped.setdefault(key, []).append(idx)

    out: Dict[str, Tuple[int, float, float]] = {}
    for k, idxs in grouped.items():
        ys = np.array([samples[i].label for i in idxs], dtype=np.float32)
        ps = np.clip(probs[idxs], 1e-6, 1.0 - 1e-6)
        loss = float(-np.mean(ys * np.log(ps) + (1.0 - ys) * np.log(1.0 - ps)))
        acc = float(np.mean((probs[idxs] >= 0.5) == (ys >= 0.5)))
        out[k] = (len(idxs), acc, loss)
    return out


def run_training(
    topics: Sequence[str] = (),
    epochs: int = 35,
    lr: float = 0.008,
    use_wiki: bool = True,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    on_epoch: Optional[Callable[[int, float, float], None]] = None,
) -> TrainingReport:
    t0 = time.perf_counter()
    clear_stop()
    model = PiNeuralRanker.load_or_init(weights_path)
    samples, fetched_topics, lm_corpus = build_training_dataset(
        topics=topics, use_wiki=use_wiki, replay_path=replay_path
    )
    tracked_topics = list(fetched_topics) + ["Albert Einstein", "Washington, D.C.", "Delhi"]
    before_topics = _eval_by_topic(model, samples, tracked_topics)

    t_train = time.perf_counter()
    init_loss, final_loss, init_acc, final_acc, ep_losses, ep_accs = model.train_on_samples(
        samples, epochs=epochs, lr=lr, batch_size=128, on_epoch=on_epoch
    )
    # Consolidate 200K talking plastic neurons with the 500K slow weights
    model.plastic_adapt(samples, eta_fast=0.015, decay=0.001)
    lm_wins, lm_before_ppl, lm_after_ppl = model.train_english_lm(
        lm_corpus, epochs=min(14, max(8, epochs)), lr=0.014, batch_size=128
    )
    train_ms = (time.perf_counter() - t_train) * 1000.0

    after_topics = _eval_by_topic(model, samples, tracked_topics)
    topic_imps: List[TopicImprovement] = []
    for k, (cnt, b_acc, b_loss) in before_topics.items():
        _, a_acc, a_loss = after_topics.get(k, (cnt, b_acc, b_loss))
        topic_imps.append(
            TopicImprovement(
                topic=k,
                samples=cnt,
                before_acc=b_acc,
                after_acc=a_acc,
                before_loss=b_loss,
                after_loss=a_loss,
            )
        )
    topic_imps.sort(key=lambda ti: (ti.after_acc - ti.before_acc, ti.before_loss - ti.after_loss), reverse=True)

    saved_path = model.save(weights_path)
    size_kb = saved_path.stat().st_size / 1024.0 if saved_path.exists() else 0.0
    pos_cnt = sum(1 for s in samples if s.label >= 0.5)
    neg_cnt = len(samples) - pos_cnt
    mastered_cnt = sum(1 for ti in topic_imps if ti.after_acc >= 0.98 and ti.after_loss <= 0.25)
    mastery_pct = (mastered_cnt / max(1, len(topic_imps))) * 100.0
    if final_acc >= 0.99 and final_loss <= 0.23 and mastered_cnt == len(topic_imps):
        eta_sessions = 0
    else:
        gain = max(0.03, init_loss - final_loss)
        eta_sessions = max(1, min(12, math.ceil(max(0.0, final_loss - 0.22) / gain)))
    return TrainingReport(
        total_params=model.total_params,
        slow_params=model.slow_params,
        plastic_params=model.plastic_params,
        samples_used=len(samples),
        positives=pos_cnt,
        negatives=neg_cnt,
        epochs=epochs,
        initial_loss=init_loss,
        final_loss=final_loss,
        initial_acc=init_acc,
        final_acc=final_acc,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        train_compute_ms=train_ms,
        native_c_accel=has_native_nn(),
        weights_path=str(weights_path),
        weights_size_kb=size_kb,
        lm_windows=lm_wins,
        lm_before_ppl=lm_before_ppl,
        lm_after_ppl=lm_after_ppl,
        epoch_losses=ep_losses,
        epoch_accs=ep_accs,
        wiki_topics_fetched=fetched_topics,
        topic_improvements=topic_imps,
        mastery_pct=mastery_pct,
        eta_sessions=eta_sessions,
    )


CURRICULUM_TOPICS: Tuple[str, ...] = (
    "Fish",
    "Lion",
    "Albert Einstein",
    "Washington, D.C.",
    "Delhi",
    "Solar System",
    "DNA",
    "Quantum mechanics",
    "Photosynthesis",
    "Mount Everest",
    "Pacific Ocean",
    "Marie Curie",
    "Nikola Tesla",
    "Black hole",
    "Oxygen",
    "Volcano",
    "Human brain",
    "Python (programming language)",
)


@dataclass
class AutoTrainProbe:
    topic: str
    neural_text: str
    true_check: Tuple[str, str, str, float]
    false_check: Tuple[str, str, str, float]
    verdict: str = "UNVERIFIED"
    verdict_detail: str = ""


def _verify_probe_output(topic: str, text: str, use_wiki: bool) -> Tuple[str, str, Tuple[str, str, str]]:
    """Verify generated LM text & pick a real ground-truth triple for `topic`."""
    from .query import QueryParser
    from .verifier import _AUTHORITATIVE_FACTS, IndependentVerifier

    sq = QueryParser().parse(f"What is {topic}?")
    subj_id = sq.entity
    kb_objs: List[Tuple[str, str, str, str]] = []
    for s, r, o, o_lbl, _src in _AUTHORITATIVE_FACTS:
        if s == subj_id or topic.lower() in (CONCEPT_BY_ID[s].label.lower() if s in CONCEPT_BY_ID else s.lower()):
            kb_objs.append((s, r, o, o_lbl))

    true_triple = kb_objs[0] if kb_objs else (subj_id, "DEFINED_AS", subj_id, topic)

    ref_corpus = " ".join(o_lbl.lower() for _, _, _, o_lbl in kb_objs)
    if use_wiki:
        wiki = IndependentVerifier._fetch_wikipedia_summary(topic)
        if wiki is not None:
            ref_corpus += " " + wiki[0].lower()

    low_text = text.lower()
    # Check if any known KB entity in `text` (other than the topic itself) is supported or contradicted
    mentioned_labels = [
        e.label for e in CONCEPT_BY_ID.values()
        if len(e.label) >= 4 and e.label.lower() in low_text and e.label.lower() not in topic.lower()
    ]
    if not ref_corpus.strip():
        return "UNVERIFIED", "no reference source available", true_triple

    supported = [lbl for lbl in mentioned_labels if lbl.lower() in ref_corpus]
    unsupported = [lbl for lbl in mentioned_labels if lbl.lower() not in ref_corpus]

    if supported and not unsupported:
        return "VERIFIED", f"matches {', '.join(supported[:2])}", true_triple
    if supported and unsupported:
        return "PARTIAL", f"ok={supported[0]}; drift={unsupported[0]}", true_triple
    if unsupported:
        return "LM DRIFT", f"15K LM blended '{unsupported[0]}' (ranker unaffected)", true_triple
    return "PARTIAL", "prose generated without contradicting KB", true_triple


def find_loophole_topics(
    model: PiNeuralRanker,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    limit: int = 3,
) -> List[str]:
    """Identify weak spots: uncertain replay predictions or lowest-accuracy KB topics."""
    loopholes: List[str] = []
    seen = set()

    replay = load_replay_samples(replay_path, limit=500)
    if replay:
        probs = model.score_batch(
            [s.intent for s in replay],
            [s.subject for s in replay],
            [s.relation for s in replay],
            [s.obj for s in replay],
        )
        scored = []
        for s, p in zip(replay, probs):
            err = abs(float(p) - float(s.label))
            if err >= 0.20 or (0.25 <= float(p) <= 0.75):
                scored.append((err, s.topic or s.subject))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _err, name in scored:
            clean = name.strip()
            if clean and clean != "Offline KB" and clean not in seen:
                seen.add(clean)
                loopholes.append(clean)
            if len(loopholes) >= limit:
                return loopholes

    kb_samples, _, _ = build_training_dataset(topics=(), use_wiki=False, replay_path=replay_path)
    topic_stats = _eval_by_topic(model, kb_samples, [])
    weakest = sorted(topic_stats.items(), key=lambda kv: (kv[1][1], -kv[1][2]))
    for name, (_cnt, acc, loss) in weakest:
        if name != "Offline KB" and (acc < 0.99 or loss > 0.05) and name not in seen:
            seen.add(name)
            loopholes.append(name)
        if len(loopholes) >= limit:
            break
    return loopholes


def run_auto_train(
    cycles: int = 0,
    epochs_per_cycle: int = 18,
    topics_per_cycle: int = 2,
    use_wiki: bool = True,
    seed_topics: Sequence[str] = (),
    interval_sec: float = 0.5,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    on_epoch: Optional[Callable[[int, float, float], None]] = None,
    on_cycle: Optional[
        Callable[[int, List[str], List[str], TrainingReport, List[AutoTrainProbe]], None]
    ] = None,
) -> List[TrainingReport]:
    """
    Continuously train the neural brain across rotating topics AND detected loopholes,
    probing live outputs after each cycle. cycles=0 runs until KeyboardInterrupt.
    """
    pool = list(seed_topics) if seed_topics else list(CURRICULUM_TOPICS)
    reports: List[TrainingReport] = []
    covered_topics = set()
    cursor = 0
    cycle_idx = 0
    stop_flag = False
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_sigint(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True
        request_stop()
        raise KeyboardInterrupt()

    clear_stop()
    try:
        signal.signal(signal.SIGINT, _handle_sigint)
    except Exception:
        pass

    try:
        while not stop_flag and (cycles <= 0 or cycle_idx < cycles):
            cycle_idx += 1
            model = PiNeuralRanker.load_or_init(weights_path)
            loopholes = find_loophole_topics(model, replay_path=replay_path, limit=2)

            fresh: List[str] = []
            for _ in range(max(1, topics_per_cycle)):
                if pool:
                    fresh.append(pool[cursor % len(pool)])
                    cursor += 1

            batch_topics: List[str] = []
            for t in loopholes + fresh:
                if t not in batch_topics:
                    batch_topics.append(t)

            rep = run_training(
                topics=batch_topics,
                epochs=epochs_per_cycle,
                use_wiki=use_wiki,
                weights_path=weights_path,
                replay_path=replay_path,
                on_epoch=on_epoch,
            )
            if stop_flag:
                break

            for t in fresh:
                covered_topics.add(t)
            remaining_curr = max(0, len(pool) - len(covered_topics))
            curr_eta = (
                math.ceil(remaining_curr / max(1, topics_per_cycle))
                if remaining_curr > 0
                else (0 if rep.final_acc >= 0.99 and rep.final_loss <= 0.23 else 1)
            )
            rep.mastery_pct = (len(covered_topics) / max(1, len(pool))) * 100.0
            rep.eta_sessions = curr_eta
            reports.append(rep)

            # Live probe on freshly trained model
            trained_model = PiNeuralRanker.load_or_init(weights_path)
            probe_topics = batch_topics[:2]
            probes: List[AutoTrainProbe] = []
            for pt in probe_topics:
                if stop_flag:
                    break
                text = trained_model.generate_english(pt, prompt=f"{pt} ", max_chars=78)
                verdict, v_detail, (t_subj, t_rel, t_obj_id, t_obj_lbl) = _verify_probe_output(pt, text, use_wiki=use_wiki)
                p_true = float(
                    trained_model.score_batch(["DEFINITION"], [t_subj], [t_rel], [t_obj_id])[0]
                )
                p_false = float(
                    trained_model.score_batch(["LOCATION"], [pt], ["LOCATED_IN"], ["Milky Way"])[0]
                )
                probes.append(
                    AutoTrainProbe(
                        topic=pt,
                        neural_text=text,
                        true_check=(t_subj, t_rel, t_obj_lbl, p_true),
                        false_check=(pt, "LOCATED_IN", "Milky Way", p_false),
                        verdict=verdict,
                        verdict_detail=v_detail,
                    )
                )

            if stop_flag:
                break
            if on_cycle is not None:
                on_cycle(cycle_idx, batch_topics, loopholes, rep, probes)

            if not stop_flag and (cycles <= 0 or cycle_idx < cycles) and interval_sec > 0:
                time.sleep(interval_sec)
    except KeyboardInterrupt:
        request_stop()
    finally:
        clear_stop()
        try:
            signal.signal(signal.SIGINT, prev_sigint)
        except Exception:
            pass

    return reports
