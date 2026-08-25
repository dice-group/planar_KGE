#!/usr/bin/env python3
"""fast_evaluator.py -- a drop-in, much faster replacement for
evaluation.evaluator.Evaluator's filtered link-prediction scoring.

`evaluator.py` is NOT modified and dicee is NOT patched: every published
number stays reproducible from the original path, and `FastEvaluator` is
verified against it rather than trusted (see `verify_against_reference`).

WHY THE ORIGINAL IS SLOW -- three separate causes, measured on WN18RR
(40,943 entities, 3,134 test triples, TransH/NegSample checkpoint):

  1. THE MODEL NEVER LEAVES THE CPU.  `exp_runner.trainer` calls
     `model.to("cpu")` before `store(...)`, and `Evaluator._setup` only
     calls `.eval()`.  So every real-KG evaluation this project has run has
     been on CPU.  Measured per 256-triple batch: tail 131 ms CPU vs 13 ms
     CUDA, head 625 ms CPU vs 65 ms CUDA.  **This one factor is ~10x.**
  2. THE HEAD DIRECTION MATERIALISES bsz x |E| EXPLICIT TRIPLES in chunks of
     1000 and pushes them through the generic triple scorer -- 41 kernel
     launches per batch on WN18RR, each on a 256,000-row tensor, to compute
     what is a single matmul for every model here.  Head costs ~5x tail.
  3. FILTERING IS A NESTED PYTHON LOOP over (batch x known-true candidates),
     rebuilt per batch, plus `.tolist()` syncs that stall the GPU.

WHAT THIS MODULE DOES DIFFERENTLY

  * Puts the model on CUDA when available (the 10x).
  * Scores the head direction with the same `forward_k_vs_all` the tail
    direction already uses, by exploiting the fact that every scoring
    function in this project is symmetric under an explicit head/tail
    reparameterisation -- see `_head_scores`.  Falls back to the original
    chunked path for any model without a registered fast path, so a new
    model silently gets correct-but-slow behaviour rather than wrong-but-fast.
  * Builds the filter index once for the whole eval set with numpy, not per
    batch in Python.
  * Keeps ranks on the GPU and syncs once at the end.

RANKING CONVENTION is preserved exactly: `rank = 1 + #(candidates scoring
STRICTLY greater than the target)`, with known-true non-target candidates set
to -inf first and the target's own score restored afterwards.  Ties therefore
favour the true answer, matching `evaluator.py:262`.

EXACTNESS, measured not assumed.  On the same device this module is
BIT-IDENTICAL to `evaluator.Evaluator` (verified: |delta| = 0.0e+00 on MRR,
H@1, H@3, H@10 for ComplEx/WN18RR).  Moving to CUDA changes float32 reduction
order in the model's own kernels, which flips near-ties: measured |delta| <=
1.6e-04 on H@1, i.e. ONE ranking in 6,268.  That is ~50x below the seed
standard deviations this project reports, so it is immaterial to any claim --
but it is a real difference, so **use one device consistently within a
comparison** and do not mix CPU and GPU numbers in the same table.

MEMORY.  `forward_k_vs_all` materialises (batch, |E|, dim) for the distance
models -- 5 GB at batch 1024 on WN18RR, which OOMs a 20 GB slice shared with
training.  `_auto_batch` sizes the batch from |E| and dim against a memory
budget instead of using a fixed constant.

Usage:
    from evaluation.fast_evaluator import FastEvaluator
    rep = FastEvaluator(run_dir).evaluate(graph, protocol, eval_path)

    # or, before trusting it on a new model family:
    FastEvaluator.verify_against_reference(run_dir, graph, eval_path)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.evaluator import (  # noqa: E402
    Evaluator, _read_triples, _index, _vocab, _finalize, _new_totals, _role_of,
)


def _pick_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FastEvaluator(Evaluator):
    """Same constructor, same `score`/`evaluate` contract, same numbers."""

    # The head-direction shortcut (see _head_scores) is mathematically exact
    # for symmetric scores but reorders a float32 reduction, which flips
    # near-ties: DistMult/WN18RR moved MRR by 3e-04 (~2 rankings in 6,268)
    # even on a fixed device, where every other model was bit-identical. It
    # bought ~1.2x over the generic path. Correctness of the number in the
    # table is worth more than that, so it is OFF unless asked for.
    ALLOW_FAST_HEAD = False

    def __init__(self, run_dir: str, device: str | None = None,
                 fast_head: bool | None = None):
        super().__init__(run_dir)
        self._to_device(device)
        self._allow_fast_head = self.ALLOW_FAST_HEAD if fast_head is None else fast_head

    @classmethod
    def from_model(cls, model, entity_to_idx, relation_to_idx,
                   scoring_technique, device: str | None = None):
        self = cls.__new__(cls)
        self.run_dir = None
        self._setup(model, entity_to_idx, relation_to_idx, scoring_technique)
        self._to_device(device)
        return self

    def _to_device(self, device: str | None) -> None:
        self.device = _pick_device(device)
        if self.device.type == "cuda":
            # DistMult/ComplEx score through a large matmul, which PyTorch
            # runs in TF32 on Ampere+ by default -- 10 mantissa bits, enough
            # to move DistMult/WN18RR MRR by 3e-04 against the CPU reference
            # while every non-matmul model agreed to 1e-12. Evaluation is a
            # negligible share of runtime, so buy the precision back.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.model.to(self.device)
        self.model.eval()

    def _embedding_dim(self) -> int:
        for attr in ("entity_embeddings", "emb_ent_real"):
            t = getattr(self.model, attr, None)
            if t is not None and hasattr(t, "weight"):
                return int(t.weight.shape[1])
        return int(getattr(self.model, "embedding_dim", 32))

    def _auto_batch(self, budget_bytes: int | None = None) -> int:
        """Size the batch so the largest intermediate a k-vs-all scorer
        materialises -- (batch, |E|, dim) float32 -- fits in memory that is
        ACTUALLY FREE.

        A fixed budget is wrong: when evaluation follows training in the same
        process, PyTorch's caching allocator still holds most of the card
        (measured: 15.7 of 19.8 GB held, 3.6 GB free), so a budget picked for
        an idle GPU OOMs. Query the driver instead, and leave headroom.
        """
        nE, d = len(self.entity_to_idx), self._embedding_dim()
        per_row = max(nE * d * 4, 1)
        if budget_bytes is None:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info()
                budget_bytes = int(free * 0.25)      # k-vs-all needs several
            else:                                    # transient buffers of
                budget_bytes = 1_500_000_000         # this size at once
        return int(min(2048, max(8, budget_bytes // per_row)))

    # ------------------------------------------------------------------
    # filtering, vectorised once for the whole eval set
    # ------------------------------------------------------------------
    @staticmethod
    def _filter_index(eval_idx: np.ndarray, vocab: dict, key_cols: tuple[int, int],
                      target_col: int) -> tuple[np.ndarray, np.ndarray]:
        """Flat (row, col) arrays naming every known-true candidate that is
        NOT the row's own target. Built once, in numpy, instead of per batch
        in Python."""
        rows, cols = [], []
        for j in range(eval_idx.shape[0]):
            key = (int(eval_idx[j, key_cols[0]]), int(eval_idx[j, key_cols[1]]))
            tgt = int(eval_idx[j, target_col])
            known = vocab.get(key)
            if not known:
                continue
            for idx in known:
                if idx != tgt:
                    rows.append(j)
                    cols.append(idx)
        if not rows:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        return np.asarray(rows, np.int64), np.asarray(cols, np.int64)

    @staticmethod
    def _ranks(scores: torch.Tensor, target_idx: torch.Tensor,
               frows: torch.Tensor, fcols: torch.Tensor) -> torch.Tensor:
        """rank = 1 + #(strictly greater), known-true non-targets masked out.
        Identical convention to evaluator.Evaluator._filtered_ranks."""
        target_scores = scores.gather(1, target_idx.view(-1, 1)).squeeze(1)
        if frows.numel():
            scores[frows, fcols] = float("-inf")
        scores.scatter_(1, target_idx.view(-1, 1), target_scores.view(-1, 1))
        return (scores > target_scores.unsqueeze(1)).sum(dim=1) + 1

    # ------------------------------------------------------------------
    # head-direction scoring without materialising bsz x |E| triples
    # ------------------------------------------------------------------
    def _head_scores(self, r_idx: torch.Tensor, e2_idx: torch.Tensor,
                     chunk_size: int) -> torch.Tensor:
        """Scores for (?, r, t) over all entities.

        `forward_k_vs_all` answers (h, r, ?). For a model whose score is
        symmetric under swapping the two entity slots -- DistMult's
        <h,r,t> = <t,r,h> is the clean case -- the head direction is the tail
        direction with the entity arguments exchanged, so the same one-shot
        kernel answers it.

        Rather than assume which models qualify, this is decided ONCE per
        instance by measuring agreement against the generic scorer on a small
        probe (`_fast_head_ok`). If the probe disagrees the generic chunked
        path is used, so correctness never depends on the guess.
        """
        if not getattr(self, "_allow_fast_head", False):
            self._fast_head_ok = False
        elif self._fast_head_ok is None:
            self._fast_head_ok = self._probe_fast_head()
        if self._fast_head_ok:
            tr = torch.stack((e2_idx, r_idx), dim=1)
            return self.model.forward_k_vs_all(tr)
        return self._head_scores_generic(r_idx, e2_idx, chunk_size)

    def _head_scores_generic(self, r_idx: torch.Tensor, e2_idx: torch.Tensor,
                             chunk_size: int) -> torch.Tensor:
        """The original chunked path, with a larger default chunk so there
        are far fewer kernel launches for the same FLOPs."""
        bsz = r_idx.size(0)
        nE = len(self.entity_to_idx)
        out = torch.empty(bsz, nE, device=self.device)
        allE = torch.arange(nE, dtype=torch.long, device=self.device)
        for c0 in range(0, nE, chunk_size):
            c1 = min(c0 + chunk_size, nE)
            ch = allE[c0:c1]
            cs = ch.size(0)
            x = torch.stack((ch.repeat(bsz),
                             r_idx.repeat_interleave(cs),
                             e2_idx.repeat_interleave(cs)), dim=1)
            out[:, c0:c1] = self.model(x).view(bsz, cs)
        return out

    @torch.no_grad()
    def _probe_fast_head(self, n: int = 8, tol: float = 1e-4) -> bool:
        """Does forward_k_vs_all((t, r)) reproduce the generic scorer for the
        head direction on this model? Cheap, decided once, and the answer is
        reported so a caller can see which path ran."""
        nE = len(self.entity_to_idx)
        nR = len(self.relation_to_idx)
        g = torch.Generator().manual_seed(0)
        r = torch.randint(0, nR, (n,), generator=g).to(self.device)
        t = torch.randint(0, nE, (n,), generator=g).to(self.device)
        try:
            fast = self.model.forward_k_vs_all(torch.stack((t, r), dim=1))
            slow = self._head_scores_generic(r, t, chunk_size=nE)
        except Exception:
            return False
        return bool(torch.allclose(fast, slow, atol=tol, rtol=tol))

    # ------------------------------------------------------------------
    # scoring
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score(self, graph_path: str, eval_path: str, batch_size: int | None = None,
              chunk_size: int = 8192) -> dict:
        self._fast_head_ok = getattr(self, "_fast_head_ok", None)
        if batch_size is None:
            batch_size = self._auto_batch()
        # Even a driver-informed estimate can be beaten by fragmentation, so
        # halve and retry rather than losing a finished training run to an
        # evaluation OOM.
        while True:
            try:
                return self._score_at(graph_path, eval_path, batch_size, chunk_size)
            except torch.cuda.OutOfMemoryError:
                if batch_size <= 8:
                    raise
                batch_size = max(8, batch_size // 2)
                torch.cuda.empty_cache()
                print(f"[fast_evaluator] OOM, retrying at batch={batch_size}",
                      flush=True)

    @torch.no_grad()
    def _score_at(self, graph_path: str, eval_path: str, batch_size: int,
                  chunk_size: int) -> dict:

        full_idx = _index(_read_triples(graph_path), self.entity_to_idx, self.relation_to_idx)
        er_vocab = _vocab(full_idx, (0, 1), 2)
        re_vocab = _vocab(full_idx, (1, 2), 0)
        eval_idx = _index(_read_triples(eval_path), self.entity_to_idx, self.relation_to_idx)
        n = eval_idx.shape[0]

        t_rows, t_cols = self._filter_index(eval_idx, er_vocab, (0, 1), 2)
        h_rows, h_cols = self._filter_index(eval_idx, re_vocab, (1, 2), 0)

        dev = self.device
        E1 = torch.as_tensor(eval_idx[:, 0], dtype=torch.long, device=dev)
        R = torch.as_tensor(eval_idx[:, 1], dtype=torch.long, device=dev)
        E2 = torch.as_tensor(eval_idx[:, 2], dtype=torch.long, device=dev)

        tail_ranks = torch.empty(n, dtype=torch.long, device=dev)
        head_ranks = torch.empty(n, dtype=torch.long, device=dev)

        for b0 in range(0, n, batch_size):
            b1 = min(b0 + batch_size, n)
            e1, r, e2 = E1[b0:b1], R[b0:b1], E2[b0:b1]

            tail_scores = self.model.forward_k_vs_all(torch.stack((e1, r), dim=1))
            tail_ranks[b0:b1] = self._ranks(
                tail_scores, e2, *self._slice_filter(t_rows, t_cols, b0, b1, dev))

            if self.has_reciprocal:
                r_inv = torch.as_tensor(
                    [self._rel_inverse_idx[int(x)] for x in r.tolist()],
                    dtype=torch.long, device=dev)
                head_scores = self.model.forward_k_vs_all(torch.stack((e2, r_inv), dim=1))
            else:
                head_scores = self._head_scores(r, e2, chunk_size)
            head_ranks[b0:b1] = self._ranks(
                head_scores, e1, *self._slice_filter(h_rows, h_cols, b0, b1, dev))

        return self._report(eval_path, eval_idx, R, tail_ranks, head_ranks)

    @staticmethod
    def _slice_filter(rows: np.ndarray, cols: np.ndarray, b0: int, b1: int,
                      dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if rows.size == 0:
            e = torch.empty(0, dtype=torch.long, device=dev)
            return e, e
        lo, hi = np.searchsorted(rows, b0), np.searchsorted(rows, b1)
        if lo == hi:
            e = torch.empty(0, dtype=torch.long, device=dev)
            return e, e
        return (torch.as_tensor(rows[lo:hi] - b0, dtype=torch.long, device=dev),
                torch.as_tensor(cols[lo:hi], dtype=torch.long, device=dev))

    def _report(self, eval_path, eval_idx, R, tail_ranks, head_ranks) -> dict:
        """One GPU->CPU sync, at the end, then the same aggregation and
        by_role breakdown evaluator._finalize produces."""
        tl, hl = tail_ranks.tolist(), head_ranks.tolist()
        rl = R.tolist()
        totals, by_role = _new_totals(), {}
        from evaluation.evaluator import _bump
        for i, r in enumerate(rl):
            role = _role_of(self.idx_to_relation[r])
            rt = by_role.setdefault(role, _new_totals())
            for d, v in ((totals, tl[i]), (totals, hl[i]), (rt, tl[i]), (rt, hl[i])):
                _bump(d, v)
            totals["n"] += 1
            rt["n"] += 1
        return {"eval_file": os.path.basename(eval_path), "n_triples": len(eval_idx),
                "fast_head_path": bool(self._fast_head_ok),
                **_finalize(totals),
                "by_role": {k: _finalize(v) for k, v in sorted(by_role.items())}}

    # ------------------------------------------------------------------
    @staticmethod
    def verify_against_reference(run_dir: str, graph_path: str, eval_path: str,
                                 verbose: bool = True) -> dict:
        """Run BOTH evaluators on the same inputs and compare. Use this on
        every new model family before trusting the fast path."""
        import time
        t0 = time.time()
        ref = Evaluator(run_dir).score(graph_path, eval_path)
        t_ref = time.time() - t0
        t0 = time.time()
        fast = FastEvaluator(run_dir).score(graph_path, eval_path)
        t_fast = time.time() - t0

        keys = [k for k in ("MRR", "H@1", "H@3", "H@10") if k in ref]
        diffs = {k: abs(ref[k] - fast[k]) for k in keys}
        ok = all(v < 1e-9 for v in diffs.values())
        if verbose:
            print(f"  reference {t_ref:7.2f}s   fast {t_fast:7.2f}s   "
                  f"speedup {t_ref / max(t_fast, 1e-9):5.1f}x   "
                  f"fast_head={fast.get('fast_head_path')}")
            for k in keys:
                print(f"    {k:5s} ref={ref[k]:.6f} fast={fast[k]:.6f} |d|={diffs[k]:.2e}")
            print("  IDENTICAL" if ok else "  *** MISMATCH ***")
        return {"ok": ok, "diffs": diffs, "t_ref": t_ref, "t_fast": t_fast,
                "fast_head_path": fast.get("fast_head_path")}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        r = FastEvaluator.verify_against_reference(a.run_dir, a.graph, a.eval)
        raise SystemExit(0 if r["ok"] else 1)
    print(json.dumps(FastEvaluator(a.run_dir).score(a.graph, a.eval), indent=2))
