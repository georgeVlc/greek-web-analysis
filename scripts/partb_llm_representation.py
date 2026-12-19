"""Part B / stage 2 bonus: LLM hidden-state website representations.

Reads the same frozen manifest, corpus and dense page-selection IDF as
partb_representations.py, so the LLM sees the same pages as the E5 export.
Each site becomes one prompt; the vector is a middle or final hidden layer of a
small open LLM (Qwen3), pooled at the last prompt token or averaged over tokens,
then standardised per dimension with statistics from development sites.

Designed for a Colab T4: the full export is written in resumable chunk files
(safe on Google Drive), then assembled into llm/vectors.npy in manifest order.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import blake2b, sha256
from pathlib import Path
from types import SimpleNamespace
import json
import math
import os
import tarfile
import time
import unicodedata
import urllib.request

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

import partb_representations as rep

SEED = rep.SEED
RELEASES = "https://github.com/georgeVlc/greek-web-analysis/releases/download"

# PromptEOL-style template (Jiang et al., 2023): the final token must summarise
# the whole text, so its hidden state acts as a sentence embedding.
PREFIX = "Κείμενο ιστότοπου:\n"
HOST_PREFIX = "Ιστότοπος: {host}\nΚείμενο ιστότοπου:\n"
SUFFIX = "\nΤο θέμα αυτού του ιστότοπου με μία λέξη είναι:\""


# ---------------------------------------------------------------- inputs ----

def _sha256(path, block=1 << 22):
    h = sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url, dest, expected=None):
    dest = Path(dest)
    if dest.exists() and (expected is None or _sha256(dest) == expected):
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    if expected is not None and _sha256(tmp) != expected:
        tmp.unlink()
        raise RuntimeError(f"Checksum mismatch for {url}")
    os.replace(tmp, dest)
    return "downloaded"


def fetch_inputs(root):
    """Download and verify the corpus databases and the E5 release (manifest,
    selection, frozen page-selection IDF, E5 vectors for reference). Files that
    already exist with the right checksum are not downloaded again."""
    root = Path(root)
    status = {}
    for line in (root / "corpus-v1.sha256").read_text().split("\n"):
        if line.strip():
            digest, rel = line.split()
            status[rel] = _fetch(f"{RELEASES}/corpus-v1/{Path(rel).name}", root / rel, digest)
    out = rep.OUT
    needed = [out / "manifest.csv", out / "manifest.json", out / "selected.json",
              out / "dense/selection_idf.joblib", out / "dense/vectors.npy"]
    if not all(p.exists() for p in needed):
        tar = root / "output/downloads/greek-web-e5-small-v1.tar"
        tar.parent.mkdir(parents=True, exist_ok=True)
        sums = root / "output/downloads/greek-web-e5-small-v1.tar.sha256"
        _fetch(f"{RELEASES}/representations-v1/{sums.name}", sums)
        status[tar.name] = _fetch(f"{RELEASES}/representations-v1/{tar.name}", tar,
                                  sums.read_text().split()[0])
        with tarfile.open(tar) as t:
            names = t.getnames()
            if any(n.startswith("/") or ".." in Path(n).parts for n in names):
                raise RuntimeError("Unsafe path in release archive")
            t.extractall(out, filter="data")
        tar.unlink()
        status["e5 release"] = "extracted"
    else:
        status["e5 release"] = "cached"
    return status


def load_inputs():
    """Manifest (row order contract), E5 selection, frozen IDF; digest checked."""
    import joblib
    manifest = pd.read_csv(rep.OUT / "manifest.csv")
    meta = json.loads((rep.OUT / "manifest.json").read_text())
    if rep._digest(manifest.host.tolist()) != meta["manifest_host_digest"]:
        raise RuntimeError("manifest.csv does not match manifest.json digest")
    selected = json.loads((rep.OUT / "selected.json").read_text())
    idf = joblib.load(rep.OUT / "dense/selection_idf.joblib")
    return manifest, meta, selected, idf


# ----------------------------------------------------------------- model ----

def make_llm(model_name, n_layers=None, device=None):
    """Tokenizer + base transformer (no LM head). fp16 on GPU, fp32 on CPU.
    n_layers keeps only the first layers: later ones cannot affect an earlier
    layer's output, so this is an exact and cheaper early exit."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Load straight to the GPU: 4B weights would strain Colab's system RAM.
    place = {"device_map": {"": device}} if device == "cuda" else {}
    model = AutoModel.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa", **place)
    total = len(model.layers)
    if n_layers is not None and n_layers < total:
        model.layers = model.layers[:n_layers]
        model.config.num_hidden_layers = n_layers
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    model.eval()
    return SimpleNamespace(name=model_name, tok=tok, model=model, device=device,
                           dtype=dtype, dim=int(model.config.hidden_size), total_layers=total)


def free_llm(llm):
    import gc
    import torch
    del llm.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------ site texts ----

def tokens_per_word(tok, sample, policy, idf, n=500):
    """Upper-quartile model tokens per whitespace word for this corpus."""
    hosts = sorted(sample)[:n]
    docs = [unicodedata.normalize("NFC", rep.document(sample[h], policy, idf)) for h in hosts]
    docs = [" ".join(d.split()[:400]) for d in docs if d.strip()]
    ids = tok(docs, add_special_tokens=False)["input_ids"]
    ratios = np.array([len(i) / max(1, len(d.split())) for i, d in zip(ids, docs)])
    return float(np.quantile(ratios, .75)), ratios


def fit_policy(policy, ratio, tokens):
    """Shrink the site word budget so all selected pages fit the token window.
    Without this, hard truncation would keep only the homepage."""
    return replace(policy, words=max(50, int(tokens / ratio)))


def site_ids(tok, pages_by_host, hosts, policy, idf, tokens, with_host=False):
    """Token ids per site: prompt prefix + text cut to `tokens` + suffix.
    Every word is at least one token, so pre-cutting to `tokens` words never
    removes text that would have fit. Accents and case are kept (NFC only)."""
    docs = [unicodedata.normalize("NFC", rep.document(pages_by_host[h], policy, idf)) for h in hosts]
    cut = [" ".join(d.split()[:tokens]) for d in docs]
    text_ids = tok(cut, add_special_tokens=False)["input_ids"]
    suffix = tok(SUFFIX, add_special_tokens=False)["input_ids"]
    if with_host:
        prefixes = tok([HOST_PREFIX.format(host=h) for h in hosts], add_special_tokens=False)["input_ids"]
    else:
        prefixes = [tok(PREFIX, add_special_tokens=False)["input_ids"]] * len(hosts)
    ids = [p + t[:tokens] + suffix for p, t in zip(prefixes, text_ids)]
    stats = {"text_tokens": np.array([min(len(t), tokens) for t in text_ids]),
             "truncated": np.array([len(t) > tokens for t in text_ids])}
    return ids, stats


# -------------------------------------------------------------- encoding ----

@contextmanager
def _layerwise_fp32(llm):
    """Run in fp32 while holding only one fp32 layer in memory at a time
    (a whole 4B model in fp32 does not fit a T4). fp16->fp32->fp16 is lossless."""
    hooks = [llm.model.embed_tokens.register_forward_hook(lambda m, a, out: out.float())]
    for layer in llm.model.layers:
        hooks.append(layer.register_forward_pre_hook(lambda m, a: (m.float(), None)[1]))
        hooks.append(layer.register_forward_hook(lambda m, a, out: (m.to(llm.dtype), None)[1]))
    llm.model.norm.float()
    try:
        yield
    finally:
        for h in hooks:
            h.remove()
        llm.model.to(llm.dtype)


def _hidden(llm, batch, layers, precise=False):
    """{layer: normalised hidden states} from one pass. The model's own final
    norm is applied to every layer, so middle and last layers are treated alike."""
    if precise:
        with _layerwise_fp32(llm):
            return _hidden(llm, batch, layers)
    got, hooks = {}, []
    for n in layers:
        def keep(module, args, out, n=n):
            got[n] = out[0] if isinstance(out, tuple) else out
        hooks.append(llm.model.layers[n - 1].register_forward_hook(keep))
    try:
        llm.model(**batch, use_cache=False)
        return {n: llm.model.norm(h).float() for n, h in got.items()}
    finally:
        for h in hooks:
            h.remove()


def llm_encode(llm, id_lists, batch_tokens=16384, layers=None):
    """Hidden states -> {(layer, 'last'|'mean'): L2-normalised float32 array}.

    layers are 1-based; default is the last loaded layer. Length-sorted batches
    (longest first, so memory errors surface at once), left padding with explicit
    position ids. A batch with non-finite fp16 activations is recomputed in fp32;
    out-of-memory halves the batch."""
    import torch
    layers = tuple(layers or (len(llm.model.layers),))
    n, dim = len(id_lists), llm.dim
    out = {(l, p): np.empty((n, dim), np.float32) for l in layers for p in ("last", "mean")}
    if n == 0:
        return out, 0
    order = np.argsort([-len(x) for x in id_lists], kind="stable")
    pad = llm.tok.pad_token_id
    fallbacks, i, budget = 0, 0, batch_tokens
    while i < n:
        width = len(id_lists[order[i]])
        idx = order[i:i + max(1, budget // width)]
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, j in enumerate(idx):
            seq = id_lists[j]
            ids[r, width - len(seq):] = torch.tensor(seq)
            mask[r, width - len(seq):] = 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        batch = {"input_ids": ids.to(llm.device), "attention_mask": mask.to(llm.device),
                 "position_ids": pos.to(llm.device)}
        # The first token carries huge, text-independent activations in
        # decoder LLMs and would dominate the mean, so it is left out.
        m = (mask * (pos > 0)).unsqueeze(-1).float().to(llm.device)
        try:
            with torch.inference_mode():
                states = _hidden(llm, batch, layers)
                # Padding positions may be non-finite; only real tokens matter.
                real = batch["attention_mask"].bool()
                if not all(torch.isfinite(h[real]).all() for h in states.values()):
                    fallbacks += 1
                    del states
                    states = _hidden(llm, batch, layers, precise=True)
                    if not all(torch.isfinite(h[real]).all() for h in states.values()):
                        raise FloatingPointError(f"Non-finite hidden states even in fp32 ({llm.name})")
                for l, h in states.items():
                    h = h.masked_fill(~real.unsqueeze(-1), 0)
                    out[l, "last"][idx] = h[:, -1, :].cpu().numpy()
                    out[l, "mean"][idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if len(idx) == 1:
                raise
            states = None
            torch.cuda.empty_cache()
            budget = width * (len(idx) // 2)
            continue
        i += len(idx)
    return {k: normalize(v) for k, v in out.items()}, fallbacks


# ------------------------------------------------------- standardisation ----

def fit_standardiser(X):
    """Per-dimension mean/std, fitted on development sites only. Raw LLM states
    are anisotropic: a few dimensions make every pair look ~0.98 similar."""
    return {"mean": X.mean(0).astype(np.float32),
            "std": np.maximum(X.std(0), 1e-8).astype(np.float32)}


def standardise(X, stats):
    return normalize((X - stats["mean"]) / stats["std"]).astype(np.float32)


def mean_cosine(X):
    """Average cosine over all distinct pairs of unit rows (0 = well spread)."""
    n = len(X)
    return float((np.square(X.sum(0, dtype=np.float64)).sum() - n) / (n * (n - 1)))


# ---------------------------------------------------------------- search ----

def probe(train, test, ks=(12,24,40), seed=SEED, silhouette_n=500):
    """Fixed clustering probe for tuning; NOT the final Step 3 benchmark.

    Frozen copy of partb_representations.probe as used for the published LLM
    search. Kept here so later changes to the shared probe cannot alter how the
    LLM configuration was selected. Do not edit.
    """
    rows=[]
    for k in ks:
        if min(train.shape[0],test.shape[0]) <= k:
            continue
        start=time.perf_counter()
        runs=[]
        for s in (seed,seed+1):
            model=MiniBatchKMeans(n_clusters=k,random_state=s,n_init=3,
                                  batch_size=min(512,train.shape[0]),max_iter=100)
            model.fit(train)
            runs.append(model.predict(test))
        y=runs[0]
        unique, counts=np.unique(y,return_counts=True)
        sil=float("nan")
        if 1<len(unique)<len(y):
            sil=float(silhouette_score(test,y,metric="cosine",
                  sample_size=min(silhouette_n,len(y)),random_state=seed))
        stability=float(np.mean([adjusted_rand_score(runs[0],rr) for rr in runs[1:]]))
        biggest=counts.max()/len(y)
        tiny=float(np.mean(counts<max(2,round(.001*len(y)))))
        # Diagnostic only. Do not compare raw scores ACROSS feature spaces.
        utility=(sil if np.isfinite(sil) else -1.) + .1*stability-.2*max(0,biggest-.5)-.02*tiny
        rows.append({"k":k,"silhouette":round(sil,5),"stability_ari":round(stability,5),
                     "largest_cluster":round(biggest,4),"tiny_cluster_fraction":round(tiny,4),
                     "score_within_family":round(float(utility),5),
                     "seconds":round(time.perf_counter()-start,1)})
    return rows


def pilot_split(hosts):
    """Same 70/30 keyed-hash split as rep.dense_search, for matched probes."""
    hosts = sorted(hosts)
    ranked = sorted(hosts, key=lambda h: blake2b(f"{SEED}:train:{h}".encode(), digest_size=8).digest())
    train = set(ranked[:int(.7 * len(hosts))])
    tr = np.array([i for i, h in enumerate(hosts) if h in train])
    te = np.array([i for i, h in enumerate(hosts) if h not in train])
    return hosts, tr, te


def llm_search(sample, policy, idf, models, depths=(.5, .75, 1.0), with_host=(False,),
               ks=(12, 24, 40), full_sites=188_945, batch_tokens=16384, log=print):
    """Grid over model x token window x layer depth x pooling x postprocessing.

    models maps a model name to the token windows to try. One forward pass gives
    all depths and poolings. Each config is scored with the frozen probe above on
    the pilot's 70/30 split. full_run_hours projects the measured encoding time
    to the whole corpus, scaled by the share of layers an early exit would run."""
    hosts, tr, te = pilot_split(sample)
    rows = []
    for name, token_limits in models.items():
        llm = make_llm(name)
        total = llm.total_layers
        layers = sorted({max(1, round(d * total)) for d in depths})
        ratio, _ = tokens_per_word(llm.tok, sample, policy, idf)
        for tokens in token_limits:
            pol = fit_policy(policy, ratio, tokens)
            for wh in with_host:
                ids, stats = site_ids(llm.tok, sample, hosts, pol, idf, tokens, wh)
                start = time.perf_counter()
                X, fallbacks = llm_encode(llm, ids, batch_tokens, layers)
                secs = time.perf_counter() - start
                log(f"{name} tokens={tokens} host={wh}: {len(hosts)} sites in {secs:.0f}s")
                base = {"method": "llm", "model": name, "tokens": tokens, "with_host": wh,
                        "policy": json.dumps(asdict(pol), sort_keys=True),
                        "tokens_per_word": round(ratio, 3),
                        "truncated_share": round(float(stats["truncated"].mean()), 4),
                        "encode_seconds": round(secs, 1), "fp32_fallbacks": fallbacks}
                hours = secs / len(hosts) * full_sites / 3600
                for (layer, pooling), raw in X.items():
                    variants = {"raw": raw, "standardised": standardise(raw, fit_standardiser(raw[tr]))}
                    for post, vecs in variants.items():
                        for score in probe(vecs[tr], vecs[te], ks):
                            rows.append({**base, "layer": layer, "total_layers": total,
                                         "depth": round(layer / total, 3),
                                         "full_run_hours": round(hours * layer / total, 2),
                                         "pooling": pooling, "postprocess": post,
                                         "mean_cosine": round(mean_cosine(vecs[te]), 4), **score})
        free_llm(llm)
    return pd.DataFrame(rows)


def llm_best(table, max_hours=6.0, tolerance=.01):
    """Cheapest standardised config whose probe utility is within `tolerance` of
    the best one that fits the budget: a bigger model must earn its extra time.
    Raw vectors are excluded a priori: collapsed geometry inflates silhouette."""
    part = table[table.score_within_family.notna() & (table.full_run_hours <= max_hours)
                 & (table.postprocess == "standardised")]
    if part.empty:
        raise ValueError(f"No configuration fits {max_hours} h")
    close = part[part.score_within_family >= part.score_within_family.max() - tolerance]
    row = close.sort_values(["full_run_hours", "score_within_family"], ascending=[True, False]).iloc[0]
    sel = {k: str(row[k]) for k in ("method", "model", "pooling", "postprocess", "policy")}
    sel.update({k: int(row[k]) for k in ("tokens", "layer", "total_layers", "k")})
    sel["with_host"] = bool(row["with_host"])
    sel["prompt"] = (HOST_PREFIX if sel["with_host"] else PREFIX) + "{text}" + SUFFIX
    return sel


def encode_sites(llm, pages_by_host, hosts, selection, idf, batch_tokens=16384):
    pol = rep.Policy(**json.loads(selection["policy"]))
    ids, stats = site_ids(llm.tok, pages_by_host, hosts, pol, idf,
                          selection["tokens"], selection["with_host"])
    X, fallbacks = llm_encode(llm, ids, batch_tokens)
    return X[selection["layer"], selection["pooling"]], stats, fallbacks


def llm_validate(train_sample, val_sample, selection, idf, batch_tokens=16384):
    """Fit standardiser and probe on pilot vectors, score on independent
    validation sites. The returned standardiser is reused by the full export."""
    llm = make_llm(selection["model"], selection["layer"])
    Xtr, _, _ = encode_sites(llm, train_sample, sorted(train_sample), selection, idf, batch_tokens)
    val_hosts = sorted(val_sample)
    Xval, _, _ = encode_sites(llm, val_sample, val_hosts, selection, idf, batch_tokens)
    free_llm(llm)
    stats = fit_standardiser(Xtr)
    Xtr, Xval = standardise(Xtr, stats), standardise(Xval, stats)
    return probe(Xtr, Xval, (selection["k"],)), Xval, stats


def rows_of(manifest, vectors, hosts):
    """Rows of a manifest-ordered matrix for the given hosts."""
    pos = pd.Series(np.arange(len(manifest)), index=manifest.host)
    return np.asarray(vectors[pos.loc[list(hosts)].to_numpy()], dtype=np.float32)


def neighbours(X, hosts, queries, k=3):
    hosts = list(hosts)
    at = {h: i for i, h in enumerate(hosts)}
    rows = []
    for q in queries:
        sims = X @ X[at[q]]
        sims[at[q]] = -1
        for j in np.argsort(sims)[-k:][::-1]:
            rows.append((q, hosts[j], round(float(sims[j]), 3)))
    return pd.DataFrame(rows, columns=["Reference website", "Nearest neighbour", "Cosine"])


# ----------------------------------------------------------- full export ----

def build_full_llm(manifest, selection, idf, stats, out_dir, chunk_sites=4096,
                   batch_tokens=16384, log=print):
    """Resumable export: one float16 file per chunk of manifest rows under
    out_dir/llm/chunks (Google Drive in Colab). Re-run after a disconnect to
    continue. Page reading and tokenising of the next chunk overlap the GPU."""
    folder = Path(out_dir) / "llm"
    chunks = folder / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    hosts = manifest.host.tolist()
    host_digest = rep._digest(hosts)
    stats_digest = sha256(stats["mean"].tobytes() + stats["std"].tobytes()).hexdigest()[:16]
    key = rep._digest({"selection": selection, "hosts": host_digest, "standardiser": stats_digest})
    progress = folder / "progress.json"
    state = json.loads(progress.read_text()) if progress.exists() else {}
    if state and state["key"] != key:
        raise RuntimeError("Existing LLM export has different settings; move it away first.")
    n_chunks = math.ceil(len(hosts) / chunk_sites)
    if state and state["chunk_sites"] != chunk_sites:
        raise RuntimeError("chunk_sites differs from the existing export")
    np.savez(folder / "standardiser.npz", **stats)
    path = lambda c: chunks / f"chunk_{c:04d}.npy"
    pending = [c for c in range(n_chunks) if not path(c).exists()]
    state = {"key": key, "rows": len(hosts) - sum(len(hosts[c*chunk_sites:(c+1)*chunk_sites]) for c in pending),
             "total": len(hosts), "chunk_sites": chunk_sites, "chunks": n_chunks,
             "manifest_digest": host_digest, "selection": selection,
             "fp32_fallbacks": state.get("fp32_fallbacks", 0),
             "encode_seconds": state.get("encode_seconds", 0.0)}
    rep._write_json(progress, state)
    if not pending:
        return state
    llm = make_llm(selection["model"], selection["layer"])
    pol = rep.Policy(**json.loads(selection["policy"]))
    state["dim"] = llm.dim

    def prepare(c):
        part = hosts[c*chunk_sites:(c+1)*chunk_sites]
        pages = rep.read_pages(part)
        return site_ids(llm.tok, pages, part, pol, idf, selection["tokens"], selection["with_host"])[0]

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(prepare, pending[0])
        for n, c in enumerate(pending):
            ids = future.result()
            if n + 1 < len(pending):
                future = pool.submit(prepare, pending[n + 1])
            start = time.perf_counter()
            X, fallbacks = llm_encode(llm, ids, batch_tokens)
            vec = standardise(X[selection["layer"], selection["pooling"]], stats).astype(np.float16)
            tmp = path(c).with_suffix(".tmp")
            with open(tmp, "wb") as f:
                np.save(f, vec)
            os.replace(tmp, path(c))
            state["rows"] += len(ids)
            state["fp32_fallbacks"] += fallbacks
            state["encode_seconds"] = round(state["encode_seconds"] + time.perf_counter() - start, 1)
            rep._write_json(progress, state)
            rate = state["encode_seconds"] / max(1, state["rows"])
            log(f"chunk {c+1}/{n_chunks}: {state['rows']:,}/{len(hosts):,} sites, "
                f"~{rate * (len(hosts) - state['rows']) / 3600:.1f} h left", flush=True)
    free_llm(llm)
    return state


def assemble_llm(out_dir, dest_dir, manifest):
    """Concatenate finished chunks into dest_dir/llm/vectors.npy (float16)."""
    src = Path(out_dir) / "llm"
    state = json.loads((src / "progress.json").read_text())
    if state["rows"] != len(manifest) or state["manifest_digest"] != rep._digest(manifest.host.tolist()):
        raise RuntimeError("LLM export is incomplete or belongs to another manifest")
    folder = Path(dest_dir) / "llm"
    folder.mkdir(parents=True, exist_ok=True)
    first = np.load(src / "chunks/chunk_0000.npy")
    out = np.lib.format.open_memmap(folder / "vectors.npy", mode="w+", dtype=np.float16,
                                    shape=(len(manifest), first.shape[1]))
    row = 0
    for c in range(state["chunks"]):
        part = np.load(src / f"chunks/chunk_{c:04d}.npy")
        out[row:row + len(part)] = part
        row += len(part)
    out.flush()
    if row != len(manifest):
        raise RuntimeError(f"Assembled {row} rows, expected {len(manifest)}")
    (folder / "standardiser.npz").write_bytes((src / "standardiser.npz").read_bytes())
    state["dim"] = int(first.shape[1])
    state["dtype"] = "float16"
    rep._write_json(folder / "progress.json", state)
    rep._write_json(Path(dest_dir) / "selected_llm.json", {"llm": state["selection"]})
    return folder / "vectors.npy"


def verify_llm(dest_dir, manifest, block=8192):
    """Shape, finiteness, unit norms and manifest contract of the full matrix."""
    folder = Path(dest_dir) / "llm"
    state = json.loads((folder / "progress.json").read_text())
    meta = json.loads((Path(dest_dir) / "manifest.json").read_text())
    X = np.load(folder / "vectors.npy", mmap_mode="r")
    norms = np.concatenate([np.linalg.norm(np.asarray(X[i:i+block], np.float32), axis=1)
                            for i in range(0, len(X), block)])
    checks = {
        "rows match manifest": X.shape[0] == len(manifest),
        "dimension": int(X.shape[1]),
        "manifest digest matches": state["manifest_digest"] == meta["manifest_host_digest"],
        "all values finite": bool(np.isfinite(norms).all()),
        "norm min": round(float(norms.min()), 4),
        "norm max": round(float(norms.max()), 4),
        "fp32 fallback batches": state["fp32_fallbacks"],
        "GPU encode hours": round(state["encode_seconds"] / 3600, 2),
    }
    if not (checks["rows match manifest"] and checks["manifest digest matches"]
            and checks["all values finite"] and abs(norms - 1).max() < 1e-2):
        raise AssertionError(f"LLM export failed verification: {checks}")
    return checks


def package_llm(dest_dir, tar_path):
    """Release archive with llm/ and selected_llm.json; never manifest.csv or
    selected.json, so extracting it cannot overwrite the teammate's files."""
    dest_dir, tar_path = Path(dest_dir), Path(tar_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as t:
        for rel in ("llm/vectors.npy", "llm/progress.json", "llm/standardiser.npz", "selected_llm.json"):
            t.add(dest_dir / rel, arcname=rel)
    digest = _sha256(tar_path)
    Path(str(tar_path) + ".sha256").write_text(f"{digest}  {tar_path.name}\n")
    return digest
