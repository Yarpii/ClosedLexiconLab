"""Graph-hard InfoNCE, full retrieval, and BCE/InfoNCE gradient conflict."""
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import load_word_split
from experiments.exp5_graph_retrieval.run import (
    _definition_batch,
    _generator,
    evaluate_retrieval,
    visible_reference_edges,
)
from graph.build import build_graph
from models.corruption_model import GraphContextCorruptionDetector, pad_token_batch
from training.config import load_config
from training.corruption_eval import evaluate_corruption_detector
from training.corruption_train_loop import _build_examples
from training.metrics import binary_classification_metrics
from training.utils import EarlyStopping, get_device, load_checkpoint, run_metadata, save_checkpoint, save_json_result, set_seed

logger = logging.getLogger(__name__)


def graph_hard_mask(words: tuple[int, ...], visible_edges: tuple[tuple[int, int], ...]) -> torch.Tensor:
    """Directly connected definition owners are harder than arbitrary definitions."""
    positions = {word: i for i, word in enumerate(words)}
    mask = torch.zeros((len(words), len(words)), dtype=torch.bool)
    for src, dst in visible_edges:
        if src in positions and dst in positions and src != dst:
            mask[positions[src], positions[dst]] = True
            mask[positions[dst], positions[src]] = True
    mask.fill_diagonal_(False)
    return mask


def weighted_infonce(logits: torch.Tensor, hard_mask: torch.Tensor, hard_weight: float) -> torch.Tensor:
    if hard_weight < 1.0:
        raise ValueError("hard-negative weight must be at least 1")
    if logits.shape != hard_mask.shape:
        raise ValueError("logits and hard-negative mask must have equal shape")
    adjusted = logits + hard_mask.to(logits.device) * math.log(hard_weight)
    labels = torch.arange(logits.shape[0], device=logits.device)
    return F.cross_entropy(adjusted, labels)


def train_hard_infonce(model, g, vocab, train_words, val_words, visible, device, cfg, weight, checkpoint):
    model = model.to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    train_ids = torch.tensor([vocab.token_to_idx[g.words[i]] for i in train_words], device=device)
    val_ids = torch.tensor([vocab.token_to_idx[g.words[i]] for i in val_words], device=device)
    train_defs, train_lengths = _definition_batch(g, vocab, train_words, device)
    val_defs, val_lengths = _definition_batch(g, vocab, val_words, device)
    hard_mask = graph_hard_mask(train_words, visible).to(device)
    stopper, history = EarlyStopping(patience=cfg["patience"]), []
    for epoch in range(cfg["max_epochs"]):
        model.train(); optimizer.zero_grad()
        words = F.normalize(model.encode_words(train_ids), dim=-1)
        definitions = F.normalize(model.encode_definition(train_defs, train_lengths), dim=-1)
        logits = model.logit_scale.exp().clamp(max=100) * words @ definitions.T
        loss = weighted_infonce(logits, hard_mask, weight)
        loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            vw = F.normalize(model.encode_words(val_ids), dim=-1)
            vd = F.normalize(model.encode_definition(val_defs, val_lengths), dim=-1)
            vl = model.logit_scale.exp().clamp(max=100) * vw @ vd.T
            order = torch.argsort(vl, dim=1, descending=True)
            labels = torch.arange(len(val_words), device=device)
            ranks = (order == labels[:, None]).nonzero()[:, 1].float() + 1
            mrr = float((1 / ranks).mean().item())
            val_loss = float(F.cross_entropy(vl, labels).item())
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_loss": val_loss, "val_mrr": mrr, "val_roc_auc": mrr})
        if stopper.step(mrr): save_checkpoint(model, checkpoint)
        if stopper.should_stop: break
    return {
        "objective": "graph_hard_infonce", "hard_negative_weight": weight,
        "n_graph_hard_pairs": int(hard_mask.sum().item()),
        "n_epochs_trained": len(history), "best_val_mrr": stopper.best_score,
        "history": history, "history_tail": history[-5:],
    }


def _cosine(a: list[torch.Tensor], b: list[torch.Tensor]) -> float | None:
    pairs = [(x.flatten(), y.flatten()) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs: return None
    x, y = torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs])
    if x.norm() == 0 or y.norm() == 0: return None
    return float(F.cosine_similarity(x, y, dim=0).item())


def gradient_conflict(model, g, vocab, train_words, generator, device, levels):
    """Compare BCE and InfoNCE gradients on identical model parameters."""
    model.eval()
    sample = tuple(train_words[: min(512, len(train_words))])
    word_ids, token_lists, labels = _build_examples(g, vocab, sample, generator, levels)
    word_t = torch.tensor(word_ids, device=device)
    padded, lengths = pad_token_batch(token_lists, vocab.pad_idx, device=device)
    labels_t = torch.tensor(labels, dtype=torch.float32, device=device)
    bce = F.binary_cross_entropy_with_logits(model(word_t, padded, lengths), labels_t)

    sample_ids = torch.tensor([vocab.token_to_idx[g.words[i]] for i in sample], device=device)
    defs, def_lengths = _definition_batch(g, vocab, sample, device)
    wr = F.normalize(model.encode_words(sample_ids), dim=-1)
    dr = F.normalize(model.encode_definition(defs, def_lengths), dim=-1)
    logits = model.logit_scale.exp().clamp(max=100) * wr @ dr.T
    infonce = F.cross_entropy(logits, torch.arange(len(sample), device=device))
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    gb = torch.autograd.grad(bce, params, retain_graph=True, allow_unused=True)
    gi = torch.autograd.grad(infonce, params, allow_unused=True)
    groups = {
        "character_and_word_encoder": lambda n: "char_embedding" in n or "word_encoder" in n,
        "graph_layers": lambda n: "graph_layers" in n,
        "definition_embedding": lambda n: "token_embedding" in n,
        "temperature": lambda n: "logit_scale" in n,
    }
    result = {"all_parameters": _cosine(list(gb), list(gi))}
    for group, predicate in groups.items():
        indices = [i for i, (name, _) in enumerate(named) if predicate(name)]
        result[group] = _cosine([gb[i] for i in indices], [gi[i] for i in indices])
    return {"gradient_cosine": result, "sample_words": len(sample), "bce_loss": float(bce.item()), "infonce_loss": float(infonce.item())}


def make_model(g, vocab, split, cfg):
    visible = visible_reference_edges(g, split["train"])
    model = GraphContextCorruptionDetector(
        vocab, {vocab.token_to_idx[w]: w for w in g.words},
        [vocab.token_to_idx[w] for w in g.words], visible,
        dim=cfg["dim"], dropout=cfg["dropout"], n_layers=cfg["n_layers"], matching_head="cosine",
    )
    return model, visible


def run_seed(g, vocab, config, seed, device):
    set_seed(seed); cfg=config["model"]; paths=config["paths"]
    split=load_word_split(g, Path(paths["splits_dir"])/f"exp2_seed{seed}.json")
    model, visible=make_model(g,vocab,split,cfg)
    checkpoint=Path(paths["checkpoints_dir"])/f"seed{seed}.pt"
    training=train_hard_infonce(model,g,vocab,split["train"],split["val"],visible,device,cfg,config["retrieval"]["hard_negative_weight"],checkpoint)
    load_checkpoint(model,checkpoint,device)
    corruption=evaluate_corruption_detector(model,g,vocab,split["test"],_generator(g,split["train"],split["test"],seed,2),("single_swap","multi_swap","neighbor_swap","definition_swap","structural_hard"),device)
    retrieval_50=evaluate_retrieval(model,g,vocab,split["test"],device,seed,49)
    retrieval_full=evaluate_retrieval(model,g,vocab,split["test"],device,seed,len(split["test"])-1)

    joint_model,_=make_model(g,vocab,split,cfg); joint_model=joint_model.to(device)
    load_checkpoint(joint_model,Path(paths["exp5_checkpoints_dir"])/"graph_joint_010"/f"seed{seed}.pt",device)
    conflict=gradient_conflict(joint_model,g,vocab,split["train"],_generator(g,split["train"],split["train"],seed,30),device,("single_swap","multi_swap","neighbor_swap","definition_swap","structural_hard"))
    return {**run_metadata(seed,config),"training":training,"corruption":corruption,"retrieval_50":retrieval_50,"retrieval_full":retrieval_full,"joint_checkpoint_gradient_conflict":conflict,"visible_reference_edges":len(visible)}


def aggregate(rows):
    metrics={}
    for scope in ("retrieval_50","retrieval_full"):
        metrics[scope]={}
        for key in ("mrr","hits_at_1","hits_at_5","hits_at_10"):
            vals=[r[scope][key] for r in rows]; metrics[scope][key]={"mean":float(np.mean(vals)),"std":float(np.std(vals))}
    vals=[r["corruption"]["definition_swap"]["classification"]["roc_auc"] for r in rows]
    metrics["definition_swap_roc_auc"]={"mean":float(np.mean(vals)),"std":float(np.std(vals)),"per_seed":vals}
    groups=rows[0]["joint_checkpoint_gradient_conflict"]["gradient_cosine"]
    metrics["gradient_cosine"]={group:{"mean":float(np.mean([r["joint_checkpoint_gradient_conflict"]["gradient_cosine"][group] for r in rows if r["joint_checkpoint_gradient_conflict"]["gradient_cosine"][group] is not None]))} for group in groups}
    return {"seeds":[r["seed"] for r in rows],**metrics}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp6_hard_retrieval/config.yaml"); parser.add_argument("--seeds",type=int,nargs="+",default=None); args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(levelname)s %(name)s: %(message)s")
    config=load_config(args.config); seeds=args.seeds or config["seeds"]; device=get_device(); g=build_graph(load_default_lexicon()); vocab=build_text_vocab(list(g.entries.values())); rows=[]
    for seed in seeds:
        logger.info("=== hard retrieval seed %d ===",seed); row=run_seed(g,vocab,config,seed,device); rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"seed{seed}.json")
    save_json_result(aggregate(rows),Path(config["paths"]["results_dir"])/"aggregate.json")


if __name__ == "__main__": main()
