"""Neural routers: nearest neighbours on embeddings and a fine-tuned encoder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from models.utils import Router, set_seed


def _device() -> torch.device:
    """Use the GPU when there is one."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average token vectors while ignoring padding."""
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-6)


class RouterNetwork(nn.Module):
    """Shared encoder with a success head (one logit per tier) and a usage head."""

    def __init__(self, encoder: nn.Module, n_tiers: int, n_usages: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        size = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.success_head = nn.Linear(size, n_tiers)
        self.usage_head = nn.Linear(size, n_usages)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return success logits and usage logits."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = self.dropout(mean_pool(hidden, attention_mask))
        return self.success_head(pooled), self.usage_head(pooled)


class KnnRouter(Router):
    """Averages the outcomes of the most similar training prompts."""

    name = "knn"

    def __init__(self, encoder: str, k: int = 15) -> None:
        self.encoder_name, self.k = encoder, k
        self.tokenizer = AutoTokenizer.from_pretrained(encoder)
        self.encoder = AutoModel.from_pretrained(encoder).to(_device()).eval()

    @torch.no_grad()
    def embed(self, prompts: Sequence[str]) -> np.ndarray:
        """Encode prompts as unit vectors."""
        chunks = []
        for start in range(0, len(prompts), 64):
            batch = self.tokenizer(
                list(prompts[start : start + 64]), padding=True, truncation=True, max_length=192, return_tensors="pt"
            ).to(_device())
            hidden = self.encoder(**batch).last_hidden_state
            chunks.append(nn.functional.normalize(mean_pool(hidden, batch["attention_mask"]), dim=1).cpu())
        return torch.cat(chunks).numpy()

    def fit(self, prompts: Sequence[str], success: np.ndarray, usages: Sequence[str]) -> "KnnRouter":
        """Store the embedded training set."""
        self.vectors = self.embed(prompts)
        self.success = success.astype(np.float32)
        self.usage_names = sorted(set(usages))
        self.usage_matrix = np.array([[u == name for name in self.usage_names] for u in usages], dtype=np.float32)
        return self

    def _average(self, prompts: Sequence[str], values: np.ndarray) -> np.ndarray:
        """Similarity-weighted average of ``values`` over the k neighbours."""
        similarity = self.embed(prompts) @ self.vectors.T
        k = min(self.k, similarity.shape[1])
        nearest = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        weights = np.clip(np.take_along_axis(similarity, nearest, axis=1), 1e-6, None)
        weights /= weights.sum(axis=1, keepdims=True)
        return (values[nearest] * weights[..., None]).sum(axis=1)

    def predict_success(self, prompts: Sequence[str]) -> np.ndarray:
        """Weighted success rate of the neighbours for each tier."""
        return self._average(prompts, self.success)

    def predict_usage(self, prompts: Sequence[str]) -> tuple[list[str], np.ndarray]:
        """Weighted vote of the neighbours' usages."""
        return self.usage_names, self._average(prompts, self.usage_matrix)

    def save(self, folder: Path) -> None:
        """Save the index; the encoder is referenced by name."""
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "index.npz", vectors=self.vectors, success=self.success, usage=self.usage_matrix)
        meta = {"encoder": self.encoder_name, "k": self.k, "usages": self.usage_names}
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @staticmethod
    def load(folder: Path) -> "KnnRouter":
        """Load a saved index."""
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        router = KnnRouter(meta["encoder"], meta["k"])
        with np.load(folder / "index.npz") as index:
            router.vectors, router.success, router.usage_matrix = index["vectors"], index["success"], index["usage"]
        router.usage_names = meta["usages"]
        return router


class TransformerRouter(Router):
    """Fine-tuned encoder trained jointly on tier success and usage."""

    name = "transformer"

    def __init__(
        self,
        encoder: str,
        epochs: int = 8,
        batch_size: int = 32,
        lr: float = 5e-5,
        usage_loss_weight: float = 0.5,
        freeze_encoder: bool = False,
        max_length: int = 192,
        seed: int = 42,
    ) -> None:
        self.settings = {
            "encoder": encoder, "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "usage_loss_weight": usage_loss_weight, "freeze_encoder": freeze_encoder,
            "max_length": max_length, "seed": seed,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(encoder)
        self.network: RouterNetwork | None = None
        self.usage_names: list[str] = []

    def _encode(self, prompts: Sequence[str]) -> dict[str, torch.Tensor]:
        """Tokenise a batch and move it to the device."""
        batch = self.tokenizer(
            list(prompts), padding=True, truncation=True,
            max_length=self.settings["max_length"], return_tensors="pt",
        )
        return {key: batch[key].to(_device()) for key in ("input_ids", "attention_mask")}

    def fit(self, prompts: Sequence[str], success: np.ndarray, usages: Sequence[str]) -> "TransformerRouter":
        """Minimise BCE(success) + weight * CE(usage) with AdamW and linear decay."""
        cfg = self.settings
        set_seed(cfg["seed"])
        self.usage_names = sorted(set(usages))
        encoder = AutoModel.from_pretrained(cfg["encoder"])
        self.network = RouterNetwork(encoder, success.shape[1], len(self.usage_names)).to(_device())
        if cfg["freeze_encoder"]:
            self.network.encoder.requires_grad_(False)
        targets = torch.tensor(success, dtype=torch.float32, device=_device())
        labels = torch.tensor([self.usage_names.index(u) for u in usages], device=_device())
        # Randomly initialised heads need larger steps than the pretrained encoder.
        heads = [*self.network.success_head.parameters(), *self.network.usage_head.parameters()]
        groups = [{"params": heads, "lr": cfg["lr"] * 20}]
        if not cfg["freeze_encoder"]:
            groups.append({"params": self.network.encoder.parameters(), "lr": cfg["lr"]})
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        steps = cfg["epochs"] * -(-len(prompts) // cfg["batch_size"])
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.05, total_iters=steps)
        generator = torch.Generator().manual_seed(cfg["seed"])
        self.network.train()
        for _ in range(cfg["epochs"]):
            for index in torch.randperm(len(prompts), generator=generator).split(cfg["batch_size"]):
                success_logits, usage_logits = self.network(**self._encode([prompts[i] for i in index]))
                index = index.to(_device())
                loss = nn.functional.binary_cross_entropy_with_logits(success_logits, targets[index])
                loss = loss + cfg["usage_loss_weight"] * nn.functional.cross_entropy(usage_logits, labels[index])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
        self.network.eval()
        return self

    @torch.no_grad()
    def _forward(self, prompts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Batched inference returning success and usage probabilities."""
        if self.network is None:
            raise RuntimeError("Call fit() or load() first.")
        success, usage = [], []
        for start in range(0, len(prompts), 64):
            success_logits, usage_logits = self.network(**self._encode(prompts[start : start + 64]))
            success.append(success_logits.sigmoid().cpu())
            usage.append(usage_logits.softmax(-1).cpu())
        return torch.cat(success).numpy(), torch.cat(usage).numpy()

    def predict_success(self, prompts: Sequence[str]) -> np.ndarray:
        """Probability of success for each tier."""
        return self._forward(prompts)[0]

    def predict_usage(self, prompts: Sequence[str]) -> tuple[list[str], np.ndarray]:
        """Usage probabilities from the auxiliary head."""
        return self.usage_names, self._forward(prompts)[1]

    def save(self, folder: Path) -> None:
        """Save weights and settings."""
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.network.state_dict(), folder / "weights.pt")
        meta = {"settings": self.settings, "usages": self.usage_names,
                "n_tiers": self.network.success_head.out_features}
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @staticmethod
    def load(folder: Path) -> "TransformerRouter":
        """Rebuild the network and load its weights."""
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        router = TransformerRouter(**meta["settings"])
        router.usage_names = meta["usages"]
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(meta["settings"]["encoder"]))
        router.network = RouterNetwork(encoder, meta["n_tiers"], len(router.usage_names))
        router.network.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
        router.network.to(_device()).eval()
        return router
