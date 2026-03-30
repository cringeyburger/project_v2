from typing import Dict, Optional
import torch
import torch.distributed as dist
from dataset.common import PuzzleDatasetMetadata


class SudokuEvaluator:
    required_outputs = {"preds", "labels"}

    def __init__(
        self,
        data_path: str,
        eval_metadata: PuzzleDatasetMetadata,
    ):
        self.correct = 0
        self.total = 0

    def begin_eval(self):
        self.correct = 0
        self.total = 0

    def update_batch(
        self, batch: Dict[str, torch.Tensor], preds: Dict[str, torch.Tensor]
    ):
        # preds can contain "preds" (indices) or "logits" (scores)
        # ACTLossHead computes "preds" = argmax(logits, dim=-1)

        if "preds" in preds:
            predictions = preds["preds"]
        elif "logits" in preds:
            predictions = torch.argmax(preds["logits"], dim=-1)
        else:
            raise ValueError("preds dict must contain 'preds' or 'logits'")

        labels = batch["labels"]

        # Mask out ignore labels
        mask = labels != -100

        # Check correctness per token
        correct_tokens = (predictions == labels) & mask

        # For Sudoku, we usually care if the *entire* puzzle is correct,
        # or at least the accuracy on the filled cells.
        # Let's report Token Accuracy for now as it's more granular.

        self.correct += correct_tokens.sum().item()
        self.total += mask.sum().item()

    def result(
        self,
        save_path: Optional[str],
        rank: int,
        world_size: int,
        group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> Optional[Dict[str, float]]:
        # Reduce stats
        stats = torch.tensor(
            [self.correct, self.total], device="cuda", dtype=torch.float64
        )
        if world_size > 1:
            dist.all_reduce(stats, group=group)

        correct = stats[0].item()
        total = stats[1].item()

        accuracy = correct / total if total > 0 else 0.0

        return {"sudoku/accuracy": accuracy}
