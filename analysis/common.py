import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1
from training.puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig
from training.pretrain_trm import PretrainConfig


class TRMAnalyzer:
    def __init__(self, checkpoint_path: str, data_path: str, device: str = "cuda"):
        self.checkpoint_path = checkpoint_path
        self.data_path = data_path
        self.device = device
        self.config = self._load_config()
        self.model = self._load_model()
        self.dataset = self._load_dataset()

    def _load_config(self) -> PretrainConfig:
        config_path = os.path.join(
            os.path.dirname(self.checkpoint_path), "all_config.yaml"
        )
        print(f"Loading config from {config_path}")
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)
        return PretrainConfig(**config_dict)

    def _load_dataset(self):
        print(f"Loading dataset from {self.data_path}")
        # Create a dummy config for dataset loading
        ds_config = PuzzleDatasetConfig(
            seed=42,
            dataset_paths=[self.data_path],
            global_batch_size=1,  # We only need one sample for visualization
            test_set_mode=True,
            epochs_per_iter=1,
            rank=0,
            num_replicas=1,
        )
        return PuzzleDataset(ds_config, split="test")

    def _load_model(self):
        print("Initializing model...")
        # We need metadata to initialize the model
        # Temporarily load dataset to get metadata
        temp_ds = self._load_dataset()
        metadata = temp_ds.metadata

        # Create model config dict
        model_cfg = dict(
            **self.config.arch.__pydantic_extra__,
            batch_size=1,
            vocab_size=metadata.vocab_size,
            seq_len=metadata.seq_len,
            num_puzzle_identifiers=metadata.num_puzzle_identifiers,
            causal=False,
        )

        model = TinyRecursiveReasoningModel_ACTV1(model_cfg)

        print(f"Loading weights from {self.checkpoint_path}")
        state_dict = torch.load(self.checkpoint_path, map_location=self.device)

        # Fix: Strip _orig_mod prefix if present (from torch.compile)
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod.model."):
                new_state_dict[k[16:]] = v
            elif k.startswith("_orig_mod."):
                new_state_dict[k[10:]] = v
            elif k.startswith("model."):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v

        model.load_state_dict(new_state_dict)
        model.to(self.device)
        model.eval()
        return model

    def plot_sudoku(self, inputs, preds, labels, entropy, step, save_path):
        """
        Plots the Sudoku grid with Uncertainty.
        - Black Text: Given digits (inputs)
        - Dark Green/Red Text: Correct/Incorrect predictions
        - Orange Background: High Confidence (Low Entropy)
        """
        inputs = inputs.cpu().numpy()
        preds = preds.cpu().numpy()
        labels = labels.cpu().numpy()
        entropy = entropy.cpu().numpy()

        pad_id = self.dataset.metadata.pad_id

        # Sudoku is 9x9 = 81 tokens.
        if len(preds) > 81:
            preds = preds[:81]
            inputs = inputs[:81]
            labels = labels[:81]
            entropy = entropy[:81]

        grid_inputs = inputs.reshape(9, 9)
        grid_preds = preds.reshape(9, 9)
        grid_labels = labels.reshape(9, 9)
        grid_entropy = entropy.reshape(9, 9)

        # Normalize entropy for visualization (0 to ~2.3 for 10 classes)
        max_entropy = np.log(self.dataset.metadata.vocab_size)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(0, 9)
        ax.set_ylim(9, 0)
        ax.set_xticks([])
        ax.set_yticks([])

        # Draw grid lines
        for i in range(10):
            lw = 2 if i % 3 == 0 else 0.5
            ax.axhline(i, color="black", lw=lw)
            ax.axvline(i, color="black", lw=lw)

        # Fill numbers
        for r in range(9):
            for c in range(9):
                val_input = grid_inputs[r, c]
                val_pred = grid_preds[r, c]
                val_label = grid_labels[r, c]
                val_entropy = grid_entropy[r, c]

                x_pos = c + 0.5
                y_pos = r + 0.5

                # Logic:
                # Based on debug:
                # 0: PAD
                # 1: EMPTY (Mask)
                # 2-10: Digits 1-9

                EMPTY_TOKEN = 1

                # Helper to map token to digit string
                def get_digit_str(token):
                    if token <= 1:
                        return ""  # 0 or 1 is empty/pad
                    return str(token - 1)  # 2->1, 10->9

                if val_input != EMPTY_TOKEN and val_input != pad_id:  # Given
                    # We print the value directly.
                    ax.text(
                        x_pos,
                        y_pos,
                        get_digit_str(val_input),
                        ha="center",
                        va="center",
                        fontsize=16,
                        color="black",
                        weight="bold",
                    )

                    # Background: Light Grey for givens
                    rect = plt.Rectangle((c, r), 1, 1, facecolor="#eeeeee")
                    ax.add_patch(rect)

                else:  # Empty, show prediction
                    # Text Color
                    # Use Dark Green for correct, Red for incorrect
                    color = "darkgreen" if val_pred == val_label else "red"
                    text = get_digit_str(val_pred)

                    # Uncertainty Visualization
                    # Alpha = 1 - (H / H_max)
                    # Low Entropy -> High Alpha (Solid)
                    # High Entropy -> Low Alpha (Transparent/White)
                    confidence = 1.0 - (val_entropy / max_entropy)
                    confidence = np.clip(confidence, 0.0, 1.0)

                    # Enhance gradient visibility: Square root to boost mid-range confidence
                    # This makes the transition from white to color more visible earlier
                    confidence_vis = np.power(confidence, 0.5)

                    # Background color based on uncertainty.
                    # Use Orange for better visibility than Gold/Yellow
                    rect = plt.Rectangle(
                        (c, r), 1, 1, facecolor="orange", alpha=confidence_vis * 0.5
                    )  # 0.5 max opacity to keep text readable
                    ax.add_patch(rect)

                    ax.text(
                        x_pos,
                        y_pos,
                        text,
                        ha="center",
                        va="center",
                        fontsize=16,
                        color=color,
                        weight="bold" if confidence > 0.9 else "normal",
                    )

                    # Display numerical entropy at the bottom
                    ax.text(
                        x_pos,
                        y_pos + 0.35,
                        f"{val_entropy:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="black",
                        alpha=0.7,
                    )

        ax.set_title(f"{step}", fontsize=20)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()


def check_sudoku_constraints(grid: np.ndarray, empty_token: int = 1) -> int:
    """
    Calculates the 'Constraint Energy' (number of violations).
    Energy = (Row Duplicates) + (Col Duplicates) + (Box Duplicates).
    Ignores empty tokens.
    """
    violations = 0

    # Rows
    for r in range(9):
        row = grid[r, :]
        row = row[row != empty_token]
        violations += len(row) - len(np.unique(row))

    # Cols
    for c in range(9):
        col = grid[:, c]
        col = col[col != empty_token]
        violations += len(col) - len(np.unique(col))

    # Boxes
    for br in range(3):
        for bc in range(3):
            box = grid[br * 3 : (br + 1) * 3, bc * 3 : (bc + 1) * 3].flatten()
            box = box[box != empty_token]
            violations += len(box) - len(np.unique(box))

    return violations
