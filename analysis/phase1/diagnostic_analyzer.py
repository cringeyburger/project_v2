import torch
from analysis.common import TRMAnalyzer


class DiagnosticAnalyzer(TRMAnalyzer):
    def __init__(self, checkpoint_path: str, data_path: str, device: str = "cuda"):
        super().__init__(checkpoint_path, data_path, device)
        # Sudoku indices for constraints
        self.rows_idx = None
        self.cols_idx = None
        self.boxes_idx = None
        self._precompute_sudoku_indices()

    def _precompute_sudoku_indices(self):
        # 9x9 indices
        rows = []
        for r in range(9):
            rows.append(list(range(r * 9, (r + 1) * 9)))

        cols = []
        for c in range(9):
            cols.append(list(range(c, 81, 9)))

        boxes = []
        for br in range(3):
            for bc in range(3):
                box = []
                for r in range(3):
                    for c in range(3):
                        idx = (br * 3 + r) * 9 + (bc * 3 + c)
                        box.append(idx)
                boxes.append(box)

        self.rows_idx = torch.tensor(rows, device=self.device)
        self.cols_idx = torch.tensor(cols, device=self.device)
        self.boxes_idx = torch.tensor(boxes, device=self.device)

    def compute_hard_intrinsic_energy(self, logits: torch.Tensor):
        """
        Computes discrete constraint violations (non-differentiable ground truth).
        Args:
            logits: (B, 81, V) or (B, Seq, V) - we focus on 81 Sudoku cells.
        Returns:
            total_violations: (B,)
            breakdown: dict
        """
        # Argmax
        preds = logits.argmax(dim=-1)  # (B, 81) assuming sliced

        # Helper count
        def count_conflicts(indices_group):
            # indices_group: (9, 9) - 9 groups of 9 indices
            # gathered: (B, 9, 9)
            # Use advanced indexing correctly
            gathered = preds[:, indices_group]

            # Check duplicates in last dim (9)
            # Efficient way: ensure unique non-zero/non-pad values?
            # Assuming values 1-9. 0/pad might be ignored or penalized?
            # Sudoku digits are usually token IDs. We need to know the mapping.
            # Assuming for now standard mapping or just checking duplicates.

            conflicts = 0
            # Brute force per group for correctness? Or vectorized?
            # Vectorized: sort and diff?
            sorted_vals, _ = torch.sort(gathered, dim=-1)
            # A conflict is when sorted_vals[..., i] == sorted_vals[..., i+1] (and not padding)
            # This counts pairs. E.g. [1, 1, 1] -> 2 conflicts.
            # Usually strict sudoku: set(group) should have size 9.
            # Violations = 9 - len(unique).

            # Since torch.unique is not batch-friendly for counts, let's iterate groups?
            # (Analysis only, speed is fine)
            batch_violations = torch.zeros(preds.shape[0], device=self.device)

            for b_i in range(preds.shape[0]):
                v_count = 0
                for g_i in range(9):
                    vals = gathered[b_i, g_i]
                    # Filter padding/empty if needed? Assuming fully filled prediction for energy.
                    # Or input-masked?
                    # Let's count duplicates of VALID digits (assuming > 0? or specific ID range?)
                    # For now just count logical duplicates including whatever the model predicts.
                    uniques = torch.unique(vals)
                    v_count += 9 - len(uniques)
                batch_violations[b_i] = v_count

            return batch_violations

        row_v = count_conflicts(self.rows_idx)
        col_v = count_conflicts(self.cols_idx)
        box_v = count_conflicts(self.boxes_idx)

        return row_v + col_v + box_v, {"row": row_v, "col": col_v, "box": box_v}

    def compute_soft_intrinsic_energy(self, logits: torch.Tensor):
        """
        Computes differentiable surrogate energy.
        Strategy: Soft-Constraint Satisfaction.
        Ideally: One-hot vectors sum to 1.

        Paper approach often:
        For a set of 9 cells, the sum of their prob vectors should be the all-ones vector (1, 1, ..., 1) for digits 1-9.
        i.e. Expected count of digit '1' in the row is 1.0.

        SoftEnergy = Sum_groups Sum_digits ( (Sum_{cell in group} P(cell, digit)) - 1 )^2
        """
        probs = torch.softmax(logits, dim=-1)  # (B, Seq, V)

        # Identify digit range. Assuming tokenizer: [pad, 1, 2, ... 9, ...]
        # We need the indices corresponding to digits 1-9.
        # Assuming metadata is available or passed.
        # For Sudoku dataset, usually vocab is trivial. Let's assume indices 1..9 are digits.
        digit_indices = torch.arange(1, 10, device=self.device)

        # Extract prob of digits: (B, 81, 9)
        digit_probs = probs[:, :, digit_indices]  # Be careful with vocabulary mapping!

        def calc_soft_group(indices_group):
            # indices_group: (9, 9)
            # gathered: (B, 9, 9, 9_digits) corresponding to (Group, CellInGroup, DigitProb)
            # We want to select the cells for each group.
            # indices_group flattened is 81.

            # Gather is tricky with 3D.
            # Let's select:
            # digit_probs: (B, 81, 9)
            # indices: (9, 9)

            # Expansion for batch:
            g_probs = digit_probs[
                :, indices_group, :
            ]  # (B, 9, 9, 9) ? torch indexing handles this?
            # Tensor indexing: digit_probs[:, indices_group] -> (B, 9, 9, 9) Yes.

            # Sum prob over cells in group (dim 2):
            # resulting shape: (B, 9, 9_digits) -> Expected count of each digit in each group.
            digit_counts_exp = g_probs.sum(dim=2)

            # We want each count to be 1.0
            penalty = (digit_counts_exp - 1.0) ** 2

            # Sum over digits and groups
            return penalty.sum(dim=(1, 2))

        return (
            calc_soft_group(self.rows_idx)
            + calc_soft_group(self.cols_idx)
            + calc_soft_group(self.boxes_idx)
        )

    def compute_intrinsic_gradient(self, z: torch.Tensor, model, current_data):
        """
        Computes gradient of Soft Intrinsic Energy w.r.t z.
        CRITICAL: READ-ONLY. NO UPDATES.
        """
        z_detached = z.detach().requires_grad_(True)

        # Forward pass from z to y (logits)
        # We need to access the appropriate part of the model.
        # Usually: y = model.inner.lm_head(model.inner.output_norm(z))
        # But wait, z iterates. y comes from y state or z state?
        # In TRM original: y is the separate state?
        # In TRM Attention: z -> (Attention) -> z_new. y is decoded from z?
        # NO: TRM has 'output' decoded from... wait.
        # Let's check trm.py forward pass.
        # It returns 'outputs' dict containing 'logits'.
        # Logits come from `self.lm_head(self.norm(hidden_states))` where hidden_states is usually Z_L or output of block.

        # We need to simulate the decoding step cleanly.
        # Assuming z is the latent state at end of step t.

        # Standard TRM:
        # Output is `self.lm_head(self.norm(hidden_states))`
        # We assume z passed here is that hidden_state.

        # Safe decoding
        with torch.enable_grad():
            # In TRM, z_H is already normalized by the last block of L_level.
            # Output generation: output = self.lm_head(z_H)[:, self.puzzle_emb_len :]

            # 1. Project to logits
            full_logits = model.inner.lm_head(z_detached)

            # 2. Slice to get the puzzle part (Sudoku grid)
            puzzle_logits = full_logits[:, model.inner.puzzle_emb_len :]

            # Compute Soft Energy
            energy = self.compute_soft_intrinsic_energy(puzzle_logits).sum()

            # Gradient
            # We are in enable_grad context, so this works.
            # z_detached has requires_grad=True
            grad = torch.autograd.grad(energy, z_detached)[0]

        return grad

    def config_maze_tokens(self):
        # Maze Token Map (Derived from build_maze_dataset.py)
        # CHARSET = "# SGo"
        # Pad=0
        # #: 1
        #  : 2
        # S: 3
        # G: 4
        # o: 5
        self.WALL_ID = 1
        self.SPACE_ID = 2
        self.START_ID = 3
        self.GOAL_ID = 4
        self.PATH_ID = 5

    def compute_maze_hard_energy(self, logits: torch.Tensor, inputs: torch.Tensor):
        """
        Hard Energy = Invalid Steps (Path on Wall) + Distance to Goal.
        inputs: (B, 900) - 30x30 flattened
        """
        preds = logits.argmax(dim=-1)  # (B, 900)

        # 1. Invalid Steps (Path on Wall)
        # Wall is where inputs == WALL_ID
        is_wall = inputs == self.WALL_ID
        # Pred is Path (o) or Start/Goal overwriting?
        # Usually model predicts 'o' for path. 'S' and 'G' are static.
        is_pred_path = preds == self.PATH_ID

        collisions = (is_wall & is_pred_path).float().sum(dim=-1)  # (B,)

        # 2. Distance to Goal
        # Find Goal location in inputs
        # inputs: (B, 900)
        # Goal index can be found by argmax of (inputs==GOAL_ID)
        # Note: If multiple goals? usually 1.
        goal_mask = inputs == self.GOAL_ID
        # If no goal (sanity check), 0 dist.

        # Find "Head" of path?
        # TRM predicts the WHOLE path at once.
        # "Distance" in intrinsic energy usually refers to "How far is the path from solving?"
        # i.e. Minimum distance from any 'o' pixel to 'G'.
        # If 'o' touches 'G', dist is 0.
        # If 'o' is far, dist is high.

        # Heuristic: Min L1 distance from any predicted 'o' to Goal.
        # Grid 30x30.
        B = logits.shape[0]
        distances = torch.zeros(B, device=self.device)

        # For each batch (efficiency warning: loop 50 samples is fine)
        for b in range(B):
            g_idx = (inputs[b] == self.GOAL_ID).nonzero()
            if len(g_idx) == 0:
                continue
            g_y, g_x = divmod(g_idx[0].item(), 30)

            p_indices = (preds[b] == self.PATH_ID).nonzero()
            if len(p_indices) == 0:
                # No path, max energy?
                distances[b] = 60.0  # Max dist 30+30
                continue

            # p_indices are (N, 1) or (N,)
            p_y = p_indices.div(30, rounding_mode="floor")
            p_x = p_indices % 30
            # L1 dist
            dists = torch.abs(p_y - g_y) + torch.abs(p_x - g_x)
            distances[b] = dists.min()

        return collisions + distances, {"collisions": collisions, "dist": distances}

    def compute_maze_soft_energy(self, logits: torch.Tensor, inputs: torch.Tensor):
        """
        Soft Energy = Soft Wall Collisions + Soft Distance.
        """
        probs = torch.softmax(logits, dim=-1)  # (B, 900, V)

        # 1. Soft Wall Collisions
        # Sum of Prob(Path) where Input is Wall.
        is_wall = (inputs == self.WALL_ID).float()  # (B, 900)
        prob_path = probs[:, :, self.PATH_ID]  # (B, 900)

        soft_collisions = (prob_path * is_wall).sum(dim=-1)  # (B,)

        # 2. Soft Distance
        # Expected position of 'o'?
        # Hard with multi-modal distribution.
        # Alternative: Soft-Min Distance?
        # Sum_{pixels} Prob(Path)_i * Dist(i, Goal).
        # We want to MINIMIZE this weighted sum?
        # No, if we fill the whole grid with 'o', weighted sum is huge.
        # We want 'o' to be concentrated NEAR the goal.
        # Actually, "Energy" should be minimized.
        # If we have a path connected to goal, energy is low.
        # Let's use: Sum_{pixels} Prob(Path)_i * (Dist(i, Goal) / MaxDist).
        # This encourages 'o' to appear closer to goal.
        # But valid path needs to start at S.
        # This proxy is imperfect but differentiable.

        # Precompute distance map for each goal?
        # Expensive per batch.
        # Approx: Use CoM of Path Probability?
        # CoM = Sum(Pos * Prob) / Sum(Prob)
        # Dist = ||CoM - Goal||

        B = logits.shape[0]
        soft_dists = torch.zeros(B, device=self.device)

        grid_h, grid_w = 30, 30
        y_coords = (
            torch.arange(grid_h, device=self.device).repeat_interleave(grid_w).float()
        )
        x_coords = torch.arange(grid_w, device=self.device).repeat(grid_h).float()

        for b in range(B):
            g_idx = (inputs[b] == self.GOAL_ID).nonzero()
            if len(g_idx) == 0:
                continue
            g_y, g_x = divmod(g_idx[0].item(), 30)

            p_probs = probs[b, :, self.PATH_ID]  # (900,)
            total_mass = p_probs.sum() + 1e-6

            com_y = (p_probs * y_coords).sum() / total_mass
            com_x = (p_probs * x_coords).sum() / total_mass

            # Distance from CoM to Goal
            d = torch.abs(com_y - g_y) + torch.abs(com_x - g_x)

            # Scale by total mass? If mass is 0 (no path), energy?
            # If mass is low, CoM is unstable.
            # Let's add penalties for low mass (empty path).
            mass_penalty = 1.0 / total_mass

            soft_dists[b] = d + mass_penalty

        return soft_collisions + soft_dists

    @staticmethod
    def apply_norm(model, z):
        # Deprecated helper
        pass
