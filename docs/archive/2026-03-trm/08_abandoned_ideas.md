# Abandoned Ideas and Theoretical Graveyard

In the pursuit of stable, deeply mechanistic recursive algorithms, we generated several hypotheses that, under rigorous scrutiny, were deemed mathematically unsound or practically fragile. This document archives those ideas to prevent future retreading.

## 1. SuRe v10: "The Subtractive Ghost" (Constraint Satisfaction Neural Solver)

**The Hypothesis:**
Instead of starting with a random dense vector and additively trying to construct the "correct" answer (which is prone to hallucination), what if the network acted as a pure Constraint Satisfaction Problem (CSP) elimination engine?

**The Proposed Architecture:**
1. **The Marble Block Initialization:** Initialize the state `y` not with noise, but with the normalized mathematical sum of *all* possible valid answer token embeddings (e.g., an equal superposition of digits 1-9 for Sudoku). The answer is guaranteed to be contained within this block.
2. **Dual-Stream Decoupling:** Maintain `z` (The Ghost) for high-dimensional recursive exploration, and `y` (The Answer) simply holds the superimposed tokens.
3. **The Subtractive Gate:** The interaction from `z` to `y` is strictly multiplicative (masking). `z` outputs a sigmoid mask between [0, 1].
   `y_new = y_old * mask(z)`

**The Logic:**
The network cannot "write" new flawed data into the answer; it can only "chisel away" (attenuate) embeddings representing invalid tokens based on the rules it discovers. The answer monotonically converges as probabilities are shaved off.

**Why We Abandoned It (The Fatal Flaw):**
*The Chisel Slip.* 
In additive neural networks (TRM, SuRe v1-9), if the model makes a poor gradient update and drifts away from the correct solution, it retains the capacity to recover in subsequent steps by adding vectors pulling it back.

The Subtractive Ghost, however, is **irreversible**. Because the update rule is strictly multiplicative (`* mask`), if the model makes a single error at step $t=1$ and outputs a `0` for the correct token embedding, that information is permanently destroyed ($0 \times \text{anything} = 0$). 

Furthermore, applying chained sigmoidal tracking ($<1.0$) across $T=16$ steps guarantees extreme vanishing magnitudes for the `y` tensor, inevitably forcing the network into numerical zero without complex, disruptive LayerNorm rescaling after every subtraction. The system demanded zero error tolerance, making it fundamentally incompatible with stochastic neural optimization.

## 2. Pure Burst Mode Evaluation (without Training Consistency)
*See SuRe v5-v8 era.*

**The Hypothesis:**
During training, if we force the model to solve the problem in a high number of steps ($H=16$), but evaluate it forcing it to answer rapidly in a "Burst" ($H=3$), we might encourage the model to learn incredibly aggressive gradient steps, thereby achieving higher efficiency later.

**Why We Abandoned It:**
The model learned to rely on the "cushion" of 16 steps. It structured its internal energy landscape such that the early steps (1-5) were used strictly for broad spatial mapping (the random walk phase seen in Phase 1 diagnostics), only beginning to descend the gradient sharply towards the end of the horizon. When evaluated at $H=3$, we essentially truncated the optimizer before it had even begun descent. If we want $H=3$ speed, we must train the model with an $H=4$ to $12$ randomized horizon to teach it to act instantly.
