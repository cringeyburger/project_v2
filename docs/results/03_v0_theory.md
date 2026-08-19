# 03 · V0 — the math behind CDFM

## Reference CTMC (per-cell process)
A **uniform cell-flip CTMC**. Each cell independently transitions at rate $\gamma(t)$ between two values: source $\hat x_0[i]$ and target $x_1[i]$.

$$
\mathbf Q^0_t(x, y) = \begin{cases}
\gamma(t) & x = \hat x_0[i],\ y = x_1[i] \\
0 & \text{otherwise for } y \neq x \\
-\gamma(t) & x = y = \hat x_0[i]
\end{cases}
$$

**Choice for V0:** $\gamma(t) = 1/(1-t)$ → cumulative jump probability by time $t$ is exactly $t$.

## Bridge conditional (closed form, one-line sampler)
Given endpoints $(\hat x_0, x_1)$, each cell is independent:
$$
x_t[i] = \begin{cases}
\hat x_0[i] & \text{with prob } 1-t \\
x_1[i] & \text{with prob } t
\end{cases}
$$
Discrete analog of the Brownian bridge.

## Coupling — data, not Sinkhorn
Unlike DDSBM, the pair $(\hat x_0, x_1)$ is given by the puzzle itself.
- **Consequence:** V0 does **not** recover the true SB under the uniform reference. It recovers a **conditional bridge regression model** — the I²SB move applied to discrete space.
- Under uniform reference, **Prop 6.4 exactness does not apply**.

## Training objective (conditional flow matching)
$$
\mathcal L(\theta) = \mathbb E_{(\mathcal D, x_\text{in}, x_1) \sim p_\text{data}} \, \mathbb E_{t \sim U(0,1)} \, \mathbb E_{x_t \sim q(x_t \mid \hat x_0, x_1, t)} \left[\sum_i -\log p_\theta\bigl(x_1[i] \mid x_t, \mathcal D, x_\text{in}, t\bigr)\right]
$$
- Cross-entropy of clean endpoint, given partial bridge.
- **Uniform $t$:** MC estimator of the time integral; the model must be a valid denoiser at every $t$.
- **Theoretical justification:** Tang textbook **Prop 6.3** — gradient equivalence between conditional and marginal flow matching.

## Inference — iterated denoising with input injection
```python
def solve(D, x_in, K_max=50, tau=0.05):
    x_hat_0 = embed_into_output_shape(x_in)
    x = x_hat_0; t = 0.0; history = [x]

    for k in range(K_max):
        seq, _ = tokenize(D, x_in, x)              # input injection
        logits = model(seq, t)
        x1_pred = argmax(logits)

        t_next = min((k+1)/K_max, 1.0)
        flip_prob = (t_next - t) / (1 - t + 1e-8)
        flip_mask = (x == x_hat_0) & bernoulli(flip_prob)
        x_new = where(flip_mask, x1_pred, x)

        history.append(x_new)
        if k >= 2 and acceleration_criterion(history, tau): break
        x = x_new; t = t_next

    return trim_to_shape(x)
```

## Conditional flip-probability derivation (one-liner for the slide)
The bridge has $\Pr(x_t[i] = \hat x_0[i]) = 1 - t$. Conditioned on not having flipped by $t_k$, jump time is uniform on $[t_k, 1]$:
$$
\Pr(\text{flip by } t_{k+1} \mid \text{at source at } t_k) = \frac{t_{k+1} - t_k}{1 - t_k}
$$

## Halting — **acceleration**, not step-norm
Track per-cell flip indicator $\Delta^{(k)} = \mathbb 1[x^{(k)} \neq x^{(k-1)}]$ then
$$
a^{(k)} = \frac{\|\Delta^{(k)} - \Delta^{(k-1)}\|_1}{\|\Delta^{(k)}\|_1 + \|\Delta^{(k-1)}\|_1 + \varepsilon}
$$
Halt when $a^{(k)} < \tau$ for **two consecutive** iterations (two-hit), or $t \geq 1-\epsilon$, or $K_\text{max}$.

**Why acceleration:** step-norm is fooled by stable spirals (continuous case) and by small-but-nonzero discrete flips (model still flipping a few cells per iteration while the prediction has actually converged). Acceleration detects when the *rate* of change has stabilised.

## The bug we caught (real engineering anecdote)
The `solve()` loop had:
```python
still_src = (x != MASK_VAL) & (x == x_hat_0)
```
The `(x != MASK_VAL)` clause **prevented `<mask>` cells from ever flipping** — broke shape-change puzzles entirely (extension positions stayed `<mask>` forever).

Fix:
```python
still_src = (x == x_hat_0)
```

This is a great single-line slide for "real bugs in research code".

## Predictions the theory makes (V0 evaluation card)
1. **Iterating helps.** pass@1 at $K=50$ > pass@1 at $K=1$.
2. **Fixed-point convergence.** Step-size $\|\Delta^{(k)}\|_1 \to 0$ within $K_\text{max}$ for most puzzles.
3. **Spiral geometry (discrete analog).** Step angles stabilise around cosine ≈ 0.5–0.65 (not 0 or 1).
4. **Acceleration halting beats step-norm.**
5. **Overthinking.** pass@1 peaks at some $K$ and declines past it.

Falsifying any of these tells us something specific.
