# Generative Modeling via Drifting — Implementation Spec

---

## Overview

A neural network f : R^C -> R^D takes noise input e ~ p_e and produces output x = f(e). The output distribution is q = f#p_e (the pushforward of p_e under f).

When f is updated during training, a sample drifts implicitly: x_{i+1} = x_i + Dx_i, where Dx_i := f_{i+1}(e) - f_i(e).

A drifting field V computes the target drift from the current sample:

x_{i+1} = x_i + V_{p,q_i}(x_i). (2)

The training update rule is:

f_{theta_{i+1}}(e) <- f_{theta_i}(e) + V_{p,q_{theta_i}}(f_{theta_i}(e)). (5)

The corresponding loss:

L = E_e[ || f_theta(e) - stopgrad( f_theta(e) + V_{p,q_theta}(f_theta(e)) ) ||^2 ] (6)

The stop-gradient provides a frozen state from the last iteration.

---

## Drifting Field

The field V_{p,q} combines attraction toward real data (V+) and repulsion from generated data (V-):

V_{p,q}(x) = (1 / Z_p Z_q) E_{p,q}[ k(x, y+) k(x, y-) (y+ - y-) ] (11)

where:

V+_p(x) := (1/Z_p) E_p[ k(x, y+)(y+ - x) ],
V-_q(x) := (1/Z_q) E_q[ k(x, y-)(y- - x) ], (8)

Z_p(x) := E_p[k(x, y+)],
Z_q(x) := E_q[k(x, y-)]. (9)

### Kernel

k(x, y) = exp( -(1/tau) ||x - y|| ), (12)

where tau is a temperature and ||.|| is L2-distance.

Apply softmax normalization to compute k: logits are -(1/tau)||x-y|| with softmax taken over y. Apply an extra softmax normalization over the set of {x} within a batch.

### Stochastic Training

Expectations in Eq. (11) are approximated with empirical means over mini-batches. Each step draws N noise samples e ~ p_e, computes x = f_theta(e) ~ q, and reuses these as negative samples y- ~ q. Separately, N_pos data points y+ ~ p_data are sampled.

---

## Drifting on Images

The drifting loss operates directly on images (or latents). The generated images x = f_theta(e) and real data samples y+, y- are used as-is for computing the kernel and drift in the loss (6).

---

## Classifier-Free Guidance

Given class label c, positive samples are drawn y+ ~ p_data(.|c). Negative samples mix generated and unconditional real data:

q~(.|c) := (1 - gamma) q_theta(.|c) + gamma p_data(.|empty). (15)

At equilibrium q~(.|c) = p_data(.|c), yielding:

q_theta(.|c) = alpha p_data(.|c) - (alpha - 1) p_data(.|empty), (16)

where alpha = 1/(1-gamma) >= 1.

CFG is a training-time behavior by design: one-step (1-NFE) inference is preserved.

---

## Algorithm 1: Training Loss

```
# f: generator
# y_pos: [N_pos, D], data samples
e = randn([N, C])          # noise
x = f(e)                   # [N, D], generated samples
y_neg = x                  # reuse x as negatives
V = compute_V(x, y_pos, y_neg)
x_drifted = stopgrad(x + V)
loss = mse_loss(x - x_drifted)
```

Note: for brevity, here the negative samples y_neg are from the same batch of generated data, though they can include other sources of negatives.

## Algorithm 2: Computing the Drifting Field V

```python
def compute_V(x, y_pos, y_neg, T):
    # x: [N, D]
    # y_pos: [N_pos, D]
    # y_neg: [N_neg, D]
    # T: temperature

    # compute pairwise distance
    dist_pos = cdist(x, y_pos)  # [N, N_pos]
    dist_neg = cdist(x, y_neg)  # [N, N_neg]

    # ignore self (if y_neg is x)
    dist_neg += eye(N) * 1e6

    # compute logits
    logit_pos = -dist_pos / T
    logit_neg = -dist_neg / T

    # concat for normalization
    logit = cat([logit_pos, logit_neg], dim=1)

    # normalize along both dimensions
    A_row = logit.softmax(dim=-1)
    A_col = logit.softmax(dim=-2)
    A = sqrt(A_row * A_col)

    # back to [N, N_pos] and [N, N_neg]
    A_pos, A_neg = split(A, [N_pos,], dim=1)

    # compute the weights
    W_pos = A_pos                              # [N, N_pos]
    W_neg = A_neg                              # [N, N_neg]
    W_pos *= A_neg.sum(dim=1, keepdim=True)
    W_neg *= A_pos.sum(dim=1, keepdim=True)

    drift_pos = W_pos @ y_pos  # [N_x, D]
    drift_neg = W_neg @ y_neg  # [N_x, D]

    V = drift_pos - drift_neg
    return V
```

---

## Implementation Details

### Tokenizer

Generation is performed in latent space using the SD-VAE tokenizer, which produces a 32x32x4 latent space.

### Generator Architecture

The generator f_theta is a DiT-style Transformer.

- Input: (e, c, alpha) -> x, where e is Gaussian noise, c is a class label, alpha is CFG strength
- Input/output shape: 32x32x4 (SD-VAE latent space)
- Patch size: 2x2 -> 256 = 16x16 tokens
- Architecture: SwiGLU, RoPE, RMSNorm, QK-Norm
- Conditioning: adaLN-zero for (c, alpha), plus in-context conditioning tokens
- In-context tokens: 16 learnable tokens prepended to the sequence, formed by summing the projected conditioning vector with positional embeddings
- Output tokens are unpatchified back to target shape

### CFG Conditioning

At training time, a CFG scale alpha (Eq. 16) is randomly sampled. Negative samples are prepared based on alpha (Eq. 15), and the network is conditioned on this value. At inference time, alpha can be freely specified without retraining.

### Batching

When class labels are involved, a batch of N_c class labels is sampled. Algorithm 1 runs independently for each label. The effective batch size is B = N_c x N, consisting of N_c x N negatives and N_c x N_pos positives.

A "training epoch" is defined by generated samples: each iteration generates B samples, and one epoch = N_data/B iterations.

---

## Distance and Drift Normalization

### Distance Normalization

Normalize samples x in R^D by a scale S:

x~ := x / S (18)

S = (1/sqrt(D)) E_x E_y [||x - y||] (21)

S is computed as the empirical mean over all x, y pairs in a batch, reusing the cdist computation from Algorithm 2. Apply stop-gradient to S.

The kernel becomes:

k(x, y) = exp( -(1/tau~) ||x~ - y~|| ), (22)

where tau~ := tau * sqrt(D). This makes temperature tau independent of sample magnitude and dimensionality. Use tau in {0.02, 0.05, 0.2}.

### Drift Normalization

Normalize V by scale lambda:

V~ := V / lambda (23)

lambda = sqrt( E[ (1/D) ||V||^2 ] ) (25)

The expectation is replaced with the empirical mean over the batch.

### Final Loss

With normalized samples and drift:

L = MSE( x~ - sg( x~ + V~ ) ) (26)

### Multiple Temperatures

For each tau, compute the normalized drift V~_tau. Aggregate: V~ <- sum_tau V~_tau, then use in Eq. (26).

Temperatures are fixed at tau in {0.02, 0.05, 0.2} and do not require tuning.

---

## CFG Implementation Details

At training time, N_unc additional unconditional samples (real images from random classes) serve as extra negatives, weighted by factor w. For generated sample x, the effective negative distribution is:

q~(.|c) := ((N_neg-1) * q_theta(.|c) + N_unc*w * p_data(.|empty)) / ((N_neg-1) + N_unc*w)

This gives:

gamma = N_unc*w / ((N_neg-1) + N_unc*w)
alpha = ((N_neg-1) + N_unc*w) / (N_neg-1)

Given alpha, compute w accordingly for kernel weighting. The same w applies to global distance normalization.

At each iteration, alpha is randomly sampled from a pre-defined distribution (see Configuration below) and the resulting w is computed. alpha is a conditioning input to f_theta(e, c, alpha).

Inference remains one-step (1-NFE).

---

## Sample Queue

- Per-class queue: size 128
- Global unconditional queue (for CFG): size 1000
- Each step pushes 64 new real (positive/unconditional) samples with labels; earliest are dequeued
- Positive samples drawn from the corresponding class queue; unconditional from the global queue
- Sampling is without replacement

---

## Training Loop

Each training step:

1. Sample a batch (N_c) of class labels.
2. For each label c, sample a CFG scale alpha.
3. Sample a batch (N_neg) of noise e. Feed (e, c, alpha) to the generator f to produce generated samples.
4. Sample positive samples (same class, N_pos) and unconditional samples (for CFG, N_unc).
5. Compute the drifting loss on generated and real samples.
6. Run backpropagation and parameter update.

---

## Configuration (B/2, Latent)

### Generator Architecture

- arch: DiT-B/2
- input size: 32x32x4
- patch size: 2x2
- hidden dim: 768
- depth: 12
- register tokens: 16

### Generator Optimizer

- optimizer: AdamW (beta1 = 0.9, beta2 = 0.95)
- learning rate: 4e-4
- weight decay: 0.0
- warmup steps: 10k
- gradient clip: 2.0
- training steps: 200k
- training epochs: 1280
- EMA decay: {0.999, 0.9995, 0.9998, 0.9999}

### Drifting Loss

- class labels N_c: 128
- positive samples N_pos: 128
- generated samples N_neg: 64
- effective batch B (N_c x N_neg): 8192
- temperatures tau: {0.02, 0.05, 0.2} — one loss per tau, sum all

### CFG

- train: alpha range [1, 4]
- train: alpha sampling p(alpha) proportional to alpha^-5
- train: uncond samples N_unc: 32
- inference: alpha search [1.0, 3.5]

---

*Based on: Deng, Li, Li, Du, He — [arXiv:2602.04770v1](https://arxiv.org/abs/2602.04770v1)*
