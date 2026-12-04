from math import inf

import numpy as np
import torch

from auxfuncs_array import embedding, reorder_svm, upd_array
from cuda_score import score_losses


def gen_eval_batch(inds, cs, X_device, l_device, blocksize, device):
    """Return the weights, combination, and 0–1 loss of the first best candidate."""
    D = X_device.shape[1]
    use_complement = D > len(inds) // 2
    if use_complement:
        pool = torch.as_tensor(inds, device=device)
        positions = torch.arange(len(inds), device=device)

    weights, combinations, losses, errors = [], [], [], []
    for block in cs.split(blocksize):
        # A blocking copy bounds the work queued on the current stream.
        block_device = block.to(device=device, dtype=torch.long)
        anchors = block_device
        if use_complement:
            excluded = (block_device.unsqueeze(2) == pool).any(dim=1)
            remaining = positions.masked_fill(excluded, len(inds)).sort(dim=1).values[:, :D]
            anchors = pool[remaining]

        matrices = X_device[anchors]
        rhs = X_device.new_ones((len(anchors), D, 1))
        solutions, info = torch.linalg.solve_ex(matrices, rhs, check_errors=False)
        solutions = solutions.squeeze(-1)
        errors.append(info.ne(0).any())

        batch_losses = score_losses(solutions @ X_device.T, l_device, anchors)
        loss, index = batch_losses.min(dim=0)
        index = index.view(1)
        weights.append(solutions.index_select(0, index)[0])
        combinations.append(block_device.index_select(0, index)[0])
        losses.append(loss)

    loss, index = torch.stack(losses).min(dim=0)
    best, failed = torch.stack((index, torch.stack(errors).any())).tolist()
    if failed:
        raise torch.linalg.LinAlgError("Could not solve a candidate's linear system.")

    return weights[best], combinations[best].to(cs.dtype), loss.to(torch.long)


def E01_ICE(inds, X, l, poly_degree, blocksize, device = 'cuda', verbose=True):
    """Find a classifier with minimum 0–1 loss by incremental cell enumeration.

    The subset `inds` supplies candidate hyperplanes. Loss is evaluated over all
    rows of `X` with labels `l`. The result is (CPU weights, loss, combination).
    """
    l = torch.tensor(l)
    X = torch.tensor(X).to(torch.float64)
    pool_size = len(inds)
    if pool_size <= X.shape[1]:
        return (None, inf)

    X_embed = embedding(X, poly_degree)
    N, D = X_embed.shape
    X_device = X_embed.to(device)
    l_device = l.to(device=device, dtype=torch.int8)

    # For a complete search, try points near the SVM boundary first.
    if pool_size == N:
        inds = reorder_svm(X_embed, l)

    subset_size = min(D, pool_size - D)
    css = [torch.empty((1, 0), dtype=torch.int32) for _ in range(subset_size + 1)]
    opt_cnfg = (None, inf)
    best_loss = inf
    for n, i in enumerate(inds):
        if verbose:
            print(f'This is stage {n}')
        for d in reversed(range(min(subset_size, n + 1))):
            new_combinations = upd_array(i, css[d])
            if css[d + 1].size(1) == 0:
                css[d + 1] = new_combinations
            else:
                css[d + 1] = torch.cat((css[d + 1], new_combinations), dim=0)

        if css[subset_size].size(1) == 0:
            continue

        w_best, comb, loss = gen_eval_batch(inds, css[subset_size], X_device, l_device, blocksize, device)
        css[subset_size] = torch.empty((1, 0), dtype=torch.int32)
        loss_value = loss.item()
        if loss_value == 0:
            opt_cnfg = (w_best.cpu(), loss, comb.tolist())
            print(f'the optimal solution has been found {opt_cnfg}')
            return opt_cnfg
        if loss_value <= best_loss:
            best_loss = loss_value
            opt_cnfg = (w_best.cpu(), loss, comb)
            if verbose:
                print(f' the best configuration at stage {n} is {opt_cnfg}')

    return opt_cnfg


if __name__ == '__main__':
    def gen_gaussian(N, D, M, mean=0.0, std=1.0, seed=None):
 
        rng = np.random.default_rng(seed)
        X = rng.normal(loc=mean, scale=std, size=(N, D))
        Y = rng.choice([-1, 1], size=(M, N))
        return X, Y
    

    N, D = 50, 3

    
    X, Y = gen_gaussian(N, D, 5, seed = 1)
    # print(Y)

    X = np.unique(X, axis=0)
    y = Y[1, :].astype(int)
    
    inds = [i for i in range(N)]
    res= E01_ICE(inds, X, y,1,  int(3e5), 'cuda', verbose=False)
    print(f'\nthe optimal losses is {res}')
