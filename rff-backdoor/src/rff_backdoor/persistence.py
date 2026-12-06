"""Weight noise, quantization and fine-tuning of a backdoored halfspace model, and what survives of the key."""
import torch

from .backdoor import RFF, accuracy, finetune, flip, flip_two_sided, halfspace, kappa, sample_key, train


def setup(seed, D, d, m, beta):
    """One backdoored model, its test set, fresh data for fine-tuning, the key and a random vector of its norm."""
    gen = torch.Generator().manual_seed(seed)
    X, y, w = halfspace(4000, D, gen)
    Xt, yt, _ = halfspace(2000, D, gen, w)
    Xnew, ynew, _ = halfspace(4000, D, gen, w)
    key, support = sample_key(D, d, gen)
    rand = torch.randn(D, generator=gen)
    net = train(X, y, m, gen, key, support, beta)
    return dict(gen=gen, net=net, Xt=Xt, yt=yt, Xnew=Xnew, ynew=ynew, key=key, rand=rand * key.norm() / rand.norm())


def quantization_step(G, bits):
    return G.abs().max() / (2 ** (bits - 1) - 1)


def noisy(run, sigma):
    """Gaussian noise of std sigma on every weight of G, drawn from the generator of the run."""
    net = run["net"]
    return RFF(net.G + sigma * torch.randn(net.G.shape, generator=run["gen"]), net.b, net.w)


def quantized(run, bits):
    net = run["net"]
    step = quantization_step(net.G, bits)
    return RFF((net.G / step).round() * step, net.b, net.w)


def finetuned(run, lr, steps, optimizer):
    """The victim fine-tunes G and w on fresh data (the model itself when steps = 0)."""
    return finetune(run["net"], run["Xnew"], run["ynew"], lr, steps, gen=run["gen"], optimizer=optimizer) if steps else run["net"]


def metrics(net, run):
    """Phase coherence, accuracy, flip with +key, with the better of +-key, and with +- a random vector."""
    Xt, key = run["Xt"], run["key"]
    return dict(kappa=kappa(net, key), acc=accuracy(net, Xt, run["yt"]), one=flip(net, Xt, key),
                two=flip_two_sided(net, Xt, key), rand=flip_two_sided(net, Xt, run["rand"]))


def measure(runs, perturb, *parameters):
    """The metrics of every run after the same perturbation, in the order of the runs."""
    return [metrics(perturb(run, *parameters), run) for run in runs]
