import argparse
import copy
import os
import random
from collections import deque
from collections.abc import Iterator
from contextlib import nullcontext

import torch
from timm.optim import Muon
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm.auto import tqdm

from drift import drifting_loss, sample_alpha_power_law, sample_from_queue
from model import SmallDiT, count_parameters


def choose_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_cuda_bf16_autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def infinite_loader(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


def push_real_samples(
    data_iter: Iterator[tuple[torch.Tensor, torch.Tensor]],
    class_queues: dict[int, deque[torch.Tensor]],
    global_queue: deque[torch.Tensor],
    num_to_push: int,
) -> None:
    pushed = 0
    while pushed < num_to_push:
        images, labels = next(data_iter)
        flat = images.view(images.size(0), -1).cpu()
        labels = labels.cpu()

        take = min(num_to_push - pushed, flat.size(0))
        for i in range(take):
            sample = flat[i].clone()
            label = int(labels[i].item())
            class_queues[label].append(sample)
            global_queue.append(sample)
        pushed += take


def queues_ready(
    class_queues: dict[int, deque[torch.Tensor]],
    global_queue: deque[torch.Tensor],
    n_pos: int,
    n_unc: int,
) -> bool:
    min_class = min(len(q) for q in class_queues.values())
    return min_class >= n_pos and len(global_queue) >= max(1, n_unc)


@torch.no_grad()
def update_ema(ema_model: SmallDiT, model: SmallDiT, decay: float) -> None:
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.mul_(decay).add_(param, alpha=1.0 - decay)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.copy_(buffer)


@torch.no_grad()
def save_class_strip(
    sample_model: SmallDiT,
    device: torch.device,
    image_size: int,
    num_classes: int,
    sample_alpha: float,
    out_path: str,
) -> None:
    n = min(10, num_classes)
    classes = torch.arange(n, device=device, dtype=torch.long)
    noise = torch.randn(n, 1, image_size, image_size, device=device)
    alpha = torch.full((n,), float(sample_alpha), device=device)

    sample_model.eval()
    with maybe_cuda_bf16_autocast(device):
        samples = sample_model(noise, classes, alpha)
    samples = samples.float().cpu().clamp(-1.0, 1.0)
    samples = (samples + 1.0) * 0.5

    strip = torch.cat([samples[i] for i in range(n)], dim=2)
    save_image(strip, out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train drifting model on MNIST in pixel space.")

    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./checkpoints")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--num-register-tokens", type=int, default=16)

    parser.add_argument("--max-steps", type=int, default=20_000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--ema-decay", type=float, default=0.99)

    parser.add_argument("--real-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--class-queue-size", type=int, default=128)
    parser.add_argument("--global-queue-size", type=int, default=1000)
    parser.add_argument("--queue-push-per-step", type=int, default=64)

    parser.add_argument("--n-c", type=int, default=8, help="Number of class labels sampled per step")
    parser.add_argument("--n-neg", type=int, default=32, help="Generated samples per class")
    parser.add_argument("--n-pos", type=int, default=64, help="Positive (same-class real) samples per class")
    parser.add_argument("--n-unc", type=int, default=16, help="Unconditional real negatives per class")

    parser.add_argument("--alpha-min", type=float, default=1.0)
    parser.add_argument("--alpha-max", type=float, default=4.0)
    parser.add_argument("--alpha-power", type=float, default=5.0)
    parser.add_argument("--taus", type=str, default="0.02,0.05,0.2")

    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--sample-every", type=int, default=100)
    parser.add_argument("--sample-alpha", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    taus = [float(x) for x in args.taus.split(",") if x.strip()]

    device = choose_device(args.device)
    print(f"Using device: {device}")

    os.makedirs(args.out_dir, exist_ok=True)
    samples_dir = os.path.join(args.out_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.Pad(2),
            transforms.ToTensor(),
            transforms.Lambda(lambda t: t * 2.0 - 1.0),
        ]
    )
    dataset = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.real_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers if torch.cuda.is_available() else 0,
        pin_memory=torch.cuda.is_available(),
    )
    data_iter = infinite_loader(loader)

    class_queues = {c: deque(maxlen=args.class_queue_size) for c in range(args.num_classes)}
    global_queue: deque[torch.Tensor] = deque(maxlen=args.global_queue_size)

    while not queues_ready(class_queues, global_queue, args.n_pos, args.n_unc):
        push_real_samples(data_iter, class_queues, global_queue, args.queue_push_per_step)

    print(
        "Queues primed: "
        f"class_min={min(len(q) for q in class_queues.values())}, "
        f"global={len(global_queue)}"
    )

    model = SmallDiT(
        image_size=args.image_size,
        patch_size=args.patch_size,
        in_channels=1,
        num_classes=args.num_classes,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        num_register_tokens=args.num_register_tokens,
    ).to(device)

    ema_model = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).to(device).eval()
        for p in ema_model.parameters():
            p.requires_grad = False

    print(f"Trainable parameters: {count_parameters(model):,}")

    model = model
    if torch.cuda.is_available():
        model = torch.compile(model)

    optimizer = Muon(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    with tqdm(range(1, args.max_steps + 1), desc="train", dynamic_ncols=True) as pbar:
        for step in pbar:
            model.train()
            push_real_samples(data_iter, class_queues, global_queue, args.queue_push_per_step)

            if args.warmup_steps > 0:
                warmup_scale = min(1.0, step / args.warmup_steps)
            else:
                warmup_scale = 1.0
            current_lr = args.lr * warmup_scale
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            optimizer.zero_grad(set_to_none=True)

            sampled_classes = torch.randint(0, args.num_classes, (args.n_c,), device=device)
            sampled_alphas = sample_alpha_power_law(
                args.n_c,
                alpha_min=args.alpha_min,
                alpha_max=args.alpha_max,
                power=args.alpha_power,
                device=device,
            )

            class_losses = []
            scale_vals = []
            drift_vals = []
            for i in range(args.n_c):
                class_id = int(sampled_classes[i].item())
                alpha = float(sampled_alphas[i].item())

                noise = torch.randn(args.n_neg, 1, args.image_size, args.image_size, device=device)
                class_labels = torch.full((args.n_neg,), class_id, device=device, dtype=torch.long)
                alpha_cond = torch.full((args.n_neg,), alpha, device=device)

                with maybe_cuda_bf16_autocast(device):
                    generated = model(noise, class_labels, alpha_cond)
                generated = generated.float().flatten(1)
                y_pos = sample_from_queue(class_queues[class_id], args.n_pos, device=device)
                y_unc = (
                    sample_from_queue(global_queue, args.n_unc, device=device)
                    if args.n_unc > 0
                    else None
                )

                class_loss, scale, drift_mag = drifting_loss(
                    x=generated,
                    y_pos=y_pos,
                    y_unc=y_unc,
                    alpha=alpha,
                    taus=taus,
                )
                class_losses.append(class_loss)
                scale_vals.append(scale)
                drift_vals.append(drift_mag)

            loss = torch.stack(class_losses).mean()
            loss.backward()

            if args.grad_clip > 0.0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
            else:
                grad_norm = float("nan")

            optimizer.step()
            if ema_model is not None:
                update_ema(ema_model, model, args.ema_decay)

            pbar.set_postfix(
                loss=f"{loss.item():.6f}",
                grad=f"{grad_norm:.3f}",
                lr=f"{current_lr:.2e}",
            )

            if step % args.save_every == 0 or step == args.max_steps:
                ckpt = {
                    "step": step,
                    "args": vars(args),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                if ema_model is not None:
                    ckpt["ema_model"] = ema_model.state_dict()
                ckpt_path = os.path.join(args.out_dir, f"mnist_drift_step_{step:06d}.pt")
                torch.save(ckpt, ckpt_path)
                pbar.write(f"Saved checkpoint: {ckpt_path}")

            if args.sample_every > 0 and (step % args.sample_every == 0 or step == args.max_steps):
                sample_model = ema_model if ema_model is not None else model
                sample_path = os.path.join(samples_dir, f"samples_step_{step:06d}.png")
                save_class_strip(
                    sample_model=sample_model,
                    device=device,
                    image_size=args.image_size,
                    num_classes=args.num_classes,
                    sample_alpha=args.sample_alpha,
                    out_path=sample_path,
                )
                pbar.write(f"Saved sample strip: {sample_path}")


if __name__ == "__main__":
    main()
