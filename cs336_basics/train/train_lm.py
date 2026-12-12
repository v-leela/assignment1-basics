import torch
import numpy as np
import time

from cs336_basics.transformer import (
    TranformerLM,
    AdamOptimizer,
    cross_entropy_loss,
    gradient_clipping,
    lr_scheduling,
    data_loading,
    save_checkpoint,
)

# Dataset paths
train_path = "data/TinyStories_train.bin"
val_path = "data/TinyStories_val.bin"

# Model hyperparameters
vocab_size = 10000
context_length = 256
num_layers = 4
d_model = 512
num_heads = 8
d_ff = 1344
rope_theta = 10000.0

# Training hyperparameters
batch_size = 16
max_iters = 50
eval_interval = 5
eval_batches = 20

# Optimizer hyperparameters
max_lr = 3e-4
min_lr = 3e-5
betas = (0.9, 0.95)
eps = 1e-8
weight_decay = 0.01

warmup_iters = 100
max_grad_norm = 1.0
checkpoint_path = "checkpoint.pt"

# Setup
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

print("Device:", device)

train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
val_data = np.memmap(val_path, dtype=np.uint16, mode="r")

model = TranformerLM(
    vocab_size=vocab_size,
    context_length=context_length,
    num_layers=num_layers,
    d_model=d_model,
    num_heads=num_heads,
    d_ff=d_ff,
    rope_theta=rope_theta,
).to(device)

optimizer = AdamOptimizer(
    model.parameters(),
    lr=max_lr,
    betas=betas,
    eps=eps,
    weight_decay=weight_decay,
)


# Training
best_val_loss = float("inf")
model.train()

start_time = time.perf_counter()

for iteration in range(1, max_iters + 1):
    lr = lr_scheduling(iteration, max_lr, min_lr, warmup_iters, max_iters)

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    x, y = data_loading(train_data, batch_size, context_length, device)

    logits = model(x)
    loss = cross_entropy_loss(logits, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    gradient_clipping(model.parameters(), max_grad_norm)
    optimizer.step()

    # Evaluate periodically
    if iteration % eval_interval == 0:
        model.eval()
        train_losses = []
        val_losses = []

        with torch.no_grad():
            for _ in range(eval_batches):
                x, y = data_loading(train_data, batch_size, context_length, device)
                train_losses.append(cross_entropy_loss(model(x), y).item())

                x, y = data_loading(val_data, batch_size, context_length, device)
                val_losses.append(cross_entropy_loss(model(x), y).item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)

        print(f"Iteration {iteration} | Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # save_checkpoint(model, optimizer, iteration, checkpoint_path)

        model.train()

        if device.type == "mps":
            torch.mps.synchronize()

        elapsed = time.perf_counter() - start_time
        print(f"Time per iteration: {elapsed / eval_interval:.4f}s")

        start_time = time.perf_counter()

# Save final checkpoint
# save_checkpoint(model, optimizer, max_iters, "final_" + checkpoint_path)

print("Training completed!")
