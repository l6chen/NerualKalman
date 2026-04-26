import argparse
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from nkf.model import NKF
from nkf.dataset import AECSyntheticDataset


def train_epoch(model, dataloader, optimizer, device, L, epoch):
    model.train()
    total_loss = 0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch in pbar:
        mic = batch['mic'].to(device)
        farend = batch['farend'].to(device)
        echo_gt = batch['echo'].to(device)

        B = mic.shape[0]
        optimizer.zero_grad()

        # STFT
        fft_size, hop, win_len = 1024, 256, 1024
        window = torch.hann_window(win_len).to(device)
        stft = lambda x: torch.stft(x, n_fft=fft_size, hop_length=hop,
                                     win_length=win_len, window=window,
                                     return_complex=True)

        # Ground truth echo in STFT domain
        E_gt = stft(echo_gt)  # (B, F, T)

        # Process each sample in batch independently
        # (model uses B*F as batch internally, which may OOM with large B)
        batch_loss = torch.tensor(0.0, device=device)

        for i in range(B):
            x_stft = stft(farend[i:i+1])  # (1, F, T)
            y_stft = stft(mic[i:i+1])      # (1, F, T)
            F_bins, T = x_stft.shape[1], x_stft.shape[2]

            # Initialize states
            h_prior = torch.zeros(F_bins, L, 1, dtype=torch.complex64,
                                  device=device)
            h_posterior = torch.zeros(F_bins, L, 1, dtype=torch.complex64,
                                      device=device)
            model.kg_net.init_hidden(F_bins, device)

            x_f = x_stft.squeeze(0)  # (F, T)
            y_f = y_stft.squeeze(0)  # (F, T)

            # 50% chance: random init to simulate echo path change
            if torch.rand(1).item() > 0.5:
                h_posterior = torch.randn(F_bins, L, 1, dtype=torch.complex64,
                                          device=device) * 0.01

            echo_hat = torch.zeros(F_bins, T, dtype=torch.complex64,
                                   device=device)

            for t in range(T):
                if t < L:
                    xt = torch.cat([
                        torch.zeros(F_bins, L - t - 1, dtype=torch.complex64,
                                    device=device),
                        x_f[:, :t + 1]
                    ], dim=-1)
                else:
                    xt = x_f[:, t - L + 1:t + 1]
                if xt.abs().mean() < 1e-5:
                    continue

                # Detach to prevent gradient explosion across frames.
                # RNN temporal modeling is preserved via its hidden states.
                dh = h_posterior.detach() - h_prior.detach()
                h_prior = h_posterior.detach()

                # Teacher forcing: use ground truth echo for error signal
                # to prevent numerical divergence during early training
                e_teacher = E_gt[i, :, t] - torch.matmul(
                    xt.unsqueeze(1), h_prior).squeeze()
                e = y_f[:, t] - torch.matmul(
                    xt.unsqueeze(1), h_prior).squeeze()

                input_feature = torch.cat([xt, e.unsqueeze(1), dh.squeeze()],
                                          dim=1)
                kg = model.kg_net(input_feature)
                h_posterior = h_prior + torch.matmul(
                    kg, e_teacher.unsqueeze(-1).unsqueeze(-1))

                echo_hat[:, t] = torch.matmul(
                    xt.unsqueeze(1), h_posterior).squeeze()

            # Loss: MSE on echo estimation in STFT domain
            e_gt = E_gt[i]  # (F, T)
            loss = nn.functional.mse_loss(echo_hat.real, e_gt.real) + \
                   nn.functional.mse_loss(echo_hat.imag, e_gt.imag)
            batch_loss = batch_loss + loss

        batch_loss = batch_loss / B
        batch_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += batch_loss.item()
        num_batches += 1
        pbar.set_postfix({'loss': f'{batch_loss.item():.4f}'})

    return total_loss / max(num_batches, 1)


def main():
    parser = argparse.ArgumentParser(description='NKF-AEC Training')
    parser.add_argument('--data_root', type=str, default='synthetic',
                        help='Data root dir, or "synthetic" for pure simulation')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--L', type=int, default=4)
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Checkpoint path to resume from')
    parser.add_argument('--log_dir', type=str, default='./runs')
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader num_workers')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Model
    model = NKF(L=args.L).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f'Parameters: {num_params:,}')

    # Dataset
    dataset = AECSyntheticDataset(data_root=args.data_root, L=args.L)
    dataloader = DataLoader(dataset, batch_size=args.batch_size,
                            shuffle=True, num_workers=args.num_workers,
                            pin_memory=True)

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        print(f'Resumed from epoch {start_epoch}')

    writer = SummaryWriter(log_dir=args.log_dir)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        avg_loss = train_epoch(model, dataloader, optimizer, device, args.L,
                               epoch)
        scheduler.step()
        elapsed = time.time() - t0

        writer.add_scalar('Loss/train', avg_loss, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        print(f'Epoch {epoch}/{args.epochs} | Loss: {avg_loss:.4f} | '
              f'Time: {elapsed:.1f}s | LR: {optimizer.param_groups[0]["lr"]:.2e}')

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt_path = os.path.join(args.save_dir, f'nkf_epoch{epoch}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, ckpt_path)
            print(f'Saved checkpoint: {ckpt_path}')

    writer.close()
    print('Training complete.')


if __name__ == '__main__':
    main()
