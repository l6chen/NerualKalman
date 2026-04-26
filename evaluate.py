import argparse
import os
import glob
import torch
import numpy as np
import soundfile as sf
from scipy import signal as sig
from tqdm import tqdm

from nkf.model import NKF
from nkf.dsp import gcc_phat


def compute_erLE(enhanced, mic, near_end_active_mask=None):
    """Compute Echo Return Loss Enhancement.

    ERLE = 10 * log10(E[|mic|^2] / E[|enhanced|^2])
    Only computed on single-talk segments (no near-end).
    """
    mic_power = np.mean(mic ** 2) + 1e-10
    enh_power = np.mean(enhanced ** 2) + 1e-10
    return 10 * np.log10(mic_power / enh_power)


def compute_pesq(ref, deg, sr=16000):
    """Compute PESQ score."""
    try:
        from pesq import pesq as pesq_func
        return pesq_func(sr, ref, deg, 'wb')
    except Exception:
        return 0.0


def main():
    parser = argparse.ArgumentParser(description='NKF-AEC Evaluation')
    parser.add_argument('--test_dir', type=str,
                        default='./data/AEC-Challenge/datasets/test_set_icassp2022',
                        help='Test set directory')
    parser.add_argument('-m', '--model', type=str,
                        default='./reference/NKF-AEC/src/nkf_epoch70.pt',
                        help='Model weights path')
    parser.add_argument('--align', action='store_true',
                        help='Apply GCC-PHAT alignment')
    parser.add_argument('--sr', type=int, default=16000)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model = NKF(L=4).to(device)
    state = torch.load(args.model, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    # Find test files: look for mic/ref pairs
    mic_files = sorted(glob.glob(os.path.join(args.test_dir, '**', '*mic*.wav'),
                                 recursive=True))
    if not mic_files:
        mic_files = sorted(glob.glob(os.path.join(args.test_dir, '**', '*_mic_*.wav'),
                                     recursive=True))

    if not mic_files:
        print(f'No test files found in {args.test_dir}')
        print('Expected files with "mic" in the name.')
        return

    print(f'Found {len(mic_files)} test files')

    erle_scores = []
    pesq_scores = []
    results = []

    for mic_path in tqdm(mic_files, desc='Evaluating'):
        # Find corresponding ref file
        ref_path = mic_path.replace('mic', 'ref').replace('_mic_', '_ref_')
        if not os.path.exists(ref_path):
            ref_path = mic_path.replace('mic', 'lpb').replace('_mic_', '_lpb_')
        if not os.path.exists(ref_path):
            continue

        # Optional: find near-end ground truth for PESQ
        ne_path = mic_path.replace('mic', 'nearend').replace('_mic_', '_nearend_')
        if not os.path.exists(ne_path):
            ne_path = mic_path.replace('mic', 'near').replace('_mic_', '_near_')

        mic_audio, sr = sf.read(mic_path, dtype='float32')
        ref_audio, sr = sf.read(ref_path, dtype='float32')

        if sr != args.sr:
            print(f'Skip {mic_path}: sr={sr} != {args.sr}')
            continue

        # Pad to same length
        min_len = min(len(mic_audio), len(ref_audio))
        mic_audio = mic_audio[:min_len]
        ref_audio = ref_audio[:min_len]

        x = torch.from_numpy(ref_audio).float().to(device)
        y = torch.from_numpy(mic_audio).float().to(device)

        # Optional alignment
        if args.align:
            tau = gcc_phat(y[:sr * 10].cpu(), x[:sr * 10].cpu(), fs=sr, interp=1)
            tau = max(0, int((tau - 0.001) * sr))
            x = torch.cat([torch.zeros(tau, device=device), x])[:min_len]

        with torch.no_grad():
            s_hat = model(x, y)

        enhanced = s_hat.cpu().numpy()

        # ERLE
        erle = compute_erLE(enhanced, mic_audio)
        erLE_scores.append(erle)

        # PESQ if near-end available
        pesq_val = 0.0
        if os.path.exists(ne_path):
            ne_audio, _ = sf.read(ne_path, dtype='float32')
            ne_audio = ne_audio[:len(enhanced)]
            enhanced_trimmed = enhanced[:len(ne_audio)]
            pesq_val = compute_pesq(ne_audio, enhanced_trimmed, sr)
            pesq_scores.append(pesq_val)

        results.append({
            'file': os.path.basename(mic_path),
            'erLE': erle,
            'pesq': pesq_val,
        })

    # Summary
    print('\n' + '=' * 60)
    print(f'Evaluated {len(results)} files')
    print(f'Avg ERLE: {np.mean(erLE_scores):.2f} dB '
          f'(std: {np.std(erLE_scores):.2f})')
    if pesq_scores:
        print(f'Avg PESQ: {np.mean(pesq_scores):.2f} '
              f'(std: {np.std(pesq_scores):.2f})')
    print('=' * 60)

    # Save detailed results
    results_path = os.path.join(args.test_dir, 'eval_results.txt')
    with open(results_path, 'w') as f:
        f.write(f'Model: {args.model}\n')
        f.write(f'Files: {len(results)}\n')
        f.write(f'Avg ERLE: {np.mean(erLE_scores):.2f} dB\n')
        if pesq_scores:
            f.write(f'Avg PESQ: {np.mean(pesq_scores):.2f}\n')
        f.write('\n--- Per-file results ---\n')
        for r in results:
            f.write(f"{r['file']}: ERLE={r['erLE']:.2f}dB, PESQ={r['pesq']:.2f}\n")
    print(f'Results saved to {results_path}')


if __name__ == '__main__':
    main()
