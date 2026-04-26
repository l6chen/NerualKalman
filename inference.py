import argparse
import torch
import soundfile as sf
from nkf.model import NKF
from nkf.dsp import gcc_phat


def main():
    parser = argparse.ArgumentParser(description="NKF-AEC inference")
    parser.add_argument('-x', type=str, default='./ref.wav',
                        help='path to the far-end (reference) signal')
    parser.add_argument('-y', type=str, default='./mic.wav',
                        help='path to the microphone signal')
    parser.add_argument('-o', type=str, default='./res.wav',
                        help='path to save the AEC result')
    parser.add_argument('-a', '--align', action='store_true',
                        help='align x and y using GCC-PHAT')
    parser.add_argument('-m', '--model', type=str,
                        default='./reference/NKF-AEC/src/nkf_epoch70.pt',
                        help='path to pre-trained model weights')
    args = parser.parse_args()

    model = NKF(L=4)
    num_params = sum(p.numel() for p in model.parameters())
    print(f'Total number of parameters: {num_params:,}')
    ckpt = torch.load(args.model, map_location='cpu')
    state_dict = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    x, sr = sf.read(args.x)
    y, sr = sf.read(args.y)
    x = torch.from_numpy(x).float()
    y = torch.from_numpy(y).float()

    if args.align:
        tau = gcc_phat(y[:sr * 10], x[:sr * 10], fs=sr, interp=1)
        tau = max(0, int((tau - 0.001) * sr))
        x = torch.cat([torch.zeros(tau), x])[:y.shape[-1]]

    with torch.no_grad():
        s_hat = model(x, y)

    sf.write(args.o, s_hat.cpu().numpy(), sr)
    print(f'Result saved to {args.o}')


if __name__ == '__main__':
    main()
