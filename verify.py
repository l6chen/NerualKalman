import torch
import soundfile as sf
import numpy as np
import sys

sys.path.insert(0, 'reference/NKF-AEC/src')
# Official
import importlib
nkf_mod = importlib.import_module('nkf')
RefNKF = nkf_mod.NKF

ref_model = RefNKF(L=4)
ref_model.load_state_dict(torch.load('reference/NKF-AEC/src/nkf_epoch70.pt', map_location='cpu'), strict=True)
ref_model.eval()

x, sr = sf.read('reference/NKF-AEC/src/ref.wav')
y, sr = sf.read('reference/NKF-AEC/src/mic.wav')
x = torch.from_numpy(x).float()
y = torch.from_numpy(y).float()

with torch.no_grad():
    ref_out = ref_model(x, y).cpu().numpy()

# Remove reference path, import ours
sys.path.remove('reference/NKF-AEC/src')
del sys.modules['nkf']
from nkf.model import NKF

our_model = NKF(L=4)
our_model.load_state_dict(torch.load('reference/NKF-AEC/src/nkf_epoch70.pt', map_location='cpu'), strict=True)
our_model.eval()

with torch.no_grad():
    our_out = our_model(x, y).cpu().numpy()

print(f'Ref shape: {ref_out.shape}, Our shape: {our_out.shape}')
print(f'Max abs diff: {np.max(np.abs(ref_out - our_out)):.2e}')
print(f'MSE: {np.mean((ref_out - our_out)**2):.2e}')
print(f'Close (atol=1e-6): {np.allclose(ref_out, our_out, atol=1e-6)}')
