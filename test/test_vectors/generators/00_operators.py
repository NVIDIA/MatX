#!/usr/bin/env python3

import numpy as np
import scipy.signal as ss
import scipy.linalg as sl
from typing import Dict, List
import matx_common

class polyval_operator:
    def __init__(self, dtype: str, size: List[int]):
        self.size = size
        pass

    def run(self) -> Dict[str, np.array]:
        c = np.random.rand(self.size[0])
        x = np.random.rand(self.size[1])

        return {
            'c': c,
            'x': x,
            'out': np.polyval(c, x),
        }

class cross_operator:
    def __init__(self, dtype: str, size: List[int]):
        self.size = size
        self.dtype = dtype
        np.random.seed(1234)
        pass

    def run(self) -> Dict[str, np.array]:
        a = matx_common.randn_ndarray(self.size, self.dtype)
        b = matx_common.randn_ndarray(self.size, self.dtype)

        # NumPy no longer supports two-component vectors in np.cross.
        if self.size[-1] == 2:
            result = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            # MatX retains a singleton vector dimension for scalar results.
            result = np.expand_dims(result, axis=-1)
        else:
            result = np.cross(a, b)

        return {
            'a': a,
            'b': b,
            'out': result
        }

class kron_operator:
    def __init__(self, dtype: str, size: List[int]):
        pass

    def run(self) -> Dict[str, np.array]:
        b = np.array([[1, -1], [-1, 1]])
        self.square = np.kron(np.eye(4), b)

        a = np.array([[1, 2, 3], [4, 5, 6]])
        self.rect = np.kron(a, np.ones([2, 2]))

        return {
            'square': self.square,
            'rect': self.rect
        }


class meshgrid_operator:
    def __init__(self, dtype: str, size: List[int]):
        self.size = size

    def run(self) -> Dict[str, np.array]:
        self.x = np.linspace(1, self.size[0], self.size[0])
        self.y = np.linspace(1, self.size[1], self.size[1])
        [X, Y] = np.meshgrid(self.x, self.y)

        return {
            'X': X,
            'Y': Y
        }


class window:
    def __init__(self, dtype: str, size: List[int]):
        self.win_size = size[0]

    def run(self) -> Dict[str, np.array]:
        self.hamming = np.hamming(self.win_size)
        self.hanning = np.hanning(self.win_size)
        self.blackman = np.blackman(self.win_size)
        self.bartlett = np.bartlett(self.win_size)
        self.flattop = ss.windows.flattop(self.win_size)
        self.taylor = ss.windows.taylor(self.win_size)
        self.kaiser = ss.windows.kaiser(self.win_size, 8.0)

        return {
            'hamming': self.hamming,
            'hanning': self.hanning,
            'blackman': self.blackman,
            'bartlett': self.bartlett,
            'flattop': self.flattop,
            'taylor': self.taylor,
            'kaiser': self.kaiser
        }


class taylor_window:
    def __init__(self, dtype: str, size: List[int]):
        self.win_size = size[0]

    def run(self) -> Dict[str, np.array]:
        M = self.win_size

        return {
            'default': ss.windows.taylor(M),
            'nbar6_sll40': ss.windows.taylor(M, nbar=6, sll=40),
            'no_norm': ss.windows.taylor(M, nbar=5, sll=35, norm=False),
            'periodic': ss.windows.taylor(M, sym=False),
            'nbar1': ss.windows.taylor(M, nbar=1),
            'nbar31_sll100': ss.windows.taylor(M, nbar=31, sll=100),
        }


class kaiser_window:
    def __init__(self, dtype: str, size: List[int]):
        self.win_size = size[0]

    def run(self) -> Dict[str, np.array]:
        M = self.win_size

        # MatX evaluates I0 from its power series below 12 (float) or 24 (double) and from its asymptotic
        # expansion above, so the betas cover both parts in both precisions. I0(120) overflows a float.
        return {
            'beta0': ss.windows.kaiser(M, 0.0),
            'beta5': ss.windows.kaiser(M, 5.0),
            'beta8': ss.windows.kaiser(M, 8.0),
            'beta14': ss.windows.kaiser(M, 14.0),
            'beta30': ss.windows.kaiser(M, 30.0),
            'beta120': ss.windows.kaiser(M, 120.0),
            'periodic': ss.windows.kaiser(M, 8.0, sym=False),
        }


class stats:
    def __init__(self, dtype: str, size: List[int]):
        self.size = size

    def run(self) -> Dict[str, np.array]:
        x = np.random.rand(self.size[0])
        var_ub = np.var(x, ddof = 1)
        var_ml = np.var(x)
        std_ub = np.std(x, ddof = 1)
        std_ml = np.std(x)

        return {
            'x': x,
            'var_ub': var_ub,
            'var_ml': var_ml,
            'std_ub': std_ub,
            'std_ml': std_ml
        }

class contraction:
    def __init__(self, dtype: str, size: List[int]):
        pass

    def run(self) -> Dict[str, np.array]:
        a1 = np.arange(60.).reshape(3,4,5)
        b1 = np.arange(24.).reshape(4,3,2)
        c1 = np.einsum('ijk,jil->kl', a1, b1)

        return {
            'a_float3d': a1,
            'b_float3d': b1,
            'c_float3d': c1
        }

class toeplitz:
    def __init__(self, dtype: str, size: List[int]):
        self.size = size
        self.dtype = dtype
        np.random.seed(1234)

    def run(self) -> Dict[str, np.array]:
        # Half-precision tests use these float32 values as references. Toeplitz
        # only rearranges its inputs, so draw values k/16 with |k| <= 255. They
        # need at most 8 significant bits, so fp16 and bf16 represent them
        # exactly and the comparisons do not depend on input rounding.
        def representable_values(shape):
            def draw():
                return np.random.randint(-255, 256, size=shape) / 16
            if np.issubdtype(self.dtype, np.complexfloating):
                return (draw() + 1j * draw()).astype(self.dtype)
            return draw().astype(self.dtype)

        c = representable_values((self.size[0],))
        r = representable_values((self.size[1],))
        r2 = representable_values((self.size[2],))

        # The first element in each array must match
        r[0]  = c[0]
        r2[0] = c[0]

        return {
            'c': c,
            'r': r,
            'r2': r2,
            'out1': sl.toeplitz(c),
            'out2': sl.toeplitz(c, r),
            'out3': sl.toeplitz(c, r2)
        }

class unwrap_operator:
    def __init__(self, dtype: str, size: List[int]):
        self.size = size
        self.dtype = dtype
        np.random.seed(1234)

    def run(self) -> Dict[str, np.array]:
        n = self.size[0]
        m = self.size[1]
        k = self.size[2]
        dtype = np.dtype(self.dtype)

        phase_1d = np.linspace(0.0, 7.0 * np.pi, n) + 0.2 * np.random.randn(n)
        in1 = np.angle(np.exp(1j * phase_1d)).astype(dtype)

        phase_2d = np.linspace(0.0, 9.0 * np.pi, m * k).reshape((m, k))
        phase_2d = phase_2d + 0.25 * np.random.randn(m, k)
        in2 = np.angle(np.exp(1j * phase_2d)).astype(dtype)

        phase_3d = np.linspace(0.0, 11.0 * np.pi, 5 * 6 * 7).reshape((5, 6, 7))
        phase_3d = phase_3d + 0.25 * np.random.randn(5, 6, 7)
        in3 = np.angle(np.exp(1j * phase_3d)).astype(dtype)

        return {
            'in1': in1,
            'in2': in2,
            'in3': in3,
            'out1_default': np.unwrap(in1).astype(dtype),
            'out1_period': np.unwrap(in1, discont=2.5, period=4.0).astype(dtype),
            'out2_axis1': np.unwrap(in2, axis=1).astype(dtype),
            'out2_axis0': np.unwrap(in2, axis=0, discont=1.0, period=6.0).astype(dtype),
            'out3_axis0': np.unwrap(in3, axis=0).astype(dtype),
            'out3_axis1': np.unwrap(in3, axis=1).astype(dtype),
            'out3_axis2': np.unwrap(in3, axis=2).astype(dtype)
        }

class pwelch_operators:
    def __init__(self, dtype: str, cfg: Dict): #PWelchGeneratorCfg):
        self.dtype = dtype

        self.signal_size = cfg['signal_size']
        self.nperseg = cfg['nperseg']
        self.noverlap = cfg['noverlap']
        self.nfft = cfg['nfft']
        self.scaling = cfg['scaling']
        self.fs = cfg['fs']
        self.ftone = cfg['ftone']
        self.sigma = cfg['sigma']
        self.window_name = cfg['window_name']
        if (cfg['window_name'] == 'none'):
            self.window_name = 'boxcar'

        np.random.seed(1234)


    def pwelch_complex_exponential(self) -> Dict[str, np.ndarray]:
        s = np.exp(2j*np.pi*self.ftone*np.linspace(0,self.signal_size-1,self.signal_size)/self.nfft)
        n = np.random.normal(loc=0,scale=self.sigma,size=self.signal_size) + 1j*np.random.normal(loc=0,scale=self.sigma,size=self.signal_size)
        x = s + n
        w = ss.get_window(self.window_name,self.nperseg,fftbins=False)
        f, Pxx = ss.welch(x,
                          fs=1.,
                          window=w,
                          nperseg=self.nperseg,
                          noverlap=self.noverlap,
                          nfft=self.nfft,
                          return_onesided=False,
                          scaling='density',
                          detrend=False)
        scale = np.sum(w*w)
        if self.scaling == 'density' or self.scaling == 'density_dB':
          scale = scale / self.fs
        Pxx = Pxx * scale

        if self.scaling == 'density_dB' or self.scaling == 'spectrum_dB':
          Pxx = 10 * np.log10(Pxx)

        return {
            'x_in': x,
            'Pxx_out': Pxx
        }
