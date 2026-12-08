import numpy as np, scipy.fft as sf
from fb import *
rng=np.random.default_rng(0)
M=4; h=windowed_sinc(M,12); x=rng.standard_normal(40)+1j*rng.standard_normal(40)
a=dft_bank_naive_modin(x,h,M,12); b=dft_bank_naive_modfilt(x,h,M,12); c,_,_=dft_bank_polyphase(x,h,M,12); d,_,_=dft_bank_polyphase(x,h,M,12,False)
print('1d', abs(a-b).max(), abs(a-c).max(), abs(a-d).max())
img=rng.standard_normal((16,16))
Y1=dft_bank_2d_naive(img,h,M); Y2=dft_bank_2d_polyphase(img,h,M); Y3=dft_bank_2d_separable(img,h,M)
print('2d', abs(Y1-Y2).max(), abs(Y1-Y3).max())
xr=rng.standard_normal(16); print('circ1d', abs(dft_bank_circ_naive_1d(xr,h,M)-dft_bank_circ_fast_1d(xr,h,M)).max())
u=rng.standard_normal(8); print('dct4', abs(dct4_direct(u)-dct4_fft(u)).max(), abs(dct4_direct(u)-sf.dct(u,type=4)/2).max())
z=rng.standard_normal(8); print('mdctfold', abs(mdct_direct(z)-dct4_direct(mdct_fold(z))).max())
hs=sine_window(M); Hk,Fk=cmfb_filters(hs,M); xs=rng.standard_normal(40)
yn=cmfb_analysis_naive(xs,Hk,M,12); yf=cmfb_analysis_fast(xs,hs,M,12); print('cmfb fast', abs(yn-yf).max(), cmfb_sign(M))
xr2=cmfb_synthesis_naive(yn,Fk,M,48); d=2*M-1
print('PR', abs(xr2[d:d+40]-2*M*xs[:40]).max())
Hk0,Fk0=cmfb_filters(hs,M,phase=False); y0=cmfb_analysis_naive(xs,Hk0,M,12); xr0=cmfb_synthesis_naive(y0,Fk0,M,48); print('PR nophase', abs(xr0[d:d+40]-2*M*xs[:40]).max())
im=rng.standard_normal((16,16)); A=cmfb_2d(im,hs,M,True); B=cmfb_2d(im,hs,M,False); print('2dcos',abs(A-B).max())
R=cmfb_2d_synth(A,hs,M); print('2dPR', abs(R-(2*M)**2*np.roll(im,(d,d),axis=(0,1))).max())
