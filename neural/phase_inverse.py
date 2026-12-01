"""Idealized known half-LR-pixel phase backprojection for evidence controls.
Assumes registered integer HR translations, 2x box PSF and periodic boundary;
not a blind camera degradation estimator. No use in default restoration.
"""
import numpy as np
import cv2


def observe(x,phase):
    dy,dx=phase;z=np.roll(x,(dy,dx),(0,1));h,w=z.shape
    return z.reshape(h//2,2,w//2,2).mean((1,3))


def adjoint(y,phase):
    dy,dx=phase;return np.roll(np.repeat(np.repeat(y,2,0),2,1)*.25,(-dy,-dx),(0,1))


def reconstruct(observations,phases,iterations=100):
    if len(observations)!=len(phases) or not len(phases):raise ValueError('one phase per observation required')
    x=cv2.resize(np.asarray(observations[0],np.float32),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    if len(set(map(tuple,phases)))==1:return np.clip(x,0,1) # no diversity claim
    for _ in range(iterations):
        grad=sum(adjoint(y-observe(x,p),p) for y,p in zip(observations,phases))
        x=np.clip(x+3.6/len(phases)*grad,0,1)
    return x
