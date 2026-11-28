"""Synthetic PF series contact-film photos with original detector masks."""
from datetime import datetime,timedelta,timezone

import numpy as np

from .frame import Frame,Scene


TRAINING_SOURCE="pressurenote-pf8-contact-film-v1"
TRAINING_LABEL="PF-8 · Synthetic film contact coupons"
WIDTH,HEIGHT=466,288
MARKS=((100,114,42,25),(220,160,36,30),(328,112,34,19),(378,183,26,17))


def coupon_image(index):
    y,x=np.indices((HEIGHT,WIDTH))
    background=np.array([223.,206.,192.])
    photo=np.broadcast_to(background,(*y.shape,3)).copy()
    plate=(x>=27)&(x<=440)&(y>=37)&(y<=252)
    photo[~plate]=np.array([93.,77.,68.])
    haze=((x-95)/80)**2+((y-109)/52)**2<1
    photo[haze] += [-1,-10,-13]
    for n,(cx,cy,wx,wy) in enumerate(MARKS):
        if index==1 and n==1:
            cx+=9
        shape=((x-cx)/wx)**2+((y-cy)/wy)**2
        stain=shape<=1
        pigment=np.clip(1-shape*.23,.2,1) if index<2 else np.clip(.94-shape*.22,.2,1)
        dye=np.array([10.,112.-7*n,100.-6*n])
        photo[stain]-=pigment[stain,None]*dye
        cut=((x-cx+4)/6)**2+((y-cy-5)/4)**2<=1
        if (index==1 and n==0) or (index==3 and n==2):
            photo[cut]=[192,158,144]
    rails=((x>=36)&(x<=41)&(y>=45)&(y<=239))|((x>=428)&(x<=434)&(y>=46)&(y<=243))
    photo[rails]*=.84
    noise=np.random.default_rng(5712+index).normal(0,1.65,size=y.shape)
    photo+=noise[...,None]
    return np.rint(np.clip(photo,0,255)).astype(np.uint8)


def survey_frames():
    at=datetime(2026,11,24,10,40,tzinfo=timezone.utc)
    names=["PF-8 · Original contact film","PF-8 · Film repeat","PF-8 · Low-load coupon","PF-8 · Edge sample"]
    rows=[]
    for index,name in enumerate(names):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if index==0:
            # The original scan missed a whole-width sweep row across the plate and a
            # wider drop-out of greater pixel area that never reaches either plate edge.
            native[151:159,27:441]=False
            native[196:222,40:401]=False
        if index==3:
            native[152:159,224:230]=False
        metadata=Scene.read({"name":name,"captured_at":(at+timedelta(minutes=5*index)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"Synthetic optical film bench",
            "specimen_kind":"contact-film" if index==0 else "repeat-film","specimen_part":"whole-specimen",
            "mm_per_pixel":.02,"notes":"Procedural contact-film cue illustration, not a force or pressure standard."},synthetic=True)
        rows.append(Frame(coupon_image(index),native,metadata))
    return rows
