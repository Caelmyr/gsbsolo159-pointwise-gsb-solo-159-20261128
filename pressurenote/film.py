"""Read original red contact-film stains and adjacent unstained stock."""
from itertools import product

import numpy as np
from scipy.ndimage import binary_dilation,label

from .cover import share,summaries
from .spatial import image_points,read_polygon
from .values import InputError,integer,rounded,value_range


def red_signal(frame):
    rgb=frame.rgb.astype(float)/255
    r,g,b=np.moveaxis(rgb,-1,0)
    return r-np.maximum(g,b)


def red_cutoff(params):
    return value_range(params.get("red_floor",.30),"Red score floor",.01,.95)


def original_stains(frame,params):
    annotation,region=read_polygon(params.get("points"),frame.shape)
    score=red_signal(frame)
    support=region&frame.valid
    cutoff=red_cutoff(params)
    minimum=integer(params.get("minimum_stain_pixels",8),"Smallest stain",2,30000)
    labels,_=label(support&(score>=cutoff))
    marks=summaries(labels,score,frame.metadata.mm_per_pixel,minimum,64)
    foreground=labels>0
    for row in marks:
        patch=labels==row["patch"]
        collar=binary_dilation(patch)&~patch&support&~foreground
        seen=score[collar]
        row["stain_red"]=row.pop("field_median")
        row["reference_pixels"]=int(len(seen))
        row["local_stock_red"]=rounded(np.median(seen),6) if len(seen) else None
        y,x=np.nonzero(patch)
        cx,cy=row["centre"]
        k=np.argmin((x-cx)**2+(y-cy)**2)
        row["anchor"]=[int(x[k]),int(y[k])]
    return annotation,score,support,labels,marks


def runs(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(edges[::2],edges[1::2],strict=True)


def original_raster_spans(mask):
    result=[]
    for y in np.flatnonzero(mask.any(axis=1)):
        for a,b in runs(mask[y]):
            result.append([int(y),int(a),int(b)-1])
    return result


def red_patch_ledger(frame,params):
    points,score,original,ids,marks=original_stains(frame,params)
    chosen=marks[0] if marks else None
    guidance=None
    if chosen:
        guidance={"spans":original_raster_spans(ids==chosen["patch"]),
                  "anchor":chosen["anchor"],"grid":list(frame.shape),
                  "scale_mm":frame.metadata.mm_per_pixel}
    selected=np.isin(ids,[row["patch"] for row in marks])
    return {
        "title":"Red stain patch ledger","annotation":points.tolist(),
        "statistics":{"original_pixels":int(original.sum()),"listed_stains":len(marks),
                      "retained_red_pixels":int(selected.sum())},
        "stains":marks,"guidance":guidance,
        "legend":"Reads visible red stains and their nearby measured stock separately. Optical red score is not a pressure value.",
    },{"main":np.where(original,score,np.nan),"support":original,"selection":selected,"stain_labels":ids}


def film_tint_line(frame,params):
    h,w=frame.shape
    points=image_points(params.get("points") or [[0,h//2],[w-1,h//2]],frame.shape,"Horizontal film tint row",2,2)
    position=np.clip(np.rint(points).astype(int),[0,0],[w-1,h-1])
    y=int(position[0,1])
    if y!=position[1,1]:
        raise InputError("Choose a horizontal detector row.")
    x0,x1=sorted(position[:,0].tolist())
    signal=red_signal(frame)
    section=np.zeros(frame.shape,dtype=bool)
    section[y,x0:x1+1]=True
    supported=section&frame.valid
    original=signal[supported]
    selection=supported&(signal>=red_cutoff(params))
    values=[rounded(signal[y,x],6) if supported[y,x] else None for x in range(x0,x1+1)]
    return {
        "title":"Original film tint row","annotation":[[x0,y],[x1,y]],
        "statistics":{"observed_on_row":int(supported.sum()),"red_sites":int(selection.sum()),
                      "median_red":rounded(np.median(original),6) if len(original) else None},
        "profile":{"column":list(range(x0,x1+1)),"red_score":values},
        "legend":"Uses original detector samples along one horizontal line.",
    },{"main":np.where(supported,signal,np.nan),"support":supported,"selection":selection,"path":supported}


def stain_rows(frame,params):
    points,score,original,labels,marks=original_stains(frame,params)
    rows=[]
    for mark in marks:
        part=labels==mark["patch"]
        for y in np.flatnonzero(part.any(axis=1)):
            columns=np.flatnonzero(part[y])
            rows.append({"stain":mark["patch"],"original_row":int(y),
                         "left":int(columns[0]),"right":int(columns[-1]),
                         "red_area_px":len(columns),"median_red":rounded(np.median(score[y,columns]),6)})
    selected=np.isin(labels,[row["patch"] for row in marks])
    return {
        "title":"Measured stain row widths","annotation":points.tolist(),
        "statistics":{"measured_rows":len(rows),"reported_stains":len(marks),"original_pixels":int(original.sum())},
        "rows":rows,"legend":"Lists each original row within an observed red stain.",
    },{"main":np.where(original,score,np.nan),"support":original,"selection":selected}


def tint_cells(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    original=area&frame.valid
    score=red_signal(frame)
    threshold=red_cutoff(params)
    width=integer(params.get("cell_px",12),"Film reading cell pixels",3,100)
    select=original&(score>=threshold)
    items=[]
    for top,left in product(range(0,frame.shape[0],width),range(0,frame.shape[1],width)):
        block=np.s_[top:top+width,left:left+width]
        records=original[block]
        if not records.any():
            continue
        amount=int(records.sum())
        n=int(select[block].sum())
        items.append({"original_top":top,"original_left":left,"measured_pixels":amount,"stained_pixels":n,
                      "red_fraction":share(n,amount),"median_red":rounded(np.median(score[block][records]),6)})
    return {
        "title":"Film tint cells","annotation":vertices.tolist(),
        "statistics":{"reported_cells":len(items),"original_pixels":int(original.sum()),"red_pixels":int(select.sum())},
        "cells":items,"legend":"Original red fraction in each fixed detector grid cell.",
    },{"main":np.where(original,score,np.nan),"support":original,"selection":select}
