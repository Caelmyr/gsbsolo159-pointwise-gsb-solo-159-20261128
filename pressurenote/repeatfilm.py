"""Reread a saved pressure-film stain from its actual native detector positions."""
import numpy as np

from .cover import share
from .film import red_cutoff,red_signal
from .spatial import polygon_mask,read_polygon
from .values import InputError,integer,mapping,rounded,sequence,value_range


def saved_patch(frame,params):
    raw=params.get("film_patch")
    if raw is None:
        return read_polygon(params.get("points"),frame.shape)
    reference=mapping(raw,"Saved film patch")
    if reference.get("grid")!=list(frame.shape):
        raise InputError("Choose film images already on the same original detector grid.")
    scale=value_range(reference.get("scale_mm"),"Saved film pixel spacing",.001,10)
    if abs(scale/frame.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use the same millimetres per pixel as the saved film patch.")
    h,w=frame.shape
    selected=np.zeros(frame.shape,dtype=bool)
    for span in sequence(reference.get("spans"),"Saved original rows",1,35000):
        y,a,b=sequence(span,"Original span",3,3)
        y=integer(y,"Original film row",0,h-1)
        a=integer(a,"Original start column",0,w-1)
        b=integer(b,"Original end column",a,w-1)
        selected[y,a:b+1]=True
    y,x=np.nonzero(selected)
    left,right,top,bottom=map(int,(x.min(),x.max(),y.min(),y.max()))
    outline=np.array([[left,top],[right,top],[right,bottom],[left,bottom]],dtype=float)
    return outline,selected


def repeat_patch_check(frame,params):
    points,target=saved_patch(frame,params)
    score=red_signal(frame)
    known=target&frame.valid
    stain=known&(score>=red_cutoff(params))
    n=int(known.sum())
    pixels=int(stain.sum())
    return {
        "title":"Patch repeat check","annotation":points.tolist(),
        "statistics":{"expected_pixels":int(target.sum()),"observed_pixels":n,"stained_pixels":pixels,
                      "native_coverage":share(n,target.sum()),"red_fraction":share(pixels,n),
                      "median_red":rounded(np.median(score[known]),6) if n else None},
        "legend":"Reads original visible red within the actual saved film shape.",
    },{"main":np.where(known,score,np.nan),"support":known,"selection":stain,"uncertain":target&~frame.valid}


def footprint_check(frame,params):
    """Read original red only inside the stored missed rows and their own columns."""
    reference=params.get("film_patch")
    selected=np.zeros(frame.shape,dtype=bool)
    if reference is not None:
        reference=mapping(reference,"Saved film patch")
        if reference.get("grid")!=list(frame.shape):
            raise InputError("Choose film images already on the same original detector grid.")
        scale=value_range(reference.get("scale_mm"),"Saved film pixel spacing",.001,10)
        if abs(scale/frame.metadata.mm_per_pixel-1)>.005:
            raise InputError("Use the same millimetres per pixel as the saved film patch.")
        h,w=frame.shape
        for span in sequence(reference.get("spans"),"Saved original rows",1,35000):
            y,a,b=sequence(span,"Original span",3,3)
            y=integer(y,"Original film row",0,h-1)
            a=integer(a,"Original start column",0,w-1)
            b=integer(b,"Original end column",a,w-1)
            selected[y,a:b+1]=True
    outline,region=read_polygon(params.get("points"),frame.shape)
    target=region
    if reference is not None:
        # Reuse the original full drawn outline; a newly drawn polygon is ignored so the
        # saved gap's own columns decide where red can count.
        if not reference.get("annotation"):
            raise InputError("Choose a saved coverage finding with its original outline.")
        outline=np.asarray(reference["annotation"],dtype=float)
        target=selected&polygon_mask(outline,frame.shape)
        if not selected.any():
            raise InputError("Choose a saved finding with adopted missed original rows.")
    score=red_signal(frame)
    visible=target&frame.valid
    red=visible&(score>=red_cutoff(params))
    recovered=bool((red&selected).any())
    measurement=frame.metadata.mm_per_pixel
    report={
        "title":"Observed contact-film footprint","annotation":outline.tolist(),
        "statistics":{"observed_pixels":int(visible.sum()),"red_pixels":int(red.sum()),
                      "area_mm2":rounded(red.sum()*measurement**2,6),"observed_fraction":share(visible.sum(),target.sum())},
        "legend":"Reports projected observed red area in original film pixels.",
    }
    if reference is not None:
        report["statistics"]["saved_whole_rows"]=int(np.count_nonzero(selected.any(axis=1)))
        report["statistics"]["red_recovered_in_missed_rows"]=recovered
        report["legend"]="Reports projected observed red area in original film pixels. Only the saved coverage finding's missed rows and their original columns are read."
        report["decision"]={"usable":recovered,
                            "reason":"Observed red inside the stored missed rows and columns." if recovered
                            else "No measured red in the stored missed rows and columns."}
    return report,{"main":np.where(visible,score,np.nan),"support":visible,"selection":red,"uncertain":target&~frame.valid}


def repeat_red(first,second,params):
    if first.shape!=second.shape or abs(first.metadata.mm_per_pixel/second.metadata.mm_per_pixel-1)>.005:
        raise InputError("Choose already aligned film scans on the same detector grid.")
    vertices,region=read_polygon(params.get("points"),first.shape)
    known=region&first.valid&second.valid
    a,b=red_signal(first),red_signal(second)
    threshold=red_cutoff(params)
    s1=known&(a>=threshold)
    s2=known&(b>=threshold)
    return {
        "title":"Paired film red change","annotation":vertices.tolist(),
        "statistics":{"paired_original_pixels":int(known.sum()),"red_in_both":int((s1&s2).sum()),
                      "first_red_only":int((s1&~s2).sum()),"second_red_only":int((s2&~s1).sum())},
        "legend":"Compares visible stain changes only where both original films are observed.",
    },{"main":np.where(known,b-a,np.nan),"support":known,"selection":s1^s2,"uncertain":region&~known}


def unstained_stock(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    signal=red_signal(frame)
    seen=area&frame.valid
    stock=seen&(signal<red_cutoff(params))
    readings=signal[stock]
    return {
        "title":"Unstained stock reference","annotation":vertices.tolist(),
        "statistics":{"observed_pixels":int(seen.sum()),"stock_pixels":len(readings),
                      "stock_median":rounded(np.median(readings),6) if len(readings) else None,
                      "stock_p90":rounded(np.quantile(readings,.90),6) if len(readings) else None},
        "legend":"Samples the photographed film stock below the current red floor.",
    },{"main":np.where(seen,signal,np.nan),"support":seen,"selection":stock,"uncertain":area&~frame.valid}
