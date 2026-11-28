"""Inspect original film edges and pale gaps on known optical contact coupons."""
import numpy as np
from scipy.ndimage import binary_erosion,label

from .colour import luminance_from_frame
from .cover import share,summaries
from .film import red_cutoff,red_signal
from .spatial import read_polygon
from .values import integer,rounded,value_range


def edge_contamination(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    depth=integer(params.get("rim_px",2),"Film rim width in pixels",1,20)
    rim=area&~binary_erosion(area,iterations=depth)
    signal=red_signal(frame)
    seen=rim&frame.valid
    red=seen&(signal>=red_cutoff(params))
    rows=[]
    for y in np.flatnonzero(rim.any(axis=1)):
        measured=int(seen[y].sum())
        rows.append({"original_row":int(y),"expected_pixels":int(rim[y].sum()),
                     "measured_pixels":measured,"red_mark_pixels":int(red[y].sum())})
    return {
        "title":"Contact-film rim contamination","annotation":vertices.tolist(),
        "statistics":{"rim_original_pixels":int(seen.sum()),"rim_expected_pixels":int(rim.sum()),
                      "red_on_rim":int(red.sum())},"rows":rows,
        "legend":"Displays measured red marks next to a cut edge of the original film.",
    },{"main":np.where(seen,signal,np.nan),"support":seen,"selection":red,"uncertain":rim&~frame.valid}


def pale_clusters(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    erosion=integer(params.get("edge_px",2),"Exclude edge pixels",1,20)
    minimum=integer(params.get("minimum_pixels",4),"Minimum observed pale cluster",1,1500)
    area=binary_erosion(region,iterations=erosion)
    score=red_signal(frame)
    seen=area&frame.valid
    pale=seen&(score<red_cutoff(params))
    ids,n=label(pale)
    patches=summaries(ids,score,frame.metadata.mm_per_pixel,minimum,75)
    selection=np.isin(ids,[mark["patch"] for mark in patches])
    return {
        "title":"Pale islands within a contact print","annotation":outline.tolist(),
        "statistics":{"original_interior_pixels":int(seen.sum()),"pale_clusters":n,
                      "reported_pale_clusters":len(patches)},"pale_sites":patches,
        "legend":"A pale optical print location is distinct from a missing original measurement.",
    },{"main":np.where(seen,score,np.nan),"support":seen,"selection":selection,"uncertain":area&~frame.valid}


def collar_shade(frame,params):
    outline,area=read_polygon(params.get("points"),frame.shape)
    depth=integer(params.get("rim_px",2),"Measured collar pixels",1,20)
    film_edge=area&~binary_erosion(area,iterations=depth)
    luminance,native=luminance_from_frame(frame)
    strength=value_range(params.get("shadow_floor",.28),"Shadowed stock cutoff",.015,.9)
    observed=film_edge&native
    bright=observed&(luminance>=strength)
    inner=area&~film_edge&native
    ref=luminance[inner]
    return {
        "title":"Film collar illumination","annotation":outline.tolist(),
        "statistics":{"observed_collar":int(observed.sum()),"lit_collar":int(bright.sum()),
                      "collar_lit_share":share(bright.sum(),observed.sum()),
                      "median_inner_light":rounded(np.median(ref),6) if len(ref) else None},
        "legend":"Shows original collar illumination rather than stain amount.",
    },{"main":np.where(observed,luminance,np.nan),"support":observed,"selection":bright,"uncertain":film_edge&~native}
