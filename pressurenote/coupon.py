"""Inspect original film edges and pale gaps on known optical contact coupons."""
import numpy as np
from scipy.ndimage import binary_erosion,label

from .colour import luminance_from_frame
from .cover import share,summaries
from .film import original_raster_spans,red_cutoff,red_signal
from .spatial import read_polygon
from .values import integer,member,rounded,value_range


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


RANKING_MODES = {"count": "more bright pale originals", "ratio": "higher bright pale ratio"}


def pale_clusters(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    erosion=integer(params.get("edge_px",2),"Exclude edge pixels",1,20)
    minimum=integer(params.get("minimum_pixels",4),"Minimum observed pale cluster",1,1500)
    listed=integer(params.get("listed_clusters",2),"Number of listed pale islands",1,75)
    bright_floor=value_range(params.get("bright_floor",.45),"Bright pale luminance floor",.001,1)
    ratio_floor=value_range(params.get("bright_ratio_floor",.5),"Bright pale ratio floor",0,1)
    ranking=member(params.get("ranking_mode","count"),RANKING_MODES,"Pale island ranking mode")
    area=binary_erosion(region,iterations=erosion)
    score=red_signal(frame)
    luminance,_=luminance_from_frame(frame)
    seen=area&frame.valid
    pale=seen&(score<red_cutoff(params))
    ids,n=label(pale)
    patches=summaries(ids,score,frame.metadata.mm_per_pixel,minimum,listed)
    bright_mask=np.zeros(frame.shape,dtype=bool)
    eligible=[]
    for row in patches:
        part=ids==row["patch"]
        observed=part&seen
        measured=int(observed.sum())
        bright=observed&(luminance>=bright_floor)
        bright_count=int(bright.sum())
        bright_ratio=share(bright_count,measured)
        row["measured_pale_pixels"]=measured
        row["bright_pale_pixels"]=bright_count
        row["bright_pale_ratio"]=bright_ratio
        row["adopted"]=bool(bright_ratio is not None and bright_ratio>=ratio_floor)
        if row["adopted"]:
            eligible.append(row)
            bright_mask|=bright
    if ranking=="ratio":
        eligible.sort(key=lambda row:(-row["bright_pale_ratio"],-row["bright_pale_pixels"],row["patch"]))
    else:
        eligible.sort(key=lambda row:(-row["bright_pale_pixels"],-row["bright_pale_ratio"],row["patch"]))
    chosen=eligible[0] if eligible else None
    guidance=None
    if chosen:
        chosen_mask=ids==chosen["patch"]
        chosen_bright=chosen_mask&seen&(luminance>=bright_floor)
        yy,xx=np.nonzero(chosen_bright)
        guidance={
            "patch":chosen["patch"],"spans":original_raster_spans(chosen_mask),
            "bright_positions":[[int(x),int(y)] for y,x in zip(yy,xx,strict=True)],
            "grid":list(frame.shape),"scale_mm":frame.metadata.mm_per_pixel,
            "orientation":frame.metadata.orientation,"points":outline.tolist(),
            "bright_floor":bright_floor,"bright_ratio_floor":ratio_floor,
            "bright_pale_pixels":chosen["bright_pale_pixels"],
            "measured_pale_pixels":chosen["measured_pale_pixels"],
            "bright_pale_ratio":chosen["bright_pale_ratio"],
        }
    listed_ids=[mark["patch"] for mark in patches]
    selection=np.isin(ids,listed_ids)
    total_measured=sum(row["measured_pale_pixels"] for row in patches)
    total_bright=sum(row["bright_pale_pixels"] for row in patches)
    usable=chosen is not None
    message=("The adopted pale island meets the bright pale ratio floor." if usable
             else "No listed pale island meets the bright pale ratio floor.")
    return {
        "title":"Pale islands within a contact print","annotation":outline.tolist(),
        "statistics":{"original_interior_pixels":int(seen.sum()),"pale_clusters":n,
                      "listed_pale_clusters":len(patches),"adopted_pale_clusters":len(eligible),
                      "measured_pale_pixels":total_measured,"bright_pale_pixels":total_bright,
                      "overall_bright_pale_ratio":share(total_bright,total_measured)},
        "pale_sites":patches,"guidance":guidance,
        "decision":{"usable":bool(usable),"reason":message},
        "legend":"A bright pale original has an original measurement whose linear luminance reaches the bright pale floor. A listed island is adopted only when its bright pale share of its measured pale pixels reaches the ratio floor.",
    },{"main":np.where(seen,luminance,np.nan),"support":seen,"selection":selection,
       "bright_pale":bright_mask,"uncertain":area&~frame.valid}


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
