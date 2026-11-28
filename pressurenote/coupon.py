"""Inspect original film edges and pale gaps on known optical contact coupons."""
import numpy as np
from scipy.ndimage import binary_erosion,label

from .colour import luminance_from_frame
from .cover import share,summaries
from .film import red_cutoff,red_signal
from .spatial import read_polygon
from .values import InputError,integer,member,rounded,value_range


def _cut_edge(name, outer_y, inner_y, rim, seen, red):
    columns = np.flatnonzero(rim[outer_y] | rim[inner_y])
    pair_rows = (outer_y,) if outer_y == inner_y else (outer_y, inner_y)
    seep_columns = [
        int(x) for x in columns
        if all(seen[y, x] and red[y, x] for y in pair_rows)
    ]
    return {
        "edge": name,
        "outer_row": int(outer_y),
        "inner_row": int(inner_y),
        "measured_pixels": int(seen[outer_y].sum() + seen[inner_y].sum()),
        "red_mark_pixels": int(red[outer_y].sum() + red[inner_y].sum()),
        "edge_seep_columns": len(seep_columns),
        "passes_column_floor": False,
        "seep_columns": seep_columns,
    }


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
    occupied=np.flatnonzero(rim.any(axis=1))
    if len(occupied)<2:
        raise InputError("Draw an area covering at least two original rows so both film cut edges can be inspected.")
    top_rows=occupied[:depth]
    bottom_rows=occupied[-depth:]
    if np.intersect1d(top_rows,bottom_rows).size:
        raise InputError("Draw an area tall enough to keep separate top and bottom two-pixel cut edges.")
    inner_step=min(1,depth-1)
    ledger=[
        _cut_edge("top",int(top_rows[0]),int(top_rows[inner_step]),rim,seen,red),
        _cut_edge("bottom",int(bottom_rows[-1]),int(bottom_rows[-1-inner_step]),rim,seen,red),
    ]
    minimum=integer(params.get("minimum_edge_columns",3),"Minimum edge-seep columns",1,10000)
    mode=member(params.get("edge_choice","seep_columns"),
                ("red_totals","seep_columns"),"Edge adoption rule")
    for record in ledger:
        record["passes_column_floor"]=record["edge_seep_columns"]>=minimum
    eligible=[record for record in ledger if record["passes_column_floor"]]
    ranking="red_mark_pixels" if mode=="red_totals" else "edge_seep_columns"
    adopted=max(eligible,key=lambda record:record[ranking],default=None) if eligible else None
    adopted_columns=adopted["seep_columns"] if adopted is not None else []
    selection=np.zeros(frame.shape,dtype=bool)
    if adopted is not None:
        for y in {adopted["outer_row"],adopted["inner_row"]}:
            selection[y,adopted_columns]=True
    return {
        "title":"Contact-film rim contamination","annotation":vertices.tolist(),
        "statistics":{"rim_original_pixels":int(seen.sum()),"rim_expected_pixels":int(rim.sum()),
                      "red_on_rim":int(red.sum()),"edge_choice":mode,
                      "minimum_edge_columns":minimum,
                      "adopted_edge":adopted["edge"] if adopted is not None else None,
                      "adopted_edge_seep_columns":len(adopted_columns)},
        "rows":rows,"edge_ledger":ledger,"adopted_edge_columns":adopted_columns,
        "legend":"Two-pixel cut-edge band: an edge-seep original column needs measured red originals on both the outer and inner rows. Only the adopted edge and its original columns are archived.",
    },{"main":np.where(seen,signal,np.nan),"support":seen,"selection":selection,"uncertain":rim&~frame.valid}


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
