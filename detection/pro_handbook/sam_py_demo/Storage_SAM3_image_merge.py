"""Experimental storage recognition from three views (no robot movement).

Reuse the previous SIFT/RANSAC/DIS/GraphCut/multiband fusion.  Run the existing
SAM3 storage dual-model request once, then save the 2-D candidate result.
Live variant: one SAM3 request; nearest two spines per side in the
reference camera (flexible maximum four visible spines). Only actual reference depth pixels outside the occluder
are used. No warped or fabricated depth. Original storage files unchanged.
"""
import argparse, time, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np


def local_align(anchor, av, source, sv, scale=.5, max_shift=12., gate=None):
    """DIS residual registration with bidirectional checks and bounded extrapolation.
    The anchor is fixed; only the donor image/mask is remapped.
    """
    h,w=av.shape; ww,hh=round(w*scale),round(h*scale)
    sx,sy=w/ww,h/hh
    def gray(a): return cv.resize(cv.cvtColor(a,cv.COLOR_BGR2GRAY),(ww,hh),interpolation=cv.INTER_AREA)
    a,b=gray(anchor),gray(source)
    va=cv.resize(av,(ww,hh),interpolation=cv.INTER_AREA)==255
    vb=cv.resize(sv,(ww,hh),interpolation=cv.INTER_AREA)==255
    joint=va&vb
    inner=cv.erode(joint.astype(np.uint8),np.ones((9,9),np.uint8))>0
    if inner.sum()<100: return source,sv,{'accepted':False,'reason':'too little overlap'}
    # Give the optimizer identical pixels outside overlap, with no false occluder edges.
    aa=a.copy(); bb=b.copy(); aa[~joint]=127; bb[~joint]=127
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setFinestScale(0); dis.setVariationalRefinementIterations(3)
    f=dis.calc(aa,bb,None); r=dis.calc(bb,aa,None)
    yy,xx=np.mgrid[:hh,:ww].astype(np.float32)
    mx=xx+f[:,:,0]; my=yy+f[:,:,1]
    back=cv.remap(r,mx,my,cv.INTER_LINEAR)
    fb=np.linalg.norm(f+back,axis=2)
    mag=np.linalg.norm(f*np.array([sx,sy],np.float32),axis=2)
    b1=cv.remap(b,mx,my,cv.INTER_LINEAR)
    valid_sample=cv.remap(vb.astype(np.uint8),mx,my,cv.INTER_NEAREST)>0
    # Texture, forward/backward consistency and local photometric agreement.
    texture=cv.boxFilter(np.abs(cv.Sobel(a,cv.CV_32F,1,0))+np.abs(cv.Sobel(a,cv.CV_32F,0,1)),-1,(7,7))
    err0=cv.boxFilter(np.abs(a.astype(np.float32)-b),-1,(7,7)); err1=cv.boxFilter(np.abs(a.astype(np.float32)-b1),-1,(7,7))
    good=inner&valid_sample&(fb<1.0)&(mag<=max_shift)&(texture>25)&(err1<err0+2)&(err1<22)
    if good.sum()<100: return source,sv,{'accepted':False,'reason':'too few consistent pixels'}
    weight=good.astype(np.float32)
    den=cv.GaussianBlur(weight,(0,0),3.)
    supported=den>.12
    if supported.sum()<100: return source,sv,{'accepted':False,'reason':'too little supported area'}
    smooth=np.stack([cv.GaussianBlur(f[:,:,k]*weight,(0,0),3.)/np.maximum(den,1e-6) for k in range(2)],axis=2)
    # Extend only a short distance into unobserved areas. No estimated correspondence there.
    dist,labels=cv.distanceTransformWithLabels((~supported).astype(np.uint8),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    lut=np.zeros((labels.max()+1,2),np.float32); lut[labels[supported]]=smooth[supported]
    field=lut[labels]*np.exp(-dist[:,:,None]/18.)
    field=cv.GaussianBlur(field,(0,0),4.)
    # Limit spatial strain: large gradients could bend text or change gap widths.
    grads=[np.abs(np.diff(field,axis=k)).max() for k in (0,1)]
    strain=max(grads); field*=min(1.,.18/max(strain,1e-6))
    if gate is not None:
        field*=np.clip(cv.resize(gate,(ww,hh),interpolation=cv.INTER_AREA)/24.,0,1)[:,:,None]
    # Evaluate before/after on same eroded common support, not the masked region.
    warped_small=cv.remap(b,xx+field[:,:,0],yy+field[:,:,1],cv.INTER_LINEAR)
    eval_mask=inner&(texture>25)
    before=float(np.mean(np.abs(a.astype(np.float32)-b)[eval_mask])); after=float(np.mean(np.abs(a.astype(np.float32)-warped_small)[eval_mask]))
    report={'accepted':after<before-.05,'overlap_pixels':int(eval_mask.sum()),'reliable_pixels':int(good.sum()),'mae_before':before,'mae_after':after,'max_shift_px':float(np.max(np.linalg.norm(field*np.array([sx,sy],np.float32),axis=2))), 'strain_cap':.18}
    if not report['accepted']: return source,sv,report
    full=cv.resize(field,(w,h),interpolation=cv.INTER_LINEAR)*np.array([sx,sy],np.float32)
    y,x=np.mgrid[:h,:w].astype(np.float32); mx=x+full[:,:,0]; my=y+full[:,:,1]
    out=cv.remap(source,mx,my,cv.INTER_LINEAR); mask=cv.remap(sv,mx,my,cv.INTER_LINEAR); mask=np.where(mask==255,255,0).astype(np.uint8)
    return out,mask,report

def prepare_merge_feature(image, scale=.5):
    """CPU-only SIFT on an owned BGR frame; safe during arm travel."""
    h,w=image.shape[:2]
    sw,sh=round(w*scale),round(h*scale)
    gray=cv.resize(cv.cvtColor(image,cv.COLOR_BGR2GRAY),(sw,sh),interpolation=cv.INTER_AREA)
    return cv.SIFT_create(nfeatures=4500).detectAndCompute(gray,None)


def prepare_merge_pair(feature_a, feature_b, shape, scale=.5):
    h,w=shape[:2]
    factor=np.array([w/round(w*scale),h/round(h*scale)],np.float32)
    k,d=feature_a; l,e=feature_b
    if d is None or e is None: raise ValueError('Insufficient features')
    bf=cv.BFMatcher(cv.NORM_L2)
    matches=[m for pair in bf.knnMatch(d,e,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance]
    p=np.float32([k[m.queryIdx].pt for m in matches]).reshape(-1,2)*factor
    q=np.float32([l[m.trainIdx].pt for m in matches]).reshape(-1,2)*factor
    return p,q


def prepare_captured_pair(view_a, view_b, scale=.5):
    p,q = prepare_merge_pair(view_a['feature_future'].result(),view_b['feature_future'].result(),view_a['rgb_bgr'].shape,scale)
    keep = np.linalg.norm(p-q,axis=1)<8
    return p,q,p[keep],q[keep]


class HeldAlignmentError(RuntimeError):
    """No reliable small foreground displacement; do not relax motion gates."""


# Soft mechanical prior: the LEFT edge of the held book stays near a fixed
# image coordinate; thickness primarily changes the right edge. Broad initial
# bounds from supplied images, not a calibrated position or a fixed mask.
HELD_LEFT_EDGE_BAND = (0.45, 0.58)
HELD_ANCHOR_PATCH_BAND = (0.52, 0.60)
# Provisional scale from one approximately 15-mm book, not calibrated.
HELD_WIDTH_PX_PER_MM_1280 = 9.5


def _width_prior(book_width_mm, w):
    if book_width_mm is None:
        return None
    t = float(book_width_mm)
    if not np.isfinite(t) or t <= 0:
        raise ValueError("Invalid measured held book thickness")
    expected = t * HELD_WIDTH_PX_PER_MM_1280 * w / 1280.
    # For exceptionally thin/thick books the calibration is not useful.
    if not 45 <= expected <= .40*w:
        return None
    lo = .52
    hi = min(.60, max(.56, .505 + .70*expected/w))
    return dict(thickness_mm=t, expected_width_px=expected,
                patch_band=(lo, hi), approximate=True)


def _grabcut_seed_roi(image, gc, scale, *, cropped):
    """Crop ONLY certain-background exterior; never truncate possible FG.
    Preserve the original downsample grid at scale=.5. The returned mask
    has the original resolution and all definite seeds are restored.
    """
    h,w = gc.shape
    x0,y0,x1,y1=0,0,w,h
    if cropped and scale == .5 and w%2==0 and h%2==0:
        x,y,bw,bh=cv.boundingRect((gc!=cv.GC_BGD).astype(np.uint8))
        if bw and bh:
            # Retain background context and even coordinates for 2x reduction.
            x0=max(0,(x-32)//2*2); y0=max(0,(y-32)//2*2)
            x1=min(w,((x+bw+33)//2)*2); y1=min(h,((y+bh+33)//2)*2)
    roi=gc[y0:y1,x0:x1].copy(); im=image[y0:y1,x0:x1]
    if scale<1.:
        size=(max(1,int(roi.shape[1]*scale)),max(1,int(roi.shape[0]*scale)))
        small=cv.resize(roi,size,interpolation=cv.INTER_NEAREST)
        if not (np.any(small==cv.GC_FGD) and np.any(small==cv.GC_BGD)):
            raise RuntimeError('Reduced GrabCut lost required seeds')
        rgb=cv.resize(im,size,interpolation=cv.INTER_AREA)
        cv.grabCut(rgb,small,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv.GC_INIT_WITH_MASK)
        roi=cv.resize(small,(roi.shape[1],roi.shape[0]),interpolation=cv.INTER_NEAREST)
    else:
        cv.grabCut(im,roi,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv.GC_INIT_WITH_MASK)
    result=np.full_like(gc,cv.GC_BGD); result[y0:y1,x0:x1]=roi
    result[gc==cv.GC_BGD]=cv.GC_BGD
    result[gc==cv.GC_FGD]=cv.GC_FGD
    return result, dict(roi_xyxy=[x0,y0,x1,y1], roi_fraction=(x1-x0)*(y1-y0)/(w*h))


def _bounded_held_alignment(gray, reference_index, max_shift, *, x_band=(.43,.75)):
    """Find textured patches shared by all three views within a small search.

    A background match displaced by the sweep cannot win this search. The
    same reference patches must agree in BOTH donors; reject weak or ambiguous
    consensus. This is image-only and does not use a fixed book width.
    """
    h,w=gray[0].shape
    radius=max(2,int(np.floor(max_shift)))
    half=max(10,round(18*h/720))
    stride=max(12,round(24*h/720))
    ref=gray[reference_index]
    donors=[i for i in range(3) if i!=reference_index]
    votes=[]; centers=[]; scores=[]
    margin=half+radius+1
    for y in range(margin,min(h-margin,int(.80*h)),stride):
        for x in range(max(margin,int(x_band[0]*w)),min(w-margin,int(x_band[1]*w)),stride):
            patch=ref[y-half:y+half+1,x-half:x+half+1]
            if float(patch.std())<12.: continue
            pair=[]; strengths=[]
            for i in donors:
                search=gray[i][y-half-radius:y+half+radius+1,x-half-radius:x+half+radius+1]
                corr=cv.matchTemplate(search,patch,cv.TM_CCOEFF_NORMED)
                _,peak,_,(px,py)=cv.minMaxLoc(corr)
                if not np.isfinite(peak) or peak<.86: break
                # A second distant peak makes repetitive/one-dimensional texture ambiguous.
                other=corr.copy()
                other[max(0,py-3):py+4,max(0,px-3):px+4]=-1.
                if peak-float(other.max())<.025: break
                pair.extend([px-radius,py-radius]); strengths.append(float(peak))
            if len(pair)==4:
                votes.append(pair); centers.append([x,y]); scores.append(strengths)
    if len(votes)<5:
        raise HeldAlignmentError(f'Bounded foreground alignment: only {len(votes)} shared textured patches')
    v=np.asarray(votes,dtype=float); xy=np.asarray(centers); sc=np.asarray(scores)
    # Joint 4-D consensus: a patch must support the same small shifts in BOTH views.
    support=np.max(np.abs(v[:,None]-v[None,:]),axis=2)<=2.5
    counts=support.sum(axis=1); best=int(np.argmax(counts)); use=support[best]
    if int(use.sum())<5 or float(use.mean())<.55:
        raise HeldAlignmentError('Bounded foreground alignment: ambiguous displacement consensus')
    estimate=np.median(v[use],axis=0)
    use=np.max(np.abs(v-estimate),axis=1)<=2.5
    spread=np.ptp(xy[use],axis=0)
    if int(use.sum())<5 or spread[1]<.12*h or spread[0]<.018*w:
        raise HeldAlignmentError(f'Bounded foreground alignment: insufficient spatial support {spread.tolist()}')
    shifts=[(0.,0.) for _ in range(3)]; responses=[1.]*3
    for k,i in enumerate(donors):
        shifts[i]=tuple(map(float,estimate[2*k:2*k+2])); responses[i]=float(np.median(sc[use,k]))
    report=dict(method='bounded_three_view_patch_consensus',shared_patches=len(votes),inlier_patches=int(use.sum()),support_span_px=spread.tolist(),median_ncc=[responses[i] for i in donors], search_x_band=list(x_band))
    return shifts,responses,report


def _width_guided_silhouette(rough, aligned, difference, prior):
    """Use thickness as a soft search prior, never as a rectangle mask.

    Both side lines must have independent RGB transition support. The bottom
    must be a common horizontal color edge in all three views. If any of these
    checks fail, return None and retain the regular GrabCut detector.
    """
    h,w=rough.shape
    x,y,bw,bh=cv.boundingRect(rough)
    report={'applied':False,'rough_bbox':[x,y,bw,bh]}
    def reject(reason):
        report['reason']=reason
        return None,report
    if prior is None:
        return reject('no_width_prior')
    expected=prior['expected_width_px']
    if y>.025*h or bh<.28*h or expected<55:
        return reject('unsupported_seed_geometry')
    # Evaluate transitions from low inter-view residual (inside) to high
    # residual (outside) independently at each candidate side.
    half=max(6,round(.009*w)); step=max(3,round(h/180))
    sm=cv.boxFilter(difference,-1,(1,5))
    left_lo=max(half+1,int(HELD_LEFT_EDGE_BAND[0]*w))
    left_hi=min(w-half-1,int(HELD_LEFT_EDGE_BAND[1]*w))
    rows=np.arange(max(half,int(.08*bh)),int(.73*bh),step)
    left=[]; right=[]
    for yy in rows:
        xs=np.flatnonzero(rough[yy])
        if xs.size<8: continue
        center=int(np.median(xs))
        # Estimate the stationary run containing the observed foreground seed.
        # Test multiple edges, rather than assume the run has the measured width.
        row=sm[yy]; pref=np.r_[0.,np.cumsum(row,dtype=np.float64)]
        q=np.arange(half,w-half)
        before=(pref[q]-pref[q-half])/half
        after=(pref[q+half]-pref[q])/half
        lc=before-after; rc=after-before
        lgood=(q>=left_lo)&(q<=left_hi)&(q<center-5)&(after<19)&(before>27)&(lc>15)
        if not lgood.any(): continue
        # prefer actual residual transitions nearest the rough seed's edge
        ls=lc-0.12*np.abs(q-xs[0]); ls[~lgood]=-np.inf
        l=int(q[np.argmax(ls)])
        rgood=(q>center+5)&(q-l>=.60*expected)&(q-l<=1.50*expected)&(before<19)&(after>27)&(rc>15)
        if not rgood.any(): continue
        rs=rc-0.16*np.abs(q-(l+expected)); rs[~rgood]=-np.inf
        r=int(q[np.argmax(rs)])
        if np.median(row[l+half:r-half])>15: continue
        left.append((yy,l)); right.append((yy,r))
    fits=[]
    for points in (left,right):
        a=np.asarray(points,dtype=np.float32).reshape(-1,2)
        if len(a)<max(14,.30*len(rows)):
            return reject('insufficient_side_transition_support')
        vx,vy,px,py=cv.fitLine(a,cv.DIST_HUBER,0,.01,.01).ravel()
        if abs(vx)<1e-6: return reject('degenerate_side')
        slope=float(vy/vx); offset=float(py-slope*px)
        inl=np.abs(a[:,1]-(slope*a[:,0]+offset))<=max(5,.009*h)
        if inl.sum()<max(12,.65*len(a)) or np.ptp(a[inl,0])<.36*bh:
            return reject('inconsistent_side_transitions')
        slope,offset=np.polyfit(a[inl,0],a[inl,1],1)
        if abs(slope)>.20: return reject('side_tilt_out_of_range')
        fits.append((float(slope),float(offset)))
    report['side_fits']=fits;report['side_samples']=len(left)
    # The bottom is not inferred from thickness. Look for a shared horizontal
    # color discontinuity around the observed seed's lower extent.
    sy=np.arange(max(half,int(y+bh-.075*h)),min(h-half,int(y+bh+.075*h)))
    if not len(sy): return reject('bottom_search_empty')
    # Use the central 60% of the predicted shaft, away from both side edges.
    by=y+bh
    l=fits[0][0]*by+fits[0][1]; r=fits[1][0]*by+fits[1][1]
    xx=np.arange(max(0,int(l+.20*(r-l))),min(w,int(r-.20*(r-l))))
    if len(xx)<20: return reject('bottom_search_too_narrow')
    # RGB gradient evidence common to all views (not just a moving background).
    edge=[]
    for im in aligned:
        a=cv.boxFilter(im.astype(np.float32),-1,(3,5))
        edge.append(np.mean(np.abs(a[sy+3][:,xx]-a[sy-3][:,xx]),axis=2))
    common=np.minimum.reduce(edge)
    # Score broad horizontal edges; text alone should not have this support.
    support=(common>12).mean(axis=1); strength=np.median(common,axis=1)
    k=int(np.argmax(strength+15*support))
    bottom=int(sy[k]);report.update(bottom_px=bottom,bottom_support=float(support[k]),bottom_strength=float(strength[k]))
    if support[k]<.62 or strength[k]<15 or bottom<y+bh-.025*h:
        return reject('weak_bottom_edge')
    # Validate extrapolation to the image top and bottom. Include modest
    # margins only around independently observed geometric boundaries.
    yy=np.arange(0,min(h,bottom+5))
    ll=np.floor(fits[0][0]*yy+fits[0][1]-4).astype(int)
    rr=np.ceil(fits[1][0]*yy+fits[1][1]+4).astype(int)
    widths=rr-ll+1
    if np.any(ll<0) or np.any(rr>=w) or np.any(widths<.65*expected) or np.any(widths>1.55*expected):
        return reject('extrapolated_width_inconsistent')
    geom=np.zeros_like(rough)
    for row,a,b in zip(yy,ll,rr): geom[row,a:b+1]=1
    overlap=float(np.count_nonzero(geom&rough)/max(1,np.count_nonzero(rough)))
    interior=cv.erode(geom,np.ones((15,15),np.uint8))>0
    agreement=float(np.mean(difference[interior]<25)) if interior.any() else 0.
    report.update(seed_coverage=overlap,interior_agreement=agreement)
    if overlap<.92 or agreement<.92:
        return reject('geometry_does_not_cover_seed_or_rgb_disagrees')
    # Require evidence of both boundaries throughout the shaft; never erase
    # a large region solely because the prior predicts it.
    report.update(applied=True,reason='rgb_verified_width_guided_edges')
    return geom,report


def _extend_held_left_face(mask, difference, book_width_mm=None):
    """Add the visible left side before donor masking; mask is binary 0/1.

    Thickness gives an upper bound, not a fixed silhouette. Use the cached
    three-view RGB residual to extend only a contiguous stationary margin.
    A small left-only safety margin covers blurred boundaries. Do not alter
    the right edge, top, bottom, or previously accepted foreground.
    """
    h,w=mask.shape
    _,_,bw,_=cv.boundingRect(mask)
    prior=_width_prior(book_width_mm,w)
    predicted=float(prior['expected_width_px']) if prior is not None else float(bw)
    scale=w/1280.
    limit=max(1,round(np.clip(.10*predicted,6*scale,20*scale)))
    guard=min(limit,max(1,round(4*scale)))
    # The residual is already aligned and smoothed by the V8 preparation.
    # Require support in neighboring rows to avoid isolated background pixels.
    stable=(difference<25).astype(np.float32)
    vertical=max(3,2*round(4*h/720)+1)
    supported=(cv.boxFilter(stable,-1,(1,vertical))>=.67)
    rows=np.flatnonzero(np.any(mask>0,axis=1))
    out=mask.copy()
    if not rows.size:
        return out,dict(applied=False,added_pixels=0,max_extra_px=0)
    left=np.argmax(mask[rows]>0,axis=1)
    offsets=np.arange(1,limit+1)
    xs=left[:,None]-offsets[None,:]
    ok=(xs>=0)&supported[rows[:,None],np.clip(xs,0,w-1)]
    # Do not jump across a moving background strip to another static region.
    run=np.cumprod(ok.astype(np.uint8),axis=1).sum(axis=1).astype(int)
    # Four pixels are a deliberate conservative margin, not observed side.
    extra=np.minimum(left,np.minimum(limit,np.maximum(run,guard)))
    for row,l,e in zip(rows,left,extra):
        out[row,l-e:l]=1
    report=dict(applied=bool(np.any(extra)),method='left_only_rgb_supported_v9',
        thickness_mm=book_width_mm,predicted_width_px=predicted,
        search_limit_px=limit,safety_margin_px=guard,
        added_pixels=int(np.count_nonzero(out)-np.count_nonzero(mask)),
        max_extra_px=int(extra.max()),median_extra_px=float(np.median(extra)),
        rgb_supported_rows=int(np.count_nonzero(run>guard)))
    return out,report


def _remove_connected_horizontal_seed(m, odd):
    """Repair a shelf-connected rough seed using observed upper shaft support.

    Only activate when a broad horizontal run and a coherent upper shaft
    belong to the SAME connected component. This is a seed cleanup, not a
    final occlusion mask; all existing geometry/GrabCut checks still apply.
    """
    h, w = m.shape
    # Long horizontal structures may be stationary even during a Y sweep.
    horizontal = cv.morphologyEx(m, cv.MORPH_OPEN,
        np.ones((1, max(3, round(.22*w))), np.uint8))
    if not horizontal.any():
        return m, None
    clean = m & (1-horizontal)
    # Observe persistent shaft columns in the upper portion, away from the
    # shelf bottom. Do not use the measured thickness to draw a mask.
    col = clean[round(.06*h):round(.42*h)].mean(axis=0)
    xx = np.arange(w)
    xs = np.flatnonzero((col > .80) & (xx >= .45*w) & (xx <= .75*w))
    if xs.size < .035*w or xs[-1]-xs[0]+1 > .32*w:
        return m, None
    if xs.size/(xs[-1]-xs[0]+1) < .85:
        return m, None
    n, labels, stats, _ = cv.connectedComponentsWithStats(m)
    upper = labels[round(.06*h):round(.42*h), xs]
    counts = np.bincount(upper.ravel(), minlength=n)
    counts[0] = 0
    idx = int(counts.argmax())
    if idx == 0 or counts[idx] < .75*upper.size:
        return m, None
    # A different stationary object is not a reason to modify this seed.
    attached = (labels == idx) & (horizontal > 0)
    if int(attached.sum()) < .003*w*h:
        return m, None
    margin = max(2, round(.005*w))
    l, r = max(0, int(xs[0])-margin), min(w, int(xs[-1])+margin+1)
    repaired = m.copy()
    repaired[labels == idx] = clean[labels == idx]
    # Restrict ONLY the contaminated component; keep independent candidates
    # so the original ambiguity rejection remains effective.
    repaired[:, :l][labels[:, :l] == idx] = 0
    repaired[:, r:][labels[:, r:] == idx] = 0
    repaired_component = (repaired & (labels == idx)).astype(np.uint8)
    repaired_component = cv.morphologyEx(repaired_component, cv.MORPH_CLOSE,
        np.ones((odd(45), 1), np.uint8))
    repaired = (repaired & (labels != idx)) | repaired_component
    report = dict(component_bbox=stats[idx, :4].tolist(),
                  shaft_x_range=[l, r], attached_horizontal_pixels=int(attached.sum()),
                  removed_pixels=int(np.count_nonzero(m & (1-repaired))))
    return repaired.astype(np.uint8), report


# Empirical camera/hand geometry for the integrated, top-clipped held book.
# Fractions are provisional; check against the actual camera setup before use.
HELD_REQUIRE_TOP_CLIPPED = True
HELD_FALLBACK_ENABLED = True
HELD_FALLBACK_X_RANGE = (0.47, 0.79)  # maximum envelope, x=602..1011 at 1280
HELD_FALLBACK_MIN_RIGHT_RATIO = 0.71  # conservative measured-width envelope
HELD_BOTTOM_MARGIN_PX_720 = 35

# V11: fixed camera/hand occlusion envelope; all values calibrated at 1280px.
# Set False to restore the V10 precision detector and its retry sequence.
HELD_RECTANGLE_PRIMARY = True
HELD_RECT_LEFT_RATIO = 0.495
HELD_RECT_BOOK_LEFT_RATIO = 0.525
HELD_RECT_WIDTH_GAIN = 1.00
HELD_RECT_RIGHT_MARGIN_PX_1280 = 38
HELD_RECT_MIN_RIGHT_RATIO = 0.64
HELD_RECT_MAX_RIGHT_RATIO = 0.79


def _held_photometric_normalization(blurred, reference_index):
    """Bounded gain/bias fit on the mechanically stable anchor strip only.

    Registration stays unchanged. Corrections are for RGB residuals, not
    source images, GrabCut colors, SAM3 images or depth. Validate on alternate
    rows excluded from the fit; do not normalize arbitrary moving scenery.
    """
    h,w=blurred[reference_index].shape[:2]
    ref=blurred[reference_index]
    yy=np.arange(round(.04*h),round(.78*h),3)
    xx=np.arange(round(.55*w),round(.60*w),3)
    report=[]; corrected=[]
    for i,im in enumerate(blurred):
        if i==reference_index:
            corrected.append(im); report.append({'applied':False,'reason':'reference'}); continue
        src=im[yy[:,None],xx]; dst=ref[yy[:,None],xx]
        train=src[::2].reshape(-1,3); target=dst[::2].reshape(-1,3)
        test=src[1::2].reshape(-1,3); expected=dst[1::2].reshape(-1,3)
        gains=[]; biases=[]; ok=True
        for ch in range(3):
            X,Y=train[:,ch],target[:,ch]; keep=np.ones(len(X),bool)
            gain,bias=1.,0.
            for _ in range(5):
                x,y=X[keep],Y[keep]
                if len(x)<max(30,.55*len(X)) or np.std(x)<10:
                    ok=False; break
                gain=float(np.dot(x-x.mean(),y-y.mean())/max(1e-6,np.dot(x-x.mean(),x-x.mean())))
                bias=float(np.median(y-gain*x))
                e=Y-gain*X-bias; med=float(np.median(e))
                keep=np.abs(e-med)<max(6.,2.5*float(np.median(np.abs(e-med))))
            if not (.70<=gain<=1.50 and abs(bias)<=45): ok=False
            gains.append(gain); biases.append(bias)
        g=np.asarray(gains,np.float32); b=np.asarray(biases,np.float32)
        before=np.mean(np.abs(test-expected),axis=1)
        after=np.mean(np.abs(np.clip(test*g+b,0,255)-expected),axis=1)
        a,z=float(np.median(before)),float(np.median(after))
        support=float(np.mean(after<15))
        use=bool(ok and a-z>=2 and z<=min(12.,.80*a) and support>=.70)
        corrected.append(np.clip(im*g+b,0,255) if use else im)
        report.append(dict(applied=use,gain=gains,bias=biases,median_before=a,median_after=z,validation_support=support))
    if any(r['applied'] for r in report): print(f"[HELD PHOTOMETRIC NORMALIZATION] {report}")
    return corrected,report


def _validate_held_completeness(mask, rough, difference):
    """Reject a plausible-looking partial mask, independently of aspect ratio."""
    h,w=mask.shape
    x,y,bw,bh=cv.boundingRect(mask)
    rx,ry,rw,rh=cv.boundingRect(rough)
    # The mounting geometry in the supplied images clips the book at the top.
    # The seed may lose a few rows; a mask starting far below the top is invalid.
    if HELD_REQUIRE_TOP_CLIPPED and y>max(3,round(.035*h)):
        raise RuntimeError(f'HELD INCOMPLETE: top missing, y={y}, limit={round(.035*h)}')
    if y-ry>.05*h or ry+rh-y-bh>.05*h:
        raise RuntimeError(f'HELD INCOMPLETE: seed vertical extent lost: seed={[rx,ry,rw,rh]}, mask={[x,y,bw,bh]}')
    # Look for coherent, RGB-supported seed pixels outside the final silhouette.
    outside=(rough>0)&(mask==0)&(difference<18)
    missed=float(outside.sum()/max(1,np.count_nonzero(rough)))
    if missed>.15:
        raise RuntimeError(f'HELD INCOMPLETE: stationary seed outside mask={missed:.3f}')
    return dict(seed_bbox=[rx,ry,rw,rh],missed_stable_seed_fraction=missed,top_y=y)


def _held_rectangle_fallback(images, reference_index, book_width_mm, failures):
    """Last resort: conservative full-height occlusion, NOT segmentation.

    The rectangle is an empirical camera/hand envelope. It is never used
    as depth or as evidence of a storage gap. Existing fusion coverage and
    actual-reference depth gates still apply. Unverified alignment is only
    permitted for diagnostic merge-only output.
    """
    h,w=images[reference_index].shape[:2]
    l,r=(round(w*v) for v in HELD_FALLBACK_X_RANGE)
    prior=_width_prior(book_width_mm,w)
    if book_width_mm is not None:
        expected=float(book_width_mm)*HELD_WIDTH_PX_PER_MM_1280*w/1280.
        if not np.isfinite(expected) or expected<=0:
            raise RuntimeError('Invalid width for held fallback')
        if expected>r-round(.52*w)-round(.035*w):
            raise RuntimeError('Held fallback envelope too narrow for measured thickness')
    # Width is provisional. Prefer an already generous rectangular envelope
    # when a reliable measured thickness is available. If unknown/inconsistent,
    # use the full user-requested crop. Both extend over the full image height.
    kind='full_crop'
    if prior is not None and not any('width inconsistent' in e.lower() for e in failures):
        proposed=max(round(HELD_FALLBACK_MIN_RIGHT_RATIO*w),
                     round(.52*w+1.5*prior['expected_width_px']+.025*w))
        if proposed<r:
            r=proposed; kind='width_margin'

    gray=[cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in images]
    verified=False; alignment_error=None
    for band in (HELD_ANCHOR_PATCH_BAND,(.43,.75)):
        try:
            shifts,responses,alignment=_bounded_held_alignment(gray,reference_index,.025*h,x_band=band)
            verified=True; break
        except HeldAlignmentError as exc:
            alignment_error=str(exc)
    if not verified:
        shifts=[(0.,0.)]*3; responses=[0.]*3; alignment={}
    # If the normal detector explicitly found an out-of-envelope position,
    # the fixed geometry is not trustworthy for live use. Keep diagnostics.
    envelope_verified=not any('outside mechanical prior' in e.lower() or 'ambiguous stationary foreground' in e.lower() for e in failures)
    # Keep all views conservative; small verified shifts receive extra margin.
    margin=max(0,int(np.ceil(np.max(np.abs(shifts)))))
    l=max(0,l-margin); r=min(w,r+margin)
    mask=np.zeros((h,w),np.uint8); mask[:,l:r]=255
    aligned=[cv.warpAffine(a,np.float32([[1,0,-dx],[0,1,-dy]]),(w,h),borderMode=cv.BORDER_REPLICATE) for a,(dx,dy) in zip(images,shifts)]
    f=[cv.GaussianBlur(a,(5,5),0).astype(np.float32) for a in aligned]
    corrected,photo=_held_photometric_normalization(f,reference_index)
    d=cv.boxFilter(np.maximum.reduce([np.mean(np.abs(corrected[i]-corrected[reference_index]),axis=2) for i in range(3) if i!=reference_index]),-1,(9,9))
    # A broad fixed box is not a precision mask. Report it separately.
    report=dict(method='conservative_full_height_rectangle_v10',fallback_used=True,fallback_kind=kind,alignment_verified=verified,envelope_verified=envelope_verified,
        fallback_reasons=list(failures),alignment_error=alignment_error,
        reference_index=reference_index,shifts_px=shifts,alignment_response=responses,
        alignment_details=alignment,width_prior=prior,photometric_normalization=photo,
        grabcut_roi={'roi_fraction':0.0,'skipped':True},bbox_xywh=[l,0,r-l,h],
        per_view_bbox_xywh=[[l,0,r-l,h]]*3,mask_pixels=int(np.count_nonzero(mask)),
        image_shape=[h,w],interior_stable_fraction=float(np.mean(d[:,l:r]<25)),
        detector_stages_seconds={},bbox_fill_fraction=1.0)
    print(f"[HELD RECTANGLE FALLBACK] bbox={[l,0,r-l,h]}, kind={kind}, alignment_verified={verified}, envelope_verified={envelope_verified}, reasons={failures}")
    return [mask.copy() for _ in images],report,d


def _held_width_rectangle_primary(images, reference_index, book_width_mm):
    """Full-height occlusion envelope, not an observed silhouette.

    Keep fixed left edge and a thickness-dependent right edge in raw camera
    coordinates. Retain the small-motion alignment check for live recognition;
    do not fit a silhouette, normalize foreground RGB or run GrabCut.
    """
    started = time.perf_counter()
    h, w = images[reference_index].shape[:2]
    scale = w / 1280.0
    left = int(np.floor(HELD_RECT_LEFT_RATIO * w))
    max_right = int(np.ceil(HELD_RECT_MAX_RIGHT_RATIO * w))
    book_left = HELD_RECT_BOOK_LEFT_RATIO * w
    expected = None
    if book_width_mm is None:
        right = max_right
        mode = 'full_crop_unknown_width'
    else:
        thickness = float(book_width_mm)
        if not np.isfinite(thickness) or thickness <= 0:
            raise ValueError('Invalid measured held book thickness')
        expected = thickness * HELD_WIDTH_PX_PER_MM_1280 * scale
        right = max(int(np.ceil(HELD_RECT_MIN_RIGHT_RATIO * w)),
                    int(np.ceil(book_left + HELD_RECT_WIDTH_GAIN * expected
                                + HELD_RECT_RIGHT_MARGIN_PX_1280 * scale)))
        # Do not silently clip a thick book to an undersized exclusion mask.
        if right > max_right:
            raise RuntimeError(f'Held rectangle exceeds calibrated envelope: width={thickness:.2f} mm, requested_right={right}, limit={max_right}; insertion blocked')
        mode = 'width_guided_rectangle'
    if not 0 <= left < right <= w:
        raise RuntimeError('Invalid held rectangle bounds')
    mask = np.zeros((h, w), np.uint8)
    mask[:, left:right] = 255
    mask_seconds = time.perf_counter() - started

    # Check only small motion in the expected foreground strip. Unlike the
    # previous detector this does not determine the mask boundary. Fail closed
    # for live use if the existing alignment evidence is insufficient.
    started = time.perf_counter()
    gray = [cv.cvtColor(a, cv.COLOR_BGR2GRAY) for a in images]
    verified = False
    errors = []
    shifts = [(0., 0.)] * 3
    responses = [0.] * 3
    alignment = {}
    prior = _width_prior(book_width_mm, w)
    bands = ([tuple(prior['patch_band'])] if prior is not None else [])
    bands += [HELD_ANCHOR_PATCH_BAND, (.43, .75)]
    for band in dict.fromkeys(bands):
        try:
            shifts, responses, alignment = _bounded_held_alignment(
                gray, reference_index, .025*h, x_band=band)
            verified = bool(np.isfinite(shifts).all() and np.max(np.abs(shifts)) <= .025*h)
            if verified:
                alignment['width_prior_used'] = prior is not None and band == tuple(prior['patch_band'])
                break
            errors.append('shift outside small-motion limit')
        except HeldAlignmentError as exc:
            errors.append(str(exc))
    alignment_seconds = time.perf_counter() - started
    # The fixed margins already accommodate the allowed small shifts. Keep
    # the same rectangle in every camera frame, without shrinking it. Reject
    # motion larger than the available margins (rather than trust the model).
    if verified and (max(abs(float(dx)) for dx, _ in shifts) >
                     min(book_left-left, HELD_RECT_RIGHT_MARGIN_PX_1280*scale)):
        verified = False
        errors.append('horizontal shift exceeds rectangle margin')
    report = dict(method='width_guided_full_height_rectangle_v11',
        rectangle_primary=True, fallback_used=book_width_mm is None,
        fallback_kind=mode if book_width_mm is None else None,
        rectangle_mode=mode, reference_index=reference_index,
        alignment_verified=verified, envelope_verified=True,
        envelope_basis='empirical_fixed_camera_hand_geometry_not_measured_silhouette',
        alignment_error='; '.join(errors) if not verified else None,
        shifts_px=shifts, alignment_response=responses, alignment_details=alignment,
        width_prior=prior, width_mm=book_width_mm, expected_width_px=expected,
        bbox_xywh=[left,0,right-left,h], per_view_bbox_xywh=[[left,0,right-left,h] for _ in images],
        mask_pixels=int(h*(right-left)), image_shape=[h,w], bbox_fill_fraction=1.0,
        interior_stable_fraction=None, grabcut_roi={'roi_fraction':0.0,'skipped':True},
        detector_stages_seconds={'rectangle':mask_seconds,'alignment':alignment_seconds})
    print(f"[HELD RECT PRIMARY] width_mm={book_width_mm}, bbox={[left,0,right-left,h]}, mode={mode}, alignment_verified={verified}, mask_ms={mask_seconds*1000:.2f}")
    return [mask.copy() for _ in images], report, None


def detect_held_book_rgb(images, reference_index=1, *, grabcut_scale=0.5, book_width_mm=None, cropped_grabcut=True, _retry_cache=None):
    """Equal-size BGR uint8 views -> per-view occlusion masks (255=held).
    Assumes near-static, vertically elongated held book near image center.
    Thresholds are initial values tested on one three-view example.
    """
    if len(images) != 3 or reference_index not in (0, 1, 2):
        raise ValueError("Expected 3 images and a reference index 0..2")
    if any(a is None or a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 for a in images):
        raise ValueError("Expected BGR uint8 images")
    if len({a.shape for a in images}) != 1:
        raise ValueError("RGB views must have the same dimensions")
    h, w = images[0].shape[:2]
    if h < 120 or w < 160:
        raise ValueError("Held-book images too small")
    s = h / 712.0
    def odd(x):
        return max(3, 2 * int(round((x * s - 1) / 2)) + 1)

    # Cache is local to one merge call; never share images across books.
    cache = {} if _retry_cache is None else _retry_cache
    stage_start = time.perf_counter()
    if 'gray' not in cache:
        cache['gray'] = [cv.cvtColor(a, cv.COLOR_BGR2GRAY) for a in images]
    gray = cache['gray']
    alignment_cache = cache.setdefault('alignment', {})
    cache_stats = cache.setdefault('stats', dict(alignment_searches=0, alignment_cache_hits=0,
        rgb_preparations=0, rgb_cache_hits=0))
    # Search for small foreground motion FIRST, within the mechanically
    # plausible strip. Do not allow a large background phase peak to win.
    prior = _width_prior(book_width_mm,w)
    bands = [tuple(prior['patch_band'])] if prior is not None else []
    bands += [HELD_ANCHOR_PATCH_BAND, (.43,.75)]
    bands = list(dict.fromkeys(bands))
    errors=[]
    for band in bands:
        try:
            if band in alignment_cache:
                cache_stats['alignment_cache_hits'] += 1
                cached = alignment_cache[band]
                if isinstance(cached, str):
                    raise HeldAlignmentError(cached)
            else:
                cache_stats['alignment_searches'] += 1
                try:
                    cached = _bounded_held_alignment(gray,reference_index,.025*h,x_band=band)
                except HeldAlignmentError as exc:
                    alignment_cache[band] = str(exc)
                    raise
                alignment_cache[band] = cached
            shifts,responses,base_report = cached
            alignment_report = dict(base_report)
            break
        except HeldAlignmentError as exc:
            errors.append(str(exc))
    else:
        raise HeldAlignmentError('; '.join(errors))
    alignment_report['anchor_search'] = band != (.43,.75)
    alignment_report['width_prior_used'] = prior is not None and band == tuple(prior['patch_band'])
    alignment_report['fallback_reasons'] = errors
    print(f"[HELD ALIGN WIDTH PRIOR V8] shifts={shifts}, support={alignment_report['inlier_patches']}, anchor={alignment_report['anchor_search']}")
    # Neither path allows a large foreground displacement.
    if not np.isfinite(shifts).all() or np.max(np.abs(shifts))>.025*h:
        raise HeldAlignmentError('Held-book shift outside small-motion limit')
    alignment_seconds = time.perf_counter()-stage_start
    stage_start = time.perf_counter()
    key = (reference_index, tuple(tuple(v) for v in shifts))
    prepared_cache = cache.setdefault('prepared', {})
    horizontal_seed_report = cache.setdefault('horizontal_seed_reports', {}).get(key)
    photo_report = cache.setdefault('photo_reports', {}).get(key)
    if key in prepared_cache:
        aligned, d, rough, candidates = prepared_cache[key]
        cache_stats['rgb_cache_hits'] += 1
    else:
        cache_stats['rgb_preparations'] += 1
        aligned=[cv.warpAffine(a,np.float32([[1,0,-dx],[0,1,-dy]]),(w,h),borderMode=cv.BORDER_REPLICATE)
                 for a,(dx,dy) in zip(images,shifts)]

        f = [cv.GaussianBlur(a, (5,5), 0).astype(np.float32) for a in aligned]
        f, photo_report = _held_photometric_normalization(f, reference_index)
        cache['photo_reports'][key] = photo_report
        d = np.maximum.reduce([np.mean(np.abs(f[i]-f[reference_index]), axis=2)
                                for i in range(3) if i != reference_index])
        d = cv.boxFilter(d, -1, (odd(9), odd(9)))
        g = gray[reference_index]
        grad = cv.magnitude(cv.Sobel(g,cv.CV_32F,1,0), cv.Sobel(g,cv.CV_32F,0,1))
        static_edges = (d < 18) & (grad > 40)
        density = cv.boxFilter(static_edges.astype(np.float32), -1, (odd(31),odd(31)))
        m = (density > .045).astype(np.uint8)
        m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((odd(31),odd(31)),np.uint8))
        m = cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((odd(65),odd(7)),np.uint8))
        m, horizontal_seed_report = _remove_connected_horizontal_seed(m, odd)
        if horizontal_seed_report is not None:
            print(f"[HELD SEED SHELF SEPARATION] {horizontal_seed_report}")
        n, labels, stats, centers = cv.connectedComponentsWithStats(m)
        candidates = []
        for i in range(1,n):
            x,y,bw,bh,area = stats[i]
            cx,cy = centers[i]
            if (x+bw >= HELD_LEFT_EDGE_BAND[0]*w and x <= .72*w
                and .25*w <= cx <= .85*w and bh >= .20*h and
                bw <= .55*w and bh > 1.2*bw and area >= .01*w*h):
                candidates.append(i)
        if not candidates:
            raise RuntimeError("No reliable stationary vertical component")
        candidates.sort(key=lambda i: int(stats[i,cv.CC_STAT_AREA]), reverse=True)
        idx = candidates[0]
        if len(candidates) > 1 and stats[candidates[1], cv.CC_STAT_AREA] >= .65 * stats[idx, cv.CC_STAT_AREA]:
            raise RuntimeError("Ambiguous stationary foreground; insertion blocked")
        rough = (labels==idx).astype(np.uint8)
        prepared_cache[key] = (aligned, d, rough, candidates)
        cache['horizontal_seed_reports'][key] = horizontal_seed_report
    preparation_seconds = time.perf_counter()-stage_start
    stage_start = time.perf_counter()
    geom, geom_report = _width_guided_silhouette(rough, aligned, d, prior)
    print(f"[HELD GEOMETRY V8] applied={geom_report['applied']}, reason={geom_report.get('reason')}")
    geometry_seconds = time.perf_counter()-stage_start
    stage_start = time.perf_counter()
    if geom is not None:
        filled=geom
        expanded=geom
        initial_box=cv.boundingRect(filled)
        initial_fill=float(filled.sum()/(initial_box[2]*initial_box[3]))
        dilation=13
        gc_report=dict(roi_fraction=0.0, skipped=True)
        side_report=dict(method='width_guided_rgb_edges_v7',applied=True)
    else:
        inner = cv.erode(rough,cv.getStructuringElement(cv.MORPH_ELLIPSE,(odd(55),odd(55))))
        outer = cv.dilate(rough,cv.getStructuringElement(cv.MORPH_ELLIPSE,(odd(35),odd(35))))
        if not inner.any():
            raise RuntimeError("No certain foreground for GrabCut")
        gc = np.full((h,w),cv.GC_BGD,np.uint8)
        gc[outer>0] = cv.GC_PR_BGD
        gc[rough>0] = cv.GC_PR_FGD
        gc[(outer>0)&(inner==0)&(d>30)] = cv.GC_BGD
        gc[inner>0] = cv.GC_FGD
        # Only the expensive segmentation runs at reduced resolution. Keep RGB
        # registration, all geometry, confidence checks and final mask full-size.
        grabcut_scale = float(grabcut_scale)
        if not 0 < grabcut_scale <= 1:
            raise ValueError("Invalid GrabCut scale")
        cv.setRNGSeed(42)
        gc, gc_report = _grabcut_seed_roi(aligned[reference_index], gc, grabcut_scale, cropped=cropped_grabcut)
        mask = np.isin(gc,[cv.GC_FGD,cv.GC_PR_FGD]).astype(np.uint8)
        n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        if n <= 1:
            raise RuntimeError("GrabCut found no foreground")
        mask = (labels==1+np.argmax(stats[1:,cv.CC_STAT_AREA])).astype(np.uint8)
        contours,_ = cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        hull = cv.convexHull(max(contours,key=cv.contourArea))
        filled = np.zeros_like(mask)
        cv.fillConvexPoly(filled,hull,1)
        initial_box = cv.boundingRect(filled)
        if gc_report['roi_fraction'] < 1.0:
            # Cropping changes GrabCut's background statistics. Refuse a fast
            # mask that loses the observed upper/lower extent of the rough seed.
            rx,ry,rw,rh=cv.boundingRect(rough)
            ix,iy,iw,ih=initial_box
            if (ry <= max(2,round(.008*h)) and iy > max(3,round(.015*h))) or (iy-ry > .05*h) or (ry+rh-iy-ih > .05*h):
                raise RuntimeError('Cropped GrabCut lost vertical silhouette support; retry full image')
        initial_fill = float(filled.sum() / (initial_box[2] * initial_box[3]))
        # An already dense rectangular silhouette needs less conservative growth.
        if initial_fill < .90:
            expanded = _expand_stationary_silhouette(filled, aligned[reference_index], d)
            dilation = 17
        else:
            expanded = filled
            dilation = 13
        expanded, side_report = _complete_upper_side_edges(expanded, d)
    # A narrow clipped top is a known failure mode: fail closed if neither
    # dense margin growth nor independent edge evidence can recover it.
    tx,ty,tw,th=cv.boundingRect(expanded)
    if ty<=max(2,round(.035*h)):
        widths=np.count_nonzero(expanded,axis=1)
        top_width=float(np.median(widths[ty:ty+max(3,round(.08*th))]))
        mid_width=float(np.median(widths[ty+round(.20*th):ty+round(.65*th)]))
        side_report['top_to_middle_width_ratio']=top_width/max(mid_width,1.)
        if top_width<.78*mid_width:
            raise RuntimeError('Held-book upper silhouette too narrow; insertion blocked')
    # The prior is only a plausibility check. The edge must come from RGB
    # evidence, not from drawing a hard-coded rectangle at a guessed x.
    ex,ey,ew,eh=cv.boundingRect(expanded)
    edge_rows=range(ey+int(.12*eh),ey+int(.65*eh))
    edge_x=[int(np.flatnonzero(expanded[row])[0]) for row in edge_rows
            if np.any(expanded[row])]
    left_x=float(np.median(edge_x)) if edge_x else -1.
    lo,hi=HELD_LEFT_EDGE_BAND
    if not lo*w <= left_x <= hi*w:
        raise RuntimeError(f'Held-book left edge outside mechanical prior: {left_x:.1f}px; expected {lo*w:.1f}..{hi*w:.1f}px; insertion blocked')
    side_report['left_edge_median_px']=left_x
    side_report['left_edge_band_px']=[lo*w,hi*w]
    mask = cv.dilate(expanded,cv.getStructuringElement(cv.MORPH_ELLIPSE,(odd(dilation),odd(dilation))))
    # Apply to the reference silhouette BEFORE constructing all three masks.
    # The existing area, aspect, agreement and coverage gates still apply.
    mask, left_face_report = _extend_held_left_face(mask, d, book_width_mm)
    print(f"[HELD LEFT FACE V9] {left_face_report}")
    completeness_report = _validate_held_completeness(mask, rough, d)
    if not .01 < mask.mean() < .35:
        raise RuntimeError("Held mask area outside initial sanity limits")
    # Require a coherent vertical silhouette and strong agreement inside the
    # extracted book. Reject rather than silently falling back to the old box.
    bx, by, bw, bh = cv.boundingRect(mask)
    fill = float(mask.sum() / (bw * bh))
    interior = cv.erode(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE,(odd(21),odd(21)))) > 0
    stable_fraction = float(np.mean(d[interior] < 25)) if interior.any() else 0.
    if bh < .20*h or bh <= 1.15*bw or fill < .55 or stable_fraction < .65:
        raise RuntimeError(f"Unreliable held silhouette: fill={fill:.3f}, agreement={stable_fraction:.3f}; insertion blocked")
    if prior is not None:
        prior['observed_mask_width_px']=bw
        prior['observed_to_expected_ratio']=bw/prior['expected_width_px']
        # Width is a search prior only, never permission to erase unseen pixels.
        # If grossly inconsistent, repeat using the original broad search.
        if not .50 <= prior['observed_to_expected_ratio'] <= 1.85:
            raise RuntimeError('Held width inconsistent with provisional prior; retry without width prior')
    # The margin is intentionally excluded from the precision-quality metrics.
    # Fill the tiny upper gap if a top-clipped book passed the precision check.
    if HELD_REQUIRE_TOP_CLIPPED and by>0:
        mask[:by]=mask[by]
    bottom_margin=max(1,round(HELD_BOTTOM_MARGIN_PX_720*h/720))
    mask=cv.dilate(mask,np.ones((bottom_margin+1,1),np.uint8),anchor=(0,bottom_margin))
    if mask.mean()>=.35:
        raise RuntimeError("Held mask with margin exceeds area limit")
    masks = [cv.warpAffine(mask*255,np.float32([[1,0,dx],[0,1,dy]]),
                           (w,h),flags=cv.INTER_NEAREST,borderMode=cv.BORDER_REPLICATE)
             for dx,dy in shifts]
    report = dict(reference_index=reference_index, shifts_px=shifts,
                  fallback_used=False, alignment_verified=True,
                  completeness=completeness_report, photometric_normalization=photo_report,
                  bottom_margin_px=bottom_margin,
                  width_prior=prior, grabcut_roi=gc_report, width_geometry=geom_report,
                  left_face_completion=left_face_report,
                  horizontal_seed_repair=horizontal_seed_report,
                  alignment_response=responses, alignment_details=alignment_report,
                  bbox_xywh=list(map(int,cv.boundingRect(mask))),
                  mask_pixels=int(mask.sum()), image_shape=[h,w],
                  method="rgb_stationary_edges_width_geometry_left_face_v9", side_completion=side_report, grabcut_scale=grabcut_scale, candidate_count=len(candidates),
                  interior_stable_fraction=stable_fraction, bbox_fill_fraction=fill,
                  initial_hull_fill=initial_fill, dense_margin_added_pixels=int(expanded.sum()-filled.sum()),
                  per_view_bbox_xywh=[list(map(int,cv.boundingRect(m))) for m in masks])
    report['detector_stages_seconds'] = dict(alignment=alignment_seconds,
        rgb_preparation=preparation_seconds, geometry=geometry_seconds,
        segmentation_and_validation=time.perf_counter()-stage_start)
    return masks, report, d




def _expand_stationary_silhouette(mask, image, difference):
    """Recover plain book margins omitted by texture-seeded GrabCut.

    Grow only horizontally from observed foreground, requiring RGB stability
    and similar Lab color. Bound expansion and smooth row endpoints; never
    grow into the static shelf below the detected book.
    """
    h,w=mask.shape
    lab=cv.cvtColor(image,cv.COLOR_BGR2LAB).astype(np.float32)
    lab=cv.medianBlur(lab,5)
    x,y,bw,bh=cv.boundingRect(mask)
    left=np.full(h,-1,np.int32); right=left.copy()
    maxgrow=round(.09*w)
    # Common cover colors supply an additional reference when text touches
    # the edge of the initial seed. Use only observed, stable foreground.
    samples=lab[(mask>0)&(difference<15)][::8]
    if len(samples)<30: return mask
    _,_,palette=cv.kmeans(samples.astype(np.float32),min(5,len(samples)),None,
        (cv.TERM_CRITERIA_EPS+cv.TERM_CRITERIA_MAX_ITER,20,.5),1,cv.KMEANS_PP_CENTERS)
    for yy in range(y,y+bh):
        xx=np.flatnonzero(mask[yy])
        if not len(xx): continue
        l,r=int(xx[0]),int(xx[-1]); left[yy]=l; right[yy]=r
        for sign,edge in [(-1,l),(1,r)]:
            inner=lab[max(y,yy-4):min(y+bh,yy+5),max(l,edge-12 if sign==1 else edge):min(r+1,edge+1 if sign==1 else edge+13)]
            color=np.median(inner.reshape(-1,3),axis=0)
            positions=edge+sign*np.arange(1,maxgrow+1)
            # Global silhouette envelope limits static ceiling/shelf leakage.
            envelope=max(8,round(.025*h))
            if yy>y+.80*bh: envelope=max(5,round(.012*h))
            positions=positions[(positions>=max(0,x-envelope))&(positions<min(w,x+bw+envelope))]
            colors=lab[yy,positions]
            near=np.minimum(np.linalg.norm(colors-color,axis=1),np.min(np.linalg.norm(colors[:,None]-palette[None],axis=2),axis=1))
            ok=(difference[yy,positions]<18)&(near<21)
            bad=np.flatnonzero(~ok)
            n=int(bad[0]) if len(bad) else len(positions)
            if n:
                if sign==-1: left[yy]=positions[n-1]
                else: right[yy]=positions[n-1]
    # suppress row-level outliers, retaining all initial foreground pixels
    for a in (left,right):
        segment=a[y:y+bh]
        radius=max(5,round(.027*h))
        padded=np.pad(segment,(radius,radius),mode='reflect')
        a[y:y+bh]=np.median(np.lib.stride_tricks.sliding_window_view(padded,2*radius+1),axis=1).astype(np.int32)
        # At a clipped top edge, avoid growing into a static shelf ceiling.
        if y==0 and bh>4*radius:
            anchor=int(np.median(a[2*radius:3*radius]))
            if a is left: a[:radius]=np.maximum(a[:radius],anchor-5)
            else: a[:radius]=np.minimum(a[:radius],anchor+5)
    expanded=mask.copy()
    for yy in range(y,y+bh):
        if 0<=left[yy]<=right[yy]<w: expanded[yy,left[yy]:right[yy]+1]=1
    return expanded


def _complete_upper_side_edges(mask, difference):
    """Independent side-boundary evidence from the three-view RGB residual.

    Fit only the upper shaft of a top-clipped elongated object; do not
    extrapolate the bottom or fill a fixed rectangle. Uniform stationary
    ceiling/shelf is not evidence: require an outward residual transition.
    """
    h,w=mask.shape
    x,y,bw,bh=cv.boundingRect(mask)
    report={'method':'stationary_side_fit_v2','applied':False,'added_pixels':0}
    if y>max(2,round(.008*h)) or bh<.2*h:
        report['reason']='not_top_clipped'; return mask,report
    # Bridge short gaps from specular reflections or imperfect registration.
    stable=cv.morphologyEx((difference<23).astype(np.uint8),cv.MORPH_CLOSE,
                            np.ones((1,max(5,round(.013*w))),np.uint8))
    rows=np.arange(max(y+1,int(y+.08*bh)),int(y+.70*bh),max(2,round(h/180)))
    samples=[[],[]]
    maxgrow=max(12,round(.09*w)); support=max(6,round(.012*w))
    for yy in rows:
        xs=np.flatnonzero(mask[yy]);
        if xs.size<12: continue
        center=int(np.median(xs))
        if not stable[yy,center]: continue
        a=np.flatnonzero(stable[yy,:center]==0)
        b=np.flatnonzero(stable[yy,center:]==0)
        if not a.size or not b.size: continue
        l=int(a[-1]+1); r=int(center+b[0]-1)
        if not (.55*bw<=r-l+1<=1.45*bw): continue
        for k,edge,old,sign in [(0,l,int(xs[0]),-1),(1,r,int(xs[-1]),1)]:
            if abs(edge-old)>maxgrow or edge<support or edge>=w-support: continue
            inside=edge-sign*np.arange(1,support+1)
            outside=edge+sign*np.arange(1,support+1)
            if np.median(difference[yy,inside])<19 and np.median(difference[yy,outside])>25:
                samples[k].append((float(yy),float(edge)))
    fits=[]; diagnostics=[]
    for data in samples:
        a=np.array(data,dtype=np.float64).reshape(-1,2)
        if len(a)<max(12,.32*len(rows)):
            report['reason']='insufficient_side_support'; return mask,report
        # Huber fit, then reject local accidental stationary background runs.
        vx,vy,px,py=cv.fitLine(a.astype(np.float32),cv.DIST_HUBER,0,0.01,0.01).ravel()
        if abs(vx)<1e-5:
            report['reason']='degenerate_side_fit'; return mask,report
        slope=float(vy/vx); intercept=float(py-slope*px)
        err=np.abs(a[:,1]-(slope*a[:,0]+intercept))
        good=err<=max(5.,.012*h)
        if good.sum()<max(10,.55*len(a)) or np.ptp(a[good,0])<.35*bh:
            report['reason']='inconsistent_side_fit'; return mask,report
        slope,intercept=np.polyfit(a[good,0],a[good,1],1)
        if abs(slope)>.30:
            report['reason']='side_slope_out_of_range'; return mask,report
        fits.append((float(slope),float(intercept)))
        diagnostics.append({'samples':int(len(a)),'inliers':int(good.sum()),'slope':float(slope),'intercept':float(intercept)})
    yy=np.arange(y,int(y+.70*bh))
    l=np.floor(fits[0][0]*yy+fits[0][1]-3).astype(int)
    r=np.ceil(fits[1][0]*yy+fits[1][1]+3).astype(int)
    if np.any(r-l<.55*bw) or np.any(r-l>1.45*bw) or np.any(l<0) or np.any(r>=w):
        report['reason']='implausible_side_width'; return mask,report
    expanded=mask.copy()
    for row,ll,rr in zip(yy,l,r):
        xs=np.flatnonzero(mask[row]);
        if not xs.size: continue
        # Bounded union; never discard foreground found by the original detector.
        if ll<xs[0]-maxgrow or rr>xs[-1]+maxgrow: continue
        expanded[row,ll:rr+1]=1
    report.update(applied=True,added_pixels=int(expanded.sum()-mask.sum()),fits=diagnostics)
    return expanded,report


def _boundary_blend(base, filled, reference_valid, observed, feather_px=18):
    """Keep donor pixels inside the occlusion and blend only outside it.

    Never restore the reference held book, never use unobserved donor pixels.
    """
    occ=reference_valid==0
    dist=cv.distanceTransform(reference_valid,cv.DIST_L2,5)
    a=np.clip(1-dist/max(1,feather_px),0,1)
    a=a*a*(3-2*a)
    a[~observed]=0
    result=np.rint(base.astype(np.float32)*(1-a[:,:,None])+filled.astype(np.float32)*a[:,:,None]).astype(np.uint8)
    result[occ&observed]=filled[occ&observed]
    result[occ&~observed]=0
    return result

# Compact diagnostics for new image_merge output directories only.
# True: keep results, measured depth, raw SAM3 masks and key reports.
# False: retain the original full V11 diagnostic output.
SAVE_COMPACT_IMAGE_MERGE = True


def merge(images, scale=.5, threads=4, local=True, prepared_features=None, prepared_pairs=None, *, debug_dir=None, book_width_mm=None):
    if len(images) != 3 or any(a is None or a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 for a in images):
        raise ValueError("Exactly three BGR uint8 images are required")
    if len({a.shape for a in images}) != 1:
        raise ValueError("All images must have identical dimensions")
    if not 0 < scale <= 1 or threads < 1:
        raise ValueError("Invalid fusion scale or threads")
    cv.setNumThreads(threads)
    cv.setRNGSeed(42)
    times={}; start=last=time.perf_counter()
    def mark(name):
        nonlocal last
        now=time.perf_counter(); times[name]=now-last; last=now
    h,w=images[2].shape[:2]
    images=[cv.resize(a,(w,h)) if a.shape[:2]!=(h,w) else a for a in images]
    # Reuse background work; standalone/replay retains the same algorithm.
    features=prepared_features if prepared_features is not None else [prepare_merge_feature(a,scale) for a in images]
    if len(features)!=3: raise ValueError('Expected three prepared feature sets')
    mark('sift')
    pairs={}
    prepared_pairs=prepared_pairs or {}
    for i,j in [(0,2),(1,2),(0,1)]:
        cached = prepared_pairs.get((i,j))
        if cached is not None:
            p,q=cached[:2]
        else:
            p,q=prepare_merge_pair(features[i],features[j],images[2].shape,scale)
        pairs[i,j]=(p,q)
    mark('match')
    # Detect in original image coordinates; each donor has its own mask.
    # Reference remains images[2], preserving the original geometry contract.
    # Geometry success skips GrabCut; geometry rejection goes straight to the
    # full-image half-resolution GrabCut, not a second speculative ROI crop.
    # If the final mask is rejected, retain the original no-width fallback.
    # Identical alignment shifts reuse RGB difference and rough seeds.
    if HELD_RECTANGLE_PRIMARY:
        started = time.perf_counter()
        held_masks, held_report, difference = _held_width_rectangle_primary(images, 2, book_width_mm)
        held_report['detector_attempts'] = [dict(method='rectangle', success=True,
            seconds=time.perf_counter()-started, width_mm=book_width_mm)]
        held_report['detector_cache_stats'] = {}
        held_report['input_book_width_mm'] = book_width_mm
        print(f"[HELD RECT TIMING] stages={held_report['detector_stages_seconds']}")
    else:
        retry_cache = {}
        attempts = []
        def run_detector(width, resolution):
            started = time.perf_counter()
            attempt = dict(width_mm=width, grabcut_scale=resolution, cropped=False)
            try:
                result = detect_held_book_rgb(images, reference_index=2,
                    grabcut_scale=resolution, book_width_mm=width,
                    cropped_grabcut=False, _retry_cache=retry_cache)
                attempt['success'] = True
                return result
            except (RuntimeError, cv.error) as exc:
                attempt.update(success=False, reason=str(exc))
                raise
            finally:
                attempt['seconds'] = time.perf_counter()-started
                attempts.append(attempt)
        failures=[]
        configurations=[(book_width_mm,0.5),(None,0.5),(None,1.0)]
        for width,resolution in dict.fromkeys(configurations):
            try:
                held_masks,held_report,difference=run_detector(width,resolution)
                break
            except (RuntimeError,cv.error) as exc:
                failures.append(str(exc))
                print(f"[HELD DETECTOR REJECTED] width={width}, scale={resolution}, reason={exc}")
                if isinstance(exc,HeldAlignmentError) and width is None:
                    break
        if not attempts[-1]['success']:
            if not HELD_FALLBACK_ENABLED:
                raise RuntimeError('; '.join(failures))
            held_masks,held_report,difference=_held_rectangle_fallback(images,2,book_width_mm,failures)
        if failures: held_report['fast_fallback_reason']=failures[0]
        held_report['detector_attempts'] = attempts
        held_report['detector_cache_stats'] = dict(retry_cache.get('stats', {}))
        print(f"[HELD V8 TIMING] attempts={len(attempts)}, cache={held_report['detector_cache_stats']}, stages={held_report['detector_stages_seconds']}")
        held_report['input_book_width_mm'] = book_width_mm
        print(f"[HELD WIDTH V8] measured_mm={book_width_mm}, prior_used={held_report['alignment_details'].get('width_prior_used',False)}, roi_fraction={held_report['grabcut_roi']['roi_fraction']:.3f}")
    valid_masks = [255-m for m in held_masks]
    mask = valid_masks[2]
    x0,y0,bw,bh = cv.boundingRect(held_masks[2])
    x1,y1=x0+bw,y0+bh
    if debug_dir is not None:
        debug_dir=Path(debug_dir)
        for i,(im,held) in enumerate(zip(images,held_masks)):
            if SAVE_COMPACT_IMAGE_MERGE and i != 2:
                continue  # reference view is last in fusion order
            overlay=im.copy()
            overlay[held>0]=(0,200,0)
            overlay=cv.addWeighted(im,.65,overlay,.35,0)
            contours,_=cv.findContours(held,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
            cv.drawContours(overlay,contours,-1,(0,255,0),2)
            if not SAVE_COMPACT_IMAGE_MERGE:
                _write_image(debug_dir/f"held_book_mask_fusion_{i+1}.png",held)
            else:
                # Also preserve this mask if registration fails before return.
                _write_image(debug_dir/"held_book_mask.png",held)
            _write_image(debug_dir/f"held_book_overlay_fusion_{i+1}.png",overlay)
        if not SAVE_COMPACT_IMAGE_MERGE and difference is not None:
            _write_image(debug_dir/"held_book_rgb_difference.png",np.uint8(np.clip(difference*5,0,255)))
        _json(debug_dir/"held_book_rgb_report.json",held_report)
    if held_report.get('rectangle_primary'):
        print(f"[HELD RECT V11] bbox={[x0,y0,x1,y1]}, pixels={held_report['mask_pixels']}; empirical envelope; no GrabCut / no depth / no SAM3")
    else:
        print(f"[HELD RGB WIDTH PRIOR V8] bbox={[x0,y0,x1,y1]}, pixels={held_report['mask_pixels']}, "
              f"agreement={held_report['interior_stable_fraction']:.3f}; no depth / no SAM3")
    mark('mask')
    # Only solve background transformations using points outside each view's
    # own held mask, with the same five-pixel exclusion margin as before.
    transforms=[]; counts=[]; reprojection_errors=[]
    exclusion=[cv.dilate(m,np.ones((11,11),np.uint8)) for m in held_masks]
    def outside(p, view):
        xy=np.rint(p).astype(np.int32)
        inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        result=np.zeros(len(xy),dtype=bool)
        x,y=xy[inside].T
        result[inside]=exclusion[view][y,x]==0
        return result
    # Independent evidence of camera sweep: reject near-identical views that
    # could make a static shelf look like a held book.
    sweep=[]
    for i in (0,1):
        p,q=pairs[i,2]; good=outside(p,i)&outside(q,2)
        moving=np.linalg.norm(p[good]-q[good],axis=1)
        sweep.append(float(np.median(moving)) if moving.size else 0.)
        if moving.size<8 or sweep[-1]<max(12.,.025*h):
            raise RuntimeError('Insufficient background motion for held-book isolation; insertion blocked')
    held_report['background_match_median_motion_px']=sweep
    if debug_dir is not None:
        _json(debug_dir/"held_book_rgb_report.json",held_report)
    for i in (0,1):
        p,q=pairs[i,2]; good=outside(p,i)&outside(q,2)
        if good.sum()<8: raise ValueError('Insufficient background matches')
        H,inl=cv.findHomography(p[good],q[good],cv.RANSAC,3.)
        if H is None or inl is None or not np.all(np.isfinite(H)) or int(inl.sum())<8: raise ValueError('Registration failed')
        transforms.append(H); counts.append([int(good.sum()),int(inl.sum())])
        src_inliers=p[good][inl.ravel().astype(bool)]
        dst_inliers=q[good][inl.ravel().astype(bool)]
        projected=cv.perspectiveTransform(src_inliers.reshape(-1,1,2),H).reshape(-1,2)
        reprojection_errors.append(float(np.percentile(np.linalg.norm(projected-dst_inliers,axis=1),95)))
    mark('homography')
    # Restrict seam and multiband operations to a crop around the auto-detected mask.
    margin=round(.08*h); pad=32
    a0=max(0,x0-margin-pad); b0=max(0,y0-margin-pad)
    a1=min(w,x1+margin+pad); b1=min(h,y1+margin+pad)
    rw,rh=a1-a0,b1-b0
    base=images[2][b0:b1,a0:a1]; bm=mask[b0:b1,a0:a1].copy()
    band=cv.dilate(255-bm,np.ones((2*margin+1,2*margin+1),np.uint8))
    warps=[base.copy()]; masks=[bm]
    # Robust photometric fit on a sparse grid over the full aligned overlap.
    step=6; ys,xs=np.mgrid[0:h:step,0:w:step]; coords=np.stack([xs,ys],axis=-1).astype(np.float32)
    target=images[2][::step,::step]; target_valid=mask[::step,::step]>0
    translation=np.array([[1,0,-a0],[0,1,-b0],[0,0,1]],dtype=float)
    for i,H in enumerate(transforms):
        source=cv.perspectiveTransform(coords.reshape(-1,1,2),np.linalg.inv(H)).reshape(coords.shape)
        mx,my=source[:,:,0].copy(),source[:,:,1].copy()
        sampled=cv.remap(images[i],mx,my,cv.INTER_LINEAR)
        sv=cv.remap(valid_masks[i],mx,my,cv.INTER_NEAREST)>0
        both=sv&target_valid&(mx>=2)&(mx<w-2)&(my>=2)&(my<h-2)
        aa=sampled[both].astype(np.float32); bb=target[both].astype(np.float32)
        cropH=translation@H
        warped=cv.warpPerspective(images[i],cropH,(rw,rh)); v=cv.warpPerspective(valid_masks[i],cropH,(rw,rh),flags=cv.INTER_NEAREST)
        v=cv.erode(v,np.ones((5,5),np.uint8)); v=cv.bitwise_and(v,band)
        for ch in range(3):
            X,Y=aa[:,ch],bb[:,ch]; sel=np.ones(len(X),bool); gain,bias=1.,0.
            for _ in range(4):
                if sel.sum()<10: break
                xx,yy=X[sel],Y[sel]; xm,ym=xx.mean(),yy.mean(); dx=xx-xm
                gain=float(np.dot(dx,yy-ym)/max(float(np.dot(dx,dx)),1e-6)); bias=float(ym-gain*xm)
                er=Y-gain*X-bias; med=np.median(er); sel=np.abs(er-med)<max(8,2.5*np.median(np.abs(er-med)))
            lut=np.clip(np.arange(256)*np.clip(gain,.6,1.6)+np.clip(bias,-50,50),0,255).astype(np.uint8)
            warped[:,:,ch]=cv.LUT(warped[:,:,ch],lut)
        warps.append(warped); masks.append(v)
    mark('warp_color')
    local_reports=[]
    original_warps=[a.copy() for a in warps]; original_masks=[m.copy() for m in masks]
    if local:
        # Register both donors to reference first; retain reference geometry.
        for j in (1,2):
            warps[j],masks[j],r=local_align(warps[0],masks[0],warps[j],masks[j],scale)
            local_reports.append(r)
        # Refine donor-to-donor alignment only inside the reference occlusion.
        # Anchor on donor 1, but smoothly taper to zero at reference-valid pixels.
        anchor_valid=cv.bitwise_and(masks[1],255-bm)
        donor2,v2,r=local_align(warps[1],anchor_valid,warps[2],masks[2],scale,gate=cv.distanceTransform(255-bm,cv.DIST_L2,5))
        local_reports.append(r)
        if r.get('accepted'):
            warps[2],masks[2]=donor2,v2
        # Avoid creating new uncovered pixels through remapping near the mask edge.
        missing=~np.any(np.array(masks)>0,axis=0)
        for j in (1,2):
            recover=missing&(original_masks[j]>0)
            warps[j][recover]=original_warps[j][recover]; masks[j][recover]=255
            missing[recover]=False
    mark('local_flow')
    valid=np.any(np.array(masks)>0,axis=0)
    coverage=float(np.mean(valid[bm==0]))
    seam=cv.detail_GraphCutSeamFinder('COST_COLOR_GRAD')
    seam_masks=[cv.UMat(m.copy()) for m in masks]
    seam.find([cv.UMat(a.astype(np.float32)) for a in warps],[(0,0)]*3,seam_masks)
    sm=[m.get() for m in seam_masks]
    for j in range(3):
        missing=~np.any(np.array(sm)>0,axis=0)&(masks[j]>0); sm[j][missing]=255
    mark('graphcut')
    bl=cv.detail_MultiBandBlender(); bl.setNumBands(3); bl.prepare((0,0,rw,rh))
    for a,m,v in zip(warps,sm,masks):
        mm=cv.bitwise_and(cv.dilate(m,np.ones((7,7),np.uint8)),v); bl.feed(a.astype(np.int16),mm,(0,0))
    out,res=bl.blend(None,None); out=np.uint8(np.clip(out,0,255))
    out[~valid]=0
    out=_boundary_blend(base,out,bm,valid,feather_px=18)
    result=images[2].copy(); result[b0:b1,a0:a1]=out
    mark('blend')
    return result,mask,{'scale':scale,'feature_counts':[len(k) for k,d in features],'bbox':[x0,y0,x1,y1],'held_book_rgb':held_report,'matches_inliers':counts,'coverage':coverage,'roi_fraction':rw*rh/(w*h),'seconds':sum(times.values()),'stages':times,'local_reports':local_reports, 'inlier_reprojection_p95_px':reprojection_errors+[0.0], 'homographies_to_reference':[H.tolist() for H in transforms]+[np.eye(3).tolist()]}



# ============================================================
# 新方式：統合画像に対する認識（ロボット動作は含めない）
# ============================================================
REFERENCE_VIEW = 2  # new sweep: 1st=-Y, 2nd=center, 3rd=+Y
MERGE_SCALE = 0.5
MERGE_THREADS = 4
MERGE_LOCAL_ALIGNMENT = True
MIN_MERGE_COVERAGE = 0.90


def _load_bgr(path):
    """保存済み shot_dir / RGB画像 / input_rgb.npy を読み込む。"""
    path = Path(path)
    if path.is_dir():
        direct = path / "input_rgb.npy"
        if not direct.is_file():
            found = sorted(path.glob("*/input_rgb.npy"))
            if len(found) != 1:
                raise ValueError(f"Choose one exact shot_dir: {path}; matches={len(found)}")
            direct = found[0]
        path = direct
    if path.suffix.lower() == ".npy":
        rgb = np.load(path, allow_pickle=False)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid RGB data: {path}")
        return cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def _write_image(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f"Image write failed: {path}")


def _json(path, value):
    def convert(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Unsupported JSON value: {type(obj)}")
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding="utf-8")


def recognize_merged_views(images_bgr, *, out_dir, reference_view=REFERENCE_VIEW,
                           runtime=None, merge_only=False, local=MERGE_LOCAL_ALIGNMENT,
                           scale=MERGE_SCALE, threads=MERGE_THREADS, return_payload=False,
                           prepared_features=None, prepared_pairs=None, return_held_mask=False, book_width_mm=None):
    """3枚の実画像 -> 統合 -> SAM3 1要求 -> 2D候補（実機指令禁止）。

    images_bgr: 1st, 2nd, 3rd の順。すべて同じ解像度・回転方向。
    runtime: 既存の StorageSam3Runtime を共有可能。
    E_noD の深度依存の候補選定や3D位置計算はここでは実行しない。
    """
    if len(images_bgr) != 3 or reference_view not in (1, 2, 3):
        raise ValueError("Provide three images and reference_view=1, 2, or 3")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    ref = reference_view - 1
    order = [i for i in range(3) if i != ref] + [ref]
    inputs = [images_bgr[i] for i in order]
    _json(out / "held_book_fusion_order.json", {"fusion_to_capture": [i+1 for i in order], "reference_view": reference_view})
    total_start = time.perf_counter()
    features=None if prepared_features is None else [prepared_features[i] for i in order]
    pairs=None if prepared_pairs is None else {(order.index(a),order.index(b)):pair for (a,b),pair in prepared_pairs.items()}
    merged, valid_reference, stats = merge(inputs, scale=scale, threads=threads, local=local,
        prepared_features=features,prepared_pairs=pairs,debug_dir=out,book_width_mm=book_width_mm)
    # merge() の mask: 0=把持書籍として除去された領域、255=その他。
    held_mask = 255 - valid_reference
    for fusion_index, capture_index in enumerate(order,1):
        if SAVE_COMPACT_IMAGE_MERGE and fusion_index != 3:
            continue
        kinds = ("overlay",) if SAVE_COMPACT_IMAGE_MERGE else ("mask", "overlay")
        for kind in kinds:
            (out/f"held_book_{kind}_fusion_{fusion_index}.png").rename(
                out/f"held_book_{kind}_capture{capture_index+1}.png")
    rgb = cv.cvtColor(merged, cv.COLOR_BGR2RGB)
    def save_merged_inputs():
        started = time.perf_counter()
        _write_image(out / "merged.png", merged)
        if not SAVE_COMPACT_IMAGE_MERGE:
            _write_image(out / "reference.png", images_bgr[ref])
            _write_image(out / "held_book_mask.png", held_mask)
            masked = images_bgr[ref].copy()
            masked[valid_reference == 0] = 0
            _write_image(out / "masked_reference.png", masked)
            np.save(out / "merged_rgb.npy", rgb, allow_pickle=False)
        return time.perf_counter() - started
    report = {"mode": "merge_only" if merge_only else "experimental_merged_2d",
              "compact_image_merge_output": SAVE_COMPACT_IMAGE_MERGE,
              "reference_view": reference_view, "fusion_input_order": [i+1 for i in order],
              "fusion": stats, "sam3_requests": 0, "motion_allowed": False,
              "geometry_3d_available": False}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="merged_inputs_save") as pool:
        save_future = pool.submit(save_merged_inputs)
        _json(out / "merge_report.json", report)
        if float(stats["coverage"]) < MIN_MERGE_COVERAGE:
            raise RuntimeError(f"Insufficient occlusion coverage: {stats['coverage']:.3f}")
        held_info = stats["held_book_rgb"]
        if not merge_only and (held_info.get("rectangle_primary") or held_info.get("fallback_used")) and not (held_info.get("alignment_verified") and held_info.get("envelope_verified")):
            raise RuntimeError("Held rectangle alignment or envelope unverified; live recognition blocked")
        if merge_only:
            report["merged_input_save_seconds"] = save_future.result()
            _json(out / "merge_report.json", report)
            return report

        from detection.pro_handbook.sam_py_demo import Storage_SAM3 as original
        active = runtime if runtime is not None else original.get_default_runtime()
        inference_start = time.perf_counter()
        spine, ends, metadata = active.infer(rgb)  # one SAM3 request
        inference_elapsed = time.perf_counter() - inference_start
        wait_started = time.perf_counter()
        report["merged_input_save_seconds"] = save_future.result()
        report["merged_input_save_remaining_seconds"] = time.perf_counter() - wait_started
        print(f"[PARALLEL] merged image save total={report['merged_input_save_seconds']:.3f}s, "
              f"remaining={report['merged_input_save_remaining_seconds']:.3f}s")
    report["sam3_requests"] = 1
    report["sam3_seconds"] = inference_elapsed
    report["sam3_inference_metadata"] = metadata
    rec = original.storage_recognition
    # 生の SAM3 マスクを先に保存し、2D候補の計算失敗時にも比較可能にする。
    rec.save_npz(out / rec.SPINE_MODEL.npz_name, spine)
    rec.save_npz(out / rec.BOOK_END_MODEL.npz_name, ends)
    report["spine_count"] = int(len(spine.masks))
    report["book_end_count"] = int(len(ends.masks))
    _json(out / "merge_report.json", report)
    # 旧2D候補評価のみ。把持書籍は画像統合で除去済みとして扱う。
    # E_noD に偽のDepthを渡すことはしない。
    result = rec.recognize_storage_space(rgb, spine, ends,
        blocked_book_spine_indices=set(),
        held_book_occlusion_policy=rec.DEFAULT_HELD_BOOK_OCCLUSION_POLICY)
    rec.save_storage_recognition_debug(out, rgb, spine, ends, result)
    # The external debug writer emits several redundant rendered overlays.
    # Remove only these known files in the newly created output directory,
    # only after a selected-space mask is available. Keep all on no-gap failure.
    if (SAVE_COMPACT_IMAGE_MERGE and result.selected_space_id is not None
            and result.selected_space_mask is not None):
        for name in ("book_spine_overlay.png", "book_end_overlay.png", "final_space_overlay.png"):
            (out / name).unlink(missing_ok=True)
    report["selected_space_id"] = result.selected_space_id
    report["selected_space"] = result.selected_space
    if result.selected_space_id is not None and result.selected_space_mask is not None:
        m = np.asarray(result.selected_space_mask, dtype=bool)
        if m.shape != rgb.shape[:2]:
            raise RuntimeError("Selected-space mask shape mismatch")
        np.save(out / "selected_space_mask.npy", m, allow_pickle=False)
        if not SAVE_COMPACT_IMAGE_MERGE:
            _write_image(out / "selected_space_mask.png", m.astype(np.uint8) * 255)
        overlay = merged.copy()
        overlay[m] = (0.45 * merged[m] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
        _write_image(out / "selected_space_overlay.png", overlay)
    report["total_seconds"] = time.perf_counter() - total_start
    _json(out / "merge_report.json", report)
    if return_payload:
        payload = (report, rgb, spine, ends, result, metadata)
        return (*payload, held_mask) if return_held_mask else payload
    return report



# ============================================================
# Live integration: three captures, merged proposal, reference neighbor depth.
# No robot motion in this module. Original Storage_SAM3 is unchanged.
# ============================================================
# All thresholds below are experimental; tune with saved actual captures.
LIVE_MIN_INLIERS = 15
LIVE_MIN_INLIER_RATIO = 0.35
LIVE_MAX_INLIER_P95_PX = 3.0


def capture_storage_view(*, out_dir, camera_session, geometry_kwargs,
                         after_capture_callback=None, timing_sink=None,
                         feature_executor=None, save_executor=None):
    """Use exactly the original acquisition path; defer inference."""
    import inspect
    from detection.pro_handbook.sam_py_demo import Storage_SAM3 as original
    # Bind the exact current capture API, including defaults. Reject unknown kwargs.
    bound = inspect.signature(original.run_capture_and_pca_depth_space).bind(
        out_dir=out_dir, camera_session=camera_session,
        after_capture_callback=after_capture_callback, **geometry_kwargs)
    bound.apply_defaults()
    p = dict(bound.arguments)
    shot_dir = Path(out_dir) / time.strftime("%Y%m%d_%H%M%S")
    shot_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    rgb_bgr, depth, intr, depth_scale, meta = original._capture_rgbd_once(
        width=p['width'], height=p['height'], fps=p['fps'],
        shot_dir=shot_dir, camera_session=camera_session,
        timing_sink=timing_sink)
    capture_sec = time.perf_counter() - started
    if timing_sink is not None:
        timing_sink['capture_time_s'] = capture_sec
    if p['rotate_180']:
        raise RuntimeError('Merged live path requires rotate_180=False')
    # _capture_rgbd_once already returns owned copies. Validate before moving.
    rgb_bgr = np.asarray(rgb_bgr, dtype=np.uint8)
    depth = np.asarray(depth, dtype=np.uint16)
    if rgb_bgr.shape[:2] != depth.shape or rgb_bgr.shape[:2] != (intr.height,intr.width):
        raise RuntimeError('RGB-D/intrinsics shape mismatch')
    # Capture-time TCP and next motion are handled synchronously by caller.
    if after_capture_callback is not None:
        after_capture_callback()
    view=dict(rgb_bgr=rgb_bgr,depth=depth,intr=intr,depth_scale=float(depth_scale),
                shot_dir=shot_dir,params=p,capture_sec=capture_sec,capture_metadata=meta)
    if feature_executor is not None:
        view['feature_future']=feature_executor.submit(prepare_merge_feature,rgb_bgr,MERGE_SCALE)
    def save():
        t=time.perf_counter()
        np.save(shot_dir/'input_rgb.npy',cv.cvtColor(rgb_bgr,cv.COLOR_BGR2RGB),allow_pickle=False)
        np.save(shot_dir/'depth_u16_raw.npy',depth,allow_pickle=False)
        _write_image(shot_dir/'input_rgb.png',rgb_bgr)
        _json(shot_dir/'camera_intrinsics.json',dict(width=int(intr.width),height=int(intr.height),
            fx=float(intr.fx),fy=float(intr.fy),ppx=float(intr.ppx),ppy=float(intr.ppy),
            model=str(intr.model),coeffs=list(intr.coeffs),depth_scale=float(depth_scale)))
        return time.perf_counter()-t
    if save_executor is None:
        elapsed=save()
        if timing_sink is not None: timing_sink['raw_save_time_s']=elapsed
    else:
        view['save_future']=save_executor.submit(save)
    return view


# Depth prefers two visible neighboring spines per side; fill from either side.
# Keep the original depth_ref valid range and exclude known occlusions.
DEPTH_NEIGHBORS_PER_SIDE = 2
DEPTH_MAX_VISIBLE_SPINES = 4
DEPTH_MASK_ERODE_PX = 3
DEPTH_OCCLUDER_MARGIN_PX = 15
DEPTH_MIN_M = 0.25
DEPTH_MAX_M = 0.50


def _neighbor_depth(depth, depth_scale, spine_masks, proposal, held_mask, roi, *, bookend_masks=None):
    """Original ROI median on the real reference depth, excluding occlusion.

    Keep the legacy function name and arguments for caller compatibility.
    Spine masks, gap and bookend masks do not restrict the median anymore.
    The separate shelf plane point selection is not changed.
    """
    depth = np.asarray(depth)
    held_mask = np.asarray(held_mask)
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise RuntimeError('Invalid reference Depth')
    h, w = depth.shape
    if held_mask.shape != (h, w) or not np.isfinite(depth_scale) or depth_scale <= 0:
        raise RuntimeError('Invalid ROI depth inputs')
    if roi is None or len(roi) != 4:
        raise RuntimeError('Merged recognition ROI unavailable')
    x0, y0, x1, y1 = map(int, roi)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise RuntimeError('Invalid merged recognition ROI')
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True
    if callable(getattr(roi, 'mask', None)):
        exact_roi = np.asarray(roi.mask(), dtype=bool)
        if exact_roi.shape != depth.shape:
            raise RuntimeError('ROI mask shape mismatch')
        roi_mask &= exact_roi
    # Keep the existing 15 px occluder margin (do not change RANSAC settings).
    r = DEPTH_OCCLUDER_MARGIN_PX
    occluded = cv.dilate((held_mask > 0).astype(np.uint8),
                         np.ones((2*r+1, 2*r+1), np.uint8)) > 0
    z = depth.astype(np.float32) * float(depth_scale)
    raw_valid = roi_mask & np.isfinite(z) & (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    support = raw_valid & ~occluded
    samples = z[support]
    if not samples.size:
        raise RuntimeError('ROI depth: no valid measured pixels outside occlusion; insertion blocked')
    filtered = np.where(support, depth, 0).astype(np.uint16)
    median = float(np.median(samples))
    raw_median = float(np.median(z[raw_valid]))
    report = dict(method='reference_roi_median_excluding_occluder',
                  valid_points=int(samples.size), initial_points=int(raw_valid.sum()),
                  excluded_occluder_points=int((raw_valid & occluded).sum()),
                  retained_fraction=float(samples.size / raw_valid.sum()),
                  raw_roi_median_mm=raw_median*1000,
                  median_depth_m=median, mean_depth_m=float(np.mean(samples)),
                  iqr_mm=float(np.percentile(samples, 75)-np.percentile(samples, 25))*1000,
                  roi_xyxy=[x0, y0, x1, y1], occluder_margin_px=r,
                  statistical_quality_gate=False, spines=[], missing_sides=[])
    print(f"[ROI DEPTH] raw={raw_median*1000:.2f} mm, masked={median*1000:.2f} mm, "
          f"valid={samples.size}, excluded={report['excluded_occluder_points']}")
    return filtered, support, report


def _shelf_plane_depth(depth, depth_scale, spine_masks, proposal, held_mask, roi):
    """Measured reference depth for RANSAC over all visible shelf spines."""
    depth = np.asarray(depth)
    masks = np.asarray(spine_masks, dtype=bool)
    proposal = np.asarray(proposal, dtype=bool)
    h, w = depth.shape
    if (depth.dtype != np.uint16 or masks.ndim != 3 or masks.shape[1:] != (h, w)
            or proposal.shape != (h, w) or np.shape(held_mask) != (h, w)
            or not np.isfinite(depth_scale) or depth_scale <= 0):
        raise RuntimeError('Invalid shelf-plane depth inputs')
    x0, y0, x1, y1 = map(int, roi)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise RuntimeError('Invalid shelf-plane ROI')
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True
    if callable(getattr(roi, 'mask', None)):
        roi_mask &= np.asarray(roi.mask(), dtype=bool)
    def kernel(r):
        return np.ones((2*r+1, 2*r+1), np.uint8)
    occluded = cv.dilate((held_mask > 0).astype(np.uint8), kernel(DEPTH_OCCLUDER_MARGIN_PX)) > 0
    gap = cv.dilate(proposal.astype(np.uint8), kernel(DEPTH_MASK_ERODE_PX)) > 0
    z = depth.astype(np.float32) * float(depth_scale)
    valid = roi_mask & ~occluded & ~gap & (depth > 0) & (depth < 65535) & (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    support = np.zeros((h, w), dtype=bool)
    records = []
    for index, mask in enumerate(masks):
        interior = cv.erode(mask.astype(np.uint8), kernel(DEPTH_MASK_ERODE_PX), borderType=cv.BORDER_CONSTANT, borderValue=0) > 0
        use = interior & valid
        if use.any():
            support |= use
            records.append(dict(spine_index=index, valid_points=int(use.sum())))
    return np.where(support, depth, 0).astype(np.uint16), support, dict(
        method='reference_all_visible_spines_for_ransac', valid_points=int(support.sum()),
        visible_spines=len(records), spines=records)


def recognize_storage_views_live(views, *, out_dir, show_debug_images=False, timing_sink=None, pair_future=None, reference_view=REFERENCE_VIEW, book_width_mm=None):
    """One merged SAM3 request; original geometry with observed reference-spine depth.

    Return the reference capture index and the original three-element result.
    Existing motion planner uses that same capture's saved TCP pose.
    """
    from detection.pro_handbook.sam_py_demo import Storage_SAM3 as original
    if len(views)!=3:
        raise ValueError('Three captured RGB-D views are required')
    out_dir=Path(out_dir)
    started=time.perf_counter()
    runtime=original.get_default_runtime()
    feature_wait_started=time.perf_counter()
    futures=[v.get('feature_future') for v in views]
    features=[f.result() for f in futures] if all(f is not None for f in futures) else None
    if reference_view not in (1, 2, 3):
        raise ValueError('Invalid reference view')
    pairs = None
    if pair_future is not None:
        if reference_view not in (1, 2):
            raise ValueError('Prepared pair only available for reference 1 or 2')
        key = (1, 0) if reference_view == 1 else (0, 1)
        pairs = {key: pair_future.result()}
    if timing_sink is not None: timing_sink['remaining_feature_wait_s']=time.perf_counter()-feature_wait_started
    report,rgb,spine,ends,recognition,metadata,held=recognize_merged_views(
        [v['rgb_bgr'] for v in views],out_dir=out_dir,runtime=runtime,return_payload=True,
        prepared_features=features,prepared_pairs=pairs,return_held_mask=True,reference_view=reference_view,book_width_mm=book_width_mm)
    index=int(report['reference_view']); v=views[index-1]; p=v['params']
    check=dict(mode='merged_single_inference_neighbor_depth',sam3_requests=1,reference_view=index,
        recognition_verified=False,motion_allowed=False)
    _json(out_dir/'live_verification.json',check)
    try:
        # Keep registration quality gates, not the old per-view visibility gate.
        stats=report['fusion']
        for (total,inliers),err in zip(stats['matches_inliers'],stats['inlier_reprojection_p95_px']):
            if inliers<LIVE_MIN_INLIERS or inliers/max(total,1)<LIVE_MIN_INLIER_RATIO or err>LIVE_MAX_INLIER_P95_PX:
                raise RuntimeError('Merged registration quality failed; insertion blocked')
        if recognition.selected_space_mask is None or recognition.selected_space_id is None:
            raise RuntimeError('Merged recognition selected no gap; insertion blocked')
        proposal=np.asarray(recognition.selected_space_mask,dtype=bool)
        # Use the exact in-memory mask; no PNG decode or filesystem dependency.
        filtered,support,depth_report=_neighbor_depth(v['depth'],v['depth_scale'],spine.masks,proposal,held,recognition.roi,bookend_masks=ends.masks)
        check['neighbor_depth']=depth_report
        _json(out_dir/'live_verification.json',check)
        _json(out_dir/'neighbor_depth_report.json',depth_report)
        if not SAVE_COMPACT_IMAGE_MERGE:
            _write_image(out_dir/'neighbor_depth_support.png',support.astype(np.uint8)*255)
        np.save(out_dir/'neighbor_depth_u16.npy',filtered,allow_pickle=False)
        print(f"[MERGED DEPTH] reference={index}, valid={depth_report['valid_points']}, "
              f"median={depth_report['median_depth_m']*1000:.2f} mm, mean={depth_report['mean_depth_m']*1000:.2f} mm, IQR={depth_report['iqr_mm']:.2f} mm")
        for record in depth_report['spines']:
            print(f"[ADJACENT DEPTH] {record['side']} #{record['rank']}, "
                  f"spine={record['spine_index']}, n={record['valid_points']}, "
                  f"median_mm={record['median_mm']}")
        if depth_report['missing_sides']:
            print(f"[ADJACENT DEPTH] unavailable sides: {depth_report['missing_sides']}")
        # Keep the adjacent median unchanged; supply a wider, measured-only
        # depth image for the independent shelf-front RANSAC calculation.
        plane_depth, plane_support, plane_report = _shelf_plane_depth(
            v['depth'], v['depth_scale'], spine.masks, proposal, held, recognition.roi)
        check['plane_depth'] = plane_report
        if not SAVE_COMPACT_IMAGE_MERGE:
            _write_image(out_dir/'shelf_plane_depth_support.png', plane_support.astype(np.uint8)*255)
        np.save(out_dir/'shelf_plane_depth_u16.npy', plane_depth, allow_pickle=False)
        _json(out_dir/'shelf_plane_report.json', plane_report)
        print(f"[SHELF PLANE DEPTH] visible_spines={plane_report['visible_spines']}, valid_pixels={plane_report['valid_points']}")
        geometry_names=(
            'crop_y_min','crop_y_max','target_y_from_space_top_px','delta_depth_m',
            'surface_depth_tol_m','surface_side_margin_px','surface_gap_px','surface_stride',
            'plane_ransac_threshold_m','plane_ransac_max_iter','plane_min_inliers','surface_clearance_m',
            'depth_filter_method','coordinate_transform_method')
        kwargs={k:p[k] for k in geometry_names}
        # Adjacent real depth determines the target Z; independently selected
        # visible spine depths determine the plane for downstream geometry.
        kwargs.update(target_3d_mode='depth_ref',use_plane_correction=True,apply_legacy_depth_ignore=False)
        held_config=original.HeldBookDetectionConfig(enabled=False, method='legacy_x_height')
        # The merged image already removes the held book. The original planner
        # nevertheless needs the per-spine bbox records for its upper-reach gate.
        # Disabled legacy detection only extracts mask geometry; no new SAM3,
        # depth-based detection or held-book classification is performed.
        spine_records=original.detect_held_book_spines(spine, held_config)
        nonempty_records=sum(r.get('bbox_xyxy') is not None for r in spine_records)
        if not nonempty_records or any(r.get('is_held_book') for r in spine_records):
            raise RuntimeError('Merged spine metadata unavailable; insertion blocked')
        print(f'[MERGED PLANNER SPINES] non_held_bbox_count={nonempty_records}')
        inference=dict(metadata)
        inference.update(held_book_detection={'status':'not_present','reason':'removed_by_image_merge',
            'held_book_spine_indices':[],'instances':spine_records},held_book_application_policy={
            'detection_executed':False,'ransac_point_exclusion_enabled':False,
            'space_candidate_occlusion_enabled':False,'space_candidate_blocked_spine_indices':[],
            'detected_held_book_spine_indices':[]},image_merge_neighbor_depth=depth_report)
        # Save geometry separately from the original raw reference capture.
        # Reuse exactly the already selected 2D mask, never rerun SAM3/E_noD.
        geometry_dir=out_dir/'geometry'
        details={}
        from detection.pro_handbook.sam_py_demo import Storage_SAM3_merge_geometry as merge_geometry
        result=merge_geometry.run_from_rgbd(rgb,plane_depth,v['intr'],v['depth_scale'],shot_dir=geometry_dir,
            depth_ref_u16_override=filtered,
            spine_instances=spine,end_instances=ends,precomputed_recognition=recognition,
            precomputed_inference_metadata=inference,recognition_profile='legacy',roi_boundary_mode='vertical',
            held_book_config=held_config,held_book_effects_for_space_candidates=False,
            held_book_effects_for_ransac=False,timing_sink=details,**kwargs)
        res=result[2]
        # Do not bypass the original upper-reach or insertion feasibility gates.
        # Verify the data they consume actually survived the geometry call.
        planner_records=res.get('held_book_detection')
        if not isinstance(planner_records,list) or sum(
            isinstance(r,dict) and not r.get('is_held_book') and r.get('bbox_xyxy') is not None
            for r in planner_records
        ) != nonempty_records:
            raise RuntimeError('Merged spine metadata lost during geometry; insertion blocked')
        check['planner_non_held_bbox_count']=nonempty_records
        original.storage_recognition.save_npz(geometry_dir/original.storage_recognition.SPINE_MODEL.npz_name,spine)
        original.storage_recognition.save_npz(geometry_dir/original.storage_recognition.BOOK_END_MODEL.npz_name,ends)
        # Original motion planner depends on a valid shelf-front plane as well.
        plane=np.asarray(res.get('plane'),dtype=float)
        plane_report.update(ransac_points=int(res.get('ransac_point_count',0)),
            ransac_inliers=int(res.get('ransac_inlier_count',0)),
            min_inliers=int(p['plane_min_inliers']), plane=res.get('plane'))
        check['plane_depth'] = plane_report
        _json(out_dir/'shelf_plane_report.json',plane_report)
        print(f"[SHELF PLANE RANSAC] points={plane_report['ransac_points']}, inliers={plane_report['ransac_inliers']}, required={plane_report['min_inliers']}")
        if plane.shape!=(4,) or not np.isfinite(plane).all() or plane_report['ransac_inliers']<plane_report['min_inliers']:
            raise RuntimeError('Reference all-visible-spine shelf-front plane unavailable; insertion blocked')
        if not np.isfinite(np.asarray(result[1],dtype=float)).all() or not np.isclose(float(res['depth_ref_m']),depth_report['median_depth_m'],atol=1e-5):
            raise RuntimeError('Neighbor depth/target mismatch; insertion blocked')
        res['rgbd_capture_time_ms']=v['capture_sec']*1000.0
        if v['capture_metadata'] is not None: res['realsense_capture_metadata']=v['capture_metadata']
        res['image_merge_verification']=str(out_dir/'live_verification.json')
        res['image_merge_neighbor_depth']=depth_report
        res['image_merge_plane_depth']=plane_report
        check.update(recognition_verified=True,geometry_ready=True,selected_view=index,
                     target_cam_m=np.asarray(result[1]).tolist(),total_seconds=time.perf_counter()-started)
        # Actual motion permission remains with the original spacer planner.
        _json(out_dir/'live_verification.json',check)
        if timing_sink is not None:
            elapsed=time.perf_counter()-started
            model_s=float((metadata.get('model_initialization') or {}).get('total_seconds') or 0)
            timing_sink.update(recognition_time_s=elapsed,model_initialization_total_s=model_s,
                recognition_compute_time_s=max(0.,elapsed-model_s),
                capture_to_recognition_end_time_s=elapsed+v['capture_sec'],
                camera_inclusive_view_time_s=elapsed+v['capture_sec'])
        if show_debug_images:
            original.legacy_geometry.show_image_from_path('final_space_target_point',res['final_space_target_point_path'],wait=True)
            cv.destroyAllWindows()
        print(f'[MERGED STORAGE] one SAM3 request; reference neighbor depth ready; view={index}')
        return index,result
    except Exception as exc:
        check.update(error=str(exc),total_seconds=time.perf_counter()-started)
        _json(out_dir/'live_verification.json',check)
        raise


def replay_saved_views(paths, *, out_dir, reference_view=None, book_width_mm=None):
    """Same perception path on saved captures, no robot or camera connection."""
    import inspect
    from detection.pro_handbook.sam_py_demo import Storage_SAM3 as original
    from storage.config import storage_geometry_run_kwargs
    bound=inspect.signature(original.run_capture_and_pca_depth_space).bind(**storage_geometry_run_kwargs())
    bound.apply_defaults(); p=dict(bound.arguments)
    views=[]
    for path in paths:
        path=Path(path)
        if not (path/'input_rgb.npy').is_file():
            found=sorted(path.glob('*/input_rgb.npy'))
            if len(found)!=1: raise ValueError(f'Choose one shot directory: {path}')
            path=found[0].parent
        camera=json.loads((path/'camera_intrinsics.json').read_text())
        views.append(dict(rgb_bgr=_load_bgr(path),depth=np.load(path/'depth_u16_raw.npy',allow_pickle=False),
            intr=original.intrinsics_from_camera_params(camera),depth_scale=float(camera['depth_scale']),
            params=p,shot_dir=path,capture_sec=0.,capture_metadata=None))
    # New captures record the real chronological order. Legacy captures had
    # center as 1st and no manifest. Explicit override remains available.
    if reference_view is None:
        manifest = Path(paths[0]).parent / 'capture_order.json'
        if not manifest.is_file():
            manifest = views[0]['shot_dir'].parent.parent / 'capture_order.json'
        reference_view = int(json.loads(manifest.read_text())['reference_view']) if manifest.is_file() else 1
    index,result=recognize_storage_views_live(views,out_dir=out_dir,reference_view=reference_view,book_width_mm=book_width_mm)
    print(f'[REPLAY ONLY] view={index}, target_cam_m={np.asarray(result[1]).tolist()}, no robot motion')
    return index,result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", nargs=3, help="1st, 2nd, 3rd: shot directories or RGB files")
    parser.add_argument("--out", required=True, help="new output directory (must not exist)")
    parser.add_argument("--reference", type=int, choices=(1,2,3), default=None, help="replay: auto from capture_order.json, legacy=1")
    parser.add_argument("--merge-only", action="store_true", help="no SAM3 request")
    parser.add_argument("--no-local", action="store_true")
    parser.add_argument("--replay-depth", action="store_true", help="one SAM3 request + reference depth; no robot motion")
    parser.add_argument("--book-width-mm", type=float, default=None, help="optional measured held-book thickness, in mm")
    args = parser.parse_args()
    if args.replay_depth:
        replay_saved_views(args.views,out_dir=args.out,reference_view=args.reference,book_width_mm=args.book_width_mm)
        return
    report = recognize_merged_views([_load_bgr(p) for p in args.views],
        out_dir=args.out, reference_view=args.reference if args.reference is not None else REFERENCE_VIEW,
        merge_only=args.merge_only, local=not args.no_local,book_width_mm=args.book_width_mm)
    print(f"[MERGED STORAGE] output={args.out}, SAM3 requests={report['sam3_requests']}, "
          f"coverage={report['fusion']['coverage']:.3f}, motion_allowed=False")


if __name__ == "__main__":
    main()
