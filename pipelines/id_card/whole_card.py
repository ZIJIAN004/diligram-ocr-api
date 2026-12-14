"""Direct whole-card geometry for IDSpace scans; no layout model or cached boxes."""
from __future__ import annotations

import time

import cv2
import numpy as np


class CardNotFoundError(ValueError):
    pass


def order_quad(points):
    points = np.asarray(points,dtype=np.float32).reshape(4,2)
    center = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:,1]-center[1],points[:,0]-center[0]))]
    points = np.roll(points,-int(np.argmin(points.sum(axis=1))),axis=0)
    return points


def locate_card(image, analysis_side=384):
    """Separate the colored card from the scanner's near-white paper background."""
    start=time.perf_counter()
    if image is None or image.ndim!=3 or min(image.shape[:2])<32:
        raise CardNotFoundError('Invalid source image')
    height,width=image.shape[:2]
    scale=min(1.,analysis_side/max(height,width))
    target=(int(round(width*scale)),int(round(height*scale)))
    if scale<.5:
        # Read a sparse, twice-target-sized image before averaging 2x2 pixels.
        # Avoid traversing every full-resolution pixel just to locate the card.
        intermediate=cv2.resize(image,(target[0]*2,target[1]*2),interpolation=cv2.INTER_NEAREST)
        small=cv2.resize(intermediate,target,interpolation=cv2.INTER_AREA)
    else:
        small=cv2.resize(image,target,interpolation=cv2.INTER_AREA) if scale<1 else image
    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    # Color handles pale patterned card surfaces; dark pixels join printed text.
    mask=np.uint8(((hsv[:,:,1]>25)&(hsv[:,:,2]<253))|(hsv[:,:,2]<215))*255
    border=max(2,int(round(min(mask.shape)*.006)))
    mask[:border]=0;mask[-border:]=0;mask[:,:border]=0;mask[:,-border:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    # A tightly framed card can have pale edges that break the foreground contour.
    # Detect the full-frame card from its aspect and foreground distribution,
    # using the same image-only rule for both modalities.
    foreground=cv2.findNonZero(mask)
    if foreground is not None:
        _,_,fw,fh=cv2.boundingRect(foreground)
        if (1.4<max(width,height)/min(width,height)<1.8 and
            cv2.countNonZero(mask)/mask.size>.35 and fw/mask.shape[1]>.9 and fh/mask.shape[0]>.9):
            quad=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
            return quad,dict(method='full_frame_card_foreground',analysis_side=analysis_side,
                analysis_size=list(small.shape[:2][::-1]),source_size=[width,height],
                detected_corners=quad.tolist(),foreground_component_fraction=float(cv2.countNonZero(mask)/mask.size),
                locate_seconds=time.perf_counter()-start)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for contour in contours:
        area=cv2.contourArea(contour)
        if area<max(120,mask.size*.008):continue
        hull=cv2.convexHull(contour)
        rect=cv2.minAreaRect(hull);rw,rh=rect[1]
        if min(rw,rh)<12:continue
        ratio=max(rw,rh)/min(rw,rh)
        rectangularity=cv2.contourArea(hull)/(rw*rh)
        if not 1.25<ratio<2.1 or rectangularity<.70:continue
        x,y,w,h=cv2.boundingRect(contour)
        touches=int(x<=border+1)+int(y<=border+1)+int(x+w>=mask.shape[1]-border-1)+int(y+h>=mask.shape[0]-border-1)
        if touches>=3 and area<.6*mask.size:continue
        score=area*rectangularity/(1+abs(np.log(ratio/1.586)))
        candidates.append((score,rect,hull,ratio,rectangularity,area,touches))
    if not candidates:
        raise CardNotFoundError('No supported card component')
    _,rect,hull,ratio,rectangularity,area,touches=max(candidates,key=lambda c:c[0])
    quad=order_quad(cv2.boxPoints(rect)/scale)
    evidence=dict(method='foreground_minimum_rectangle',analysis_side=analysis_side,
        analysis_size=list(small.shape[:2][::-1]),source_size=[width,height],
        card_aspect_ratio=float(ratio),rectangularity=float(rectangularity),
        foreground_component_fraction=float(area/mask.size),candidates=len(candidates),
        border_contacts=touches,detected_corners=quad.tolist(),
        downsampling='nearest_2x_then_area',locate_seconds=time.perf_counter()-start)
    return quad,evidence


def rectify_card(image,quad,max_pixels=262144,margin=.025):
    """Fuse corner correction and the model's image budget into one resampling."""
    tick=time.perf_counter()
    quad=order_quad(quad)
    edge_lengths=np.linalg.norm(quad-np.roll(quad,-1,axis=0),axis=1)
    if edge_lengths[[0,2]].mean()<edge_lengths[[1,3]].mean():
        quad=np.roll(quad,-1,axis=0)
    center=quad.mean(axis=0)
    expanded=center+(quad-center)*(1+2*margin)
    lengths=np.linalg.norm(expanded-np.roll(expanded,-1,axis=0),axis=1)
    width,height=float(lengths[[0,2]].max()),float(lengths[[1,3]].max())
    resize=min(1.,np.sqrt(max_pixels/(width*height))) if max_pixels else 1.
    output_width,output_height=max(32,int(width*resize)),max(32,int(height*resize))
    destination=np.array([[0,0],[output_width-1,0],[output_width-1,output_height-1],[0,output_height-1]],np.float32)
    matrix=cv2.getPerspectiveTransform(expanded.astype(np.float32),destination)
    output=cv2.warpPerspective(image,matrix,(output_width,output_height),
        flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    return output,dict(crop_corners=expanded.tolist(),matrix=matrix.tolist(),
        margin_fraction_per_side=margin,output_size=[output_width,output_height],
        output_pixels=output_width*output_height,resize_fused=True,
        rectify_seconds=time.perf_counter()-tick)


def process_card(image,analysis_side=384,max_pixels=262144,margin=.025):
    started=time.perf_counter()
    quad,evidence=locate_card(image,analysis_side)
    output,warp=rectify_card(image,quad,max_pixels,margin)
    return output,dict(**evidence,**warp,geometry_seconds=time.perf_counter()-started)
