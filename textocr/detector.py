"""MSER region detection and simple geometry-based word grouping."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]  # x, y, width, height
    score: float | None = None
    text: str = ""


def prepare_image(image: np.ndarray, mode: str = "none") -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Image vide ou invalide")
    if mode == "none":
        return image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    if mode == "adaptive":
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 11)
    raise ValueError(f"Mode de prétraitement inconnu : {mode}")


def detect_text(image: np.ndarray, min_area: int = 60, max_area: int = 12000) -> list[Detection]:
    """Return word-like boxes by merging nearby MSER character candidates."""
    if image is None or image.size == 0:
        raise ValueError("Image vide ou invalide")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    mser = cv2.MSER_create()
    mser.setMinArea(int(min_area)); mser.setMaxArea(int(max_area))
    regions, _ = mser.detectRegions(gray)
    h_img, w_img = gray.shape[:2]
    chars = []
    for points in regions:
        x, y, w, h = cv2.boundingRect(points)
        area = w * h
        if area < min_area or area > max_area or h < 8 or w < 2:
            continue
        ratio = w / float(h)
        if ratio > 1.5 or h > h_img * .25:
            continue
        chars.append((x, y, w, h))
    if not chars:
        return []
    # Greedy horizontal grouping: similar heights and baselines, with modest gaps.
    chars.sort(key=lambda b: (b[1] + b[3] / 2, b[0]))
    groups: list[list[tuple[int, int, int, int]]] = []
    for box in chars:
        x, y, w, h = box
        cy = y + h / 2
        candidates = []
        for i, group in enumerate(groups):
            gx0 = min(b[0] for b in group); gx1 = max(b[0] + b[2] for b in group)
            gy0 = min(b[1] for b in group); gy1 = max(b[1] + b[3] for b in group)
            gh = gy1 - gy0
            gap = max(0, x - gx1, gx0 - (x + w))
            if gh and abs(cy - (gy0 + gy1) / 2) <= max(h, gh) * .65 and gap <= max(h, gh) * 1.5:
                candidates.append((gap, i))
        if candidates:
            groups[min(candidates)[1]].append(box)
        else:
            groups.append([box])
    out = []
    for group in groups:
        if len(group) < 2:
            continue
        x0 = max(0, min(b[0] for b in group) - 3); y0 = max(0, min(b[1] for b in group) - 3)
        x1 = min(w_img, max(b[0] + b[2] for b in group) + 3)
        y1 = min(h_img, max(b[1] + b[3] for b in group) + 3)
        if x1 > x0 and y1 > y0:
            out.append(Detection((x0, y0, x1 - x0, y1 - y0)))
    # Suppress duplicate/near-contained proposals.
    out.sort(key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)
    kept = []
    for d in out:
        x, y, w, h = d.bbox
        if not any((max(0, min(x+w, k.bbox[0]+k.bbox[2])-max(x,k.bbox[0])) *
                    max(0, min(y+h,k.bbox[1]+k.bbox[3])-max(y,k.bbox[1]))) / float(w*h) > .8 for k in kept):
            kept.append(d)
    return sorted(kept, key=lambda d: (d.bbox[1], d.bbox[0]))


def _rect_iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    inter = max(0, min(ax+aw, bx+bw)-max(ax,bx)) * max(0, min(ay+ah, by+bh)-max(ay,by))
    union = aw*ah+bw*bh-inter
    return inter/union if union else 0.0


def _deduplicate_character_boxes(candidates):
    """Keep one tight component when threshold/MSER yields nested duplicates."""
    ranked = sorted(candidates, key=lambda item: (item[1], item[0][2]*item[0][3]), reverse=True)
    kept = []
    for box, fill in ranked:
        x,y,w,h=box; duplicate=False
        for prior,_ in kept:
            px,py,pw,ph=prior
            inter=max(0,min(x+w,px+pw)-max(x,px))*max(0,min(y+h,py+ph)-max(y,py))
            if _rect_iou(box,prior)>.72 or inter/max(1,min(w*h,pw*ph))>.9:
                duplicate=True; break
        if not duplicate: kept.append((box,fill))
    return [box for box,_ in kept]


def group_character_boxes(char_boxes, image_shape, *, min_group_size=2):
    """Group character-sized boxes into word-like proposals without chaining rows."""
    height,width=image_shape[:2]
    if not char_boxes: return []
    ordered=sorted(char_boxes,key=lambda b:(b[1]+b[3]/2,b[0]))
    lines=[]
    for box in ordered:
        x,y,w,h=box; cy=y+h/2; choices=[]
        for idx,line in enumerate(lines):
            hs=sorted(b[3] for b in line); med_h=hs[len(hs)//2]
            centers=sorted(b[1]+b[3]/2 for b in line); med_y=centers[len(centers)//2]
            height_ratio=min(h,med_h)/max(h,med_h)
            vertical_overlap=max(0,min(y+h, max(b[1]+b[3] for b in line))-max(y,min(b[1] for b in line)))
            overlap_ratio=vertical_overlap/max(1,min(h,med_h))
            if height_ratio>=.45 and (abs(cy-med_y)<=.48*max(h,med_h) or overlap_ratio>=.45):
                choices.append((abs(cy-med_y)/max(1,med_h),idx))
        if choices: lines[min(choices)[1]].append(box)
        else: lines.append([box])

    proposals=[]
    for line in lines:
        line=sorted(line,key=lambda b:b[0])
        hs=sorted(b[3] for b in line); med_h=hs[len(hs)//2]
        groups=[]; current=[]
        for box in line:
            if current:
                gap=box[0]-(current[-1][0]+current[-1][2])
                h_ratio=min(box[3],med_h)/max(box[3],med_h)
                if gap>max(2,med_h*.35) or h_ratio<.48:
                    groups.append(current); current=[]
            current.append(box)
        if current: groups.append(current)
        for group in groups:
            if len(group)<min_group_size: continue
            x0=min(b[0] for b in group); y0=min(b[1] for b in group)
            x1=max(b[0]+b[2] for b in group); y1=max(b[1]+b[3] for b in group)
            pad=max(1,round(med_h*.12))
            x0=max(0,x0-pad); y0=max(0,y0-pad); x1=min(width,x1+pad); y1=min(height,y1+pad)
            bw=x1-x0; bh=y1-y0
            if bh<6 or bh>max(48,height*.20) or bw>min(width*.95,bh*20): continue
            proposals.append(Detection((x0,y0,bw,bh)))
    proposals.sort(key=lambda d:(d.bbox[1],d.bbox[0]))
    kept=[]
    for proposal in proposals:
        if all(_rect_iou(proposal.bbox,prior.bbox)<.65 for prior in kept): kept.append(proposal)
    return kept


def _mser_character_boxes(gray, min_area, max_area):
    h_img,w_img=gray.shape[:2]
    mser=cv2.MSER_create(); mser.setMinArea(int(min_area)); mser.setMaxArea(int(max_area))
    regions,_=mser.detectRegions(gray); candidates=[]
    for points in regions:
        x,y,w,h=cv2.boundingRect(points); area=w*h
        if area<min_area or area>max_area or h<7 or w<2 or h>max(40,h_img*.18): continue
        ratio=w/float(h)
        if not .10<=ratio<=1.55: continue
        fill=len(points)/float(area)
        if fill<.12: continue
        candidates.append(((x,y,w,h),fill))
    return _deduplicate_character_boxes(candidates)


def detect_text_mser_grouped(image: np.ndarray, min_area: int = 60, max_area: int = 12000) -> list[Detection]:
    """MSER with tighter component filters and fixed-center line grouping.

    The original `detect_text` remains the frozen baseline. This variant avoids
    the baseline's expanding-box chaining, which could absorb most of an image.
    """
    if image is None or image.size==0: raise ValueError("Image vide ou invalide")
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    chars=_mser_character_boxes(gray,min_area,max_area)
    return group_character_boxes(chars,gray.shape,min_group_size=3)


def _component_character_boxes(binary, min_area, max_area):
    h_img,w_img=binary.shape[:2]; candidates=[]
    _,_,stats,_=cv2.connectedComponentsWithStats(binary,8)
    for x,y,w,h,area in stats[1:]:
        rect_area=int(w)*int(h); area=int(area)
        if rect_area<min_area or rect_area>max_area or h<7 or h>max(40,h_img*.18) or w<2: continue
        ratio=w/float(h)
        if not .10<=ratio<=1.55: continue
        fill=area/float(rect_area)
        if fill<.12: continue
        candidates.append(((int(x),int(y),int(w),int(h)),fill))
    return _deduplicate_character_boxes(candidates)


def detect_text_connected_components(image: np.ndarray, min_area: int = 60, max_area: int = 12000) -> list[Detection]:
    """Lightweight alternative: Otsu binary connected components + geometry.

    It uses only OpenCV CPU operations and needs no learned weights. Both
    foreground polarities are tested because scene text may be light or dark.
    """
    if image is None or image.size==0: raise ValueError("Image vide ou invalide")
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    blurred=cv2.GaussianBlur(gray,(3,3),0)
    _,dark=cv2.threshold(blurred,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    _,light=cv2.threshold(blurred,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    chars=_component_character_boxes(dark,min_area,max_area)+_component_character_boxes(light,min_area,max_area)
    chars=_deduplicate_character_boxes([(b,1.0) for b in chars])
    return group_character_boxes(chars,gray.shape)
