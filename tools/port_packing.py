"""Pick red, gold and purple expedition items using the displayed price and footprint."""
from dataclasses import dataclass
import re
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class Item:
    cells: frozenset
    origin: tuple
    width: int
    height: int
    rarity: str


@dataclass(frozen=True)
class PackingResult:
    reason: str
    remaining: int
    direct_fits: int
    free_bag: int
    free_safe: int
    round_seconds: int | None


def rectangle(x,y,w,h):
    return frozenset((x+i*86,y+j*86) for i in range(w) for j in range(h))


def rarity(hsv,x,y,w,h):
    # The background remains visible at the four outer corners even when
    # a shield or ingot covers the interior of several inventory cells.
    left,top=x-43,y-43
    right,bottom=left+w*86,top+h*86
    for name,lo,hi,min_sat in (("red",170,8,65),("gold",10,27,70),("purple",126,168,45)):
        def matches(samples):
            hue,sat,val=cv2.split(samples)
            hue_match=((hue>=lo)|(hue<=hi)) if lo>hi else ((hue>=lo)&(hue<=hi))
            return (hue_match&(sat>=min_sat)&(val>=65)).mean()
        # The top of some purple tiles is almost black. The lower rim has
        # the full rarity colour; sample inward too when a selection glows.
        for inset in (6,9,13,16):
            floor=hsv[bottom-inset-2:bottom-inset+2,left+inset:right-inset]
            if (matches(floor)>.65 and matches(floor[:,:6])>.7
                    and matches(floor[:,-6:])>.7):
                return name
    return ""


def joined(frame,a,b):
    x,y=a
    if a[0]!=b[0]:
        patch=frame[y-39:y+40,x+36:x+51]
    else:
        patch=frame[y+36:y+51,x-39:x+40].transpose(1,0,2)
    return np.percentile(np.ptp(patch.astype(np.int16),axis=1).max(axis=1),12)<19


def inventory(frame,grid):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    pending=set(grid)
    items=[]
    while pending:
        start=pending.pop()
        group={start}
        stack=[start]
        while stack:
            x,y=stack.pop()
            for cell in ((x+86,y),(x-86,y),(x,y+86),(x,y-86)):
                if cell in pending and joined(frame,*sorted(((x,y),cell))):
                    pending.remove(cell)
                    group.add(cell)
                    stack.append(cell)
        xs,ys=zip(*group)
        origin=min(xs),min(ys)
        w=(max(xs)-min(xs))//86+1
        h=(max(ys)-min(ys))//86+1
        if w*h!=len(group):
            continue
        colour=rarity(hsv,*origin,w,h)
        if colour and w==1 and h==1:
            # The rim of a selected neighbour can illuminate this empty dark slot.
            x,y=origin
            core=hsv[y-23:y+23,x-23:x+23,2]
            if np.percentile(core,99)<62 and core.std()<9:
                continue
        if colour:
            items.append(Item(frozenset(group),origin,w,h,colour))
    return items


def price(run,frame,box):
    match=re.fullmatch(r"\s*(\d{1,6})\s*",run.read_label(frame,box))
    return int(match[1]) if match else None


def wait_within_budget(delay,deadline):
    left=deadline-time.monotonic()
    if left<=0:
        return False
    time.sleep(min(left,delay))
    return time.monotonic()<deadline


def inspect_price(run,item,deadline):
    def read_after(delay,box):
        if not wait_within_budget(delay,deadline):
            return None
        frame=run.frame()
        if not run.in_chest(frame):
            raise RuntimeError("Chest closed while checking item price")
        if time.monotonic()<deadline:
            return price(run,frame,box)
        return None

    if time.monotonic()>=deadline:
        return None
    run.input("tap",*item.origin)
    first=read_after(.55,(518,866,95,43))
    second=read_after(.18,(476,856,140,69))
    if first is not None and first==second:
        return first
    if second is not None:
        third=read_after(.2,(473,865,150,47))
        return second if second==third else None
    if first is None and time.monotonic()<deadline:
        # A tap on the already selected item can dismiss its price label.
        run.input("tap",*item.origin)
        candidate=read_after(.4,(476,856,140,69))
        if candidate is not None and candidate==read_after(.18,(476,856,140,69)):
            return candidate
    return None


def item_centres(frame,item,origin):
    # Only compare the interior of each tile; the selection highlight is on its rim.
    x,y=origin
    patches=[frame[y+j*86-15:y+j*86+15,x+i*86-15:x+i*86+15]
             for j in range(item.height) for i in range(item.width)]
    return np.concatenate([cv2.GaussianBlur(patch,(5,5),1.15)
                           for patch in patches],axis=0)


def available_destinations(item,placements,grids):
    for dest in placements:
        area=rectangle(*dest,item.width,item.height)
        if any(area<=grid for grid in grids):
            yield dest,area


def priced_move(sources,frame,free,placements,grids,failed,cached_price,deadline):
    """Choose a value-increasing move when the remaining items compete for space."""
    carried=[item for grid in grids for item in inventory(frame,grid)]
    proposals=[]
    for item in sources:
        if time.monotonic()>=deadline:
            break
        value=cached_price(item,frame)
        for dest,area in available_destinations(item,placements,grids):
            if (item,dest) in failed:
                continue
            overlap=area-free
            if not overlap:
                proposals.append(((value or 0)/len(area),value or 0,0,item,dest,item))
                break
            blockers=[other for other in carried if other.cells & overlap]
            if overlap-set().union(*(b.cells for b in blockers)):
                continue
            # First try to vacate the target rectangle without losing any stock.
            slots=free-area
            moves=[]
            for other in blockers:
                space=next(((cell,footprint) for cell,footprint in
                            available_destinations(other,placements,grids)
                            if footprint<=slots and (other,cell) not in failed),None)
                if space is None:
                    break
                cell,footprint=space
                moves.append((other,cell))
                slots=slots-footprint
            if len(moves)==len(blockers):
                mover,cell=moves[0]
                proposals.append(((value or 0)/len(area),value or 0,-len(moves),mover,cell,item))
                continue
            if not value or time.monotonic()>=deadline:
                continue
            costs=[cached_price(b,frame) for b in blockers]
            if all(cost is not None for cost in costs):
                gain=value-sum(costs)
                if gain>0:
                    proposals.append((gain/len(area),gain,-len(blockers),item,dest,item))
    if proposals:
        return max(proposals,key=lambda p:p[:3])[3:]


def next_move(sources,frame,free,placements,grids,failed,cached_price,deadline,quote_deadline):
    # If every remaining candidate fits, its price cannot change the decision.
    # Assign safe slots to rarer items, then reserve the larger footprints.
    slots=set(free)
    plan=[]
    priority={"red":0,"gold":1,"purple":2}
    for item in sorted(sources,key=lambda i:(priority[i.rarity],-len(i.cells),i.origin)):
        for dest,area in available_destinations(item,placements,grids):
            if area<=slots and (item,dest) not in failed:
                plan.append((item,dest,item))
                slots-=area
                break
        else:
            break
    if plan and len(plan)==len(sources):
        return plan[0]

    # Prefer actually free positions before spending time pricing carried stock.
    direct=[]
    for item in sources:
        dest=next((dest for dest,area in available_destinations(item,placements,grids)
                   if area<=free and (item,dest) not in failed),None)
        if dest is not None:
            direct.append((item,dest))
    if direct:
        direct.sort(key=lambda pair:(priority[pair[0].rarity],len(pair[0].cells),pair[0].origin))
        item,dest=direct[0]
        if len(direct)>1:
            priced=[]
            unknown=[]
            for candidate,cell in direct:
                value=cached_price(candidate,frame,quote_deadline)
                if value is None:
                    unknown.append((candidate,cell))
                else:
                    priced.append((value/len(candidate.cells),value,candidate,cell))
            if priced:
                _,_,item,dest=max(priced,key=lambda choice:choice[:2])
                if unknown and priority[unknown[0][0].rarity]<priority[item.rarity]:
                    item,dest=unknown[0]
        return item,dest,item
    return priced_move(sources,frame,free,placements,grids,failed,cached_price,deadline)


def pack(run,bag,safe,empty_slot,*,budget=65,prices=None):
    source=rectangle(320,296,6,6)
    placements=safe+bag
    grids=(set(safe),set(bag))
    total_box=(1510,78,171,64)
    clock=getattr(run,"clock_deadline",None)
    pos=getattr(run,"last_hud_pos",None)
    end=time.monotonic()+max(0,budget)
    if clock is not None and pos is not None and getattr(run,"exit_goal",None) is not None:
        end=min(end,clock-run.exit_reserve(pos))
    # Spend most of a short visit moving cargo. An individually placeable item
    # never needs a price lookup merely to verify that the drag succeeded.
    now=time.monotonic()
    quote_deadline=now+min(4,max(0,end-now)*.25)
    if prices is None:
        prices={}
    failed=set()
    failures={}
    def cached_price(item,frame,until=None):
        sample=item_centres(frame,item,item.origin)
        old=prices.get(item)
        if old and cv2.absdiff(old[0],sample).mean()<7:
            return old[1]
        if old:
            del prices[item]
        limit=end if until is None else min(end,until)
        if time.monotonic()>=limit:
            return None
        value=inspect_price(run,item,limit)
        if value is not None and value>0:
            prices[item]=(sample,value)
            return value
        return None

    for _ in range(10):
        frame=run.frame()
        if not run.in_chest(frame):
            raise RuntimeError("Chest closed while packing")
        hidden=False
        for x,y in source:
            patch=frame[y+18:y+30,x-32:x-21]
            if np.max(np.abs(np.median(patch,axis=(0,1))-[73,84,92]))<7 and patch.std(axis=(0,1)).max()<4:
                hidden=True
                break
        if not hidden or time.monotonic()>=end:
            break
        if not wait_within_budget(.35,end):
            break

    rechecked=False
    reason="time budget"
    while time.monotonic()<end:
        frame=run.frame()
        if not run.in_chest(frame):
            raise RuntimeError("Chest closed while packing")
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        free={cell for cell in placements if empty_slot(hsv,*cell)}
        sources=inventory(frame,source)
        eligible=[item for item in sources if failures.get(item,0)<3]
        move=next_move(eligible,frame,free,placements,grids,failed,cached_price,end,quote_deadline)
        if not move:
            reason=("no eligible items" if not sources else
                    "drag unverified" if failures else "no fitting or profitable move")
            if rechecked:
                break
            rechecked=True
            wait_within_budget(.45,end)
            continue
        if time.monotonic()>=end:
            reason="time budget"
            break
        mover,dest,item=move
        latest=run.frame()
        if not run.in_chest(latest):
            raise RuntimeError("Chest closed before transfer")
        sample=item_centres(latest,mover,mover.origin)
        if (cv2.absdiff(sample,item_centres(frame,mover,mover.origin)).mean()>=18 or
                cv2.absdiff(item_centres(latest,mover,dest),item_centres(frame,mover,dest)).mean()>=18):
            continue
        if time.monotonic()>=end:
            frame=latest
            break
        current=price(run,latest,total_box)
        # Leave room for the timed swipe and one post-swipe verification.
        if end-time.monotonic()<1.25:
            frame=latest
            reason="time budget"
            break
        run.input("swipe",*mover.origin,*dest,350)
        arrived=departed=False
        for _ in range(2):
            if not wait_within_budget(.4,end):
                break
            after=run.frame()
            frame=after
            if not run.in_chest(after):
                raise RuntimeError("Chest closed during transfer")
            total=price(run,after,total_box) if time.monotonic()<end else None
            if total is not None:
                run.bag_value=total
            # A fast total change alone might be stale OCR. Verify source and
            # destination visually, even when either total is temporarily unreadable.
            arrived=cv2.absdiff(sample,item_centres(after,mover,dest)).mean()<22
            departed=cv2.absdiff(sample,item_centres(after,mover,mover.origin)).mean()>13
            if arrived and departed:
                break
        if not (arrived and departed):
            failed.add((mover,dest))
            failures[item]=failures.get(item,0)+1
            print("Unverified drag",mover.origin,dest,flush=True)
            continue
        rechecked=False
        if mover==item:
            run.carrying=True
            delta=total-current if total is not None and current is not None else None
            known=prices.get(item)
            value=known[1] if known else (delta if delta is not None and delta>0 else None)
            print("Item transferred",item.rarity,"price",value,"slots",len(item.cells),
                  "bag",current,"->",total,flush=True)
            run.record_transfer(after)
            failed.clear()
            failures.clear()
        elif current is not None and total is not None and current!=total:
            print("Changed total on rearrangement",current,total,flush=True)

    final=run.frame() if time.monotonic()<end else frame
    if not run.in_chest(final):
        raise RuntimeError("Chest closed before inventory verification")
    hsv=cv2.cvtColor(final,cv2.COLOR_BGR2HSV)
    free={cell for cell in placements if empty_slot(hsv,*cell)}
    run.full=not free
    total=price(run,final,total_box) if time.monotonic()<end else None
    if total is not None:
        run.bag_value=total
    remaining=inventory(final,source)
    fitting=sum(any(area<=free for _,area in available_destinations(item,placements,grids))
                for item in remaining)
    if not remaining:
        reason="no eligible items"
    elif time.monotonic()>=end:
        reason="time budget"
    result=PackingResult(reason,len(remaining),fitting,len(free&grids[1]),len(free&grids[0]),
                         max(0,round(clock-time.monotonic())) if clock is not None else None)
    print("Packing exit",result.reason,"remaining eligible",result.remaining,
          "direct fits",result.direct_fits,"free bag",result.free_bag,
          "free safe",result.free_safe,"round seconds",result.round_seconds,flush=True)
    return result
