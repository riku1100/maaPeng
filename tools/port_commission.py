"""Select the highest-paying satisfied Capital Port commission before extraction."""
import re
import time
from math import ceil
from pathlib import Path

import cv2
import numpy as np
from port_packing import inventory, rectangle


def compact(text):
    return re.sub(r"\s+", "", text).replace("撒离","撤离").replace("＞", ">").replace("＝", "=").strip("—_-")


def heart_count(frame):
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    count = 0
    for x in (1574,1668,1760):
        hue,sat,val = cv2.split(hsv[32:70,x-27:x+12])
        red = ((hue<10)|(hue>174)) & (sat>105) & (val>55)
        count += red.mean()>.45
    return int(count)


def rarity_counts(frame,bag_rows,safe_rows):
    counts = dict.fromkeys("红金紫蓝绿",0)
    if frame is None:
        return counts
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    names={"red":"红","gold":"金","purple":"紫"}
    for x0,cols,rows in ((990,5,bag_rows),(1473,2,safe_rows)):
        occupied=set()
        for item in inventory(frame,rectangle(x0,295,cols,rows)):
            counts[names[item.rarity]]+=1
            occupied.update(item.cells)
        # Blue/green stock is outside the packing filter and can still count
        # toward a lower-rarity commission.
        grid=np.zeros((rows,cols),np.uint8)
        for j in range(rows):
            for i in range(cols):
                x,y=x0+i*86,295+j*86
                if (x,y) in occupied:
                    continue
                bands=np.concatenate([hsv[y+18:y+39,x-39:x-32],hsv[y+18:y+39,x+32:x+39]],axis=1)
                hue,sat,val=cv2.split(bands)
                vivid=(sat>60)&(val>65)
                for code,mask in enumerate(((hue>=86)&(hue<=122),(hue>=38)&(hue<=85)),1):
                    if (vivid&mask).mean()>.72:
                        grid[j,i]=code
                        break
        for code,colour in enumerate(("蓝","绿"),1):
            counts[colour]+=cv2.connectedComponents((grid==code).astype(np.uint8),connectivity=4)[0]-1
    return counts


def item_requirement(label, rarities):
    item=re.search(r"带出(\d+)个([红橙金紫蓝绿])色(及以上)?品质",label)
    if not item:
        return None
    order="绿蓝紫金红"
    colour=item[2].replace("橙","金")
    colours=order[order.index(colour):] if item[3] else colour
    return colour, int(item[1])-sum(rarities.get(c,0) for c in colours)


def eligible(label,progress,hearts,value,rarities):
    if not label:
        return False
    tally=re.search(r"(?<!\d)(\d+)[/／](\d+)$",progress)
    if tally:
        return int(tally[1])>=int(tally[2])>0
    if label in ("成功撤离","成功完成撤离"):
        return hearts>0
    if "已完成" in progress:
        return True
    if "剩余血量" in label or "物品总价值" in label:
        actual=hearts if "剩余血量" in label else value
        limit=re.search(r"(≥|>=|>)(\d+)",label)
        if limit and actual is not None:
            return actual>int(limit[2]) if limit[1]==">" else actual>=int(limit[2])
    requirement=item_requirement(label,rarities)
    return requirement is not None and requirement[1]<=0


def remaining_required(label,progress):
    tally=re.search(r"(\d+)[/／](\d+)$",progress)
    if tally:
        return int(tally[2])-int(tally[1])
    quota=re.search(r"(\d+)(?:次|个)",label)
    return int(quota[1]) if quota else None


def assess_card(label, progress, hearts, value, rarities, fresh_statue, fresh_truck):
    """Return effort tier, estimated extra seconds, and action. Times are planning estimates."""
    if "首领" in label or "BOSS" in label.upper():
        return None
    if eligible(label,progress,hearts,value,rarities):
        return 0,0,"ready"
    remaining=remaining_required(label,progress)
    if remaining and ("石像" in label or "密报" in label or "雕像" in label):
        if fresh_statue:
            return (1 if remaining==1 else 3),15*remaining,"statue"
    elif remaining and "击败" in label and "敌人" in label:
        return (2 if remaining<=2 else 3),45*remaining,"encounter"
    elif remaining and "搜索" in label:
        if fresh_truck:
            return (1 if remaining==1 else 3),40*remaining,"truck"
        if remaining in (1,2,3) and re.search(r"\d+[/／]\d+$",progress):
            return (1 if remaining<3 else 2),25*remaining,"search_chest"
    elif "物品总价值" in label and fresh_truck:
        limit=re.search(r"(≥|>=|>)(\d+)",label)
        if limit:
            gap=max(1,int(limit[2])+(limit[1]==">")-(value or 0))
            return (2 if gap<=3000 else 3),ceil(gap/3000)*40,"truck"
    elif "带出" in label and fresh_truck:
        item=item_requirement(label,rarities)
        if item and item[1]>0:
            colour,missing=item
            return (4 if colour=="红" else 3),missing*45,"truck"
    elif remaining and "际遇" in label:
        return (3 if remaining==1 else 4),remaining*45,"event"
    elif "易物" in label:
        return 4,(120 if "红色" in label else 90),"trade"
    return None


def best_plan(cards, hearts, value, rarities, fresh_statue, fresh_truck, spare_seconds,search_cost=None):
    choices=[]
    for i,(label,progress,reward) in enumerate(cards):
        label=compact(label)
        assessment=assess_card(label,compact(progress),hearts,value,rarities,
                               fresh_statue,fresh_truck)
        if assessment is None:
            continue
        tier,seconds,action=assessment
        if action=="search_chest" and search_cost:
            seconds=search_cost(remaining_required(label,compact(progress)))
        if spare_seconds is not None and seconds>max(0,spare_seconds):
            continue
        health_risk=0
        if action=="ready" and "剩余血量" in label:
            limit=re.search(r"(≥|>=|>)(\d+)",label)
            if limit:
                minimum=int(limit[2])+(limit[1]==">")
                # One heart is already required to extract. Requiring two or three
                # exposes the card to hits before arrival, even when starting at full HP.
                health_risk=max(0,minimum-1)
                if health_risk:
                    action="conditional_ready"
        choices.append((tier,health_risk,seconds,-(reward or 0),i,action))
    if not choices:
        return None,"none"
    _,_,_,_,index,action=min(choices)
    return index,action


def choose_commission(cards, *, hearts=3, value=0, rarities=None, fresh_statue=True, fresh_truck=True):
    """Pick a card by its full condition. Cards contain (label, progress, integer reward or None)."""
    index,_=best_plan(cards,hearts,value,rarities or {},fresh_statue,fresh_truck,None)
    return index


def commission_label(run,panel,y):
    label=compact(run.read_label(panel,(480,y+58,726,63)))
    if "剩余血量" in label and label.endswith("≥"):
        if run.match(panel,"heart_at_least_one",(474,y+52,580,64)):
            label+="1"
    return label


def commission_progress(run,panel,y,label):
    box=(1211,y+54,92,54)
    raw=compact(run.read_label(panel,box))
    target=remaining_required(label,"")
    if not target or not raw.endswith(str(target)) or re.search(r"\d+[/／]\d+$",raw):
        return raw
    # The narrow slash in e.g. 7/7 can be read as a third digit. Confirm
    # completion visually only when the digits on both sides are the same.
    x,top,w,h=box
    gray=cv2.cvtColor(panel[top:top+h,x:x+w],cv2.COLOR_BGR2GRAY)
    ink=(gray<158).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(ink)
    slash=[(sx,sy,sw,sh) for sx,sy,sw,sh,area in stats[1:]
           if 7<=sw<=11 and 25<=sh<=31 and 26<=area<=52 and 10<sy<24 and 12<sx<65]
    if len(slash)!=1:
        return raw
    sx,sy,sw,sh=slash[0]
    sides=(ink[sy:sy+sh,6:sx],ink[sy:sy+sh,sx+sw:85])
    glyphs=[]
    for side in sides:
        gx,gy,gw,gh=cv2.boundingRect(side)
        if gw<3 or gh<15:
            return raw
        glyphs.append(side[gy:gy+gh,gx:gx+gw])
    left,right=glyphs
    if abs(left.shape[1]-right.shape[1])>2:
        return raw
    a,b=(cv2.resize(g.astype(np.float32),(36,32)) for g in glyphs)
    overlap=np.minimum(a,b).sum()/np.maximum(a,b).sum()
    return f"{target}/{target}" if overlap>.90 else raw


def select_best(run, inspect_only=False):
    if inspect_only:
        run.encounter_missing=0
        run.truck_patrol_helps=False
        run.commission_action="none"
        run.search_chest_label=None
        run.search_progress={}
    hud=run.frame()
    pos=run.position(hud)
    if pos is None:
        return False
    run.input("tap",188,395)
    time.sleep(.65)
    panel=run.frame()
    if "本局任务" not in run.read_label(panel,(474,195,221,68)):
        return False
    evidence=Path(__file__).resolve().parents[1]/"debug"/"port_last_commission.png"
    cv2.imencode(".png",panel)[1].tofile(str(evidence))
    try:
        allowance=compact(run.read_label(panel,(1035,206,438,74))).replace("／","/")
        if not re.search(r"[01]/1(?!\d)",allowance):
            print("Commission allowance unreadable",allowance,flush=True)
            return False
        can_switch="1/1" in allowance
        stock=getattr(run,"last_inventory",None)
        price=None
        if stock is not None:
            digits=re.search(r"(\d+)[^\d]*$",run.read_label(stock,(1510,78,171,64)).replace(" ",""))
            if digits:
                price=int(digits[1])
        # The HUD rounds thousands to one decimal. Its lower bound is safe
        # when there has been no recent exact inventory reading.
        hud_price=compact(run.read_label(hud,(1581,897,152,67))).lower()
        rounded=re.search(r"(\d+(?:\.\d+)?)k",hud_price)
        if rounded:
            approx=int(float(rounded[1])*1000)
            if price is None or abs(price-approx)>100:
                price=max(0,approx-100)
        elif re.fullmatch(r"\d+",hud_price):
            price=int(hud_price)
        rarities=rarity_counts(stock,run.bag_rows,run.safe_rows)
        hearts=heart_count(hud)
        offers=[]
        cards=[]
        observed=[]
        for i in range(4):
            y=296+134*i
            label=commission_label(run,panel,y)
            progress=commission_progress(run,panel,y,label)
            reward=compact(run.read_label(panel,(1371,y+75,41,38)))
            complete=eligible(label,progress,hearts,price,rarities)
            observed.append((label,progress,reward,complete))
            if i>0 and not can_switch:
                continue
            cards.append((label,progress,int(reward) if reward.isdecimal() else None))
            if inspect_only and "搜索" in label:
                quota=re.search(r"搜索(\d+)次物资点",label)
                tally=re.search(r"(\d+)[/／](\d+)$",progress)
                if quota and tally and int(quota[1])==int(tally[2]) and int(tally[1])<=int(tally[2]):
                    run.search_progress[label]=(int(tally[1]),int(tally[2]))
            if reward.isdecimal() and complete:
                offers.append((int(reward),-i,label))
        print("Commission offers",observed,"HP",hearts,"value",price,"stock",rarities,flush=True)
        if inspect_only:
            index,action=best_plan(cards,hearts,price,rarities,
                                  getattr(run,"commission_fresh_statue",True),
                                  getattr(run,"commission_fresh_truck",True),
                                  getattr(run,"commission_spare_seconds",None),
                                  lambda missing:run.search_cost(missing,pos))
            run.commission_action=action
            if index is not None:
                label,progress,_=cards[index]
                if action=="encounter":
                    tally=re.search(r"(\d+)[/／](\d+)$",compact(progress))
                    quota=re.search(r"击败(\d+)个敌人",compact(label))
                    if tally and quota and int(tally[2])==int(quota[1]):
                        missing=int(tally[2])-int(tally[1])
                        if missing in (1,2):
                            run.encounter_missing=missing
                if action=="search_chest" and label in run.search_progress:
                    run.search_chest_label=label
                run.truck_patrol_helps=action=="truck"
                print("Commission plan",action,label,progress,flush=True)
            return action in ("ready","conditional_ready")
        pending=getattr(run,"pending_commission",None)
        if pending and not can_switch:
            if cards[0][0]!=pending:
                print("Commission switch still unverified",cards[0][0],flush=True)
                return False
            run.pending_commission=None
            print("Commission switch verified",pending,flush=True)
        if not offers:
            print("Commission: no verified eligible offer",flush=True)
            return False
        reward,minus_row,label=max(offers)
        if minus_row==0:
            print("Commission kept",label,reward,flush=True)
            return True
        run.pending_commission=label
        run.input("tap",805,365-134*minus_row)
        time.sleep(.25)
        run.input("tap",1535,777)
        time.sleep(1)
        for attempt in range(2):
            if attempt:
                time.sleep(.3)
            after=run.frame()
            first=commission_label(run,after,296)
            remaining=compact(run.read_label(after,(1035,206,438,74))).replace("／","/")
            if first==label and "0/1" in remaining:
                run.pending_commission=None
                print("Commission switched",label,reward,flush=True)
                return True
        print("Commission switch unverified",first,remaining,flush=True)
        return False
    finally:
        run.input("tap",1552,135)
        time.sleep(.5)
