"""Pilot a Capital Port route to a candidate exit, or loot a visible supply chest."""
import argparse
from functools import lru_cache
import heapq
import math
from pathlib import Path
import re
import struct
import subprocess
import time

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from mumu_display import MuMuDisplay

# Capital Port grid coordinates, starting at the southwest telephone booth.
ROUTE = [(6, 7), (12, 7), (18, 7), (22, 9), (22, 14), (24, 19),
         (23, 24), (22, 28), (20, 32), (18, 35), (12, 35), (8, 33),
         (7, 30), (5, 29)]


EAST_ROUTE = [(5,29), (8,34), (15,36), (16,45), (28,46), (31,49),
              (42,49), (54,49), (66,49), (71,46), (79,46), (84,47)]


SOUTHEAST_ROUTE = [(6,7), (14,7), (19,9), (22,14), (23,16), (28,15), (31,13),
                   (42,13), (52,14), (56,16), (66,16), (70,13), (72,9), (80,9), (81,6)]


COAST_ROUTE = [(80,6), (80,11), (84,13), (84,17), (80,22), (80,27), (82,31), (77,33),
               (77,39), (79,43), (84,47)]


NORTHWEST_ROUTE = [(9,67), (11,65), (11,59), (11,54), (12,50), (11,45),
                   (16,45), (15,36), (8,34), (5,29)]
NORTHEAST_ROUTE = [(70,67), (72,65), (73,62), (76,61), (76,59),
                   (81,58), (82,54), (81,48), (84,47)]


SOUTHBOUND_ROUTE = [(84,47), (80,47), (77,46), (77,43), (77,37), (77,30),
                    (76,27), (76,23), (80,21), (83,18), (84,14), (84,11),
                    (81,11), (81,7)]


SPAWNS = [(70,67), (9,67), (6,7)]
EXITS = [(5,29), (81,7), (84,47)]


def map_icon(frame, colour):
    # Only the map canvas; the legend uses the same colours.
    crop = frame[255:845,455:1544].astype(np.int16)
    mask = np.all(np.abs(crop-colour)<12, axis=2).astype(np.uint8)
    _,_,stats,_ = cv2.connectedComponentsWithStats(mask)
    hits=[]
    height,width=crop.shape[:2]
    for x,y,w,h,n in stats[1:]:
        if n<=.5*w*h:
            continue
        if 24<=w<=38 and 24<=h<=38 and abs(w-h)<=2:
            cx,cy,side=x+w/2,y+h/2,(w+h)/2
        elif 24<=h<=38 and .35*h<=w<h-2 and y>1 and y+h<height-1:
            # The tilted legend overlaps the left side of the canvas. Use
            # the intact horizontal edge and height of this square marker.
            if x<=20:
                cx=x+w-h/2
            elif x+w>=width-2:
                cx=x+h/2
            else:
                continue
            cy,side=y+h/2,h
        elif 24<=w<=38 and .35*w<=h<w-2 and x>1 and x+w<width-1:
            if y<=2:
                cy=y+h-w/2
            elif y+h>=height-2:
                cy=y+w/2
            else:
                continue
            cx,side=x+w/2,w
        else:
            continue
        hits.append((np.array([cx,cy]),side))
    return hits[0] if len(hits)==1 else None


def map_markers(frame, pan=None, start=None):
    spawn_colour, exit_colour = (165,155,118), (102,137,104)
    spawn_cell = min(SPAWNS,key=lambda s:math.dist(s,start)) if start is not None else None
    spawn = exit_icon = None
    observations = []
    for dy in (0,-140,-140,-140,140,140,140,140,140,140):
        if dy:
            if pan is None:
                break
            frame = pan(dy)
        blue = map_icon(frame,spawn_colour)
        green = map_icon(frame,exit_colour)
        observations.append((blue,green))
        spawn = blue or spawn
        exit_icon = green or exit_icon
        if not (spawn and exit_icon) or abs(spawn[1]-exit_icon[1])>3:
            continue
        scale=(spawn[1]+exit_icon[1])/6
        dx=(exit_icon[0][0]-spawn[0][0])/scale
        if blue and green:
            return dx,(blue[0][1]-green[0][1])/scale
        if spawn_cell is None:
            continue
        # A visible marker constrains where the other marker would be.
        # Discard a candidate if it would have been fully visible in a view
        # where we actually observed only the other marker.
        possible=[]
        for goal in EXITS:
            gx,gy=np.subtract(goal,spawn_cell)
            if abs(gx-dx)>4:
                continue
            for seen_blue,seen_green in observations:
                anchor=seen_blue or seen_green
                if anchor is None:
                    continue
                sign=1 if seen_blue else -1
                x,y=anchor[0]+sign*np.array([gx,-gy])*scale
                if 38<x<1050 and 38<y<552:
                    break
            else:
                possible.append(goal)
        if len(possible)==1:
            return tuple(np.subtract(possible[0],spawn_cell))
    raise RuntimeError(f"Map marker geometry unresolved: spawn={spawn}, exit={exit_icon}")


# User-supplied port minimap, sampled at one character coordinate per cell.
ROADS = Path(__file__).with_name("port_expedition_assets").joinpath("roads.txt").read_text().splitlines()


# Exclude the northern high-risk block and the central boss courtyard.
def boss_depth(x,y):
    """Steps needed to leave either boss area if an encounter displaced us."""
    return max(0,min(x-24,63-x,y-49),min(x-32,52-x,y-15,33-y))


ROADS = ["".join("#" if boss_depth(x,y) else c for x,c in enumerate(row))
         for y,row in enumerate(ROADS)]


def truck_depth(cell, opened):
    """A confirmed truck occupies its marker even after the inventory is closed."""
    x,y=cell
    if (73,27) in opened:
        # Both east-truck runs hit its north face from (70..73,29). The east
        # lane at x=75 connects the two sides without tapping the vehicle.
        depth=min(x-69,75-x,y-25,29-y)
        if depth>0:
            return depth
    return int(cell in opened)


def road_path(start, goal, blocked, observed=None, avoid_exit=None, opened=(),enemy_costs=None,forbidden=()):
    if goal in forbidden and start not in forbidden:
        return []
    if opened and truck_depth(goal,opened)>truck_depth(start,opened):
        return []
    queue = [(math.dist(start,goal),0,start)]
    parent = {start: None}
    costs = {start: 0}
    while queue:
        _, cost, pos = heapq.heappop(queue)
        if cost != costs[pos]:
            continue
        if pos == goal:
            path = []
            while pos != start:
                path.append(pos)
                pos = parent[pos]
            return path[::-1]
        x,y = pos
        for nxt in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            nx,ny = nxt
            if not (0<=ny<len(ROADS) and 0<=nx<len(ROADS[ny])):
                continue
            depth=boss_depth(nx,ny)
            if depth and depth>=boss_depth(x,y):
                continue
            if avoid_exit and math.dist(nxt,avoid_exit)<4:
                continue
            if nxt in forbidden and (pos not in forbidden or
                    (enemy_costs and enemy_costs.get(nxt,0)>enemy_costs.get(pos,0))):
                continue
            if opened and truck_depth(nxt,opened)>truck_depth(pos,opened):
                continue
            walkable = ROADS[ny][nx] == "."
            if observed is not None:
                walkable = observed.get(nxt,walkable)
            off_road = not walkable
            if off_road and not depth and not (ROADS[start[1]][start[0]]=="#" and math.dist(nxt,start)<=3):
                continue
            next_cost = cost + (5 if off_road else 1)
            if enemy_costs:
                next_cost+=enemy_costs.get(nxt,0)
            if (pos,nxt) in blocked or next_cost>=costs.get(nxt,float("inf")):
                continue
            costs[nxt] = next_cost
            parent[nxt] = pos
            heapq.heappush(queue,(next_cost+abs(nx-goal[0])+abs(ny-goal[1]),next_cost,nxt))
    return []


def plan(pos, displacement):
    spawn = min(SPAWNS,key=lambda s:math.dist(pos,s))
    if math.dist(pos,spawn)>3:
        raise RuntimeError(f"Opening HUD position {pos} does not match a known spawn")
    dx,dy = displacement
    # E1, E2 and E3 have distinct x coordinates. Use the observed spawn,
    # and retain the vertical cross-check whenever both icons share a view.
    horizontal = spawn[0]+dx
    candidates = [e for e in EXITS if abs(e[0]-horizontal)<=(4 if dy is not None else 1.1)
                  and (dy is None or abs(e[1]-(spawn[1]+dy))<=3)]
    if len(candidates)!=1:
        raise RuntimeError(f"Exit unresolved: HUD={pos}, spawn={spawn}, map delta={displacement}, "
                           f"projected x={horizontal:.1f}, candidates={candidates}")
    goal = candidates[0]
    path = coverage_route(pos,goal)
    return spawn,goal,path


def route_turns(cells, avoid_exit=None, opened=()):
    """Keep long open stretches and the corners that a joystick must follow."""
    route=[cells[0]]
    i=0
    while i<len(cells)-1:
        for j in range(min(i+12,len(cells)-1),i,-1):
            ax,ay=cells[i]
            bx,by=cells[j]
            samples=max(abs(bx-ax),abs(by-ay))*2
            if not samples:
                continue
            if all(ROADS[y][x]=="." and (not avoid_exit or math.dist((x,y),avoid_exit)>=4)
                   and (not opened or not truck_depth((x,y),opened)) for k in range(1,samples+1)
                   for x in {math.floor(ax+(bx-ax)*k/samples),math.ceil(ax+(bx-ax)*k/samples)}
                   for y in {math.floor(ay+(by-ay)*k/samples),math.ceil(ay+(by-ay)*k/samples)}):
                break
        route.append(cells[j])
        i=j
    return route


# The guide has five trucks and three statues outside the two boss areas.
# Keep the safe observation tile separate from the truck's map marker.
TRUCK_STOP_TO_SITE = {(21,45):(21,43), (51,45):(51,43), (73,27):(73,27),
                      (60,4):(60,4), (30,29):(30,29)}
TRUCK_SITES = tuple(TRUCK_STOP_TO_SITE.values())
TRUCK_STOPS = frozenset(TRUCK_STOP_TO_SITE)
STATUE_SITES = ((72,48),(72,17),(24,20))
SAFE_STOPS = TRUCK_STOPS.union(STATUE_SITES)


def coverage_route(start,goal,stops=SAFE_STOPS):
    """Shortest safe grid walk through every required stop, ending at this exit."""
    @lru_cache(None)
    def leg(a,b):
        return road_path(a,b,set(),avoid_exit=goal if b!=goal else None)

    def distance(a,b):
        path=leg(a,b)
        return len(path) if path or a==b else math.inf

    @lru_cache(None)
    def tour(current,remaining):
        if not remaining:
            return distance(current,goal), (goal,)
        options=[]
        for stop in remaining:
            cost,tail=tour(stop,remaining-{stop})
            options.append((distance(current,stop)+cost,(stop,)+tail))
        return min(options)

    cost,order=tour(start,frozenset(stops))
    if not math.isfinite(cost):
        raise RuntimeError(f"No safe route through all stops from {start} to {goal}")
    route=[start]
    for target in order:
        cells=[route[-1]]+leg(route[-1],target)
        route.extend(route_turns(cells,goal if target!=goal else None)[1:])
    return route


CHESTS=("truck_body",)+tuple(f"{view}@{width}" for view in ("truck_side","truck_front")
             for width in (128,160,192,224,256,288,320,384))


@lru_cache(maxsize=None)
def asset(name):
    if "@" in name:
        view,width=name.split("@")
        base=asset(view)
        scale=int(width)/max(base.shape[:2])
        return cv2.resize(base,None,fx=scale,fy=scale)
    path=Path(__file__).with_name("port_expedition_assets")/(name+".png")
    return cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)


@lru_cache(maxsize=None)
def coarse_asset(name):
    return cv2.resize(cv2.cvtColor(asset(name),cv2.COLOR_BGR2GRAY),None,
                      fx=.25,fy=.25,interpolation=cv2.INTER_AREA)


def minimap_enemies(frame,pos):
    """Decode red gun tiles on the circular HUD, aligned to its 20.6 px grid."""
    tile=asset("ordinary_enemy_marker")
    crop=frame[64:285,97:320]
    scores=cv2.matchTemplate(crop,tile,cv2.TM_CCOEFF_NORMED)
    cells=set()
    for y,x in zip(*np.where(scores>=.62)):
        cx,cy=x+97+tile.shape[1]//2,y+64+tile.shape[0]//2
        dx,dy=round((cx-208)/20.6),round((174-cy)/20.6)
        if (dx*dx+dy*dy>26 or (dx==dy==0)
                or abs(cx-208-20.6*dx)>3 or abs(cy-174+20.6*dy)>3):
            continue
        h,s,v=cv2.split(cv2.cvtColor(frame[cy-7:cy+8,cx-7:cx+8],cv2.COLOR_BGR2HSV))
        red=((h<=8)|(h>=172))&(s>95)&(v>85)
        if red.mean()>=.62 and np.count_nonzero((s<105)&(v>160))>=10:
            cells.add((pos[0]+dx,pos[1]+dy))
    return cells


def enemy_cost_map(enemies):
    cost={}
    for x,y in enemies:
        for dx in range(-2,3):
            for dy in range(-2,3):
                d=dx*dx+dy*dy
                if d<=5:
                    cell=x+dx,y+dy
                    weight=70 if d==0 else 28 if d<=2 else 6
                    cost[cell]=max(cost.get(cell,0),weight)
    return cost


def first_straight_step(pos,path):
    dx,dy=path[0][0]-pos[0],path[0][1]-pos[1]
    steps=1
    while steps<min(3,len(path)) and path[steps]==(pos[0]+(steps+1)*dx,pos[1]+(steps+1)*dy):
        steps+=1
    return dx*steps,dy*steps


def empty_slot(hsv, x, y):
    patch = hsv[y-28:y+28,x-28:x+28]
    return (patch[:,:,2].std()<10 and patch[:,:,2].mean()>145
            and (patch[:,:,1]<65).mean()>.98)


class Extracted(Exception):
    """Confirmed game settlement."""


class ExtractionFailed(RuntimeError):
    """The game has settled this attempt as a failed extraction."""


class CaptureTimeout(TimeoutError):
    """All raw and PNG ADB capture attempts timed out."""


def opening_commissions(rows):
    """Read each card's wrapped condition and reward in screen order (1920x1080)."""
    cards = []
    for center in (304, 738, 1172, 1606):
        lines = []
        reward = None
        for box, text, _ in rows:
            x, y = np.mean(box, axis=0)
            if abs(x-center) > 205:
                continue
            text = re.sub(r"\s+", "", text)
            if 445 <= y <= 575:
                lines.append((round(y / 14), x, text))
            elif 719 <= y <= 762 and text.isdecimal():
                reward = int(text)
        cards.append(("".join(line for _, _, line in sorted(lines)), "", reward))
    return cards


class PortRun:
    def __init__(self, adb, serial):
        self.adb = [adb, "-s", serial]
        self.display = MuMuDisplay.for_adb(adb, serial)
        self.search_goal = 0
        self.auto = False
        self.carrying = False
        self.full = False
        self.bag_value = 0
        self.safe_rows = 3
        self.bag_rows = 4
        self.commission_checked = False
        self.final_approach = False
        self.exit_review_state = None
        self.commission_state = None
        self.commission_read_at = float("-inf")
        self.commission_spare_seconds = 0
        self.encounter_missing = 0
        self.opened = set()
        self.truck_reports = {}
        self.checked_sites = set()
        self.site_samples_dir = None
        self.claimed_statues = set()
        self.statue_attempts = {}
        self.statue_claim_attempts = {}
        self.battles_seen = 0
        self.search_chest_label = None
        self.search_progress = {}
        self.search_chest_attempts = set()
        self.last_search_probe = None
        self.search_sights = {}
        self.search_probed = set()
        self.search_open_seconds = 16
        self.exit_search_finished = False
        self.enemy_hunt_finished = False
        self.enemy_sightings = {}
        self.open_attempts = {}
        self.active_truck = None
        self.step_around_truck = False
        self.retry_chest_after = {}
        self.recent_enemies = {}
        self.last_navigation_view = None
        self.return_committed = False
        self.retried_missing = False
        self.ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=2)

    def frame(self):
        if self.display is not None:
            try:
                return self.display.frame()
            except RuntimeError as error:
                print(f"{error}; using ADB capture", flush=True)
                self.display.close()
                self.display = None
        failures=[]
        timeouts=0
        for attempt in range(2):
            for args in ([], ["-p"]):
                mode="PNG" if args else "raw"
                try:
                    raw=subprocess.check_output(self.adb+["exec-out","screencap"]+args,
                                                timeout=8,stderr=subprocess.PIPE)
                except subprocess.TimeoutExpired:
                    timeouts+=1
                    failures.append(f"{mode} timed out after 8s")
                    continue
                except subprocess.CalledProcessError as error:
                    message=(error.stderr or b"").decode("utf-8","replace").strip()
                    failures.append(f"{mode} adb exit {error.returncode}: {message[:160]}")
                    continue
                if not args and len(raw)>=12:
                    w,h,fmt=struct.unpack_from("<III",raw)
                    header=len(raw)-w*h*4
                    if (w,h)==(1920,1080) and fmt in (1,2) and header in (12,16):
                        rgba=np.frombuffer(raw,np.uint8,offset=header).reshape(h,w,4)
                        return cv2.cvtColor(rgba,cv2.COLOR_RGBA2BGR)
                if args and raw.startswith(b"\x89PNG\r\n\x1a\n"):
                    try:
                        frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                    except cv2.error:
                        frame=None
                    if frame is not None and frame.shape[:2]==(1080,1920):
                        return frame
                failures.append(f"{mode} invalid 1920x1080 capture ({len(raw)} bytes)")
            if attempt==0:
                print("Screen capture retry:",", ".join(failures),flush=True)
                # A stale MuMu connection can still appear in "adb devices"
                # while both raw and PNG captures time out.
                serial = self.adb[-1]
                if timeouts == 2 and re.fullmatch(r"(?:127\.0\.0\.1|localhost):\d+", serial):
                    for command in ("disconnect", "connect"):
                        try:
                            reply = subprocess.run([self.adb[0], command, serial],
                                                   capture_output=True, timeout=6)
                            print("ADB", command, serial, reply.returncode, flush=True)
                        except subprocess.TimeoutExpired:
                            print("ADB", command, serial, "timed out", flush=True)
                time.sleep(.4)
        message="ADB screen capture failed: "+"; ".join(failures)
        if timeouts==len(failures):
            raise CaptureTimeout(message)
        raise RuntimeError(message)

    def start_round(self):
        frame = self.frame()
        if "开始行动" in self.read_label(frame,(1590,938,217,81)):
            capacity = self.read_label(frame,(337,578,220,65)).lower()
            size = re.search(r"2\s*[x×*]\s*([123])",capacity)
            if size:
                self.safe_rows = int(size.group(1))
            self.input("tap",1650,978)
        elif "开始探寻" not in self.read_label(frame,(765,891,360,85)):
            raise RuntimeError("Expected expedition team preview or commission page")
        partial_reads=0
        for _ in range(16):
            time.sleep(.7)
            frame = self.frame()
            if self.position(frame) is not None:
                return
            rows,_ = self.ocr(frame)
            if not any("开始探寻" in text or "请选择本次委托" in text for _,text,_ in rows or []):
                continue
            from port_commission import choose_commission
            cards = opening_commissions(rows)
            # The four cards animate in one after another. An early frame may
            # already show the start button while only the left card is legible.
            if any(not label for label,_,_ in cards):
                partial_reads+=1
                if partial_reads<4:
                    continue
            for i,(condition,progress,reward) in enumerate(cards):
                if condition and reward is None:
                    x=304+434*i
                    amount=self.read_label(frame,(x+12,710,58,57)).strip()
                    if amount.isdecimal() and 0<int(amount)<100:
                        cards[i]=(condition,progress,int(amount))
            index = choose_commission(cards)
            if index is not None:
                label, _, reward = cards[index]
                goal = re.search(r"搜索(\d+)次", label)
                self.search_goal = int(goal[1]) if goal else 0
                self.input("tap",304 + 434 * index,545)
                print("Commission selected",label,"reward",reward,"from",cards,flush=True)
                time.sleep(.4)
                if "开始探寻" in self.read_label(self.frame(),(765,891,360,85)):
                    self.clock_deadline = time.monotonic()+600
                    self.input("tap",947,931)
                    time.sleep(2)
        raise RuntimeError("Commission selection or entry not confirmed")

    def position(self, frame=None):
        if frame is None:
            frame = self.frame()
        title = frame[272:310, 130:288]
        coords = frame[308:342, 145:275]
        # Trim the variable side margins for one- and two-digit coordinates.
        ink = cv2.cvtColor(coords, cv2.COLOR_BGR2GRAY) > 184
        columns = np.flatnonzero(ink[3:29].sum(axis=0) >= 3)
        if not columns.size:
            return None
        tight = coords[:, max(0, columns[0]-4):columns[-1]+5]
        readings, _ = self.ocr.text_recognizer([title, coords, 255 - coords, tight, 255-tight])
        if "港区" not in readings[0][0]:
            return None
        guesses = []
        for value, score in readings[1:]:
            match = re.fullmatch(r"[（(](\d{1,2})[,，、](\d{1,2})[)）]", value)
            if match and score > .65:
                guesses.append(tuple(map(int, match.groups())))
        if len(set(guesses)) == 1:
            return guesses[0]
        return None

    def move(self, dx, dy):
        distance = max(abs(dx), abs(dy))
        x = round(343 + 100 * dx / distance)
        y = round(844 - 100 * dy / distance)
        duration = min(2.4, .19 * distance)
        command = (f"input motionevent DOWN 343 844 && input motionevent MOVE {x} {y} "
                   f"&& sleep {duration:.2f} ; input motionevent UP {x} {y}")
        subprocess.run(self.adb + ["shell", command], check=True, timeout=6)
        time.sleep(.25)

    def travel(self,dx,dy,scout,pos,avoid_exit=False):
        # Tap a visible ground tile. Camera stops scrolling near the map edges.
        self.last_hud_pos=pos
        if self.final_approach and not avoid_exit and math.dist(pos,self.exit_goal)<=8:
            state=(self.battles_seen,self.bag_value,len(self.claimed_statues))
            if state!=self.exit_review_state:
                self.exit_review_state=state
                print("Reviewing commission before stepping near exit",pos,flush=True)
                self.commission_checked=False
                self.check_exit_commission()
        scale=max(1,abs(dx)/(3 if self.step_around_truck else 5),abs(dy)/3)
        samples=max(1,math.ceil(2*max(abs(dx),abs(dy))/scale))
        if self.opened:
            depth=truck_depth(pos,self.opened)
            for k in range(1,samples+1):
                cell=(round(pos[0]+dx*k/(scale*samples)),round(pos[1]+dy*k/(scale*samples)))
                next_depth=truck_depth(cell,self.opened)
                if next_depth>depth:
                    goal=(round(pos[0]+dx),round(pos[1]+dy))
                    exit_guard=self.exit_goal if scout or avoid_exit else None
                    if truck_depth(goal,self.opened):
                        # The caller can inspect a truck from an adjacent tile.
                        return False
                    path=road_path(pos,goal,set(),avoid_exit=exit_guard,opened=self.opened)
                    if not path:
                        return False
                    dx,dy=first_straight_step(pos,path)
                    scale=1
                    samples=2*max(abs(dx),abs(dy))
                    print("Skirting opened truck",pos,"via",(pos[0]+dx,pos[1]+dy),"toward",goal,flush=True)
                    break
                depth=next_depth
        depth=boss_depth(*pos)
        for k in range(1,samples+1):
            cell=(round(pos[0]+dx*k/(scale*samples)),round(pos[1]+dy*k/(scale*samples)))
            next_depth=boss_depth(*cell)
            if next_depth>depth or ((scout or avoid_exit) and math.dist(cell,self.exit_goal)<4):
                return False
            depth=next_depth
        if depth and depth==boss_depth(*pos):
            return False
        if self.step_around_truck:
            self.step_around_truck=False
            self.move(dx/scale,dy/scale)
            return False
        cam_x=min(81.5,max(9.5,pos[0]))
        cam_y=min(66,max(5,pos[1]))
        tx,ty=pos[0]+dx/scale,pos[1]+dy/scale
        x=round(960+(tx-cam_x)*108)
        y=round(540-(ty-cam_y)*108)
        if not (45<=x<=1870 and 85<=y<=995) or (x<430 and (y<455 or y>680)) or (x>1520 and y>875):
            self.move(dx/scale,dy/scale)
            return False
        self.input("tap",x,y)
        deadline=time.monotonic()+.22+.18*max(abs(dx),abs(dy))/scale
        if not scout:
            time.sleep(max(0,deadline-time.monotonic()))
            return False
        while time.monotonic()<deadline:
            frame=self.frame()
            hits=self.visible_chests(frame)
            if hits:
                current=self.position(frame)
                if current and self.chest_candidates(current,hits):
                    time.sleep(max(0,deadline-time.monotonic()))
                    try:
                        return bool(self.loot_visible())
                    except RuntimeError as error:
                        print(error,flush=True)
                        return False
        return False

    def match(self, frame, name, region):
        x, y, w, h = region
        template = asset(name)
        crop=frame[y:y+h,x:x+w]
        if any(a<b for a,b in zip(crop.shape[:2],template.shape[:2])):
            return None
        scores = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (left, top) = cv2.minMaxLoc(scores)
        if score >= .87:
            return x+left+template.shape[1]//2, y+top+template.shape[0]//2

    def input(self, action, *args):
        subprocess.run(self.adb + ["shell", "input", action, *map(str,args)], check=True, timeout=6)

    def in_chest(self, frame):
        return any(self.match(frame, title, (244,160,300,90))
                   for title in ("truck_title","advanced_supply","large_supply","paired_supply","ordinary_title","treasure_title_suffix"))

    @staticmethod
    def green_lid(frame, center):
        x,y = center
        patch = frame[y-31:y-7,x-34:x+34]
        if patch.size == 0:
            return False
        hue,sat,val = cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
        return ((hue>=33)&(hue<=83)&(sat>=31)&(val>=35)).mean()>.45

    def record_transfer(self,frame):
        """Optional observer for run evidence."""

    def visible_chests(self,frame,names=CHESTS):
        crop=frame[80:1004,60:1860]
        small=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
        hits=[]
        for rank,name in enumerate(names):
            coarse=coarse_asset(name)
            scores=cv2.matchTemplate(small,coarse,cv2.TM_CCOEFF_NORMED)
            h,w=asset(name).shape[:2]
            for _ in range(12):
                _,peak,_,(x,y)=cv2.minMaxLoc(scores)
                if peak<.67:
                    break
                scores[max(0,y-h//8):y+h//8+1,max(0,x-w//8):x+w//8+1]=-1
                left,top=max(0,4*x-6),max(0,4*y-6)
                region=crop[top:4*y+h+7,left:4*x+w+7]
                if region.shape[0]<h or region.shape[1]<w:
                    continue
                match=cv2.matchTemplate(region,asset(name),cv2.TM_CCOEFF_NORMED)
                _,confidence,_,(mx,my)=cv2.minMaxLoc(match)
                target=(60+left+mx+w//2,80+top+my+h//2)
                if confidence>=.87 and (name!="green_chest" or self.green_lid(frame,target)):
                    hits.append((rank,name,target))
        return hits

    def chest_candidates(self,pos,hits):
        cam_x=min(81.5,max(9.5,pos[0]))
        cam_y=min(66,max(5,pos[1]))
        candidates=[]
        for rank,name,target in hits:
            key=(round(cam_x+(target[0]-960)/108),round(cam_y-(target[1]-540)/108))
            nearest=min(TRUCK_SITES,key=lambda site:math.dist(key,site))
            if math.dist(nearest,key)>6:
                continue
            key=nearest
            if (self.open_attempts.get(key,0)<2
                    and time.monotonic()>=self.retry_chest_after.get(key,0)
                    and not any(math.dist(key,k)<=1.1 for k in self.opened)):
                candidates.append((rank,math.dist(pos,key),name,key,target))
        return candidates

    def leave_supply(self):
        for _ in range(3):
            self.input("tap",1776,110)
            time.sleep(.45)
            if not self.in_chest(self.frame()):
                self.step_around_truck=True
                return
        raise RuntimeError("Supply window remained open after closing")

    def storage_grids(self,frame):
        capacity=self.read_label(frame,(1425,195,230,53)).lower()
        size=re.search(r"2\s*[x×*]\s*([123])",capacity)
        if size:
            self.safe_rows=int(size[1])
        bag_size=self.read_label(frame,(944,191,287,61)).lower()
        size=re.search(r"5\s*[x×*]\s*([45678])",bag_size)
        if size:
            self.bag_rows=int(size[1])
        bag=[(x,y) for y in range(295,295+86*self.bag_rows,86) for x in range(990,1336,86)]
        safe=[(x,y) for y in (295,381,467)[:self.safe_rows] for x in (1473,1559)]
        return bag,safe

    def loot_visible(self,frame=None):
        if frame is None:
            frame=self.frame()
        if self.in_chest(frame):
            if not self.match(frame,"truck_title",(244,160,300,90)):
                self.leave_supply()
                self.step_around_truck=True
                time.sleep(.5)
                return False
            if self.active_truck in self.opened:
                self.leave_supply()
                self.active_truck=None
                return False
            pos=self.position(frame) or getattr(self,"last_hud_pos",None)
            if self.active_truck is None and pos:
                site=min(TRUCK_SITES,key=lambda site:math.dist(pos,site))
                if math.dist(pos,site)<=7:
                    if site in self.opened:
                        self.leave_supply()
                        self.step_around_truck=True
                        time.sleep(.5)
                        return False
                    self.active_truck=site
        if not self.in_chest(frame):
            hits=self.visible_chests(frame)
            if not hits:
                return
            pos=self.position(frame)
            if pos is None:
                return
            candidates=self.chest_candidates(pos,hits)
            if not candidates:
                return
            _,_,name,key,target = min(candidates)
            latest = self.frame()
            if self.position(latest)!=pos:
                return
            tx,ty = target
            radius=max(asset(name).shape[:2])//2+36
            x0,y0 = max(0,tx-radius),max(0,ty-radius)
            verified = self.match(latest,name,(x0,y0,min(1920-x0,2*radius),min(1080-y0,2*radius)))
            if not verified or math.dist(target,verified)>45:
                return
            if name=="green_chest" and not self.green_lid(latest,verified):
                return
            print("Opening",name,key,flush=True)
            self.open_attempts[key]=self.open_attempts.get(key,0)+1
            self.input("tap",*verified)
            for _ in range(15):
                time.sleep(.5)
                opened_frame=self.frame()
                if self.match(opened_frame,"truck_title",(244,160,300,90)):
                    break
                if self.in_chest(opened_frame):
                    self.leave_supply()
                    self.step_around_truck=True
                    return False
            else:
                self.retry_chest_after[key]=time.monotonic()+1
                raise RuntimeError("Chest did not open")
            self.active_truck=key
        time.sleep(1)
        from port_packing import pack
        bag,safe=self.storage_grids(self.frame())
        pos=getattr(self,"last_hud_pos",None)
        budget=65
        if self.auto and pos and getattr(self,"patrol_tail",None):
            points=[pos]+self.patrol_tail
            distance=sum(math.dist(a,b) for a,b in zip(points,points[1:]))
            unvisited=SAFE_STOPS-self.checked_sites
            available=self.loot_time_left()-max(self.exit_reserve(pos),45+1.6*distance+2*len(unvisited))
            competing=sum(TRUCK_STOP_TO_SITE[stop] not in self.opened for stop in TRUCK_STOPS & unvisited
                          if TRUCK_STOP_TO_SITE[stop]!=self.active_truck)
            budget=min(65,max(8,available/(1+competing)))
        prices={}
        result=pack(self,bag,safe,empty_slot,budget=budget,prices=prices)
        if (result.direct_fits and result.reason in ("time budget","drag unverified")
                and (not self.auto or (pos and self.loot_time_left()>self.exit_reserve(pos)+12))):
            extra=8
            if self.auto and self.bag_value<10000 and result.reason=="time budget" and getattr(self,"patrol_tail",None):
                # On live trucks, eight seconds moved two direct-fit items.
                # Spend the extra time only when both the patrol and exit fit.
                reserve=max(self.exit_reserve(pos),45+1.6*distance+2*len(unvisited))
                spare=self.loot_time_left()-reserve
                extra=max(8,min(18,3+4*result.direct_fits,spare))
            print("Retrying remaining cargo in open truck",self.active_truck,result.direct_fits,
                  "seconds",round(extra),flush=True)
            result=pack(self,bag,safe,empty_slot,budget=extra,prices=prices)
        final_grid = self.frame()
        if not self.in_chest(final_grid):
            raise RuntimeError("Truck window closed before final inspection")
        self.last_inventory = final_grid
        cv2.imencode(".png",final_grid)[1].tofile(str(Path(__file__).resolve().parents[1]/"debug"/"port_last_inventory.png"))
        if self.active_truck is not None:
            self.opened.add(self.active_truck)
            self.truck_reports[self.active_truck]=result
            stop=next(s for s,site in TRUCK_STOP_TO_SITE.items() if site==self.active_truck)
            if stop not in self.checked_sites:
                self.checked_sites.add(stop)
                print("Site inspected",stop,"confirmed at open truck",flush=True)
        self.leave_supply()
        if self.active_truck is not None:
            print("Truck closed",self.active_truck,result.reason,"remaining eligible",result.remaining,
                  "direct fits",result.direct_fits,"bag",self.bag_value,flush=True)
            self.active_truck=None
        return True

    def read_label(self, frame, box):
        x,y,w,h = box
        rows, _ = self.ocr.text_recognizer([frame[y:y+h,x:x+w]])
        return rows[0][0]

    def close_team_overlay(self, frame):
        if ("确认" in self.read_label(frame, (1574,930,126,78))
                and "风格" in self.read_label(frame, (145,111,108,60))):
            self.input("tap",1632,969)
            time.sleep(.8)
            return True
        return False

    def handle_statue_panel(self,frame,site=None,collect=True):
        if "藏密石像" not in self.read_label(frame,(916,207,239,70)):
            return False
        footer=self.read_label(frame,(860,752,345,100)).replace(" ","")
        active="已激活" in footer
        ready="收取密报" in footer or footer.strip("一—-")=="领取"
        if not active and not (collect and ready):
            return False
        if site is None:
            coords=self.read_label(frame,(143,306,132,36))
            observed=re.search(r"[（(](\d{1,2})\s*[,，、]\s*(\d{1,2})[)）]",coords)
            pos=(int(observed[1]),int(observed[2])) if observed else getattr(self,"last_hud_pos",None)
            if pos is not None:
                nearby=[s for s in STATUE_SITES if math.dist(pos,s)<=6]
                if len(nearby)==1:
                    site=nearby[0]
        if not active and site is not None and self.statue_claim_attempts.get(site,0)<2:
            print("Collecting statue report",site,flush=True)
            self.collect_statue(site,(1040,798))
            return True
        if active and site is not None and site not in self.claimed_statues:
            self.claimed_statues.add(site)
            self.checked_sites.add(site)
            print("Statue outcome",site,"已激活",flush=True)
        self.input("tap",1626,136)
        time.sleep(.45)
        return True

    def collect_statue(self,site,target):
        self.statue_claim_attempts[site]=self.statue_claim_attempts.get(site,0)+1
        self.input("tap",*target)
        # Capture the short toast before full-screen OCR consumes its display time.
        feedback=[]
        for delay in (.35,.4,.6):
            time.sleep(delay)
            frame=self.frame()
            if self.handle_statue_panel(frame,site,collect=False):
                return
            feedback.append(frame)
        for frame in feedback:
            after,_=self.ocr(frame)
            outcome=" ".join(row[1].replace(" ","") for row in after or [])
            if "获得增益" in outcome:
                self.claimed_statues.add(site)
                self.checked_sites.add(site)
                print("Statue outcome",site,outcome,flush=True)
                return
        print("Statue claim unconfirmed",site,flush=True)

    def round_entry_screen(self,frame):
        return ("探寻搭档" in self.read_label(frame,(87,133,240,76))
                or "背包预览" in self.read_label(frame,(83,512,224,81))
                or "开始探寻" in self.read_label(frame,(765,891,360,85)))

    def navigation_position(self, *, recovering_capture=False):
        if not self.auto:
            return self.position()
        deadline = time.monotonic() + 100
        recovery_limit=time.monotonic()+215 if recovering_capture else math.inf
        unknown_since=None
        reported=False
        in_battle=False
        while time.monotonic() < min(deadline,recovery_limit):
            frame = self.frame()
            if self.match(frame, "extraction_success", (780,320,360,120)):
                raise Extracted()
            if self.match(frame,"extraction_failed",(780,320,360,120)):
                raise ExtractionFailed("Failed extraction confirmed by settlement screen")
            if recovering_capture and self.round_entry_screen(frame):
                raise RuntimeError("Capture recovered on round entry screen; stopping without starting another round")
            if self.in_chest(frame):
                unknown_since=None
                if not self.match(frame,"truck_title",(244,160,300,90)):
                    self.step_around_truck=True
                    self.input("tap",1776,110)
                    time.sleep(.5)
                    continue
                try:
                    self.loot_visible()
                except RuntimeError:
                    if self.in_chest(self.frame()):
                        raise
                continue
            if self.match(frame,"event_dialog_corner",(1460,96,135,131)):
                unknown_since=None
                self.input("tap",1552,135)
                self.step_around_truck=True
                time.sleep(.55)
                continue
            pos=self.position(frame)
            if pos is not None:
                self.last_hud_pos=pos
                self.last_navigation_view=(pos,time.monotonic(),frame)
                if hasattr(self,"exit_goal") and math.dist(pos,self.exit_goal)<=13:
                    self.remember_supply_marks(frame,pos)
                self.active_truck=None
                return pos
            if self.handle_statue_panel(frame):
                unknown_since=None
                continue
            if "沿途易物" in self.read_label(frame,(796,196,352,88)):
                unknown_since=None
                self.input("tap",1552,135)
                self.step_around_truck=True
                time.sleep(.5)
                continue
            if self.close_team_overlay(frame):
                unknown_since=None
                continue
            if (self.match(frame,"battle_start",(1580,912,245,92))
                    or (not recovering_capture and "开始行动" in self.read_label(frame,(1624,934,193,70)))):
                if not recovering_capture and self.round_entry_screen(frame):
                    raise RuntimeError("Expedition returned to the round entry screen; stopping without starting another round")
                unknown_since=None
                if not in_battle:
                    deadline=max(deadline,time.monotonic()+210)
                in_battle=True
                print("Forced encounter: starting battle", flush=True)
                self.input("tap",1700,966)
                time.sleep(3)
                continue
            if "作战用时" in self.read_label(frame,(135,826,120,45)):
                unknown_since=None
                in_battle=False
                self.battles_seen+=1
                deadline=max(deadline,time.monotonic()+20)
                self.input("tap",950,980)
                time.sleep(3)
                continue
            if ("战斗失败" in self.read_label(frame,(825,325,270,94))
                    and "点击空白" in self.read_label(frame,(760,940,400,105))):
                print("Combat defeat acknowledged; checking expedition state",flush=True)
                in_battle=False
                unknown_since=None
                deadline=max(deadline,time.monotonic()+20)
                self.input("tap",960,997)
                time.sleep(1)
                continue
            now=time.monotonic()
            if not in_battle and self.site_samples_dir and not reported:
                if unknown_since is None:
                    unknown_since=now
                elif now-unknown_since>=12:
                    reported=True
                    path=self.site_samples_dir/f"unknown_{time.time_ns()}.jpg"
                    try:
                        path.parent.mkdir(parents=True,exist_ok=True)
                        cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile(str(path))
                        rows,_=self.ocr(frame)
                        print("Unrecognized navigation screen",path,[r[1] for r in rows or []][:16],flush=True)
                    except (OSError,cv2.error) as error:
                        print("Navigation evidence save failed",error,flush=True)
            time.sleep(.65)
        raise RuntimeError("Map HUD did not return")

    def observe_enemies(self,frame,pos):
        now=time.monotonic()
        visible=minimap_enemies(frame,pos)
        # A sighting outside the HUD is a place to look again. Only the short
        # nine-second history below affects ordinary patrol avoidance.
        self.enemy_sightings = {cell: stamp for cell, stamp in self.enemy_sightings.items()
                                if now-stamp < 120 and math.dist(cell,pos) > 4.5}
        self.enemy_sightings.update((cell,now) for cell in visible)
        return visible

    def enemy_costs(self,frame,pos):
        now=time.monotonic()
        visible=self.observe_enemies(frame,pos)
        # A moving marker replaces its former visible position immediately.
        # Keep a recently observed tile just outside the HUD across a corner.
        self.recent_enemies={cell:stamp for cell,stamp in self.recent_enemies.items()
                             if now-stamp<9 and (cell==pos or math.dist(cell,pos)>4.5)}
        self.recent_enemies.update((cell,now) for cell in visible)
        return enemy_cost_map(self.recent_enemies)

    def enemy_route(self,pos,target,tolerance,costs,blocked,observed,exit_guard,forbidden=()):
        if tolerance and costs.get(target,0):
            nearby=[(target[0]+dx,target[1]+dy) for dx in range(-tolerance,tolerance+1)
                    for dy in range(-tolerance,tolerance+1)]
            nearby.sort(key=lambda c:(costs.get(c,0),math.dist(pos,c),math.dist(target,c)))
            for cell in nearby:
                if costs.get(cell,0)>=costs[target]:
                    break
                x,y=cell
                if 0<=y<len(ROADS) and 0<=x<len(ROADS[y]) and ROADS[y][x]==".":
                    path=road_path(pos,cell,blocked,observed,exit_guard,self.opened,costs,forbidden)
                    if path:
                        return path
        return road_path(pos,target,blocked,observed,exit_guard,self.opened,costs,forbidden)

    def current_enemy_costs(self,pos):
        view=self.last_navigation_view
        frame=view[2] if view and view[0]==pos and time.monotonic()-view[1]<1.5 else self.frame()
        return self.enemy_costs(frame,pos)

    def avoid_enemy(self,dx,dy,pos,tolerance,scout,costs):
        if not costs:
            return dx,dy
        scale=max(1,abs(dx)/5,abs(dy)/3)
        samples=max(1,math.ceil(2*max(abs(dx),abs(dy))/scale))
        risks=[costs.get((round(pos[0]+dx*k/(scale*samples)),round(pos[1]+dy*k/(scale*samples))),0)
               for k in range(samples+1)]
        if not max(risks) or (risks[-1]<risks[0] and all(a>=b for a,b in zip(risks,risks[1:]))):
            return dx,dy
        target=pos[0]+dx,pos[1]+dy
        path=self.enemy_route(pos,target,tolerance,costs,set(),None,self.exit_goal if scout else None)
        if not path:
            return dx,dy
        step=first_straight_step(pos,path)
        print("Enemy avoidance",pos,"markers",sorted(self.recent_enemies),"via",
              (pos[0]+step[0],pos[1]+step[1]),"toward",target,flush=True)
        return step

    def guarded_walk_limit(self,pos,goal,exit_guard):
        direct=road_path(pos,goal,set(),avoid_exit=exit_guard,opened=self.opened)
        # At the return planner's 1.5 s/cell, a discretionary fight detour
        # can spend up to 18 extra seconds before the original leg wins.
        return len(direct)+12 if direct or pos==goal else 0

    def forward_leg_after_bypass(self,start,turn,pos,anchor):
        """Rejoin only when the HUD is beyond the old turn on the safe road graph."""
        exit_guard=None if anchor==self.exit_goal else self.exit_goal
        def leg(cell):
            return road_path(cell,anchor,set(),avoid_exit=exit_guard,opened=self.opened)
        forward=leg(pos)
        if pos==anchor:
            return [anchor]
        if not forward:
            return []
        # One tile is within normal waypoint tolerance. A failed sidestep or
        # a detour that moved away from the next required stop stays local.
        if len(forward)+2>min(len(leg(start)),len(leg(turn))):
            return []
        return route_turns([pos]+forward,exit_guard,self.opened)[1:]

    def guarded_waypoint_bypass(self,pos,target,remaining,required,costs,returning):
        """Replace only transit waypoints. The next patrol stop/exit stays queued."""
        if not costs or target in required or target==self.exit_goal:
            return None
        guarded={(x+dx,y+dy) for x,y in self.recent_enemies
                 for dx in range(-2,3) for dy in range(-2,3) if dx*dx+dy*dy<9}
        if target not in guarded:
            return None
        anchor_index=next((i for i,p in enumerate(remaining) if p in required or p==self.exit_goal),None)
        if anchor_index is None:
            return None
        anchor=remaining[anchor_index]
        final=anchor==self.exit_goal
        if final and not returning and required-self.checked_sites:
            return None
        exit_guard=None if final else self.exit_goal
        path=road_path(pos,anchor,set(),avoid_exit=exit_guard,opened=self.opened,
                       enemy_costs=costs,forbidden=guarded)
        if not path and not final:
            nearby=[(anchor[0]+dx,anchor[1]+dy) for dx in range(-2,3)
                    for dy in range(-2,3) if dx or dy]
            options=(road_path(pos,c,set(),avoid_exit=exit_guard,opened=self.opened,
                               enemy_costs=costs,forbidden=guarded) for c in nearby
                     if c not in guarded and 0<=c[1]<len(ROADS) and 0<=c[0]<len(ROADS[c[1]])
                     and ROADS[c[1]][c[0]]==".")
            path=min((p for p in options if p),key=len,default=[])
        if not path:
            return None
        if len(path)>self.guarded_walk_limit(pos,path[-1],exit_guard):
            return None
        if final:
            # Leave the final pad and last commission check to the exit handler.
            path=[cell for cell in path if math.dist(cell,anchor)>=6]
            if not path:
                return None
            guarded.update((anchor[0]+dx,anchor[1]+dy) for dx in range(-3,4)
                           for dy in range(-3,4) if dx*dx+dy*dy<16)
        return anchor_index,path[-1],guarded

    def detour(self, pos, target, tolerance, scout=False, *, guarded=()):
        blocked = set()
        observed={}
        visits={}
        avoid_exit=self.exit_goal if scout else None
        budget=self.guarded_walk_limit(pos,target,avoid_exit) if guarded else None
        for _ in range(45):
            if scout and self.finished_truck_nearby(target,pos):
                return pos
            if max(abs(a-b) for a,b in zip(pos,target))<=tolerance:
                return pos
            if scout and (self.loot_time_left()<=self.exit_reserve(pos)):
                return pos
            hud=self.frame()
            for dy in range(-5,6):
                for dx in range(-5,6):
                    if not 0<dx*dx+dy*dy<=24:
                        continue
                    x,y=round(208+20.6*dx),round(174-20.6*dy)
                    colour=np.median(hud[y-3:y+4,x-3:x+4],axis=(0,1))
                    cell=(pos[0]+dx,pos[1]+dy)
                    if np.max(np.abs(colour-[190,206,215]))<12 and (not guarded or
                            (0<=cell[1]<len(ROADS) and 0<=cell[0]<len(ROADS[cell[1]]) and ROADS[cell[1]][cell[0]]==".")):
                        observed[cell]=True
                    elif np.max(np.abs(colour-[138,155,166]))<12:
                        observed[cell]=False
            costs=self.enemy_costs(hud,pos)
            path=self.enemy_route(pos,target,tolerance,costs,blocked,observed,avoid_exit,guarded)
            if not path and tolerance:
                nearby = [(target[0]+dx,target[1]+dy) for dx in range(-tolerance,tolerance+1)
                          for dy in range(-tolerance,tolerance+1) if dx or dy]
                paths = (road_path(pos,cell,blocked,observed,avoid_exit,self.opened,costs,guarded) for cell in nearby)
                path = min((option for option in paths if option),
                           key=lambda p:len(p)+sum(costs.get(c,0) for c in p),default=[])
            if not path:
                break
            if budget is not None and len(path)>budget:
                print("Guarded detour exceeds remaining walk budget",pos,target,len(path),budget,flush=True)
                break
            step = path[0]
            dx,dy=first_straight_step(pos,path)
            # A tap on a truck beside this lane could auto-walk back into the
            # guarded area. The queued patrol site still handles its own survey.
            self.travel(dx,dy,scout and not guarded,pos,avoid_exit=scout)
            reached = self.navigation_position()
            if reached is None:
                raise RuntimeError("Map HUD lost on detour")
            if budget is not None:
                budget-=max(1,abs(reached[0]-pos[0])+abs(reached[1]-pos[1]))
            print("Detour",pos,step,reached,flush=True)
            edge=(pos,step)
            visits[edge]=visits.get(edge,0)+1
            if reached == pos or visits[edge]>=2:
                blocked.add(edge)
            pos = reached
        raise RuntimeError(f"No verified detour to {target} from {pos}")

    def refresh_commission(self, pos, remaining):
        """Reassess after real progress; cover every safe stop before extra work."""
        from port_commission import select_best

        unvisited = SAFE_STOPS.difference(self.checked_sites)
        state = (frozenset(unvisited), frozenset(self.opened), frozenset(self.claimed_statues),
                 self.battles_seen, self.bag_value)
        now = time.monotonic()
        final_leg = list(remaining) == [self.exit_goal]
        if state == self.commission_state or (now-self.commission_read_at < 25 and unvisited and not final_leg):
            return
        seconds = self.loot_time_left()
        reserve = self.exit_reserve(pos)
        if seconds < reserve+12:
            self.encounter_missing = 0
            return
        # Remaining segments include the way to the exit. Budget extra activity
        # only after allowing for travel, on-site inspection, and settlement.
        points = [pos, *remaining]
        travel_cells = sum(math.dist(a,b) for a,b in zip(points,points[1:]))
        self.commission_spare_seconds = max(0, seconds-max(reserve,45+2.5*travel_cells)-8*len(unvisited))
        self.commission_fresh_truck = any(
            stop in unvisited and site not in self.opened for stop,site in TRUCK_STOP_TO_SITE.items())
        self.commission_fresh_statue = bool((unvisited & set(STATUE_SITES))-self.claimed_statues)
        self.commission_read_at = now
        select_best(self,inspect_only=True)
        self.commission_state = state

    def hunt_commission_enemy(self, pos):
        """Use spare time after the patrol to finish a verified ordinary-enemy quota."""
        if (self.enemy_hunt_finished or self.encounter_missing not in (1,2)
                or self.return_committed or not SAFE_STOPS.issubset(self.checked_sites)):
            return pos
        from port_commission import heart_count

        self.enemy_hunt_finished = True
        origin = pos
        viewpoints = [pos]
        lookout = None
        blocked = set()
        deadline = time.monotonic() + 120
        print("Looking for ordinary enemies for commission; remaining",self.encounter_missing,
              "from",pos,flush=True)
        for _ in range(24):
            seconds = self.loot_time_left()
            fight_time = 45*self.encounter_missing
            if (time.monotonic()>=deadline or seconds<self.exit_reserve(pos)+fight_time+6
                    or boss_depth(*pos) or math.dist(pos,self.exit_goal)<4):
                break
            frame = self.frame()
            if self.position(frame)!=pos or heart_count(frame)<2:
                break
            visible = self.observe_enemies(frame,pos)

            def safe_path(cell):
                x,y = cell
                if (not (0<=y<len(ROADS) and 0<=x<len(ROADS[y]) and ROADS[y][x]==".")
                        or math.dist(cell,origin)>22 or math.dist(cell,self.exit_goal)<4):
                    return []
                path = road_path(pos,cell,blocked,avoid_exit=self.exit_goal,opened=self.opened)
                if not path or len(path)>26 or seconds<self.exit_reserve(cell)+fight_time+2.5*len(path):
                    return []
                return path

            # Prefer a current red gun tile over revisiting a past sighting.
            options = [(cell not in visible,len(path),-stamp,cell,path)
                       for cell,stamp in self.enemy_sightings.items() if (path:=safe_path(cell))]
            if options:
                _,_,_,cell,path = min(options)
                source = "visible" if cell in visible else "last seen"
            else:
                # Sweep up to three new viewpoints. Keep the chosen corner
                # between steps so a moving viewport cannot reverse the walk.
                path = safe_path(lookout) if lookout is not None else []
                if not path:
                    if len(viewpoints)>=4:
                        break
                    choices = []
                    for dx in (-5,0,5):
                        for dy in (-5,0,5):
                            cell = pos[0]+dx,pos[1]+dy
                            distance = min(math.dist(cell,old) for old in viewpoints)
                            if distance>=5 and (candidate:=safe_path(cell)) and len(candidate)<=12:
                                choices.append((-distance,len(candidate),self.exit_distance(cell),cell,candidate))
                    if not choices:
                        break
                    _,_,_,lookout,path = min(choices)
                    viewpoints.append(lookout)
                cell,source = lookout,"scout"

            before = self.battles_seen
            dx,dy = first_straight_step(pos,path)
            print("Commission enemy search",source,cell,"from",pos,"step",(dx,dy),flush=True)
            self.travel(dx,dy,False,pos,avoid_exit=True)
            current = self.navigation_position()
            if current is None or math.dist(pos,current)>14:
                raise RuntimeError(f"Unverified position during enemy search: {pos} -> {current}")
            if current==pos:
                blocked.add((pos,path[0]))
            pos = current
            if self.battles_seen!=before:
                # Battle animation and victory screens are not proof of credit.
                previous_missing = self.encounter_missing
                self.commission_state = None
                self.commission_checked = False
                self.refresh_commission(pos,[self.exit_goal])
                print("Commission after battle; remaining on encounter plan",self.encounter_missing,flush=True)
                if not 0 < self.encounter_missing < previous_missing:
                    break
        return pos

    def remember_supply_marks(self,frame,pos):
        # An amber map marker identifies a possible viewing spot only. The
        # box itself must match a permitted sprite before it can be opened.
        hud=frame[65:282,96:320]
        h,s,v=cv2.split(cv2.cvtColor(hud,cv2.COLOR_BGR2HSV))
        mask=((h>=18)&(h<=25)&(s>75)&(s<175)&(v>100)&(v<203)).astype(np.uint8)
        count,_,stats,_=cv2.connectedComponentsWithStats(mask)
        for x,y,w,t,area in stats[1:count]:
            if not (16<=w<=45 and 16<=t<=45 and area>=190):
                continue
            if np.count_nonzero((s[y:y+t,x:x+w]<95)&(v[y:y+t,x:x+w]>205))<8:
                continue
            dx,dy=round((x+w/2-112)/20.6),round((109-y-t/2)/20.6)
            cell=pos[0]+dx,pos[1]+dy
            if dx*dx+dy*dy<=25 and 3<=math.dist(cell,self.exit_goal)<=12 and not boss_depth(*cell):
                self.search_sights.setdefault(cell,False)

    def search_cost(self,missing,pos):
        known=[]
        for cell,identified in self.search_sights.items():
            if (identified and math.dist(cell,pos)<=9
                    and not any(math.dist(cell,s)<=1.5 for s in self.search_chest_attempts)
                    and not any(math.dist(cell,s)<=1.5 for s in known)):
                known.append(cell)
        return 8+missing*self.search_open_seconds+6*max(0,missing-len(known))

    def search_blocked(self,pos,frame):
        self.enemy_costs(frame,pos)
        blocked={(x+dx,y+dy) for x,y in self.recent_enemies for dx in range(-2,3)
                 for dy in range(-2,3) if dx*dx+dy*dy<9}
        gx,gy=self.exit_goal
        # A player already beside the exit may move outwards. Never tap through
        # the exit when starting closer than the usual four-tile patrol buffer.
        radius=min(4,math.dist(pos,self.exit_goal))
        blocked.update((gx+dx,gy+dy) for dx in range(-3,4) for dy in range(-3,4)
                       if dx*dx+dy*dy<radius*radius)
        blocked.add(self.exit_goal)
        return blocked

    def try_search_chest(self,pos):
        label=self.search_chest_label
        before=self.search_progress.get(label)
        if (not before or before[1]-before[0] not in (1,2,3) or len(self.search_chest_attempts)>=5
                or not SAFE_STOPS.issubset(self.checked_sites) or self.last_search_probe==pos or boss_depth(*pos)
                or self.return_committed
                or self.loot_time_left()-self.exit_reserve(pos)<8+(before[1]-before[0])*self.search_open_seconds):
            return False
        self.last_search_probe=pos
        frame=self.frame()
        if self.position(frame)!=pos:
            return False
        from port_commission import heart_count
        if heart_count(frame)<=1:
            return False
        blocked=self.search_blocked(pos,frame)
        names=("gold_chest","green_chest","wood_cluster","horizontal_wood","paired_wood")
        hits=self.visible_chests(frame,names)
        cam_x=min(81.5,max(9.5,pos[0]))
        cam_y=min(66,max(5,pos[1]))
        candidates=[]
        for rank,name,(x,y) in hits:
            cell=(round(cam_x+(x-960)/108),round(cam_y-(y-540)/108))
            if not boss_depth(*cell) and 3<=math.dist(cell,self.exit_goal)<=12:
                self.search_sights[cell]=True
            if (math.dist(cell,pos)>4 or cell in blocked or boss_depth(*cell)
                    or any(math.dist(cell,old)<=1.5 for old in self.search_chest_attempts)):
                continue
            # A crate may occupy an impassable tile; its adjacent floor is the
            # interaction point. Require a short, clear approach there.
            distances=[]
            for dx,dy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
                stand=cell[0]+dx,cell[1]+dy
                if stand==pos:
                    distances.append(0)
                    break
                if not (0<=stand[1]<len(ROADS) and 0<=stand[0]<len(ROADS[stand[1]])
                        and ROADS[stand[1]][stand[0]]=="."):
                    continue
                path=road_path(pos,stand,set(),opened=self.opened,forbidden=blocked)
                if (path and len(path)<=5 and len(route_turns([pos]+path))==2
                        and not any((round(pos[0]+(stand[0]-pos[0])*k/10),
                                     round(pos[1]+(stand[1]-pos[1])*k/10)) in blocked for k in range(1,11))):
                    distances.append(len(path))
            if distances:
                candidates.append((min(distances),rank,name,cell,(x,y)))
        if not candidates or self.loot_time_left()-self.exit_reserve(pos)<self.search_cost(before[1]-before[0],pos):
            return False
        _,_,name,cell,(x,y)=min(candidates)
        latest=self.frame()
        if self.position(latest)!=pos:
            return False
        h,w=asset(name).shape[:2]
        target=self.match(latest,name,(x-w//2-12,y-h//2-12,w+24,h+24))
        if not target or math.dist(target,(x,y))>12 or (name=="green_chest" and not self.green_lid(latest,target)):
            return False
        self.search_chest_attempts.add(cell)
        started=time.monotonic()
        print("Commission chest attempt",name,cell,label,before,flush=True)
        self.input("tap",*target)
        deadline=time.monotonic()+6
        while time.monotonic()<deadline:
            time.sleep(.35)
            panel=self.frame()
            if self.in_chest(panel):
                break
        else:
            print("Commission chest did not open",cell,flush=True)
            return True
        title=self.read_label(panel,(238,153,325,104)).replace(" ","")
        accepted={"gold_chest":("高级物资箱",),"green_chest":("高级宝箱",)}.get(name,("物资箱","大物资箱"))
        try:
            if title not in accepted:
                print("Unexpected commission chest title",cell,title,flush=True)
                return True
            from port_packing import pack
            bag,safe=self.storage_grids(panel)
            try:
                pack(self,bag,safe,empty_slot,budget=8)
            except RuntimeError as error:
                print("Commission chest packing interrupted",cell,error,flush=True)
            latest=self.frame()
            if self.in_chest(latest):
                self.last_inventory=latest
                out=Path(__file__).resolve().parents[1]/"debug"/"port_last_inventory.png"
                cv2.imencode(".png",latest)[1].tofile(str(out))
        finally:
            if self.in_chest(self.frame()):
                self.leave_supply()
        pos=self.navigation_position()
        from port_commission import select_best
        self.commission_spare_seconds=max(0,self.loot_time_left()-self.exit_reserve(pos))
        ready=select_best(self,inspect_only=True)
        after=self.search_progress.get(label)
        verified=after is not None and after[1]==before[1] and after[0]>before[0]
        self.search_open_seconds=max(16,math.ceil(time.monotonic()-started))
        self.last_search_probe=None
        if ready or (verified and after[0]>=after[1]):
            self.return_committed=True
        print("Commission chest progress",cell,title,before,"->",after,"verified",verified,flush=True)
        return True

    def check_exit_commission(self):
        if not self.commission_checked:
            from port_commission import select_best
            self.commission_checked = select_best(self)

    def search_near_exit(self,pos):
        if (self.exit_search_finished or self.return_committed or not self.search_chest_label
                or not SAFE_STOPS.issubset(self.checked_sites) or math.dist(pos,self.exit_goal)>9):
            return pos
        self.exit_search_finished=True
        label=self.search_chest_label
        origin=pos
        looked_around=False
        deadline=time.monotonic()+min(90,self.loot_time_left()-self.exit_reserve(pos))
        from port_commission import heart_count
        for _ in range(14):
            progress=self.search_progress.get(label)
            if not progress or self.search_chest_label!=label or self.return_committed or len(self.search_chest_attempts)>=5:
                break
            missing=progress[1]-progress[0]
            spare=min(deadline-time.monotonic(),self.loot_time_left()-self.exit_reserve(pos))
            if missing not in (1,2,3) or spare<self.search_cost(missing,pos):
                break
            frame=self.frame()
            if self.position(frame)!=pos or heart_count(frame)<=1:
                break
            self.remember_supply_marks(frame,pos)
            if self.try_search_chest(pos):
                pos=self.navigation_position()
                continue
            blocked=self.search_blocked(pos,frame)
            candidates=[]
            for cell,identified in self.search_sights.items():
                if (cell in self.search_probed or cell in blocked or math.dist(cell,origin)>11 or
                        any(math.dist(cell,old)<=1.5 for old in self.search_chest_attempts)):
                    continue
                if math.dist(cell,pos)<=2:
                    self.search_probed.add(cell)
                    continue
                candidates.append((not identified,math.dist(cell,pos),cell))
            exploratory=not candidates
            if exploratory:
                if looked_around or spare<self.search_cost(missing,pos)+14:
                    break
                # One short, safe change of viewpoint when the HUD shows no
                # supplies. Further travel requires an actual sighting or map mark.
                looked_around=True
                candidates=[(True,4,(pos[0]+dx,pos[1]+dy)) for dx,dy in ((-4,0),(4,0),(0,-4),(0,4))]
            selected=None
            for _,_,cell in sorted(candidates):
                if math.dist(cell,self.exit_goal)>12:
                    continue
                for dx,dy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
                    stand=cell[0]+dx,cell[1]+dy
                    if (stand==pos or stand in blocked or not (0<=stand[1]<len(ROADS) and
                            0<=stand[0]<len(ROADS[stand[1]]) and ROADS[stand[1]][stand[0]]==".")):
                        continue
                    path=road_path(pos,stand,set(),opened=self.opened,forbidden=blocked)
                    if not path or len(path)>9 or any(math.dist(c,self.exit_goal)>12 for c in path):
                        continue
                    if spare<self.search_cost(missing,pos)+2*len(path):
                        continue
                    if selected is None or len(path)<len(selected[1]):
                        selected=cell,path
                if selected:
                    break
            if not selected:
                break
            cell,path=selected
            step=first_straight_step(pos,path)
            print("Looking for exit commission chest",cell,"from",pos,"remaining",missing,
                  "spare",round(spare),"hint",self.search_sights.get(cell),flush=True)
            self.travel(*step,False,pos)
            current=self.navigation_position()
            if current==pos or math.dist(current,origin)>12:
                self.search_probed.add(cell)
                if current!=pos:
                    pos=current
                    break
            pos=current
        self.return_committed=True
        print("Exit search finished",label,self.search_progress.get(label),"at",pos,
              "seconds",round(self.loot_time_left()),flush=True)
        return pos

    def exit_in_sight(self):
        if self.position() is None:
            return False
        target = self.match(self.frame(), "exit_pad", (0,0,1920,1080))
        if target is None:
            return False
        print("Exit visible; seconds left",round(self.loot_time_left()),flush=True)
        self.check_exit_commission()
        target = self.match(self.frame(),"exit_pad",(0,0,1920,1080))
        if target is None:
            return False
        self.input("tap", *target)
        # An encounter may interrupt the walk to the exit after it is tapped.
        for _ in range(16):
            time.sleep(.45)
            frame=self.frame()
            if self.match(frame,"extraction_success",(780,320,360,120)):
                return True
            if self.match(frame,"battle_start",(1580,912,245,92)):
                return False
        return False

    def confirm_extraction(self, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.match(self.frame(), "extraction_success", (780,320,360,120)):
                print("Extraction confirmed by settlement screen.", flush=True)
                return
            time.sleep(.4)
        raise RuntimeError("Candidate exit reached without a confirmed extraction")

    def search_complete(self):
        if not self.search_goal:
            return True
        frame = self.frame()
        crop = frame[355:445,75:416]
        rows,_ = self.ocr(cv2.resize(crop,None,fx=2,fy=2))
        text = "".join(row[1] for row in rows or []).replace(" ","")
        return f"{self.search_goal}/{self.search_goal}" in text or "已完成" in text

    def statue_targets(self,frame,pos,site):
        hud=frame[68:281,98:319]
        mask=cv2.inRange(cv2.cvtColor(hud,cv2.COLOR_BGR2HSV),(12,110,110),(20,235,245))
        sprite=next((hit for name in ("white_statue","gold_statue")
                     if (hit:=self.match(frame,name,(60,85,1800,920)))),None)
        targets=[sprite] if sprite else []
        if not targets:
            count,_,stats,centers=cv2.connectedComponentsWithStats(mask)
            for i in range(1,count):
                _,_,w,h,area=stats[i]
                if not (8<=w<=25 and 8<=h<=25 and 55<=area<=490):
                    continue
                offset=(centers[i]-[110,106])/20.6
                predicted=(round(pos[0]+offset[0]),round(pos[1]-offset[1]))
                if math.dist(predicted,site)<=5:
                    targets.append((round(960+108*(predicted[0]-min(81.5,max(9.5,pos[0])))),
                                    round(540-108*(predicted[1]-min(66,max(5,pos[1]))))))
        return [(x,y) for x,y in targets if 180<x<1800 and 120<y<930]

    def touch_statue(self,pos,site=None,frame=None):
        if site is None:
            site=min(STATUE_SITES,key=lambda point:math.dist(point,pos))
        if math.dist(site,pos)>9 or site in self.claimed_statues or self.statue_attempts.get(site,0)>=2:
            return
        if frame is None:
            frame=self.frame()
        targets=self.statue_targets(frame,pos,site)
        if not targets:
            return
        latest=self.frame()
        if self.position(latest)!=pos:
            return
        for x,y in self.statue_targets(latest,pos,site):
            if not any(math.dist((x,y),target)<=45 for target in targets):
                continue
            self.statue_attempts[site]=self.statue_attempts.get(site,0)+1
            self.input("tap",x,y)
            time.sleep(1.5)
            panel=self.frame()
            if self.handle_statue_panel(panel,site):
                return
            rows,_=self.ocr(panel)
            words=[row[1].replace(" ","") for row in rows or []]
            print("Statue interaction",site,words,flush=True)
            if not any("石像" in w or "雕像" in w or "密报" in w for w in words):
                return
            for box,label,_ in rows or []:
                if "收取密报" in label.replace(" ","") or label.strip()=="领取":
                    if self.statue_claim_attempts.get(site,0)<2:
                        self.collect_statue(site,tuple(np.mean(box,axis=0).astype(int)))
                    return
            print("Statue claim unconfirmed",site,flush=True)
            return

    def inspect_site(self,stop,pos):
        if stop not in STATUE_SITES and stop not in TRUCK_STOPS:
            return pos
        if stop in self.checked_sites:
            return pos
        is_statue=stop in STATUE_SITES
        site=stop if is_statue else TRUCK_STOP_TO_SITE[stop]
        confirmed=self.claimed_statues if is_statue else self.opened
        attempts=self.statue_attempts if is_statue else self.open_attempts
        samples=[]
        # A capture during a fight or a stalled walk is not an on-site survey.
        for attempt in range(2):
            pos=self.navigation_position()
            if math.dist(pos,stop)>3 or self.loot_time_left()<=self.exit_reserve(pos):
                if not samples:
                    return pos
                break
            view=self.last_navigation_view
            if view and view[0]==pos and time.monotonic()-view[1]<1.5:
                frame=view[2]
            else:
                frame=self.frame()
                if self.position(frame)!=pos:
                    continue
            self.checked_sites.add(stop)
            if site in confirmed or attempts.get(site,0)>=2:
                break
            if self.site_samples_dir:
                samples.append((pos,frame))
            if is_statue:
                self.touch_statue(pos,site,frame)
            else:
                try:
                    self.loot_visible(frame)
                except RuntimeError as error:
                    print("On-site truck interaction interrupted",site,error,flush=True)
            if site in confirmed:
                break
            if attempt==0 and self.loot_time_left()>self.exit_reserve(pos)+10:
                alternatives=[(pos[0]+dx,pos[1]+dy) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1))]
                safe=[cell for cell in alternatives if 0<=cell[1]<len(ROADS) and 0<=cell[0]<len(ROADS[cell[1]])
                      and ROADS[cell[1]][cell[0]]=="." and math.dist(cell,stop)<=3 and math.dist(cell,self.exit_goal)>=4]
                if safe:
                    adjacent=min(safe,key=lambda cell:math.dist(cell,site))
                    self.travel(adjacent[0]-pos[0],adjacent[1]-pos[1],False,pos,avoid_exit=True)
            time.sleep(max(.3,self.retry_chest_after.get(site,0)-time.monotonic()))
        if stop not in self.checked_sites:
            print("Site survey deferred; no confirmed on-site HUD",stop,flush=True)
            return self.navigation_position()
        if site in confirmed:
            if is_statue:
                status="claimed"
            else:
                result=self.truck_reports[site]
                status=f"opened; {result.reason}; remaining eligible {result.remaining}, direct fits {result.direct_fits}"
        elif attempts.get(site,0):
            status="interaction unconfirmed"
        else:
            status="no marker confirmed on site"
        if site not in confirmed and samples:
            try:
                self.site_samples_dir.mkdir(parents=True,exist_ok=True)
                for i,(observed,frame) in enumerate(samples,1):
                    path=self.site_samples_dir/f"{'statue' if is_statue else 'truck'}_{site[0]}_{site[1]}_{i}.png"
                    if not path.exists():
                        cv2.imencode(".png",frame,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tofile(str(path))
                        print("Unconfirmed site frame",site,"observed from",observed,path,flush=True)
            except (OSError,cv2.error) as error:
                print("Site evidence save failed",site,error,flush=True)
        print("Site inspected",stop,status,flush=True)
        return self.navigation_position()

    def exit_reserve(self,pos):
        # Keep time for the actual walk around buildings plus the exit panel.
        # In the S2 -> E2 live return 48 seconds covered nearly 60 road cells.
        # Keep extra time for a forced fight or blocked crossing as well.
        return 45+1.5*self.exit_distance(pos)

    @lru_cache(maxsize=256)
    def exit_distance(self,pos):
        path=road_path(pos,self.exit_goal,set())
        return len(path) if path or pos==self.exit_goal else 1.5*math.dist(pos,self.exit_goal)

    def loot_time_left(self):
        now=time.monotonic()
        if now-getattr(self,"clock_read_at",0)>=3:
            self.clock_read_at=now
            value=self.read_label(self.frame(),(137,8,144,78))
            clock=re.search(r"(\d{1,2})[:：]([0-5]\d)",value.replace(" ",""))
            if clock and int(clock[1])*60+int(clock[2])<=600:
                self.clock_deadline=now+int(clock[1])*60+int(clock[2])
        if not hasattr(self,"clock_deadline"):
            raise RuntimeError("Cannot read the remaining time on the expedition HUD")
        return max(0,self.clock_deadline-now)

    def finished_truck_nearby(self,target,pos):
        return TRUCK_STOP_TO_SITE.get(target) in self.opened and math.dist(target,pos)<=7

    def run_confirmed_round(self,route):
        """One recovery after an in-round capture outage, using this round's state."""
        if not self.auto or not route or route[-1] not in EXITS:
            raise RuntimeError("A confirmed automatic map route is required")
        self.exit_goal=route[-1]
        try:
            self.run(route)
            self.confirm_extraction()
            return
        except CaptureTimeout as error:
            view=self.last_navigation_view
            if view is None or not hasattr(self,"clock_deadline"):
                raise
            previous,_,frame=view
            print("In-round ADB capture timed out; recovering once",error,
                  "HUD",previous,"exit",self.exit_goal,"inspected",sorted(self.checked_sites),flush=True)
            directory=self.site_samples_dir or Path(__file__).resolve().parents[1]/"debug"
            evidence=directory/f"capture_timeout_last_hud_{time.time_ns()}.jpg"
            try:
                directory.mkdir(parents=True,exist_ok=True)
                cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile(str(evidence))
                print("Last confirmed HUD before capture timeout",evidence,flush=True)
            except (OSError,cv2.error) as save_error:
                print("Capture timeout evidence save failed",save_error,flush=True)
        # Recovery is outside the catch: a second outage propagates directly.
        pos=self.navigation_position(recovering_capture=True)
        if (pos is None or not (0<=pos[1]<len(ROADS) and 0<=pos[0]<len(ROADS[pos[1]]))
                or max(abs(a-b) for a,b in zip(pos,previous))>14):
            raise RuntimeError(f"Unverified HUD position after capture outage: {previous} -> {pos}")
        seconds=self.loot_time_left()
        print("Continuing the same round at",pos,"seconds",round(seconds),
              "unvisited",sorted(SAFE_STOPS-self.checked_sites),flush=True)
        self.run(route,resume_at=pos)
        self.confirm_extraction()

    def run(self, route, *, resume_at=None):
        pos = self.navigation_position() if resume_at is None else resume_at
        if pos is None:
            raise RuntimeError("Capital Port coordinates are not visible")
        if not route:
            raise RuntimeError("Empty expedition route")
        self.exit_goal=route[-1]
        self.exit_distance.cache_clear()
        required=SAFE_STOPS.intersection(route)
        if resume_at is not None and self.return_committed:
            remaining=[self.exit_goal]
        elif pos==route[0] and resume_at is None:
            remaining=list(route[1:])
        else:
            # A recovered full patrol starts at the observed HUD cell and retains
            # all eight objectives. Explicit short recovery routes retain theirs.
            remaining=coverage_route(pos,self.exit_goal,required-self.checked_sites)[1:] or [self.exit_goal]
        if self.auto and route[0] in required and pos==route[0] and resume_at is None:
            pos=self.inspect_site(pos,pos)
        returning=False
        if resume_at is None:
            self.encounter_missing=0
        while remaining:
            seconds=self.loot_time_left() if self.auto else 600
            if self.auto and not returning and (self.return_committed or seconds<=self.exit_reserve(pos)):
                home=road_path(pos,self.exit_goal,set())
                if not home and pos!=self.exit_goal:
                    raise RuntimeError(f"No safe return from {pos} to {self.exit_goal}")
                remaining=route_turns([pos]+home)[1:] or [self.exit_goal]
                returning=True
                self.return_committed=True
                reason="Return deadline" if seconds<=self.exit_reserve(pos) else "Returning after completed exit search"
                print(reason,pos,round(seconds),"unvisited",
                      sorted(required-self.checked_sites),flush=True)
            if self.auto and not returning:
                self.refresh_commission(pos,remaining)
                if required==SAFE_STOPS and self.encounter_missing and not self.enemy_hunt_finished:
                    current=self.hunt_commission_enemy(pos)
                    if current!=pos:
                        pos=current
                        remaining=coverage_route(pos,self.exit_goal,())[1:] or [self.exit_goal]
                        continue
                missing=required-self.checked_sites
                if len(remaining)==1 and missing and not self.retried_missing:
                    self.retried_missing=True
                    remaining=coverage_route(pos,self.exit_goal,missing)[1:] or [self.exit_goal]
                    if pos in missing:
                        pos=self.inspect_site(pos,pos)
            target=remaining.pop(0)
            covered=required<=self.checked_sites
            if self.auto and covered and math.dist(pos,self.exit_goal)<=7:
                target=self.exit_goal
                remaining.clear()
            self.patrol_tail=[target]+remaining
            stalled=0
            scout=self.auto and not returning and not covered and target!=self.exit_goal
            if self.auto and target==self.exit_goal:
                if not returning:
                    pos=self.search_near_exit(pos)
                    if self.return_committed and math.dist(pos,target)>7:
                        remaining=[target]
                        continue
                if not returning and self.try_search_chest(pos):
                    pos=self.navigation_position()
                print("Patrol coverage",len(self.checked_sites & required),"/",len(required),
                      "missing",sorted(required-self.checked_sites),
                      "trucks opened",sorted(self.opened),"statues claimed",sorted(self.claimed_statues),flush=True)
                if self.exit_in_sight():
                    raise Extracted()
            if target == route[-1] and not self.search_complete():
                print("Search commission incomplete, extracting with supplies",flush=True)
            best_distance = math.dist(pos,target)
            self.final_approach=self.auto and (returning or target==self.exit_goal or
                                              (covered and not self.search_chest_label))
            bypass_attempted=False
            for attempt in range(18):
                # A long final road segment can bring us into the exit radius
                # before its waypoint. Handle exit tasks while still outside the pad.
                if self.auto and covered and target!=self.exit_goal and math.dist(pos,self.exit_goal)<=9:
                    remaining=[self.exit_goal]
                    break
                if scout and self.finished_truck_nearby(target,pos):
                    break
                if scout and (self.loot_time_left()<=self.exit_reserve(pos)):
                    remaining.insert(0,target)
                    break
                if self.auto and not returning and self.try_search_chest(pos):
                    pos=self.navigation_position()
                if self.auto and not returning and target==self.exit_goal:
                    pos=self.search_near_exit(pos)
                if self.auto and not returning and self.return_committed:
                    remaining.insert(0,target)
                    break
                dx, dy = target[0] - pos[0], target[1] - pos[1]
                tolerance = 0 if target == self.exit_goal else (2 if target in SAFE_STOPS else 1)
                if max(abs(dx), abs(dy)) <= tolerance:
                    break
                if self.auto and (target==self.exit_goal or returning) and max(abs(pos[0]-self.exit_goal[0]),abs(pos[1]-self.exit_goal[1]))<=7 and self.exit_in_sight():
                    raise Extracted()
                previous = pos
                if self.auto:
                    costs=self.current_enemy_costs(pos)
                    bypass=None if bypass_attempted else self.guarded_waypoint_bypass(
                        pos,target,remaining,required,costs,returning)
                    if bypass:
                        bypass_attempted=True
                        i,dest,guarded=bypass
                        print("Bypassing guarded waypoint",target,"from",pos,"toward",remaining[i],
                              "markers",sorted(self.recent_enemies),flush=True)
                        try:
                            pos=self.detour(pos,dest,2 if dest in required else 0,
                                            scout=not returning,guarded=guarded)
                        except RuntimeError as error:
                            if not str(error).startswith("No verified detour"):
                                raise
                            pos=self.navigation_position()
                            forward=self.forward_leg_after_bypass(previous,target,pos,remaining[i])
                            if forward:
                                remaining=forward+remaining[i+1:]
                                print("Rejoining patrol after guarded bypass",pos,"toward",forward[-1],
                                      "next",forward[0],flush=True)
                                break
                            print("Guarded bypass obstructed; retrying local approach",pos,flush=True)
                            continue
                        remaining=remaining[i:]
                        break
                    dx,dy=self.avoid_enemy(dx,dy,pos,tolerance,scout,costs)
                before_battles=self.battles_seen
                picked=self.travel(dx,dy,scout,pos)
                current = self.navigation_position()
                if (self.auto and covered and not returning and not self.enemy_hunt_finished
                        and self.battles_seen!=before_battles):
                    pos=current
                    remaining.insert(0,target)
                    break
                if picked:
                    pos=current
                    stalled=0
                    continue
                print(target, current, flush=True)
                if current is None:
                    raise RuntimeError("Map HUD lost; check for an encounter")
                if max(abs(a-b) for a,b in zip(current,previous)) > 14:
                    raise RuntimeError(f"Implausible coordinate change: {previous} -> {current}")
                stalled = stalled + 1 if current == pos else 0
                if stalled >= 2 or (attempt >= 6 and math.dist(current,target)>=best_distance):
                    try:
                        current = self.detour(current,target,tolerance,scout)
                    except RuntimeError as error:
                        if not tolerance or not str(error).startswith("No verified detour"):
                            raise
                        current=self.navigation_position()
                        print("Skipping obstructed patrol waypoint",target,current,flush=True)
                    pos = current
                    break
                best_distance = min(best_distance,math.dist(current,target))
                pos = current
            else:
                if target==route[-1]:
                    raise RuntimeError(f"Could not reach {target}")
                print("Skipping stalled patrol waypoint",target,pos,flush=True)
            if (scout and target in required and math.dist(pos,target)<=3
                    and self.loot_time_left()>self.exit_reserve(pos)):
                pos=self.inspect_site(target,pos)
            if self.auto and target==self.exit_goal and pos==target and self.exit_in_sight():
                raise Extracted()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--loot-visible", action="store_true")
    parser.add_argument("--east", action="store_true", help="Follow E1 to E3 candidate route")
    parser.add_argument("--southeast", action="store_true", help="Follow S3 to E2 candidate route")
    parser.add_argument("--coast", action="store_true", help="Search the east coast from E2 to E3")
    parser.add_argument("--start", action="store_true", help="Start one round from team preview")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--search-goal", type=int, default=0)
    parser.add_argument("--site-samples",type=Path,help="Save the on-site views of unconfirmed stops here")
    args = parser.parse_args()
    run = PortRun(args.adb, args.serial)
    run.site_samples_dir=args.site_samples
    run.search_goal = args.search_goal
    if args.auto:
        run.auto = True
        try:
            if args.start:
                run.start_round()
            start = run.navigation_position()
            # A resumed round can already be several minutes old. Read its HUD
            # before the map overlay hides the clock.
            for attempt in range(3):
                try:
                    run.loot_time_left()
                    break
                except RuntimeError:
                    if attempt==2:
                        raise
                    time.sleep(.4)
                    run.clock_read_at=0
            if not run.search_goal:
                hud = run.frame()[355:445,75:416]
                rows,_ = run.ocr(cv2.resize(hud,None,fx=2,fy=2))
                label = "".join(row[1] for row in rows or [])
                count = re.search(r"搜索(\d+)次",label.replace(" ",""))
                if count:
                    run.search_goal = int(count.group(1))
            run.input("tap",208,172)
            time.sleep(.7)
            run.input("swipe",1625,360,1625,728,350)
            run.input("tap",1625,790)
            time.sleep(.5)
            def pan_map(dy):
                run.input("swipe",1100,550,1100,550+dy,470)
                time.sleep(.5)
                return run.frame()
            for attempt in range(2):
                try:
                    delta = map_markers(run.frame(),pan_map,start)
                    spawn,goal,path = plan(start,delta)
                    break
                except RuntimeError as error:
                    print("Opening map:",error,flush=True)
                    debug = Path(__file__).resolve().parents[1]/"debug"
                    debug.mkdir(exist_ok=True)
                    cv2.imencode(".png",run.frame())[1].tofile(str(debug/"port_map_unresolved.png"))
                    if attempt:
                        raise
                    run.input("tap",1664,188)
                    time.sleep(.6)
                    start = run.navigation_position()
                    run.input("tap",208,172)
                    time.sleep(.7)
                    run.input("tap",1625,790)
                    time.sleep(.5)
            print("Map spawn",spawn,"exit",goal,"path",path,flush=True)
            run.input("tap",1664,188)
            time.sleep(.6)
            run.run_confirmed_round(path)
        except Extracted:
            print("Extraction confirmed by settlement screen.", flush=True)
        except ExtractionFailed as error:
            print(error,flush=True)
    elif args.loot_visible:
        run.loot_visible()
    else:
        route = COAST_ROUTE if args.coast else SOUTHEAST_ROUTE if args.southeast else EAST_ROUTE if args.east else ROUTE
        run.run(route)
        run.confirm_extraction()


if __name__ == "__main__":
    main()
