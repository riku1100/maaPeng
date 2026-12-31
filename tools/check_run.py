# -*- coding: utf-8 -*-
"""MaaPeng 跑后日志体检：解析 MFA 日志，检查每个任务是否留下完成标记。

用法：
    python tools/check_run.py            # 检查今天日志里最后一次启动的队列
    python tools/check_run.py 20260801   # 指定日期
"""
import io
import os
import re
import sys
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")

# 任务名关键词 -> 判定完成的 [Record] 标记（子串匹配）
MARKERS = {
    "夜幕之下启动": "直接进入游戏",
    "主页面切换账号": "直接进入游戏",
    "巡夜简报": "✅巡夜简报完成",
    "据点收菜": "✅据点收菜完成",
    "纪行领取": "✅纪行领取完成",
    "战斗物资": "扫荡完成",
    "日常收尾": "日常任务已全部完成",
    "秘密派遣": "✅秘密派遣完成",
    "商城日常领取": "✅商城日常领取",
    "领日常体力": "✅日常体力领取完成",
    "领好友体力": "✅好友体力领取完成",
    "限时活动关卡扫荡": "活动扫荡完成",
    "五星通行证": "✅五星通行证完成",
    "抽奖小游戏": "✅抽奖小游戏完成",
    "活动boss关": "✅活动boss关完成",
    "活动道具每日领取": "✅抽卡道具领取完成",
    "快车票根领取": "✅快车票根领取完成",
    "游园合珍每日打卡": "✅游园合珍打卡完成",
    "自动读密讯": "密讯本轮未读已处理",
}
SKIP_TASKS = ("任务分割线",)
WAREHOUSE_FULL = "据点仓库已满"
# 这些任务无论打勾几次都显示计数（其余任务只在 >=2 次时显示）
ALWAYS_COUNT = ("秘密派遣",)
# Monitor 噪声行（非业务记录）。focus 输出分两个通道：
#   op=MonitorLog       "[Record] xxx"  ← 纯字符串 focus
#   op=MonitorMarkdown  "xxx"           ← 对象形式 focus，无前缀
# 两者都要收，控制类消息在此过滤。
NOISE = ("截图耗时", "字体", "内存优化", "正在连接", "正在停止", "已放弃",
         "实例切换", "准备执行", "资源路径", "连接状态")
SLOW_SEC = 900  # 单任务超过 15 分钟标记 ⚠️

TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.\d+\]\[\w+\] \[cfg=[^\]]*\]\[inst=([^\]]+)\]\[src=(\w+)\]\[op=(\w+)\] (.*)$")

# pipeline 的 focus 只能是静态字符串，识别到的数值写不进去。
# 想拿到 boss 战绩的确切数字，只能反过来从框架日志的 all_results_ 里捞。
DEBUG_DIR = os.path.join(os.path.dirname(LOG_DIR), "debug")
SCORE_NODE = "boss_战绩破百万"
TS_MAAFW = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
# 允许以逗号开头：OCR 会把首位数字单独切出去认错（1 → T），剩下 ",245,219"
SCORE_TEXT = re.compile(r'"text":"([0-9,]{5,})"')


def read_boss_scores(day):
    """返回 [(时间, 战绩文本)]，按时间排序。日志缺失时返回空表，不影响体检主流程。"""
    out = []
    if not os.path.isdir(DEBUG_DIR):
        return out
    for fn in sorted(os.listdir(DEBUG_DIR)):
        if not (fn.startswith("maafw") and fn.endswith(".log")):
            continue
        p = os.path.join(DEBUG_DIR, fn)
        try:
            if datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y%m%d") < day:
                continue  # 轮转日志早于当天，跳过，省得扫十几 MB
        except OSError:
            continue
        with io.open(p, encoding="utf-8", errors="replace") as f:
            for raw in f:
                if SCORE_NODE not in raw or "all_results_" not in raw:
                    continue
                m = TS_MAAFW.match(raw)
                if not m:
                    continue
                seg = raw.split("all_results_=", 1)[1].split("] [filtered", 1)[0]
                cands = [c for c in SCORE_TEXT.findall(seg)
                         if len(c.replace(",", "")) >= 5]
                if cands:
                    out.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"),
                                max(cands, key=len)))
    out.sort()
    return out


def parse(path):
    lines = []
    with io.open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            m = TS_RE.match(raw.rstrip("\n"))
            if m:
                lines.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"),
                              m.group(2), m.group(3), m.group(4), m.group(5)))
    return lines


def is_queue_start(l):
    # 队列启动的可靠锚点：每次执行都有 Worker 的"准备执行任务队列"。
    # UI 的"用户操作：启动任务"只在手动点击时出现（重试/自动启动没有），
    # 只认它会让体检锚在旧的那次运行上。
    return l[3] == "ExecuteTaskQueue" and "准备执行任务队列" in l[4]


def last_run(lines):
    starts = [i for i, l in enumerate(lines) if is_queue_start(l)]
    if not starts:
        starts = [i for i, l in enumerate(lines) if l[3] == "StartTask" and "启动任务" in l[4]]
    if not starts:
        return None
    i = starts[-1]
    inst = lines[i][1]
    return i, inst


def analyze(lines, start_idx, inst):
    tasks = []  # [name, start_ts, end_ts, records]
    finished = False
    for ts, li, src, op, msg in lines[start_idx + 1:]:
        if li != inst:
            continue
        # 队列被中途放弃时不会有结束标记，靠下一次启动兜住，避免串到后面那次运行
        if is_queue_start((ts, li, src, op, msg)):
            break
        if src != "Monitor":
            continue
        if msg.startswith("开始任务："):
            if tasks:
                tasks[-1][2] = ts
            tasks.append([msg[5:].strip(), ts, None, []])
        # 队列结束标记是 MFA 自己打的 "任务已全部完成！"；
        # 而每段末尾 日常收尾 的 focus "日常任务已全部完成" 含同样子串，
        # 用 startswith 区分，否则多账号队列只会解析出第一段。
        elif msg.strip().startswith("任务已全部完成"):
            if tasks:
                tasks[-1][2] = ts
            finished = True
            break
        else:
            rec = msg
            if rec.startswith("[Record]"):
                rec = rec[len("[Record]"):].strip()
            if tasks and rec and not any(n in rec for n in NOISE):
                tasks[-1][3].append(rec)
    return tasks, finished


def judge(name, records):
    """返回 (状态, 原因, 标记命中次数)。次数按单个任务统计，账号段天然分开。"""
    if any(s in name for s in SKIP_TASKS):
        return "➖", "分割线", 0
    if "据点收菜" in name:
        for rec in reversed(records):
            if MARKERS["据点收菜"] in rec:
                break
            if WAREHOUSE_FULL in rec:
                return "❌", "据点仓库已满，物资未领取", 0
    for key, marker in MARKERS.items():
        if key in name:
            n = sum(1 for r in records if marker in r)
            if n:
                if key == "自动读密讯":
                    topics = sum("读完1个密讯话题" in record for record in records)
                    return "✅", "读完 %d 个话题" % topics if topics else "暂无未读", 1
                return "✅", "", n
            return "❌", "未见完成标记 [%s]" % marker, 0
    # 自定义名称的换号任务只有确认到达主页后才会记录「直接进入游戏」。
    if any("直接进入游戏" in r for r in records):
        return "✅", "", 1
    if "准备进入游戏" in records:
        return "❌", "未确认到达主页", 0
    return "➖", "未配置标记", 0


def account_of(seg_tasks):
    """取段内第一个尝试进入游戏的任务名，通常是换号备注。"""
    for name, _, _, recs in seg_tasks:
        if "准备进入游戏" in recs or any("直接进入游戏" in r for r in recs):
            return name
    return ""


def fmt_dur(a, b):
    if not b:
        return "?"
    s = int((b - a).total_seconds())
    return "%d:%02d" % (s // 60, s % 60)


def main():
    day = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y%m%d")
    path = os.path.join(LOG_DIR, "log-%s.log" % day)
    if not os.path.exists(path):
        print("找不到日志:", path)
        return 1
    lines = parse(path)
    run = last_run(lines)
    if not run:
        print("日志里没有找到启动记录")
        return 1
    idx, inst = run
    tasks, finished = analyze(lines, idx, inst)

    # 按分割线切成账号段，每段独立统计
    segments = [[]]
    for t in tasks:
        if any(s in t[0] for s in SKIP_TASKS):
            segments.append([])
        else:
            segments[-1].append(t)
    real = [t for seg in segments for t in seg]

    out = []
    out.append("=" * 62)
    out.append("跑后体检  日志=%s  实例=%s  账号段=%d  任务数=%d  队列%s" % (
        os.path.basename(path), inst, len(segments), len(real),
        "已完成" if finished else "未见结束标记"))
    out.append("-" * 62)
    scores = read_boss_scores(day) if any("活动boss" in t[0] for t in real) else []
    full = []
    bad = 0
    for seg_no, seg in enumerate(segments, 1):
        if seg_no > 1:
            acc = account_of(seg)
            out.append("--- 第 %d 段%s ---" % (seg_no, "：" + acc if acc else ""))
        for name, ts0, ts1, recs in seg:
            st, why, hits = judge(name, recs)
            if WAREHOUSE_FULL in why:
                full.append(account_of(seg) or "第 %d 段" % seg_no)
            dur = fmt_dur(ts0, ts1)
            slow = ts1 and (ts1 - ts0).total_seconds() > SLOW_SEC
            line = "%s %-5s %s  %s" % (st, dur, ts0.strftime("%H:%M:%S"), name)
            # 多次触发的任务显示打勾数（派遣始终显示，便于核对各号派了几单）
            if st == "✅" and (hits >= 2 or any(k in name for k in ALWAYS_COUNT)):
                line += "  ✔×%d" % hits
            if "活动boss" in name:
                # 破没破以 pipeline 的判定为准（它数的是逗号，不受首位漏识别影响），
                # 这里的数字只是把 maafw.log 里的原始识别文本带出来参考
                verdict = ""
                for r in recs:
                    if "战绩破百万" in r:
                        verdict = "🎯破百万"
                        break
                    if "战绩未破百万" in r:
                        verdict = "未破百万"
                        break
                got = [s for t, s in scores if ts0 <= t <= (ts1 or ts0)]
                num = ""
                if got:
                    raw = got[-1]
                    # 以逗号开头 = 首位数字没被识别出来，用 ? 占位提示
                    num = ("?" + raw.lstrip(",")) if raw.startswith(",") else raw
                line += "  战绩=%s" % (" ".join(x for x in (num, verdict) if x) or "未读到")
            if why and st == "❌":
                line += "  <- " + why
            elif why and "自动读密讯" in name:
                line += "  " + why
            waits = sum("服务器维护中" in r for r in recs)
            if waits:
                line += f"  服务器维护等待×{waits}"
            if slow:
                line += "  ⚠️耗时>15min"
            if st == "❌" or slow:
                bad += 1
                for r in recs[-3:]:
                    if WAREHOUSE_FULL in r and WAREHOUSE_FULL in why:
                        continue
                    line += "\n      记录: " + r
            out.append(line)
    out.append("-" * 62)
    out.append("异常 %d 项（❌缺标记 / ⚠️超时）；➖ 为未配置标记的任务" % bad)
    if full:
        out.append("⚠️ %s 的据点仓库已满，物资未领取。请腾出空间后重新收菜。" %
                   "、".join(dict.fromkeys(full)))
    text = "\n".join(out)
    print(text)
    with io.open(os.path.join(LOG_DIR, "check_report.txt"), "a", encoding="utf-8") as f:
        f.write("\n[生成于 %s]\n%s\n" % (datetime.now().strftime("%F %T"), text))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
