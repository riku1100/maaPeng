"""Run consecutive Capital Port expeditions, keeping the final conversion screen visible."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import cv2

from port_expedition import PortRun


TOOLS = Path(__file__).resolve().parent
DEBUG = TOOLS.parent / "debug"

def resolve_device(adb, serial):
    if not adb:
        script = ('[Console]::OutputEncoding=[Text.Encoding]::UTF8; '
                  'Get-Process -Name MuMuNxMain -ErrorAction SilentlyContinue | '
                  'Select-Object -ExpandProperty Path -Unique')
        powershell = Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
        paths = subprocess.run([str(powershell), '-NoProfile', '-NonInteractive', '-Command', script],
                               capture_output=True, timeout=10).stdout.decode('utf-8-sig').splitlines()
        if len(paths) != 1:
            raise RuntimeError('请先打开 MuMu 12，或用 --adb 指定模拟器自带的 adb.exe 路径。')
        adb = str(Path(paths[0]).with_name('adb.exe'))
    if not serial:
        manager = Path(adb).with_name('MuMuManager.exe')
        info = json.loads(subprocess.check_output([str(manager),'info','--vmindex','all'],timeout=10))
        ports = [v['adb_port'] for v in info.values() if v.get('is_android_started')
                 and v.get('adb_port') and v.get('adb_host_ip') in ('127.0.0.1','localhost')]
        if len(ports) != 1:
            raise RuntimeError('请只开启一个 MuMu 实例，或用 --serial 指定目标实例的 ADB 地址。')
        serial = f'127.0.0.1:{ports[0]}'
    subprocess.run([adb, 'connect', serial], check=True, timeout=10)
    return adb, serial


def save_image(path, frame):
    cv2.imencode(".png", frame)[1].tofile(str(path))


def outcome(run, frame):
    for key in ("extraction_success", "extraction_failed"):
        if run.match(frame, key, (780, 320, 360, 120)):
            return key
    return None


def page(run, frame):
    # The extraction header remains visible on the conversion page.
    if run.match(frame, "conversion_title", (638, 490, 637, 82)):
        return "value"
    if run.match(frame, "team_bag_preview", (42, 515, 280, 87)):
        if "开始行动" in run.read_label(frame, (1590, 938, 217, 81)):
            return "preview"
    if run.match(frame, "expedition_lobby", (1300, 162, 470, 331)):
        return "lobby"
    result = outcome(run, frame)
    if result:
        return result
    if ("开始探寻" in run.read_label(frame, (765, 891, 360, 85))
            and "请选择本次委托" in run.read_label(frame, (735, 220, 416, 86))):
        return "commission"


def wait_page(run, expected):
    for _ in range(12):
        frame = run.frame()
        kind = page(run, frame)
        if kind in expected:
            return kind, frame
        time.sleep(.5)
    raise RuntimeError("未能确认当前页面，请查看停止截图。")


def enter_preview(run, allowed):
    kind, frame = wait_page(run, allowed)
    if kind == "value":
        run.input("tap", 950, 990)
        kind, frame = wait_page(run, {"lobby"})
    if kind == "lobby":
        run.input("tap", 921, 864)
        kind, frame = wait_page(run, {"preview"})
    return kind, frame


def available_tickets(run, frame):
    for _ in range(3):
        label = run.read_label(frame, (1650, 22, 165, 85))
        match = re.search(r"(\d+)\s*[/／]\s*(\d+)", label)
        if match and int(match[1]) <= int(match[2]) and int(match[2]) > 0:
            return int(match[1])
        time.sleep(.4)
        _, frame = wait_page(run, {"preview"})
    raise RuntimeError("队伍页门票数量未读清。")


def play_round(run, folder):
    adb, _, serial = run.adb
    worker = ([sys.executable, "--worker"] if getattr(sys, "frozen", False) else
              [sys.executable, "-X", "utf8", "-u", str(TOOLS / "port_expedition.py")])
    command = [*worker,
               "--adb", adb, "--serial", serial, "--auto", "--start",
               "--site-samples", str(folder / "sites")]
    with (folder / "run.log").open("x", encoding="utf-8") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode


def read_settlement(run, folder):
    recognized = {"extraction_success", "extraction_failed", "value"}
    for step in range(5):
        kind, frame = wait_page(run, recognized)
        result = outcome(run, frame)
        if not result:
            raise RuntimeError("无法确认撤离结果。")
        if kind == "value":
            for _ in range(4):
                raw = run.read_label(frame, (865, 590, 220, 108))
                amount = raw.strip().replace(",", "").replace("，", "")
                if re.fullmatch(r"[0-9]+", amount):
                    save_image(folder / "value.png", frame)
                    return result, int(amount)
                time.sleep(.5)
                _, frame = wait_page(run, {"value"})
            raise RuntimeError("折算金额未读清，已停在金额页。")
        # Only advance item and treasure pages. An unrecognized value header
        # must not cause the balance to be dismissed before it is recorded.
        rows, _ = run.ocr(frame)
        words = "".join(text for _, text, _ in rows or [])
        if not any(label in words for label in ("带出物资", "获得珍宝", "带走以下物品")):
            time.sleep(.6)
            continue
        save_image(folder / f"result_{step + 1}.png", frame)
        run.input("tap", 950, 990)
        time.sleep(1.5)
    raise RuntimeError("结算翻页后仍未确认折算金额。")


def final_commission(log):
    if log.exists():
        for line in reversed(log.read_text(encoding="utf-8").splitlines()):
            match = re.fullmatch(r"Commission (?:kept|switched) (.+) (\d+)", line)
            if match:
                return match[1]
            if line.startswith(("Commission switch unverified", "Commission switch still unverified",
                                "Commission: no verified eligible offer")):
                break
    return None


def save_report(out, report):
    temporary = out / "summary.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out / "summary.json")


def run_batch(run, out, rounds, play=play_round):
    out.mkdir(parents=True, exist_ok=False)
    report = {"requested": rounds, "status": "running", "rounds": [], "total_value": 0}
    save_report(out, report)
    print(f"本次记录保存在 {out}", flush=True)
    try:
        number = 1
        while rounds == "all" or number <= rounds:
            allowed = {"preview", "lobby", "value", "commission"} if number == 1 else {"value"}
            kind, frame = enter_preview(run, allowed)
            ticket_info = "接续已打开的委托页"
            if kind == "commission":
                if rounds == "all":
                    raise RuntimeError("委托页看不到剩余门票。请从活动大厅或队伍预览页开始耗尽门票。")
            else:
                tickets = available_tickets(run, frame)
                if rounds == "all":
                    # Freeze the budget at the first verified preview, even if tickets refill mid-run.
                    rounds = tickets
                    report["requested"] = rounds
                    save_report(out, report)
                    if not rounds:
                        save_image(out / "no_tickets.png", frame)
                        print("门票已用尽，本次无需开局。", flush=True)
                        break
                needed = rounds - number + 1
                if tickets < needed:
                    raise RuntimeError(f"剩余 {tickets} 张门票，本次还需 {needed} 张。")
                ticket_info = f"门票 {tickets} 张"
            folder = out / f"{number:02d}"
            folder.mkdir()
            save_image(folder / "start.png", frame)
            print(f"第 {number}/{rounds} 局开始，{ticket_info}。", flush=True)
            started = time.time()
            code = play(run, folder)
            for key in ("inventory", "commission"):
                source = DEBUG / f"port_last_{key}.png"
                if source.exists() and source.stat().st_mtime >= started:
                    shutil.copyfile(source, folder / f"{key}.png")
            try:
                result, amount = read_settlement(run, folder)
            except RuntimeError as error:
                if code:
                    raise RuntimeError(f"单局脚本中断（{code}），未确认结算。请查看 {folder / 'run.log'}") from error
                raise
            commission = final_commission(folder / "run.log")
            report["rounds"].append({"round": number, "outcome": result, "value": amount,
                                     "eligible_commission_at_exit": commission, "runner_exit_code": code})
            report["total_value"] += amount
            save_report(out, report)
            label = "撤离成功" if result == "extraction_success" else "撤离失败"
            print(f"第 {number}/{rounds} 局{label}，带出 {amount:,}，累计 {report['total_value']:,}。", flush=True)
            number += 1
        report["status"] = "complete"
        save_report(out, report)
        return report
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="stopped", error=str(error) or "已手动中止")
        save_report(out, report)
        try:
            save_image(out / "stopped.png", run.frame())
        except Exception as capture_error:
            print(f"停止截图失败：{capture_error}", file=sys.stderr)
        raise


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", choices=("3", "6", "all"), default="3",
                        help="跑 3 局、6 局，或用完开始时队伍页显示的全部门票。")
    parser.add_argument("--serial")
    parser.add_argument("--adb")
    parser.add_argument("--check", action="store_true", help="只检查连接、截图和识别，不操作游戏")
    args = parser.parse_args()
    try:
        args.adb, args.serial = resolve_device(args.adb, args.serial)
        print(f"当前设备 {args.serial}", flush=True)
        if args.check:
            run = PortRun(args.adb, args.serial)
            frame = run.frame()
            print(f"截图 {frame.shape[1]}×{frame.shape[0]}，页面 {page(run, frame) or '非活动入口'}")
            return
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"设备检查失败：{error}\n")
    DEBUG.mkdir(exist_ok=True)
    device = re.sub(r"[^a-zA-Z0-9_-]", "_", args.serial)
    with (DEBUG / f"port_batch_{device}.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.exit(1, "这个模拟器已经有连跑脚本在运行。\n")
        out = DEBUG / datetime.now().strftime("port_batch_%Y%m%d_%H%M%S_%f")
        try:
            rounds = args.rounds if args.rounds == "all" else int(args.rounds)
            run_batch(PortRun(args.adb, args.serial), out, rounds)
        except (RuntimeError, OSError) as error:
            parser.exit(1, f"连跑已停止：{error}\n")


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(encoding="utf-8", line_buffering=True)
    if sys.argv[1:2] == ["--worker"]:
        from port_expedition import main as single_round
        del sys.argv[1]
        single_round()
    else:
        main()
