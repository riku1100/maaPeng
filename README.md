<div align="center">

# MaaPeng

基于全新架构的 **《夜幕之下》** 日常 / 肝活小助手。图像技术 + 模拟控制，解放双手！

由 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 强力驱动！

流程结构改自 [MaaLYSK](https://github.com/Witty36/MaaLYSK)（恋与深空助手），感谢原作者。

</div>

## 功能一览

| 分类 | 功能 |
|------|------|
| 启动 | 启动游戏、主页面切换账号 |
| 日常 | 体力领取、好友体力、商城每日礼包与每周赠礼、据点收菜 |
| 战斗 | 金钱时代 / 经验书 / 码头生意 / 家族遗迹 / 欲望酒会（扫荡 1-9 次或至体力耗尽） |
| 简报 | 巡夜简报（自动处理战斗、据点、角色房间等事件） |
| 周常 | 可选兑换每周契约之刃、罪恶博弈、周常收尾、周常分享（需消耗 1 次抽卡） |
| 领取 | 累计签到金砖、日常收尾、周常收尾、纪行领取（每日 + 每周任务一键领取） |
| 特色 | 秘密派遣、自动读密讯、兑换码、邮箱领取、体力药消耗、主页面互动 |
| 活动 | 五星通行证、林间寻礼抽奖（五连）；限时活动关卡扫荡和活动 BOSS 入口暂时关闭 |

## 免责条款

- 请不要去任何平台的《夜幕之下》官方账号下面宣传 MaaPeng！
- 本资源按"现状"提供，不附带任何形式的明示或暗示担保。使用者需自行承担所有风险。
- 本资源为独立组件，其 MIT 许可证不传染，也不受与之集成的其他软件许可证的影响。

## 使用说明

1. 从 [Releases](https://github.com/riku1100/maaPeng/releases) 下载 `MaaPeng-vX.X.X-win-x64.zip` 并解压（不要下载 Source code）
2. 运行 `MaaYMZX.exe`（首次运行报缺少运行库时，先双击 `DependencySetup_依赖库安装_win.bat`）
3. 连接 MuMu 模拟器 12，分辨率设置见下方警告
4. 选择预设或自行勾选任务，点击开始

> [!WARNING]
> 模拟器要求：**MuMu 模拟器 12**，分辨率必须为 **1920×1080、280 DPI（平板版）**，其他设置可能导致识别错乱！

## 金羊毛 · 首都港区自动连跑

这是独立小组件，不在 MaaPeng 的任务列表中。Windows x64 发布包已自带运行环境。

1. 打开一个 MuMu 12 实例，进入首都港区活动大厅或队伍预览页。先停止其他自动化任务。
2. 双击解压目录里的「首都港区-自动连跑.bat」。默认消耗门票连跑 3 局，最后停在折算页。运行中不要切换画面。
3. 要自选局数，在解压目录打开 PowerShell，运行 `.\首都港区-自动连跑.bat --rounds 6`。用 `--rounds all` 会消耗开始时显示的全部门票。
4. 用 `--check` 只检查连接和截图。多开时需加 `--serial 127.0.0.1:端口号` 指定实例。找不到 MuMu 时用 `--adb "实际路径\adb.exe"` 指定 MuMu 自带的 ADB。
5. 识别失败时查看金羊毛目录下的 debug 记录。截图可能含 UID，分享前请遮挡。

从源码运行时需要 Python 3，先运行 `python -m pip install -r tools/port-requirements.txt`，再使用同名批处理。源码版记录位于项目根目录的 debug 文件夹。

## 联系方式

- 小红书：小陆66C02CA5
- B站：[space.bilibili.com/2879402](https://space.bilibili.com/2879402)

## 鸣谢

- [MaaFramework](https://github.com/MaaXYZ/MaaFramework) — 基于图像识别的自动化黑盒测试框架
- [MFAAvalonia](https://github.com/SweetSmellFox/MFAAvalonia) — 基于 Avalonia UI 的 MaaFramework 通用 GUI
- [MaaLYSK](https://github.com/Witty36/MaaLYSK) — 恋与深空助手，本项目的流程结构基础
