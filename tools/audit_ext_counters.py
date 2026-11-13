#!/usr/bin/env python3
"""外部臂「配置指纹」审计：把 slumbot 结果行里的开关计数器变成可复核的验收口径。

背景（2026-11-13，R62 事故）：`r62_chain.sh` 把多个 CLI 开关塞进标量 `$cfg`，
zsh 默认不分词 → 整串成为一个 argv，`argDouble/argInt` 精确匹配失败 → 开关全关。
程序**不报错、不告警、1,500 手照常打完**，唯一痕迹是结果行里
「翻前弃 3bet/4bet」「河牌诈唬压尺寸」等计数器全为 0。9,000 手数据因此作废。

本工具事后批量复核所有链条日志，回答两个问题：
  1. 历史臂（R43/R45/R55/R56/R61…）的开关是否真的触发过 → 账本结论是否可信；
  2. 有没有别的链条也出现「应触发却全 0」的静默失效。

用法：
  python3 tools/audit_ext_counters.py                       # 扫 ~/models 下所有链条日志
  python3 tools/audit_ext_counters.py FILE [FILE ...]        # 指定日志
  python3 tools/audit_ext_counters.py --require "翻前弃 3bet/4bet,河牌诈唬压尺寸" FILE...
      # 任一键在所有段里全 0 → 打印告警并以退出码 1 结束（可用于链条自动验收）

口径：结果行形如
  slumbot 结果: 1500/1500 手完成（中止 0，错误 0，…，翻前弃 3bet/4bet 65，…）
逐段提取「名称 数字」对，忽略非计数器字段。
"""
import argparse
import glob
import os
import re
import sys

HOME = os.path.expanduser("~/models")
# 注意：计数器名里本身含数字（"翻前弃 3bet/4bet"、"BB 加宽 3-bet"），
# 不能用「名称\s+数字」直接 findall（会把名称里的 3 当成值）。
# 改为先按「，」切段，再取每段**末尾**的整数。
TAIL_INT = re.compile(r"^(.*?)\s+(\d+)\s*$")
DEFAULT_KEYS = [
    "翻前弃 3bet/4bet", "河牌诈唬压尺寸", "BB 加宽 3-bet",
    "SB 开牌压尺寸", "翻牌改过牌", "rangeEq 决策",
]


def parse(path):
    """返回 [(计数器名, 值), ...] 的逐段列表。"""
    segs = []
    with open(path, errors="ignore") as fh:
        for line in fh:
            if "slumbot 结果:" not in line:
                continue
            body = line.split("（", 1)[-1].split("）", 1)[0]
            d = {}
            for part in body.split("，"):
                m = TAIL_INT.match(part.strip())
                if m:
                    d[m.group(1).strip()] = int(m.group(2))
            segs.append(d)
    return segs


def main():
    ap = argparse.ArgumentParser(description="外部链条开关计数器审计")
    ap.add_argument("files", nargs="*", help="日志路径（默认扫 ~/models）")
    ap.add_argument("--require", default="",
                    help="逗号分隔的计数器名；任一键全 0 则判失败")
    ap.add_argument("--all-keys", action="store_true", help="打印所有计数器（默认只打印关键几项）")
    a = ap.parse_args()

    files = a.files
    if not files:
        pats = ["*chain*.log", "r62*.log", "*12k*.log"]
        files = sorted({p for pat in pats for p in glob.glob(os.path.join(HOME, pat))})
    require = [k.strip() for k in a.require.split(",") if k.strip()]

    bad = []
    print(f"扫描 {len(files)} 个日志文件  要求非零: {require or '(无)'}")
    print("-" * 96)
    for p in files:
        try:
            segs = parse(p)
        except OSError as e:
            print(f"  [跳过] {os.path.basename(p)}: {e}")
            continue
        if not segs:
            continue
        keys = sorted({k for s in segs for k in s})
        if a.all_keys:
            shown = keys
        else:
            shown = sorted(set([k for k in DEFAULT_KEYS if k in keys]) | set(require))
        print(f"{os.path.basename(p):<44s} 段数={len(segs):>3d}")
        for k in shown:
            vals = [s.get(k, 0) for s in segs]
            if k in require and sum(vals) == 0:
                flag = "  <== 要求项全 0（配置失效）"
            elif sum(vals) == 0:
                flag = "  (该臂未启用此开关)"
            else:
                flag = ""
            print(f"    {k:<24s} 合计 {sum(vals):>6d}  逐段 {min(vals)}~{max(vals)}{flag}")
        for k in require:
            vals = [s.get(k, 0) for s in segs]
            if sum(vals) == 0:
                bad.append((os.path.basename(p), k))
                print(f"    !! 要求项「{k}」在所有 {len(segs)} 段均为 0")
    print("-" * 96)
    if bad:
        print(f"发现 {len(bad)} 处可疑静默失效：")
        for f, k in bad:
            print(f"  {f}: {k}")
        sys.exit(1)
    print("审计通过：要求项均有触发。" if require else "审计完成（未指定 --require）。")


if __name__ == "__main__":
    main()
