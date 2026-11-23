#!/bin/bash
# 汇总 supervisor 跑过的所有轮次：rc、吞吐、异常、证据。
# 用法：bash experiments/rl/overnight_summary.sh [日志根目录]
ROOT="${1:-$HOME/mini-AlphaStar/log}"
cd "$ROOT" || exit 1

echo "==================== sup_index ===================="
[ -f sup_index.txt ] && tail -40 sup_index.txt || echo "（无 sup_index.txt）"

echo
echo "==================== 每轮明细 ===================="
printf "%-34s %-7s %-7s %-9s %-7s %-6s %s\n" 目录 rc 墙钟 稳态吞吐 平均batch stall Traceback
for d in $(ls -d soak_* 2>/dev/null | sort); do
    [ -d "$d" ] || continue
    rc=$(grep -oE "rc=[0-9-]+" "$d/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)
    wall=$(grep -oE "wall=[0-9]+" "$d/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)
    line=$(grep -h "\[async\]" "$d/run.log" 2>/dev/null | tail -1)
    tp=$(echo "$line" | grep -oE "稳态 [0-9]+ step/s" | grep -oE "[0-9]+" | head -1)
    ba=$(echo "$line" | grep -oE "平均 batch [0-9.]+" | grep -oE "[0-9.]+" | head -1)
    st=$(grep -c "\[stall\]" "$d/run.log" 2>/dev/null)
    tb=$(grep -c "Traceback" "$d/run.log" 2>/dev/null)
    printf "%-34s %-7s %-7s %-9s %-7s %-6s %s\n" \
        "$d" "${rc:-?}" "${wall:-?}" "${tp:-?}" "${ba:-?}" "${st:-0}" "${tb:-0}"
done

echo
echo "==================== 证据目录 ===================="
ls -d soak_*/ext_evidence 2>/dev/null || echo "（无外部证据：说明没有复发，或进程内看门狗已处理）"

echo
echo "==================== 异常汇总 ===================="
echo "有 Traceback 的轮次：$(grep -l "Traceback" soak_*/run.log 2>/dev/null | wc -l)"
echo "有 [stall] 的轮次：  $(grep -l "\[stall\]" soak_*/run.log 2>/dev/null | wc -l)"
echo "有 [spawn] 告警的轮次：$(grep -l "\[spawn\]" soak_*/run.log 2>/dev/null | wc -l)"
