"""Count spoken words per speaker in video_script.md (ignores [SHOW]/[DO]/[PAUSE] cues)."""
import re, sys, os
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video_script.md")
text = open(path, encoding="utf-8").read().split("## Speaking balance")[0]
counts = {"JORDAN": 0, "JACQUELINE": 0}
for m in re.finditer(r"\*\*(JORDAN|JACQUELINE):\*\*\s*(.+)", text):
    line = re.sub(r"\[[^\]]*\]", "", m.group(2))
    counts[m.group(1)] += len(re.findall(r"[A-Za-z0-9'’\-]+", line))
total = sum(counts.values())
for k, v in counts.items():
    print(f"{k:11s} {v:5d} words  {v/total:5.1%}  ~{v/140:4.1f} min at 140 wpm")
print(f"TOTAL       {total:5d} words  ~{total/140:4.1f} min at 140 wpm (plus ~10 s pause and demo click time)")
