"""Print "<family> <arch> <head>" for the selected model in selection.json ("classical - -" for a classical winner)."""

import json
import sys

sel = json.load(open(sys.argv[1], encoding="utf-8"))["selected"]
if sel["family"] == "deep_learning":
    arch, head = sel["candidate"].split(":", 1)[1].split("/")
    print("deep_learning", arch, head)
else:
    print(sel["family"], "-", "-")
