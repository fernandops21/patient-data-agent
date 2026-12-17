"""Show what people asked the deployed app, what it answered and their thumbs up/down (from s3://<bucket>/logs/).

Usage: python scripts/read_logs.py [--full]   (--full prints whole answers instead of the first 120 characters)
"""
import sys

from patient_data_agent.storage import read_logs

if __name__ == "__main__":
    width = None if "--full" in sys.argv else 120
    for r in read_logs():
        when = f"{r['time'][:16].replace('T', ' ')} UTC  session {r['session']}"
        if r["type"] == "answer":
            tools = ", ".join(t["tool"] for t in r["tools"]) or "no tool"
            print(f"\n{when}\n  Q: {r['question']}\n  A: {r['answer'][:width]}\n  tools: {tools}")
        else:
            print(f"{when}  turn {r['turn']}: {'thumbs up' if r['thumbs_up'] else 'thumbs DOWN'}")
