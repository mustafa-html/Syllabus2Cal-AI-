from __future__ import annotations
import argparse, json, os
from dataclasses import dataclass
from typing import List, Tuple
from rapidfuzz import fuzz
from syllabus2cal.pipeline import extract_text_from_pdf, extract_events, Event
from syllabus2cal.llm import LLMConfig

@dataclass
class GoldEvent:
    title: str
    date: str
    type: str

def load_gold(path: str) -> List[GoldEvent]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [GoldEvent(title=e["title"], date=e["date"], type=e.get("type","deadline")) for e in data.get("events", [])]

def match_events(pred: List[Event], gold: List[GoldEvent]) -> Tuple[int,int,int,int,int]:
    used = set()
    tp=0; fp=0; correct_dates=0
    for p in pred:
        best_j = None
        best = 0
        for j,g in enumerate(gold):
            if j in used or p.date != g.date:
                continue
            score = fuzz.ratio(p.title.lower(), g.title.lower())
            if score > best:
                best = score; best_j = j
        if best_j is not None and best >= 85:
            tp += 1
            used.add(best_j)
            correct_dates += 1
        else:
            fp += 1
    fn = len(gold) - len(used)
    return tp, fp, fn, correct_dates, len(pred)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples_dir", required=True)
    ap.add_argument("--gold_dir", required=True)
    args = ap.parse_args()

    cfg = LLMConfig.from_env()
    pdfs = [p for p in os.listdir(args.samples_dir) if p.lower().endswith(".pdf")]
    if not pdfs:
        print("No PDFs found in samples_dir.")
        return

    agg = {"tp":0,"fp":0,"fn":0,"correct_dates":0,"pred":0,"gold":0}

    for pdf in pdfs:
        stem = os.path.splitext(pdf)[0]
        gold_path = os.path.join(args.gold_dir, stem + ".json")
        if not os.path.exists(gold_path):
            print(f"Skipping {pdf}: missing gold {stem}.json")
            continue

        text = extract_text_from_pdf(os.path.join(args.samples_dir, pdf))
        pred = extract_events(text, cfg)
        gold = load_gold(gold_path)

        tp, fp, fn, cd, np = match_events(pred, gold)
        agg["tp"] += tp; agg["fp"] += fp; agg["fn"] += fn
        agg["correct_dates"] += cd
        agg["pred"] += np; agg["gold"] += len(gold)

        halluc = (fp / np) if np else 0.0
        miss = (fn / len(gold)) if gold else 0.0
        print(f"\n{pdf}")
        print(f"  Pred: {np} | Gold: {len(gold)}")
        print(f"  TP={tp} FP={fp} FN={fn}")
        print(f"  Hallucination rate: {halluc:.2%}")
        print(f"  Miss rate: {miss:.2%}")

    tp=agg["tp"]; fp=agg["fp"]; fn=agg["fn"]
    prec = tp/(tp+fp) if (tp+fp) else 0.0
    rec = tp/(tp+fn) if (tp+fn) else 0.0
    f1 = (2*prec*rec/(prec+rec)) if (prec+rec) else 0.0
    date_acc = agg["correct_dates"]/agg["gold"] if agg["gold"] else 0.0

    print("\n=== Aggregate ===")
    print(f"Gold events: {agg['gold']} | Pred events: {agg['pred']}")
    print(f"Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f}")
    print(f"Date accuracy (for matched events): {date_acc:.3f}")

if __name__ == '__main__':
    main()
