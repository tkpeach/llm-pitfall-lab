"""在候选开发集上运行固定的零样本贪心生成与正式评分。"""
import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from process import run, require_success

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = ROOT / "runs/models/qwen35-4b-text-4bit"
BUILD = ROOT / "runs/build"
WORKER = BUILD / "tools/numerical_validation/qwen35/lab_qwen35_interpret"
DATA = ROOT / "fixtures/order-evaluation/v1"
PROMPT = (
    "从单条订单抽取信息，仅输出 JSON 对象。键必须恰好为 order_id、product、quantity、"
    "unit_price_minor、currency、delivery_date。缺失值填 null，商品名和订单号保留原文，"
    "数量为整数，明确单价换算为分，币种仅限明确的 CNY 或 USD，绝对日期用 YYYY-MM-DD。"
    "不从总价推算单价，不推测相对日期。订单原文：\n"
)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    if not directory.is_relative_to(ROOT / "runs"):
        raise ValueError("output must be under runs")
    directory.mkdir(parents=True, exist_ok=False)
    gold = DATA / "dev.json"
    tokenizer = AutoTokenizer.from_pretrained(ARTIFACT, local_files_only=True)
    files = [gold, DATA / "annotations.json", ARTIFACT / "artifact.json", ARTIFACT / "tokenizer.json",
             ARTIFACT / "chat_template.jinja", WORKER, BUILD / "pitfall-lab"]
    write(directory / "config.json", dict(prompt=PROMPT, enable_thinking=False, decoding="greedy",
          limit=128, stop_ids=[248044, 248046], review="candidate dev",
          sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    predictions = []
    for i, row in enumerate(json.loads(gold.read_text())):
        prompt = tokenizer.apply_chat_template([dict(role="user", content=PROMPT + row["input"])],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        request = directory / f"request-{i}.json"
        write(request, dict(tokens=tokens, candidates=[], generate=128, observed=False))
        result = run([str(WORKER), str(ROOT), str(ARTIFACT), str(request)], timeout=180)
        require_success(result, row["id"])
        response = json.loads(result.stdout)
        write(directory / f"response-{i}.json", response)
        ids = response["generated"]
        if response["stop"] == "eos":
            ids = ids[:-1]
        output = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        predictions.append(dict(id=row["id"], output=output))
    pred = directory / "predictions.json"
    write(pred, predictions)
    result = run([str(BUILD / "pitfall-lab"), "evaluate", "--gold", str(gold),
                  "--predictions", str(pred)])
    require_success(result, "evaluate dev")
    report = json.loads(result.stdout)
    groups = {r["id"]: r["group_id"] for r in json.loads((DATA / "annotations.json").read_text())
              if r["split"] == "dev"}
    per_group = {}
    for sample in report["samples"]:
        per_group.setdefault(groups[sample["id"]], {})[sample["id"]] = sample["exact"]
    report["order_groups"] = per_group
    write(directory / "report.json", report)
    print(directory, report["exact"])


if __name__ == "__main__":
    main()
