import re
import csv
import argparse
from typing import Dict, List, Optional

EXTRACT_RULES = {
    "max_concurrency": (r"Maximum request concurrency:\s+(\d+\.?\d*)", False),
    "num_prompts": (r"Successful requests:\s+(\d+\.?\d*)", False),
    "req_tp": (r"Request throughput \(req/s\):\s+(\d+\.?\d*)", False),
    "out_tok_tp": (r"Output token throughput \(tok/s\):\s+(\d+\.?\d*)", False),
    "mean_ttft": (r"Mean TTFT \(ms\):\s+(\d+\.?\d*)", False),
    "median_ttft": (r"Median TTFT \(ms\):\s+(\d+\.?\d*)", False),
    "p99_ttft": (r"P99 TTFT \(ms\):\s+(\d+\.?\d*)", False),
    "mean_tpot": (r"Mean TPOT \(ms\):\s+(\d+\.?\d*)", False),
    "median_tpot": (r"Median TPOT \(ms\):\s+(\d+\.?\d*)", False),
    "p99_tpot": (r"P99 TPOT \(ms\):\s+(\d+\.?\d*)", False),
    "mean_itl": (r"Mean ITL \(ms\):\s+(\d+\.?\d*)", False),
    "p99_itl": (r"P99 ITL \(ms\):\s+(\d+\.?\d*)", False),
    "real_concurrency": (r"Peak concurrent requests:\s+(\d+\.?\d*)", False),
    "duration": (r"Benchmark duration \(s\):\s+(\d+\.?\d*)", False),
    "total_input_tokens": (r"Total input tokens:\s+(\d+\.?\d*)", False),
    "total_output_tokens": (r"Total generated tokens:\s+(\d+\.?\d*)", False),
}

DERIVED_FIELDS = [
    "in_tok_tp",  # total_input_tokens / duration
    "mean_e2e"    # mean_ttft + (mean_tpot * (total_output_tokens/num_prompts))
]

def extract_benchmark_block(log_content: str) -> List[str]:
    block_pattern = re.compile(
        r"============ Serving Benchmark Result ============\n(.*?)\n==================================================",
        re.DOTALL
    )
    blocks = block_pattern.findall(log_content)
    return blocks

def parse_block(block: str) -> Optional[Dict[str, float]]:
    result = {}

    for field, (pattern, _) in EXTRACT_RULES.items():
        match = re.search(pattern, block)
        if match:
            try:
                result[field] = float(match.group(1))
            except ValueError:
                result[field] = 0.0
        else:
            result[field] = 0.0
    
    if result["duration"] > 0:
        result["in_tok_tp"] = result["total_input_tokens"] / result["duration"]
    else:
        result["in_tok_tp"] = 0.0

    if result["num_prompts"] > 0:
        avg_output_tokens_per_req = result["total_output_tokens"] / result["num_prompts"]
        result["mean_e2e"] = result["mean_ttft"] + (result["mean_tpot"] * avg_output_tokens_per_req)
    else:
        result["mean_e2e"] = 0.0

    if result["num_prompts"] == 0 or result["duration"] == 0:
        return None
    
    return result

def extract_from_log(log_file: str) -> List[Dict[str, float]]:
    with open(log_file, "r", encoding="utf-8") as f:
        log_content = f.read()

    blocks = extract_benchmark_block(log_content)
    if not blocks:
        print(f"Cannot find block in {log_file}")
        return []

    parsed_results = []
    for i, block in enumerate(blocks):
        parsed = parse_block(block)
        if parsed:
            parsed["block_index"] = i + 1
            parsed_results.append(parsed)
        else:
            print(f"Parse {i+1} block failed")
    
    return parsed_results

def save_to_csv(results: List[Dict[str, float]], output_file: str):
    if not results:
        print("Warning: nothing saved")
        return

    headers = [
        "max_concurrency", "num_prompts", "req_tp", "in_tok_tp", "out_tok_tp",
        "mean_ttft", "median_ttft", "p99_ttft", "mean_tpot", "median_tpot",
        "p99_tpot", "mean_itl", "p99_itl", "mean_e2e", "real_concurrency",
        "duration", "total_input_tokens", "total_output_tokens", "block_index"
    ]
    
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for res in results:
            row = {k: round(res.get(k, 0.0), 2) for k in headers}
            writer.writerow(row)
    
    print(f"Saved to ：{output_file}")

def main():
    parser = argparse.ArgumentParser(description="vLLM bench serve extract")
    parser.add_argument("--log-file", type=str, required=True, help="vLLM bench result file name")
    parser.add_argument("--output-csv", type=str, default="vllm_bench_metrics.csv", help="output name")
    args = parser.parse_args()

    results = extract_from_log(args.log_file)
    save_to_csv(results, args.output_csv)

    print(f"\nDone！Found {len(results)} results")
    if results:
        print("Preview：")
        first = results[0]
        print(f"  concurrency：{first['max_concurrency']} | output：{first['out_tok_tp']:.2f} tok/s")
        print(f"  mean TTFT：{first['mean_ttft']:.2f} ms | mean e2e：{first['mean_e2e']:.2f} ms")

if __name__ == "__main__":
    main()