#!/usr/bin/env python3
"""Concurrency-limited serving benchmark with a TTFT abort guard.

Sends --num-prompts requests with at most --concurrency in flight
(request-rate inf behaviour, matching `vllm bench serve`), records
per-request TTFT / TPOT / ITL, and prints a summary in the same layout
as `vllm bench serve` ("Serving Benchmark Result").

Abort rule: if any request's TTFT exceeds --ttft-abort-ms (default 60s),
all remaining requests are cancelled, the summary is still printed for
completed requests, and a TTFT_EXCEEDED marker is written. Exit code:
0 = all requests completed, 2 = aborted due to TTFT limit.
"""

import argparse
import asyncio
import json
import sys
import time

import aiohttp
import numpy as np

TTFT_ABORTED = False
ABORT_INFO = {}


async def one_request(session, args, sem, in_flight, peak, results, csv_rows):
    global TTFT_ABORTED, ABORT_INFO
    prompt_ids = np.random.randint(0, args.vocab_size, size=args.input_len).tolist()
    payload = {
        "model": args.model,
        "prompt": prompt_ids,
        "max_tokens": args.output_len,
        "ignore_eos": True,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft_ms = None
    token_ts = []
    out_tokens = 0
    status = "completed"
    async with sem:
        if TTFT_ABORTED:
            status = "cancelled_before_start"
            results.append(None)
            csv_rows.append((len(csv_rows), status, 0, 0, 0, 0, 0))
            return
        in_flight[0] += 1
        peak[0] = max(peak[0], in_flight[0])
        try:
            async with session.post(
                f"{args.base_url}/v1/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {body[:300]}")
                async for raw in resp.content:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    delta = choices[0].get("text", "") if choices else ""
                    if delta:
                        now = time.perf_counter()
                        if ttft_ms is None:
                            ttft_ms = (now - t0) * 1000.0
                        token_ts.append(now)
                        out_tokens += 1
                        if TTFT_ABORTED:
                            status = "cancelled_due_to_ttft_abort"
                            raise asyncio.CancelledError()
                        if ttft_ms is not None and ttft_ms > args.ttft_abort_ms:
                            TTFT_ABORTED = True
                            ABORT_INFO = {
                                "ttft_ms": ttft_ms,
                                "threshold_ms": args.ttft_abort_ms,
                                "completed": sum(
                                    1 for r in results if r and r["status"] == "completed"
                                ),
                                "request_index": len(csv_rows),
                            }
                            status = "aborted_first_token_over_threshold"
                            raise asyncio.CancelledError()
        except asyncio.CancelledError:
            if status == "completed":
                status = "cancelled"
        except Exception as e:
            status = f"failed: {e}"
        finally:
            in_flight[0] -= 1
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = latency_ms
    itls = [
        (b - a) * 1000.0 for a, b in zip(token_ts, token_ts[1:])
    ]
    tpot = float(np.mean(itls)) if itls else 0.0
    results.append(
        {
            "ttft": ttft_ms,
            "tpot": tpot,
            "itls": itls,
            "latency": latency_ms,
            "out_tokens": out_tokens,
            "status": status,
        }
    )
    csv_rows.append((len(csv_rows), status, ttft_ms, tpot, latency_ms, out_tokens, args.input_len))


def pct(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q))


def fmt(v):
    return f"{v:.2f}"


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18082")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--num-prompts", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--ttft-abort-ms", type=float, default=60000)
    parser.add_argument("--vocab-size", type=int, default=151000)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    np.random.seed(args.seed)

    sem = asyncio.Semaphore(args.concurrency)
    in_flight = [0]
    peak = [0]
    results = []
    csv_rows = []

    wall0 = time.perf_counter()
    async with aiohttp.ClientSession() as session:
        tasks = [
            asyncio.create_task(
                one_request(session, args, sem, in_flight, peak, results, csv_rows)
            )
            for _ in range(args.num_prompts)
        ]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass
        if TTFT_ABORTED:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    duration = time.perf_counter() - wall0

    ok = [r for r in results if r and r["status"] == "completed"]
    failed = args.num_prompts - len(ok)

    ttfts = [r["ttft"] for r in ok]
    tpots = [r["tpot"] for r in ok]
    itls = [i for r in ok for i in r["itls"]]
    total_out = sum(r["out_tokens"] for r in ok)
    total_in = sum(rw[6] for rw in csv_rows if rw[1] == "completed")

    # peak output throughput: max tokens completed within any 10s window
    peak_tok = 0.0
    win = 10.0
    out_per_req = args.output_len
    comp_events = sorted(r["latency"] / 1000.0 for r in ok)
    if comp_events:
        j = 0
        for i, t in enumerate(comp_events):
            while comp_events[j] <= t - win:
                j += 1
            peak_tok = max(peak_tok, (i - j + 1) * out_per_req / win)

    def lines():
        yield "============ Serving Benchmark Result ============"
        yield f"Successful requests:                     {len(ok)}"
        yield f"Failed requests:                         {failed}"
        yield f"Benchmark duration (s):                  {duration:.2f}"
        yield f"Total input tokens:                      {total_in}"
        yield f"Total generated tokens:                  {total_out}"
        yield f"Request throughput (req/s):              {len(ok) / duration:.2f}"
        yield f"Output token throughput (tok/s):         {total_out / duration:.2f}"
        yield f"Peak output token throughput (tok/s):    {peak_tok:.2f}"
        yield f"Peak concurrent requests:                {float(peak[0]):.2f}"
        yield f"Total token throughput (tok/s):          {(total_in + total_out) / duration:.2f}"
        yield "---------------Time to First Token----------------"
        if ttfts:
            yield f"Mean TTFT (ms):                          {fmt(np.mean(ttfts))}"
            yield f"Median TTFT (ms):                        {fmt(pct(ttfts, 50))}"
            yield f"P99 TTFT (ms):                           {fmt(pct(ttfts, 99))}"
        else:
            yield "Mean TTFT (ms):                          nan"
            yield "Median TTFT (ms):                        nan"
            yield "P99 TTFT (ms):                           nan"
        yield "-----Time per Output Token (excl. 1st token)------"
        if tpots:
            yield f"Mean TPOT (ms):                          {fmt(np.mean(tpots))}"
            yield f"Median TPOT (ms):                        {fmt(pct(tpots, 50))}"
            yield f"P99 TPOT (ms):                           {fmt(pct(tpots, 99))}"
        else:
            yield "Mean TPOT (ms):                          nan"
            yield "Median TPOT (ms):                        nan"
            yield "P99 TPOT (ms):                           nan"
        yield "---------------Inter-token Latency----------------"
        if itls:
            yield f"Mean ITL (ms):                           {fmt(np.mean(itls))}"
            yield f"Median ITL (ms):                         {fmt(pct(itls, 50))}"
            yield f"P99 ITL (ms):                            {fmt(pct(itls, 99))}"
        else:
            yield "Mean ITL (ms):                          nan"
            yield "Median ITL (ms):                        nan"
            yield "P99 ITL (ms):                           nan"
        if TTFT_ABORTED:
            yield (
                f"!!!!!! TTFT_EXCEEDED_{int(args.ttft_abort_ms)}ms: "
                f"request#{ABORT_INFO['request_index']} ttft={ABORT_INFO['ttft_ms']:.0f}ms "
                f"> {ABORT_INFO['threshold_ms']:.0f}ms, "
                f"completed {ABORT_INFO['completed']}/{args.num_prompts}, "
                f"remaining cancelled !!!!!!"
            )
        yield "=================================================="

    out = "\n".join(lines())
    print(out)

    if args.csv:
        with open(args.csv, "w", encoding="utf-8") as f:
            f.write("request_id,status,ttft_ms,tpot_ms,latency_ms,output_tokens,input_tokens\n")
            for row in csv_rows:
                f.write(",".join(str(x) for x in row) + "\n")

    if TTFT_ABORTED:
        print(
            f"TTFT_EXCEEDED_{int(args.ttft_abort_ms)}MS "
            f"ttft={ABORT_INFO['ttft_ms']:.0f} completed={ABORT_INFO['completed']}/{args.num_prompts}",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    asyncio.run(main())
