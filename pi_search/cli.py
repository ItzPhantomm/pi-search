"""
cli.py — Command-line interface for pi-SEARCH.

Commands:
    query        Ask a natural-language question and print all 8 required outputs
    extract      Extract arbitrary-position hex digits of pi in O(1) memory via BBP/Bellard
    encode       Encode text using E(X) = HEX(COMPRESS(X))
    decode       Decode hex sequence using R(X) = DECODE(H)
    locate       Stream pi_16 and find P(X) = min {n : pi_16[n:n+L] = E(X)} in O(L) memory
    investigate  Run empirical benchmarks across pi generators, O(L) matchers, codecs & substrate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Optional, Sequence

from .benchmarks import (
    benchmark_bbp_arbitrary_jumps,
    benchmark_codecs,
    benchmark_generators,
    benchmark_matchers,
)
from .codec import decode, encode, inspect_decode
from .display import (
    format_auto_train_cycle,
    format_live_epoch,
    format_query_result,
    format_training_report,
)
from .engine import PiSearchEngine, PiSearchResult
from .matchers import stream_find_first
from .neural_weights import DEFAULT_WEIGHTS_PATH, run_auto_train, run_training
from .pi_engine import extract_hex, has_native_accel, stream_hex, verify_pi_slice


def _result_to_dict(res: PiSearchResult) -> dict:
    return {
        "question": res.question,
        "interpreted_intent": {
            "tuple": res.structured_query.as_tuple_str(),
            "intent": res.structured_query.intent,
            "entity": res.structured_query.entity,
            "context": res.structured_query.context,
            "output": res.structured_query.output,
        },
        "retrieved_candidates": {
            "entity_anchor_position": res.entity_first_pos,
            "supported": [
                {
                    "subject": cv.candidate.subject,
                    "relation": cv.candidate.relation,
                    "object": cv.candidate.obj,
                    "object_label": cv.candidate.obj_label,
                    "position": cv.candidate.position,
                    "channel": cv.candidate.channel,
                    "operator": cv.candidate.operator,
                    "raw_pi_hex": cv.candidate.raw_pi_hex,
                    "derived_hex": cv.candidate.derived_hex,
                    "bbp_verified": cv.candidate.bbp_verified,
                }
                for cv in res.supported_candidates
            ],
            "contradicted_sample": [
                {
                    "relation": cv.candidate.relation,
                    "object": cv.candidate.obj,
                    "position": cv.candidate.position,
                    "evidence": cv.evidence,
                }
                for cv in res.contradicted_sample
            ],
            "substrate_stats": vars(res.substrate_stats),
        },
        "decoded_answer": {
            "success": res.success,
            "text": res.decoded_answer,
            "codec": res.codec_name,
            "encoded_hex": res.encoded_answer_hex,
            "roundtrip_verified": res.roundtrip_verified,
            "compositional_chunks": [vars(c) for c in res.compositional_chunks],
        },
        "verification_evidence": res.verification_evidence,
        "confidence": vars(res.confidence) if res.confidence else None,
        "retrieval_positions": {
            "primary_position": res.primary_pi_position,
            "entity_anchor_position": res.entity_first_pos,
            "summary": res.pi_positions_summary,
        },
        "performance": {
            "elapsed_ms": round(res.elapsed_ms, 2),
            "peak_python_bytes": res.peak_python_bytes,
            "rss_delta_kb": res.rss_delta_kb,
            "process_max_rss_kb": res.process_max_rss_kb,
            "memory_complexity_note": res.memory_complexity_note,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="pi-search", description="Low-memory pi_16 search engine")
    sub = parser.add_subparsers(dest="command", required=True)

    # query
    p_q = sub.add_parser("query", help="Answer a natural-language question via pi_16 substrate")
    p_q.add_argument("question", help="Natural-language question")
    p_q.add_argument("--backend", default="chudnovsky", choices=["chudnovsky", "bbp", "bellard", "spigot"])
    p_q.add_argument("--codec", default="subword", choices=["subword", "compact6", "zlib", "deflate_raw", "utf8"])
    p_q.add_argument("--max-digits", type=int, default=200_000)
    p_q.add_argument("--channels", type=int, default=48)
    p_q.add_argument("--online", action="store_true", help="Always consult live Wikipedia verification")
    p_q.add_argument("--offline", action="store_true", help="Disable online fallback verification completely")
    p_q.add_argument("--color", default="auto", choices=["auto", "always", "never"], help="Terminal color mode")
    p_q.add_argument("--profile-memory", action="store_true", help="Enable exact Python tracemalloc heap profiling")
    p_q.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_q.add_argument("-v", "--verbose", action="store_true")

    # extract
    p_e = sub.add_parser("extract", help="Arbitrary-position O(1)-memory hex extraction from pi_16")
    p_e.add_argument("position", type=int, help="1-based fractional hex digit position")
    p_e.add_argument("--length", type=int, default=16, help="Number of hex digits to extract")
    p_e.add_argument("--algo", default="bellard", choices=["bellard", "bbp"])

    # encode / decode
    p_enc = sub.add_parser("encode", help="Encode text via E(X) = HEX(COMPRESS(X))")
    p_enc.add_argument("text")
    p_enc.add_argument("--codec", default="zlib", choices=["zlib", "deflate_raw", "subword", "compact6", "utf8"])

    p_dec = sub.add_parser("decode", help="Decode hex sequence via R(X) = DECODE(H)")
    p_dec.add_argument("hex_str")
    p_dec.add_argument("--codec", default="zlib", choices=["zlib", "deflate_raw", "subword", "compact6", "utf8"])

    # locate
    p_loc = sub.add_parser("locate", help="Find first occurrence P(X) of hex pattern in streaming pi_16")
    p_loc.add_argument("pattern", help="Hex pattern (or text if --text is set)")
    p_loc.add_argument("--text", action="store_true", help="Encode input string using --codec first")
    p_loc.add_argument("--codec", default="utf8", choices=["utf8", "compact6", "subword", "zlib", "deflate_raw"])
    p_loc.add_argument("--algo", default="kmp", choices=["kmp", "rabin-karp", "bmh", "aho-corasick"])
    p_loc.add_argument("--backend", default="chudnovsky", choices=["chudnovsky", "bbp", "bellard", "spigot"])
    p_loc.add_argument("--max-digits", type=int, default=200_000)

    # investigate
    p_inv = sub.add_parser("investigate", help="Run empirical benchmarks across pi algorithms, matchers & codecs")
    p_inv.add_argument("--digits", type=int, default=50_000)

    # train
    p_tr = sub.add_parser("train", help="Manually train the ~150K neural weights on KB, replay buffer & Wikipedia")
    p_tr.add_argument("--topics", nargs="*", default=[], help="Wikipedia topics to extract & train on")
    p_tr.add_argument("--epochs", type=int, default=35)
    p_tr.add_argument("--lr", type=float, default=0.008)
    p_tr.add_argument("--no-wiki", action="store_true", help="Train strictly offline on KB + replay buffer")
    p_tr.add_argument("--weights-path", default=str(DEFAULT_WEIGHTS_PATH))
    p_tr.add_argument("--color", default="auto", choices=["auto", "always", "never"], help="Terminal color mode")
    p_tr.add_argument("--quiet", action="store_true", help="Suppress live per-epoch progress")
    p_tr.add_argument("--json", action="store_true", help="Emit structured JSON output")

    # auto-train
    p_at = sub.add_parser(
        "auto-train",
        help="Continuously train across rotating topics and detected loopholes with live output probes",
    )
    p_at.add_argument("--cycles", type=int, default=0, help="Number of cycles to run (0 = continuous until Ctrl+C)")
    p_at.add_argument("--epochs", type=int, default=18, help="Epochs per cycle")
    p_at.add_argument("--topics-per-cycle", type=int, default=2, help="Fresh topics per cycle")
    p_at.add_argument("--topics", nargs="*", default=[], help="Optional seed topic list")
    p_at.add_argument("--interval", type=float, default=0.5, help="Pause in seconds between cycles")
    p_at.add_argument("--no-wiki", action="store_true", help="Run strictly offline on KB + replay buffer")
    p_at.add_argument("--weights-path", default=str(DEFAULT_WEIGHTS_PATH))
    p_at.add_argument("--color", default="auto", choices=["auto", "always", "never"], help="Terminal color mode")
    p_at.add_argument("--quiet", action="store_true", help="Suppress live per-epoch progress")
    p_at.add_argument("--json", action="store_true", help="Emit structured JSON per cycle")

    args = parser.parse_args(argv)

    if args.command == "query":
        online_mode = "off" if args.offline else ("on" if args.online else "auto")
        eng = PiSearchEngine(
            backend=args.backend,
            codec_name=args.codec,
            max_digits=args.max_digits,
            num_channels=args.channels,
            online_mode=online_mode,
            profile_memory=args.profile_memory,
            record_experience=True,
        )
        res = eng.query(args.question)
        if args.json:
            print(json.dumps(_result_to_dict(res), indent=2))
        else:
            print(format_query_result(res, verbose=args.verbose, color_mode=args.color))
        return 0 if res.success else 1

    if args.command == "extract":
        t0 = time.perf_counter()
        hx = extract_hex(args.position, args.length, algo=args.algo)
        dt = (time.perf_counter() - t0) * 1000.0
        print(
            json.dumps(
                {
                    "position_1based": args.position,
                    "length": args.length,
                    "algorithm": args.algo,
                    "native_c_accel": has_native_accel(),
                    "hex": hx,
                    "elapsed_ms": round(dt, 2),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "encode":
        hx = encode(args.text, codec=args.codec)
        print(json.dumps({"codec": args.codec, "hex": hx, "hex_len": len(hx)}, indent=2))
        return 0

    if args.command == "decode":
        res = inspect_decode(args.hex_str, codec=args.codec)
        print(json.dumps(vars(res), indent=2))
        return 0 if res.valid else 1

    if args.command == "locate":
        pattern = encode(args.pattern, codec=args.codec) if args.text else args.pattern.lower()
        tracemalloc.start()
        t0 = time.perf_counter()
        stream = stream_hex(args.max_digits, backend=args.backend, chunk_size=4096)
        pos, st = stream_find_first(stream, pattern, algorithm=args.algo)
        dt = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        bbp_ok = verify_pi_slice(pos, pattern, algo="bellard") if pos is not None else False
        print(
            json.dumps(
                {
                    "pattern": pattern,
                    "pattern_len_L": len(pattern),
                    "expected_distance_16_pow_L": 16 ** len(pattern),
                    "first_occurrence_P": pos,
                    "bbp_verified": bbp_ok,
                    "matcher": vars(st),
                    "elapsed_ms": round(dt, 2),
                    "peak_python_bytes": peak,
                },
                indent=2,
            )
        )
        return 0 if pos is not None else 1

    if args.command == "investigate":
        print("=== 1. Arbitrary-Position O(1)-Memory Extraction (BBP vs Bellard) ===")
        for row in benchmark_bbp_arbitrary_jumps():
            print(row)
        print("\n=== 2. Streaming pi_16 Generators ===")
        for row in benchmark_generators(digits_bbp=4096, digits_fast=args.digits):
            print(row)
        print("\n=== 3. Incremental O(L) Pattern Matchers ===")
        for row in benchmark_matchers(stream_digits=args.digits):
            print(row)
        print("\n=== 4. Reversible Codecs & 16^L Feasibility ===")
        for row in benchmark_codecs():
            print(row)
        return 0

    if args.command == "train":
        live_cb = None
        if not args.json and not args.quiet:
            print(
                f"Training on topics: {', '.join(args.topics) if args.topics else 'Offline KB + Replay'} "
                f"({args.epochs} epochs)...",
                flush=True,
            )

            def _on_ep(ep: int, loss: float, acc: float) -> None:
                if ep == 1 or ep == args.epochs or ep % max(1, args.epochs // 5) == 0:
                    print(format_live_epoch(ep, args.epochs, loss, acc, color_mode=args.color), flush=True)

            live_cb = _on_ep

        rep = run_training(
            topics=args.topics,
            epochs=args.epochs,
            lr=args.lr,
            use_wiki=not args.no_wiki,
            weights_path=Path(args.weights_path),
            on_epoch=live_cb,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "total_params": rep.total_params,
                        "samples_used": rep.samples_used,
                        "positives": rep.positives,
                        "negatives": rep.negatives,
                        "epochs": rep.epochs,
                        "initial_loss": round(rep.initial_loss, 4),
                        "final_loss": round(rep.final_loss, 4),
                        "initial_acc": round(rep.initial_acc, 4),
                        "final_acc": round(rep.final_acc, 4),
                        "train_compute_ms": round(rep.train_compute_ms, 2),
                        "native_c_accel": rep.native_c_accel,
                        "wiki_topics_fetched": rep.wiki_topics_fetched,
                        "elapsed_ms": round(rep.elapsed_ms, 2),
                        "weights_path": rep.weights_path,
                    },
                    indent=2,
                )
            )
        else:
            print(format_training_report(rep, color_mode=args.color))
        return 0

    if args.command == "auto-train":
        live_cb = None
        if not args.json and not args.quiet:
            print("Starting continuous π-SEARCH auto-trainer (Ctrl+C to stop)...", flush=True)

            def _on_at_ep(ep: int, loss: float, acc: float) -> None:
                if ep == 1 or ep == args.epochs or ep % max(1, args.epochs // 3) == 0:
                    print(format_live_epoch(ep, args.epochs, loss, acc, color_mode=args.color), flush=True)

            live_cb = _on_at_ep

        def _on_cycle(cycle, batch_topics, loopholes, rep, probes) -> None:
            if args.json:
                print(
                    json.dumps(
                        {
                            "cycle": cycle,
                            "topics": batch_topics,
                            "loopholes": loopholes,
                            "final_loss": round(rep.final_loss, 4),
                            "final_acc": round(rep.final_acc, 4),
                            "probes": [
                                {
                                    "topic": p.topic,
                                    "neural_text": p.neural_text,
                                    "sanity_false_p": round(p.false_check[3], 4),
                                }
                                for p in probes
                            ],
                        }
                    ),
                    flush=True,
                )
            else:
                print(
                    format_auto_train_cycle(
                        cycle, batch_topics, loopholes, rep, probes, color_mode=args.color
                    ),
                    flush=True,
                )

        run_auto_train(
            cycles=args.cycles,
            epochs_per_cycle=args.epochs,
            topics_per_cycle=args.topics_per_cycle,
            use_wiki=not args.no_wiki,
            seed_topics=args.topics,
            interval_sec=args.interval,
            weights_path=Path(args.weights_path),
            on_epoch=live_cb,
            on_cycle=_on_cycle,
        )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
