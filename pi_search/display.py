"""
display.py — Clean, minimal default UI and detailed (-v) technical trace for pi-SEARCH.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import textwrap
from typing import List, Optional

from .engine import PiSearchResult
from .neural_weights import AutoTrainProbe, TrainingReport


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class Theme:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _w(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._w("1", text)

    def dim(self, text: str) -> str:
        return self._w("2", text)

    def cyan(self, text: str) -> str:
        return self._w("36", text)

    def bold_cyan(self, text: str) -> str:
        return self._w("1;36", text)

    def blue(self, text: str) -> str:
        return self._w("34", text)

    def magenta(self, text: str) -> str:
        return self._w("35", text)

    def bold_green(self, text: str) -> str:
        return self._w("1;32", text)

    def green(self, text: str) -> str:
        return self._w("32", text)

    def bold_yellow(self, text: str) -> str:
        return self._w("1;33", text)

    def yellow(self, text: str) -> str:
        return self._w("33", text)

    def bold_red(self, text: str) -> str:
        return self._w("1;31", text)

    def red(self, text: str) -> str:
        return self._w("31", text)

    def white(self, text: str) -> str:
        return self._w("97", text)


def should_use_color(mode: str = "auto") -> bool:
    if mode == "always":
        return True
    if mode == "never" or os.environ.get("NO_COLOR"):
        return False
    return bool(sys.stdout.isatty())


def _vis_len(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


def _bar(value: float, width: int = 20, theme: Optional[Theme] = None, color_fn=None) -> str:
    v = max(0.0, min(1.0, value))
    filled = int(round(v * width))
    full_str = "█" * filled
    empty_str = "░" * (width - filled)
    if theme and theme.enabled:
        c = color_fn or theme.cyan
        return f"{c(full_str)}{theme.dim(empty_str)}"
    return f"{full_str}{empty_str}"


def _wrap_colored(text: str, width: int, color_fn) -> List[str]:
    wrapped = textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=False) or [""]
    return [color_fn(seg) for seg in wrapped]


def _box_section(title: str, body_lines: List[str], width: int, theme: Theme, border_fn=None) -> List[str]:
    bf = border_fn or theme.cyan
    inner = width - 4
    title_clean = f" {title} "
    dashes = max(2, width - 3 - len(title_clean))
    out = [bf("╭─") + theme.bold(title_clean) + bf("─" * dashes + "╮")]
    for raw_line in body_lines:
        plain = _ANSI_RE.sub("", raw_line)
        if len(plain) <= inner:
            pad = " " * (inner - len(plain))
            out.append(bf("│ ") + raw_line + pad + bf(" │"))
        else:
            for sub in textwrap.wrap(plain, width=inner, break_long_words=True, break_on_hyphens=False) or [""]:
                pad = " " * (inner - len(sub))
                out.append(bf("│ ") + sub + pad + bf(" │"))
    out.append(bf("╰" + "─" * (width - 2) + "╯"))
    return out


def _verified_corner_label(res: PiSearchResult) -> str:
    if not res.success:
        return " UNVERIFIED · π-ONLY "
    src = res.verification_source_type
    if "Wikipedia" in src:
        return " VERIFIED AGAINST: Wikipedia "
    if "Offline" in src:
        return " VERIFIED AGAINST: Offline KB "
    return f" VERIFIED AGAINST: {src} "


def _format_minimal(res: PiSearchResult, width: int, t: Theme) -> str:
    inner = width - 4
    conf = res.confidence
    corner_txt = _verified_corner_label(res)
    if res.success:
        badge = t.bold_green(corner_txt)
        border = t.green
        c_fn = t.bold_green
    else:
        badge = t.bold_yellow(corner_txt)
        border = t.yellow
        c_fn = t.bold_yellow

    body: List[str] = []
    # Question + Answer
    body.extend(_wrap_colored(f"Q: {res.question}", inner, t.dim))
    body.append("")

    if res.success:
        body.extend(_wrap_colored(res.decoded_answer, inner, t.bold_green))
    elif res.pi_hypothesis_answer:
        body.extend(_wrap_colored(f"π-Decoded: {res.pi_hypothesis_answer}", inner, t.bold_yellow))
        body.extend(
            _wrap_colored(
                "Unverified π₁₆ multi-witness hypothesis (V=0.00 · no external verification).",
                inner,
                t.dim,
            )
        )
    else:
        body.extend(_wrap_colored(res.decoded_answer, inner, t.bold_red))

    body.append(t.dim("─" * min(inner, 64)))

    if res.raw_pi_writing:
        body.extend(_wrap_colored(f"Raw π₁₆   : \"{res.raw_pi_writing}\"", inner, t.magenta))
    if res.api_vocab_hits:
        api_preview = ", ".join(f"'{a.text}'@{a.position:,}" for a in res.api_vocab_hits[:4])
        body.extend(_wrap_colored(f"API Vocab : {api_preview} (0 B disk)", inner, t.blue))

    if conf is not None:
        meter = _bar(conf.score / 100.0, width=16, theme=t, color_fn=c_fn)
        body.append(
            f"{t.bold('Confidence:')} {c_fn(f'{conf.score:5.1f}/100')}  [{meter}]  {c_fn(conf.interpretation)}"
        )

    top_cands = [cv.candidate for cv in (res.supported_candidates or res.pi_hypothesis_candidates)]
    if top_cands:
        c0 = top_cands[0]
        if c0.witnesses:
            w_str = ", ".join(f"@{w.position:,}" for w in c0.witnesses[:3])
            body.extend(
                _wrap_colored(
                    f"π₁₆ Proof : {len(c0.witnesses)} witnesses ({w_str}) · {c0.occurrence_count}x (z={c0.z_score:+.2f})",
                    inner,
                    t.cyan,
                )
            )
    elif res.primary_pi_position:
        body.append(t.cyan(f"π₁₆ Anchor: pos={res.primary_pi_position:,} (Bellard O(1) verified)"))

    src = res.verification_source_type if res.success else "None (pure π₁₆ mathematical decoding)"
    body.extend(_wrap_colored(f"Source    : {src}", inner, t.dim))
    body.extend(
        _wrap_colored(
            f"Runtime   : {res.elapsed_ms / 1000.0:.2f}s · {res.process_max_rss_kb / 1024.0:.1f} MB RSS · "
            f"{res.substrate_stats.digits_scanned:,} digits × {res.substrate_stats.channels_evaluated}ch",
            inner,
            t.dim,
        )
    )

    title_str = " π-SEARCH "
    dashes = max(2, width - 4 - len(title_str) - _vis_len(badge))
    header = border("╭─") + t.bold_cyan(title_str) + border("─" * dashes) + badge + border("─╮")
    lines = [header]
    for raw_line in body:
        plain = _ANSI_RE.sub("", raw_line)
        if len(plain) <= inner:
            lines.append(border("│ ") + raw_line + (" " * (inner - len(plain))) + border(" │"))
        else:
            for sub in textwrap.wrap(plain, width=inner, break_long_words=True, break_on_hyphens=False) or [""]:
                lines.append(border("│ ") + sub + (" " * (inner - len(sub))) + border(" │"))
    lines.append(border("╰" + "─" * (width - 2) + "╯"))

    # Dedicated Brain Weights card
    if res.neural_rankings or res.neural_generated_text:
        nn_lines: List[str] = []
        if res.neural_generated_text:
            nn_lines.extend(_wrap_colored(f"Neural Text: \"{res.neural_generated_text}\"", inner, t.bold_cyan))
        lbl_w = max(28, min(44, inner - 24))
        for item in res.neural_rankings[:3]:
            icon = t.green("✓") if item.status == "SUPPORTED" else (t.yellow("~") if item.status == "HYPOTHESIS" else t.red("✗"))
            p_bar = _bar(item.neural_prob, width=10, theme=t, color_fn=t.cyan if item.neural_prob >= 0.5 else t.red)
            lbl = f"{icon} ({item.relation} -> {item.obj_label})"
            if len(lbl) > lbl_w:
                lbl = lbl[: lbl_w - 3] + "..."
            nn_lines.append(f"{lbl:<{lbl_w}} [{p_bar}] p={item.neural_prob:.3f}")
        nn_lines.append(
            t.dim(
                f"Plasticity: {res.neural_plastic_params:,} plastic params · "
                f"adaptations={res.neural_plastic_adaptations} · last_Δ={res.neural_plastic_delta:.4f}"
            )
        )
        sec_title = f"Brain ({res.neural_slow_params:,} slow + {res.neural_plastic_params:,} plastic)"
        lines.extend(_box_section(sec_title, nn_lines, width, t, t.magenta))

    return "\n".join(lines)


def format_query_result(res: PiSearchResult, verbose: bool = False, color_mode: str = "auto") -> str:
    term_cols = shutil.get_terminal_size((88, 24)).columns
    width = max(68, min(96, term_cols))
    t = Theme(should_use_color(color_mode))

    if not verbose:
        return _format_minimal(res, width, t)

    inner = width - 4
    lines: List[str] = []

    # Banner with right-corner "VERIFIED AGAINST: ..." badge
    corner_txt = _verified_corner_label(res)
    status_badge = (
        t.bold_green(corner_txt) if res.success else t.bold_yellow(corner_txt)
    )
    banner_title = f" π-SEARCH · {res.structured_query.as_tuple_str()} "
    if len(banner_title) + _vis_len(status_badge) > inner:
        banner_title = banner_title[: max(10, inner - _vis_len(status_badge) - 1)] + " "
    lines.append(t.bold_cyan("╭" + "─" * (width - 2) + "╮"))
    pad_b = max(1, inner - len(banner_title) - _vis_len(status_badge))
    lines.append(
        t.bold_cyan("│ ")
        + t.bold(banner_title)
        + (" " * pad_b)
        + status_badge
        + t.bold_cyan(" │")
    )
    lines.append(t.bold_cyan("╰" + "─" * (width - 2) + "╯"))

    # 1 & 2: Query & Intent
    q_lines: List[str] = []
    q_wrapped = textwrap.wrap(res.question, width=max(20, inner - 14)) or [""]
    q_lines.append(f"{t.bold('1. Question :')} {t.white(q_wrapped[0])}")
    for cont in q_wrapped[1:]:
        q_lines.append(f"{' ' * 14}{t.white(cont)}")
    q_lines.append(f"{t.bold('2. Intent   :')} {t.cyan(res.structured_query.as_tuple_str())}")
    lines.extend(_box_section("Query Decomposition", q_lines, width, t, t.blue))

    # 4: Answer Highlight Box
    ans_lines: List[str] = []
    if res.success:
        ans_lines.extend(_wrap_colored(res.decoded_answer, inner, t.bold_green))
        ans_lines.append("")
        codec_meta = (
            f"Codec: {res.codec_name} | Hex len: {len(res.encoded_answer_hex)} | "
            f"Chunks in π₁₆: {len(res.compositional_chunks)} | Roundtrip: {res.roundtrip_verified}"
        )
        ans_lines.extend(_wrap_colored(codec_meta, inner, t.dim))
        if res.compositional_chunks:
            preview = ", ".join(f"{c.chunk_hex}@{c.position}" for c in res.compositional_chunks[:8])
            if len(res.compositional_chunks) > 8:
                preview += f", ... (+{len(res.compositional_chunks) - 8} more)"
            ans_lines.extend(_wrap_colored(f"Chunks: {preview}", inner, t.dim))
        lines.extend(_box_section("4. Decoded Answer", ans_lines, width, t, t.green))
    else:
        ans_lines.extend(_wrap_colored(res.decoded_answer, inner, t.bold_yellow))
        if res.pi_hypothesis_answer:
            ans_lines.append("")
            ans_lines.extend(
                _wrap_colored(
                    f"Codec: {res.codec_name} | Hex len: {len(res.encoded_answer_hex)} | "
                    f"Roundtrip: {res.roundtrip_verified} | Note: Unverified (V=0.00)",
                    inner,
                    t.dim,
                )
            )
        lines.extend(_box_section("4. Decoded Answer (Unverified π-Only)", ans_lines, width, t, t.yellow))

    # 3 & 7: π₁₆ Substrate Discovery & Coordinates (with 3 witnesses per fact)
    st = res.substrate_stats
    sub_lines: List[str] = []
    sub_lines.extend(
        _wrap_colored(
            f"Scanned {st.digits_scanned:,} hex digits × {st.channels_evaluated} channels "
            f"({st.effective_trials:,} operator trials)",
            inner,
            t.white,
        )
    )
    sub_lines.extend(
        _wrap_colored(
            f"Anchors: {st.anchor_hits:,} | Checksum-valid: {st.checksum_passed:,} | "
            f"Unique triples: {st.unique_triples_discovered:,}",
            inner,
            t.dim,
        )
    )
    if res.supported_candidates:
        sub_lines.append("")
        sub_lines.append(t.bold_green("Verified π₁₆-Discovered Relationships (multi-witness):"))
        for cv in res.supported_candidates:
            c = cv.candidate
            line_txt = (
                f"  ✓ ({c.subject}, {c.relation}, {c.obj_label}) · {c.occurrence_count}x in π₁₆ (z={c.z_score:+.2f})"
            )
            sub_lines.extend(_wrap_colored(line_txt, inner, t.green))
            for idx_w, w in enumerate(c.witnesses[:3], 1):
                sub_lines.extend(
                    _wrap_colored(
                        f"      W{idx_w}: pos={w.position:,} [{w.channel}/{w.operator}] raw_π={w.raw_pi_hex} BBP={w.bbp_verified}",
                        inner,
                        t.dim,
                    )
                )

    if res.pi_hypothesis_candidates:
        sub_lines.append("")
        sub_lines.append(t.bold_yellow("Top π₁₆ Multi-Witness Consensus (Unverified Hypothesis):"))
        for cv in res.pi_hypothesis_candidates:
            c = cv.candidate
            line_txt = (
                f"  ~ ({c.subject}, {c.relation}, {c.obj_label}) · {c.occurrence_count}x in π₁₆ (z={c.z_score:+.2f})"
            )
            sub_lines.extend(_wrap_colored(line_txt, inner, t.yellow))
            for idx_w, w in enumerate(c.witnesses[:3], 1):
                sub_lines.extend(
                    _wrap_colored(
                        f"      W{idx_w}: pos={w.position:,} [{w.channel}/{w.operator}] raw_π={w.raw_pi_hex} BBP={w.bbp_verified}",
                        inner,
                        t.dim,
                    )
                )

    if res.contradicted_sample:
        sub_lines.append("")
        sub_lines.append(t.bold_red("Rejected π₁₆ Hallucinations (Contradicted):"))
        for cv in res.contradicted_sample[:3]:
            c = cv.candidate
            txt = f"  ✗ ({c.subject}, {c.relation}, {c.obj_label}) @ pos={c.position:,} [{c.channel}/{c.operator}]"
            sub_lines.extend(_wrap_colored(txt, inner, t.red))
            sub_lines.extend(_wrap_colored(f"      ↳ Failed: {cv.evidence}", inner, t.dim))

    if res.unverified_sample:
        sub_lines.append("")
        sub_lines.append(t.bold_yellow("Unverified / Failed π₁₆ Candidates (No Truth Support):"))
        for cv in res.unverified_sample[:3]:
            c = cv.candidate
            txt = f"  ? ({c.subject}, {c.relation}, {c.obj_label}) @ pos={c.position:,} [{c.channel}/{c.operator}]"
            sub_lines.extend(_wrap_colored(txt, inner, t.yellow))
            sub_lines.extend(_wrap_colored(f"      ↳ Failed: {cv.evidence}", inner, t.dim))

    if res.blind_text_discoveries:
        toks = ", ".join(f"'{td.text}'@{td.position}" for td in res.blind_text_discoveries[:8])
        sub_lines.extend(_wrap_colored(f"Blind text atoms in π₁₆: {toks}", inner, t.dim))

    if res.raw_pi_fragments:
        sub_lines.append("")
        sub_lines.append(t.bold_cyan("Raw π₁₆ Stream (ZERO vocabulary / raw digit decoding):"))
        for rf in res.raw_pi_fragments[:4]:
            sub_lines.extend(
                _wrap_colored(
                    f"  • \"{rf.text}\" @ pos={rf.position:,} [raw_π={rf.raw_hex}] BBP={rf.bbp_verified}",
                    inner,
                    t.magenta,
                )
            )

    if res.api_vocab_hits:
        sub_lines.append("")
        srcs = ", ".join(res.api_vocab_sources) if res.api_vocab_sources else "Online API"
        sub_lines.append(t.bold_cyan(f"Zero-Disk Online Vocab Hits in π₁₆ ({srcs}, 0 B disk):"))
        api_str = ", ".join(f"'{a.text}'@{a.position:,}" for a in res.api_vocab_hits[:10])
        sub_lines.extend(_wrap_colored(f"  {api_str}", inner, t.blue))

    sub_lines.append("")
    sub_lines.extend(
        _wrap_colored(
            f"7. Primary π₁₆ Position: {res.primary_pi_position} | Entity Anchor: {res.entity_first_pos}",
            inner,
            t.cyan,
        )
    )
    if res.anchor_context_hex and res.primary_pi_position:
        ctx_start = max(1, res.primary_pi_position - 4)
        sub_lines.extend(
            _wrap_colored(
                f"   π₁₆[{ctx_start}..{ctx_start+15}] = {res.anchor_context_hex} (Bellard O(1) verified)",
                inner,
                t.dim,
            )
        )

    lines.extend(_box_section("3 & 7. π₁₆ Substrate Discovery & Coordinates", sub_lines, width, t, t.cyan))

    # 5 & 6: Independent Verification & Confidence Meter
    ver_lines: List[str] = [
        f"Source Type: {t.bold(res.verification_source_type)}",
    ]
    if res.verification_evidence:
        for ev in res.verification_evidence[:6]:
            ver_lines.extend(_wrap_colored(f"• {ev}", inner, lambda s: s))
    else:
        ver_lines.append(t.yellow("• None (no independent factual evidence available)"))

    if res.online_evidence:
        ver_lines.extend(_wrap_colored(f"Wikipedia: {res.online_evidence[:220]}...", inner, t.dim))

    conf = res.confidence
    if conf is not None:
        ver_lines.append("")
        c_fn = t.bold_green if conf.score >= 75.0 else (t.bold_yellow if conf.score >= 50.0 else t.bold_red)
        main_bar_w = 18 if inner < 74 else 22
        meter = _bar(conf.score / 100.0, width=main_bar_w, theme=t, color_fn=c_fn)
        ver_lines.append(
            f"{t.bold('6. Confidence:')} {c_fn(f'{conf.score:.2f}/100')} [{meter}] {c_fn(conf.interpretation)}"
        )
        sub_bar_w = 18 if inner >= 60 else 12
        ver_lines.append(f"   S Semantic Relevance   [{_bar(conf.S, sub_bar_w, t, t.cyan)}] {conf.S:.2f} (w=0.25)")
        ver_lines.append(f"   R Retrieval Integrity  [{_bar(conf.R, sub_bar_w, t, t.cyan)}] {conf.R:.2f} (w=0.10)")
        ver_lines.append(f"   V Factual Verification [{_bar(conf.V, sub_bar_w, t, c_fn)}] {conf.V:.2f} (w=0.35)")
        ver_lines.append(f"   K Context Consistency  [{_bar(conf.K, sub_bar_w, t, t.cyan)}] {conf.K:.2f} (w=0.15)")
        ver_lines.append(f"   D Decoding Integrity   [{_bar(conf.D, sub_bar_w, t, t.cyan)}] {conf.D:.2f} (w=0.15)")
        if not conf.passed and conf.failure_reason:
            ver_lines.extend(_wrap_colored(f"Guard: {conf.failure_reason}", inner, t.red))

    lines.extend(_box_section("5 & 6. Verification Evidence & Confidence", ver_lines, width, t, t.magenta))

    # Dedicated 700K Brain section
    if res.neural_rankings or res.neural_generated_text:
        nn_lines = [
            f"Brain: {res.neural_params:,} params ({res.neural_slow_params:,} slow + {res.neural_plastic_params:,} talking plastic) | steps={res.neural_train_steps}"
            + (f" | loss={res.neural_last_loss:.4f}" if res.neural_last_loss is not None else "")
        ]
        if res.neural_generated_text:
            nn_lines.extend(_wrap_colored(f"Neural Text: \"{res.neural_generated_text}\"", inner, t.bold_cyan))
        lbl_w = max(26, min(38, inner - 32))
        for item in res.neural_rankings:
            icon = t.green("✓") if item.status == "SUPPORTED" else (t.yellow("~") if item.status == "HYPOTHESIS" else t.red("✗"))
            p_bar = _bar(item.neural_prob, width=10, theme=t, color_fn=t.cyan if item.neural_prob >= 0.5 else t.red)
            lbl = f"{icon} ({item.relation} -> {item.obj_label})"
            if len(lbl) > lbl_w:
                lbl = lbl[: lbl_w - 3] + "..."
            nn_lines.append(f"{lbl:<{lbl_w}} [{p_bar}] p={item.neural_prob:.3f} ({item.status})")
        nn_lines.append(
            t.dim(
                f"Plasticity: {res.neural_plastic_params:,} talking neurons · "
                f"adaptations={res.neural_plastic_adaptations} · last_Δ={res.neural_plastic_delta:.4f}"
            )
        )
        lines.extend(_box_section("700K Neural Brain (Slow + Talking Plastic)", nn_lines, width, t, t.magenta))

    # 8: Epistemic Split & Efficiency Telemetry
    perf_summary = (
        f"Runtime: {res.elapsed_ms:.2f} ms | RSS Δ: {res.rss_delta_kb} KB | "
        f"Max RSS: {res.process_max_rss_kb / 1024.0:.2f} MB"
    )
    if res.peak_python_bytes is not None:
        perf_summary += f" | PyPeak: {res.peak_python_bytes / 1024.0:.1f} KB"
    nn_line = f"Neural Ranker: {res.neural_params:,} params | steps={res.neural_train_steps}"
    if res.neural_last_loss is not None:
        nn_line += f" | loss={res.neural_last_loss:.4f}"
    if res.neural_top_score is not None:
        nn_line += f" | top_p={res.neural_top_score:.3f}"
    perf_lines = [
        *_wrap_colored(perf_summary, inner, t.white),
        *_wrap_colored(nn_line, inner, t.cyan),
        *_wrap_colored(
            f"Entropy: H(π₁₆)={st.shannon_entropy_bits:.4f}b | H(T_Q)={st.transformed_entropy_bits:.4f}b | "
            f"χ²={st.chi_square_uniformity:.2f}",
            inner,
            t.dim,
        ),
        *_wrap_colored(
            "Epistemic Split: π₁₆ generates & addresses candidates; truth is validated ONLY by V.",
            inner,
            t.dim,
        ),
    ]
    lines.extend(_box_section("8. Execution Time, Memory & Epistemic Note", perf_lines, width, t, t.blue))

    return "\n".join(lines)


def _sparkline(values: List[float], width: int = 24) -> str:
    if not values:
        return ""
    blocks = " ▁▂▃▄▅▆▇█"
    # Downsample or stretch to `width`
    if len(values) > width:
        idxs = [int(i * (len(values) - 1) / (width - 1)) for i in range(width)]
        pts = [values[i] for i in idxs]
    else:
        pts = list(values)
    lo, hi = min(pts), max(pts)
    span = hi - lo
    if span < 1e-9:
        return blocks[4] * len(pts)
    return "".join(blocks[1 + int(round(((v - lo) / span) * (len(blocks) - 2)))] for v in pts)


def format_training_report(rep: TrainingReport, color_mode: str = "auto") -> str:
    term_cols = shutil.get_terminal_size((88, 24)).columns
    width = max(68, min(92, term_cols))
    inner = width - 4
    t = Theme(should_use_color(color_mode))

    engine_badge = t.bold_green(" C99 NATIVE ") if rep.native_c_accel else t.bold_yellow(" NUMPY ")
    title = " π-SEARCH · 700K BRAIN TRAINER "
    dashes = max(2, width - 4 - len(title) - _vis_len(engine_badge))
    lines = [t.bold_cyan("╭─") + t.bold(title) + t.bold_cyan("─" * dashes) + engine_badge + t.bold_cyan("─╮")]

    body: List[str] = []
    body.append(
        f"{t.bold('Model      :')} {t.cyan(f'{rep.total_params:,} params')} "
        f"({rep.slow_params:,} slow + {rep.plastic_params:,} plastic, {rep.weights_size_kb:.1f} KB)"
    )
    body.append(
        f"{t.bold('Dataset    :')} {rep.samples_used:,} samples "
        f"({t.green(f'{rep.positives} pos')} / {t.red(f'{rep.negatives} neg')})"
    )
    if rep.wiki_topics_fetched:
        topics_str = ", ".join(rep.wiki_topics_fetched)
        body.extend(_wrap_colored(f"Wiki Topics: {topics_str}", inner, t.blue))

    body.append("")
    # Loss & Accuracy visuals
    spark_w = min(28, max(12, inner - 36))
    loss_spark = _sparkline(rep.epoch_losses, width=spark_w) if rep.epoch_losses else ""
    body.append(
        f"{t.bold('Loss       :')} {t.yellow(f'{rep.initial_loss:.4f}')} ━━▶ "
        f"{t.bold_green(f'{rep.final_loss:.4f}')}   {t.cyan(loss_spark)}"
    )

    acc_bar = _bar(rep.final_acc, width=20, theme=t, color_fn=t.bold_green)
    body.append(
        f"{t.bold('Accuracy   :')} {t.yellow(f'{rep.initial_acc*100:.1f}%')} ━━▶ "
        f"{t.bold_green(f'{rep.final_acc*100:.1f}%')}  [{acc_bar}]"
    )
    if rep.lm_windows > 0:
        ppl_drop = ((rep.lm_before_ppl - rep.lm_after_ppl) / max(1e-6, rep.lm_before_ppl)) * 100.0
        body.append(
            f"{t.bold('English LM :')} ppl {t.yellow(f'{rep.lm_before_ppl:.1f}')} ━━▶ "
            f"{t.bold_green(f'{rep.lm_after_ppl:.1f}')} ({t.green(f'-{ppl_drop:.1f}%')}) · {rep.lm_windows:,} char windows"
        )

    if rep.topic_improvements:
        body.append("")
        body.append(t.bold("Per-Topic Improvement (Before ━━▶ After):"))
        for ti in rep.topic_improvements[:8]:
            delta_acc = (ti.after_acc - ti.before_acc) * 100.0
            sign = "+" if delta_acc >= 0 else ""
            t_lbl = ti.topic[:16]
            body.append(
                f"  • {t_lbl:<16} │ acc {ti.before_acc*100:4.0f}%━━▶{ti.after_acc*100:4.0f}% "
                f"({t.bold_green(f'{sign}{delta_acc:.1f}%')}) │ loss {ti.before_loss:.2f}━━▶{ti.after_loss:.2f}"
            )

    if len(rep.epoch_losses) >= 3:
        body.append("")
        body.append(t.bold("Epoch Trajectory:"))
        picks = sorted({0, len(rep.epoch_losses) // 4, len(rep.epoch_losses) // 2, len(rep.epoch_losses) - 1})
        for ep_i in picks:
            ep_l = rep.epoch_losses[ep_i]
            ep_a = rep.epoch_accs[ep_i]
            ep_bar = _bar(ep_a, width=14, theme=t, color_fn=t.green)
            body.append(
                f"  Epoch {ep_i + 1:>2}/{rep.epochs:<2} │ loss {ep_l:.4f} │ acc [{ep_bar}] {ep_a*100:5.1f}%"
            )

    body.append("")
    eta_txt = t.bold_green("CONVERGED (0 sessions left)") if rep.eta_sessions == 0 else t.yellow(f"~{rep.eta_sessions} sessions until mastery")
    body.append(
        f"{t.bold('Mastery    :')} {t.bold_cyan(f'{rep.mastery_pct:5.1f}%')} · {eta_txt}"
    )
    body.append(
        f"{t.bold('Speed      :')} {t.bold_green(f'{rep.train_compute_ms:.1f} ms')} C backprop "
        f"({rep.elapsed_ms:.1f} ms total w/ dataset & Wiki)"
    )
    body.extend(_wrap_colored(f"Saved      : {rep.weights_path}", inner, t.dim))

    for raw_line in body:
        plain = _ANSI_RE.sub("", raw_line)
        if len(plain) <= inner:
            lines.append(t.bold_cyan("│ ") + raw_line + (" " * (inner - len(plain))) + t.bold_cyan(" │"))
        else:
            for sub in textwrap.wrap(plain, width=inner, break_long_words=True, break_on_hyphens=False) or [""]:
                lines.append(t.bold_cyan("│ ") + sub + (" " * (inner - len(sub))) + t.bold_cyan(" │"))
    lines.append(t.bold_cyan("╰" + "─" * (width - 2) + "╯"))
    return "\n".join(lines)


def format_live_epoch(
    epoch: int,
    total_epochs: int,
    loss: float,
    acc: float,
    color_mode: str = "auto",
) -> str:
    t = Theme(should_use_color(color_mode))
    bar = _bar(acc, width=16, theme=t, color_fn=t.bold_green if acc >= 0.9 else t.yellow)
    return (
        f"  {t.cyan('▸')} Epoch {t.bold(f'{epoch:>2}/{total_epochs:<2}')} "
        f"│ loss {t.yellow(f'{loss:.4f}')} "
        f"│ acc [{bar}] {t.bold_green(f'{acc * 100:5.1f}%')}"
    )


def format_auto_train_cycle(
    cycle: int,
    batch_topics: List[str],
    loopholes: List[str],
    rep: TrainingReport,
    probes: List[AutoTrainProbe],
    color_mode: str = "auto",
) -> str:
    term_cols = shutil.get_terminal_size((88, 24)).columns
    width = max(68, min(92, term_cols))
    inner = width - 4
    t = Theme(should_use_color(color_mode))

    badge = t.bold_green(f" CYCLE {cycle} · LIVE ")
    title = " π-SEARCH · AUTO-TRAINER "
    dashes = max(2, width - 4 - len(title) - _vis_len(badge))
    lines = [t.bold_cyan("╭─") + t.bold(title) + t.bold_cyan("─" * dashes) + badge + t.bold_cyan("─╮")]

    body: List[str] = []
    body.extend(_wrap_colored(f"Topics    : {', '.join(batch_topics)}", inner, t.white))
    if loopholes:
        body.extend(_wrap_colored(f"Loopholes : {', '.join(loopholes)} (targeted)", inner, t.yellow))
    if rep.wiki_topics_fetched:
        body.extend(_wrap_colored(f"Wikipedia : {', '.join(rep.wiki_topics_fetched)} (synced)", inner, t.blue))

    bar = _bar(rep.final_acc, width=18, theme=t, color_fn=t.bold_green)
    body.append(
        f"{t.bold('Metrics   :')} loss {t.yellow(f'{rep.initial_loss:.4f}')} → {t.bold_green(f'{rep.final_loss:.4f}')} "
        f"│ acc [{bar}] {t.bold_green(f'{rep.final_acc * 100:.1f}%')}"
    )
    if rep.lm_windows > 0:
        body.append(
            f"{t.bold('English LM:')} ppl {t.yellow(f'{rep.lm_before_ppl:.1f}')} → {t.bold_green(f'{rep.lm_after_ppl:.1f}')} "
            f"· {rep.train_compute_ms:.0f} ms C99"
        )
    eta_txt = t.bold_green("Mastered (0 left)") if rep.eta_sessions == 0 else t.yellow(f"~{rep.eta_sessions} sessions to full mastery")
    body.append(
        f"{t.bold('Progress  :')} curriculum {t.bold_cyan(f'{rep.mastery_pct:5.1f}%')} · {eta_txt}"
    )

    if probes:
        body.append(t.dim("─" * min(inner, 64)))
        body.append(t.bold("Live Output Probes & Factual Verifier:"))
        for pr in probes:
            v_tag = (
                t.bold_green(f"[{pr.verdict}]")
                if pr.verdict == "VERIFIED"
                else (t.bold_yellow(f"[{pr.verdict}]") if pr.verdict == "PARTIAL" else t.bold_red(f"[{pr.verdict}]"))
            )
            body.extend(_wrap_colored(f"  • {pr.topic}: \"{pr.neural_text}\"", inner, t.cyan))
            body.extend(_wrap_colored(f"    Verifier: {v_tag} {t.dim(pr.verdict_detail)}", inner, lambda s: s))
            _, t_rel, t_obj, p_true = pr.true_check
            _, _, _, p_false = pr.false_check
            t_col = t.green if p_true >= 0.5 else t.yellow
            f_col = t.green if p_false < 0.35 else t.red
            body.extend(
                _wrap_colored(
                    f"    Ranker  : True ({t_rel} → {t_obj}) {t_col(f'p={p_true:.3f}')} │ "
                    f"False (LOCATED_IN → Milky Way) {f_col(f'p={p_false:.3f}')}",
                    inner,
                    lambda s: s,
                )
            )

    for raw_line in body:
        plain = _ANSI_RE.sub("", raw_line)
        if len(plain) <= inner:
            lines.append(t.bold_cyan("│ ") + raw_line + (" " * (inner - len(plain))) + t.bold_cyan(" │"))
        else:
            for sub in textwrap.wrap(plain, width=inner, break_long_words=True, break_on_hyphens=False) or [""]:
                lines.append(t.bold_cyan("│ ") + sub + (" " * (inner - len(sub))) + t.bold_cyan(" │"))
    lines.append(t.bold_cyan("╰" + "─" * (width - 2) + "╯"))
    return "\n".join(lines)
