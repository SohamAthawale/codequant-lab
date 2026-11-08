"""Layer 1 — KLD screening: parse llama-perplexity's KL-divergence report (format from b12144 perplexity.cpp)."""
import pytest

from harness.kld import kld_args, parse_kld_report

REPORT = """\
noise
====== Perplexity statistics ======
Mean PPL(Q)                   :   3.456789 ±   0.012345
Mean PPL(base)                :   3.400000 ±   0.012000
Cor(ln(PPL(Q)), ln(PPL(base))):  99.12%
Mean ln(PPL(Q)/PPL(base))     :   0.016563 ±   0.000500
Mean PPL(Q)/PPL(base)         :   1.016703 ±   0.000508
Mean PPL(Q)-PPL(base)         :   0.056789 ±   0.001700

====== KL divergence statistics ======
Mean    KLD:   0.023456 ±   0.000321
Maximum KLD:   4.567890
99.9%   KLD:   1.234567
99.0%   KLD:   0.345678
95.0%   KLD:   0.098765
90.0%   KLD:   0.054321
Median  KLD:   0.006543
10.0%   KLD:   0.000123
 5.0%   KLD:   0.000045
 1.0%   KLD:   0.000002
Minimum KLD:  -0.000001

====== Token probability statistics ======
Mean    Δp: -0.321 ± 0.045 %
Maximum Δp: 45.678%
99.9%   Δp: 20.123%
Median  Δp: -0.001%
Minimum Δp: -60.123%
RMS Δp    :  4.567 ± 0.123 %
Same top p: 94.321 ± 0.234 %
"""


def test_parse_report():
    r = parse_kld_report(REPORT)
    assert r["ppl_q"] == pytest.approx(3.456789)
    assert r["ppl_base"] == pytest.approx(3.4)
    assert r["ppl_ratio"] == pytest.approx(1.016703)
    assert r["delta_ppl"] == pytest.approx(0.056789)
    assert r["kld_mean"] == pytest.approx(0.023456) and r["kld_mean_se"] == pytest.approx(0.000321)
    assert r["kld_p99"] == pytest.approx(0.345678)
    assert r["kld_p99_9"] == pytest.approx(1.234567)
    assert r["kld_max"] == pytest.approx(4.56789)
    assert r["kld_median"] == pytest.approx(0.006543)
    assert r["same_top_p"] == pytest.approx(94.321)
    assert r["rms_dp"] == pytest.approx(4.567)


def test_parse_missing_raises():
    with pytest.raises(ValueError):
        parse_kld_report("nothing here")


def test_args_base_and_compare():
    base = kld_args("m/ref.gguf", "/data/x.txt", "/work/kld/m.kld", base=True, ctx=1024, chunks=32)
    s = " ".join(base)
    assert "-f /data/x.txt" in s and "--kl-divergence-base /work/kld/m.kld" in s and "--chunks 32" in s
    assert "--kl-divergence " not in s + " "
    assert "-ngl 999" in s and "-fa on" in s and "-c 1024" in s
    cmp = kld_args("m/var.gguf", None, "/work/kld/m.kld", base=False, ctx=1024, chunks=32)
    s = " ".join(cmp)
    assert "--kl-divergence-base /work/kld/m.kld" in s and "--kl-divergence" in cmp and "-f" not in cmp
