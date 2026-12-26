"""Regression checks for the revised differential analysis."""

import numpy as np
import pytest

from braid.adapters.parsers import parse_majiq
from braid.target.conformal import ConformalCalibrator, conformal_quantile


def test_mixed_support_marginal_floor():
    y = np.arange(1, 41) / 50
    support = np.where(np.arange(40) < 21, 110, 300)
    missed = 0
    for i in range(40):
        keep = np.arange(40) != i
        cal = ConformalCalibrator(
            alpha=0.05,
            q_global=conformal_quantile(y[keep], 0.05),
            q_by_bin={
                k: conformal_quantile(y[keep & (support == s)], 0.05)
                for k, s in [("100-249", 110), ("250+", 300)]
            },
            scale_kind="absolute_dpsi",
        )
        missed += int(cal.q_for(support[i]) < y[i])
    assert missed <= 2


def test_floor_applies_to_group_and_small_sample():
    c = ConformalCalibrator(
        alpha=0.05,
        q_global=np.inf,
        q_by_bin={"250+": 0.01},
        q_by_group={"SE|250+": 0.1},
        scale_kind="absolute_dpsi",
    )
    assert np.isinf(c.q_for(320, "SE"))
    assert c.interval(0, 1.0, 320, clip=(-1, 1)) == (-1.0, 1.0)


def test_majiq_v3(tmp_path):
    path = tmp_path / "v3.tsv"
    header = (
        "seqid strand gene_name gene_id event_type "
        "ref_exon_start ref_exon_end "
        "start end is_intron other_exon_start other_exon_end dpsi_std dpsi_mean "
        "probability_nonchanging probability_changing"
    )
    row = "1 + G E s 20 50 50 63 False 63 89 0.11 -0.23 0.04 0.86"
    prefix = "# {\n# group_order\n# }\n"
    path.write_text(
        prefix + "\n".join(x.replace(" ", "\t") for x in (header, row, row.replace("63", "65")))
    )
    a, b = parse_majiq(str(path))
    assert a.event_id != b.event_id
    assert a.dpsi == -0.23 and a.sampling_std == 0.11
    assert a.pvalue == pytest.approx(0.14)
    path.write_text("\n".join(x.replace(" ", "\t") for x in (header, row, row)))
    with pytest.raises(ValueError, match="uplicate"):
        parse_majiq(str(path))
