import pytest

from pywatershed.parameters import PrmsParameters


def _write_param_file(path, body):
    path.write_text("test parameter file\n" + body)
    return path


# A one dimensional parameter whose value count matches its declared
# dimension loads and keeps every value.
@pytest.mark.domainless
def test_one_dim_param_count_matches_loads(tmp_path):
    pf = _write_param_file(
        tmp_path / "ok.param",
        "** Dimensions **\n####\nnhru\n4\n"
        "** Parameters **\n####\nhru_area\n1\nnhru\n4\n2\n"
        "1.0\n2.0\n3.0\n4.0\n",
    )
    params = PrmsParameters.load(pf)
    assert params.parameters["hru_area"].shape == (4,)


# A one dimensional parameter whose value count disagrees with its declared
# dimension used to slip past the reader (only two dimensional parameters
# were validated, by the reshape) and was later bound to whichever dimension
# happened to match the count. It now raises at read time.
@pytest.mark.domainless
def test_one_dim_param_count_mismatch_raises(tmp_path):
    pf = _write_param_file(
        tmp_path / "short.param",
        "** Dimensions **\n####\nnhru\n4\n"
        "** Parameters **\n####\nhru_area\n1\nnhru\n3\n2\n"
        "1.0\n2.0\n3.0\n",
    )
    with pytest.raises(ValueError, match="but provides 3 values"):
        PrmsParameters.load(pf)


# The motivating case: padj_rn has metadata dimensions (nrain, nmonth).
# Declared over nrain alone with a count that matches nmonth, it loaded
# silently bound to nmonth. It now raises.
@pytest.mark.domainless
def test_wrong_single_dim_matching_other_dim_raises(tmp_path):
    values = "\n".join(f"{0.1 * i:.1f}" for i in range(1, 13))
    pf = _write_param_file(
        tmp_path / "misbind.param",
        "** Dimensions **\n####\nnhru\n3\n####\nnrain\n5\n"
        "** Parameters **\n"
        "####\nhru_area\n1\nnhru\n3\n2\n1.0\n1.0\n1.0\n"
        "####\npadj_rn\n1\nnrain\n12\n2\n" + values + "\n",
    )
    with pytest.raises(ValueError, match="but provides 12 values"):
        PrmsParameters.load(pf)


# A single value is a legitimate scalar that is broadcast to the full
# dimension downstream, so it must still be accepted by the reader.
@pytest.mark.domainless
def test_scalar_value_still_loads(tmp_path):
    pf = _write_param_file(
        tmp_path / "scalar.param",
        "** Dimensions **\n####\nnhru\n4\n"
        "** Parameters **\n####\nhru_area\n1\nnhru\n1\n2\n5.0\n",
    )
    params = PrmsParameters.load(pf)
    assert "hru_area" in params.parameters
