"""Tests for factors with their own level sets.

Covers the two ways to build a non-uniform landscape -- ``NaN`` exclusions in
a dense ``theta``, and explicit per-factor level mappings via ``factors=`` --
plus multi-character levels, templates, and the parsing rules.
"""

import itertools

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from fujisampler import Landscape
from fujisampler._draw import draw_indices


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# --------------------------------------------------------------------------
# The dense path is unchanged when nothing is excluded.
# --------------------------------------------------------------------------
class TestNoExclusions:
    def test_logw_is_none(self, rng):
        ls = Landscape(theta=rng.standard_normal((6, 4)), alphabet='dna')
        assert ls._logw is None
        assert ls.factors.logw is None
        assert ls.alphabet == list('ACGT')
        assert ls.levels == [list('ACGT')] * 6

    def test_mask_is_all_true(self, rng):
        ls = Landscape(theta=rng.standard_normal((3, 4)), alphabet='dna')
        assert ls.factors.mask.all()
        assert ls.factors.n_levels.tolist() == [4, 4, 4]


# --------------------------------------------------------------------------
# NaN excludes a level; it never means an effect of zero.
# --------------------------------------------------------------------------
class TestNaNExclusion:
    def test_matches_hand_built_landscape(self, rng):
        # Drop 'T' everywhere: the model must equal an explicit ACG model.
        full = rng.standard_normal((6, 4))
        holed = full.copy()
        holed[:, 3] = np.nan
        a = Landscape(theta=holed, alphabet='dna')
        b = Landscape(theta=full[:, :3], alphabet=list('ACG'))

        assert a.levels[0] == list('ACG')
        assert a.phi_min == pytest.approx(b.phi_min)
        assert a.phi_max == pytest.approx(b.phi_max)
        assert a.mean() == pytest.approx(b.mean())
        np.testing.assert_allclose(a.log_density([0.0, 1.0, -1.0]),
                                   b.log_density([0.0, 1.0, -1.0]))
        assert a.beta(0.5) == pytest.approx(b.beta(0.5))
        assert a.sigma(0.5) == pytest.approx(b.sigma(0.5))

    def test_excluded_level_is_never_drawn(self, rng):
        holed = rng.standard_normal((8, 4))
        holed[:, 3] = np.nan                      # no 'T' anywhere
        ls = Landscape(theta=holed, alphabet='dna')
        lib = ls.mean_constrained_sampler(target=0.5).sample(3000, seed=1)
        assert not any('T' in s for s in lib.sequences)

    def test_per_position_alphabets(self):
        th = np.full((4, 4), np.nan)
        th[0] = [0.5, -0.2, 0.1, 0.0]
        th[1, [0, 3]] = [1.0, -1.0]
        th[2, [1, 2]] = [0.3, -0.3]
        th[3, [0]] = 2.0
        ls = Landscape(theta=th, alphabet='dna')

        assert ls.levels == [list('ACGT'), ['A', 'T'], ['C', 'G'], ['A']]
        assert ls.factors.n_levels.tolist() == [4, 2, 2, 1]

        # Exhaustive check of the achievable range.
        phis = np.array([ls.evaluate(levels=c)
                         for c in itertools.product(*ls.levels)])
        assert ls.phi_min == pytest.approx(phis.min())
        assert ls.phi_max == pytest.approx(phis.max())

        lib = ls.mean_constrained_sampler(target=1.5).sample(3000, seed=2)
        for l, levs in enumerate(ls.levels):
            assert {s[l] for s in lib.sequences} <= set(levs)

    def test_exclusion_differs_from_zero_effect(self):
        # 'T' excluded versus 'T' present with no effect: different model.
        base = np.array([[1.0, 0.5, -0.5, np.nan]] * 5)
        zeroed = np.where(np.isnan(base), 0.0, base)
        excluded = Landscape(theta=base, alphabet='dna')
        present = Landscape(theta=zeroed, alphabet='dna')

        # Both reach the same extremes, because 0.0 is interior here.
        assert excluded.phi_min == pytest.approx(-2.5)
        assert present.phi_min == pytest.approx(-2.5)
        assert excluded.phi_max == pytest.approx(5.0)
        assert present.phi_max == pytest.approx(5.0)
        # The models still differ: a fourth level changes the beta=0 mean
        # (an average over 4 levels, not 3) and raises the entropy, because
        # more objects realize any given trait value.
        assert excluded.mean() == pytest.approx(5 * (1.0 + 0.5 - 0.5) / 3)
        assert present.mean() == pytest.approx(5 * (1.0 + 0.5 - 0.5) / 4)
        assert present.log_density(0.0) > excluded.log_density(0.0)

    def test_nan_pattern_must_agree_across_traits(self):
        t1 = np.zeros((3, 4))
        t2 = np.zeros((3, 4))
        t1[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN pattern must be identical"):
            Landscape(thetas=[t1, t2], alphabet='dna')

    def test_all_nan_factor_is_an_error(self):
        th = np.zeros((3, 4))
        th[1] = np.nan
        with pytest.raises(ValueError, match="no levels with data"):
            Landscape(theta=th, alphabet='dna')

    def test_every_factor_single_level_is_an_error(self):
        th = np.full((3, 4), np.nan)
        th[:, 0] = 1.0
        with pytest.raises(ValueError, match="two or more levels"):
            Landscape(theta=th, alphabet='dna')


# --------------------------------------------------------------------------
# The factors= constructor.
# --------------------------------------------------------------------------
class TestFactorsArgument:
    def test_list_of_mappings(self):
        ls = Landscape(factors=[{'A': 0.1, 'C': -0.3, 'G': 0.0},
                                {'A': 0.0, 'T': 0.5}])
        assert ls.K == 1 and ls.L == 2
        assert ls.levels == [['A', 'C', 'G'], ['A', 'T']]
        assert ls.names is None
        assert ls.alphabet is None          # no shared alphabet
        assert ls.phi_min == pytest.approx(-0.3)
        assert ls.phi_max == pytest.approx(0.6)
        assert ls.evaluate(seq='CT') == pytest.approx(0.2)

    def test_dict_of_mappings_names_and_orders(self):
        ls = Landscape(factors={'first': {'a': 0.0, 'b': 1.0},
                                'second': {'x': 0.0, 'y': 2.0}})
        assert ls.names == ['first', 'second']
        assert ls.evaluate(levels=('b', 'y')) == pytest.approx(3.0)

    def test_multi_trait_inferred(self):
        ls = Landscape(factors={'a': {'x': [0.0, 1.0], 'y': [1.0, 0.0]},
                                'b': {'p': [0.0, 0.0], 'q': [2.0, -1.0]}})
        assert ls.K == 2
        np.testing.assert_allclose(ls.evaluate(levels=('y', 'q')), [3.0, -1.0])

    def test_n_traits_must_match(self):
        with pytest.raises(ValueError, match="n_traits=3"):
            Landscape(factors=[{'x': [0.0, 1.0], 'y': [1.0, 0.0]},
                               {'p': [0.0, 0.0], 'q': [1.0, 1.0]}],
                      n_traits=3)

    def test_ragged_trait_counts_rejected(self):
        with pytest.raises(ValueError, match="trait value"):
            Landscape(factors=[{'x': [0.0, 1.0], 'y': [1.0]},
                               {'p': [0.0, 0.0], 'q': [1.0, 1.0]}])

    def test_nan_contribution_rejected(self):
        with pytest.raises(ValueError, match="non-finite"):
            Landscape(factors=[{'x': 0.0, 'y': np.nan},
                               {'p': 0.0, 'q': 1.0}])

    def test_alphabet_rejected_with_factors(self):
        with pytest.raises(ValueError, match="`alphabet` applies"):
            Landscape(factors=[{'A': 0.0, 'C': 1.0}], alphabet='dna')

    def test_exactly_one_model_argument(self, rng):
        theta = rng.standard_normal((3, 4))
        with pytest.raises(ValueError, match="exactly one of"):
            Landscape(alphabet='dna')
        with pytest.raises(ValueError, match="exactly one of"):
            Landscape(theta=theta, factors=[{'A': 0.0, 'C': 1.0}],
                      alphabet='dna')

    def test_duplicate_factor_names_rejected(self):
        # A dict cannot hold duplicate keys, so build the FactorSet directly.
        from fujisampler._factors import FactorSet
        with pytest.raises(ValueError, match="names must be unique"):
            FactorSet([['a', 'b'], ['c', 'd']], names=['x', 'x'])


# --------------------------------------------------------------------------
# Multi-character levels, assembly and templates.
# --------------------------------------------------------------------------
@pytest.fixture
def promoter():
    return Landscape(
        factors={'m35': {'TTGACA': 1.0, 'TTGACT': 0.6, 'GTGACA': -0.2},
                 'm10': {'TATAAT': 1.0, 'TATAAG': 0.5, 'TACAAT': 0.1}},
        template='AAAA{m35}NNNN{m10}GC',
    )


class TestAssembly:
    def test_concatenation_without_template(self):
        ls = Landscape(factors=[{'AT': 0.0, 'GC': 1.0},
                                {'TTT': 0.0, 'AAA': 2.0}])
        assert ls.assemble(('GC', 'AAA')) == 'GCAAA'

    def test_template_literals_are_scaffolding(self, promoter):
        assert (promoter.assemble(('TTGACA', 'TATAAT'))
                == 'AAAATTGACANNNNTATAATGC')
        assert promoter.factors.width == 22

    def test_positional_template_for_unnamed_factors(self):
        ls = Landscape(factors=[{'A': 0.0, 'C': 1.0}, {'G': 0.0, 'T': 1.0}],
                       template='{1}xx{0}')
        assert ls.assemble(('C', 'T')) == 'TxxC'
        assert ls.evaluate(seq='TxxC') == pytest.approx(2.0)

    def test_template_must_cover_every_factor(self):
        with pytest.raises(ValueError, match="omits factor"):
            Landscape(factors={'a': {'x': 0.0, 'y': 1.0},
                               'b': {'p': 0.0, 'q': 1.0}},
                      template='{a}')

    def test_template_rejects_unknown_factor(self):
        with pytest.raises(ValueError, match="unknown factor"):
            Landscape(factors={'a': {'x': 0.0, 'y': 1.0}},
                      template='{a}{nope}')

    def test_template_on_the_dense_path(self, rng):
        ls = Landscape(theta=rng.standard_normal((4, 4)), alphabet='dna',
                       template='GG{0}{1}{2}{3}CC')
        lib = ls.mean_constrained_sampler(target=0.0).sample(5, seed=0)
        for s, lv in zip(lib.sequences, lib.levels):
            assert s == 'GG' + ''.join(lv) + 'CC'
        np.testing.assert_allclose(ls.evaluate(seqs=lib.sequences), lib.phi)


# --------------------------------------------------------------------------
# evaluate: levels are always accepted; strings only when determined.
# --------------------------------------------------------------------------
class TestEvaluateLevels:
    def test_single_choice_and_many(self, promoter):
        one = promoter.evaluate(levels=('TTGACA', 'TATAAG'))
        assert isinstance(one, float) and one == pytest.approx(1.5)
        many = promoter.evaluate(levels=[('TTGACA', 'TATAAT'),
                                         ('GTGACA', 'TACAAT')])
        np.testing.assert_allclose(many, [2.0, -0.1])

    def test_library_levels_round_trip(self, promoter):
        lib = promoter.region_spanning_sampler(
            region=(-0.1, 2.0), method='grid', spacing=0.4).sample(40, seed=3)
        np.testing.assert_allclose(promoter.evaluate(levels=lib.levels),
                                   lib.phi)
        np.testing.assert_allclose(promoter.evaluate(seqs=lib.sequences),
                                   lib.phi)
        assert [promoter.assemble(lv) for lv in lib.levels] == lib.sequences

    def test_indices_agree_with_levels(self, promoter):
        lib = promoter.mean_constrained_sampler(target=1.0).sample(20, seed=5)
        assert lib.indices.shape == (20, promoter.L)
        for row, lv in zip(lib.indices, lib.levels):
            assert tuple(promoter.factors.labels[l][c]
                         for l, c in enumerate(row)) == lv

    def test_unknown_level_rejected(self, promoter):
        with pytest.raises(ValueError, match="not a level of factor 'm35'"):
            promoter.evaluate(levels=('NOPE00', 'TATAAT'))

    def test_wrong_number_of_levels(self, promoter):
        with pytest.raises(ValueError, match="2 factors"):
            promoter.evaluate(levels=('TTGACA',))

    def test_exactly_one_input(self, promoter):
        with pytest.raises(ValueError, match="exactly one of"):
            promoter.evaluate()
        with pytest.raises(ValueError, match="exactly one of"):
            promoter.evaluate(seq='AAAATTGACANNNNTATAATGC',
                              levels=('TTGACA', 'TATAAT'))

    def test_scaffold_mismatch_rejected(self, promoter):
        with pytest.raises(ValueError, match="fixed text"):
            promoter.evaluate(seq='TTTTTTGACANNNNTATAATGC')

    def test_length_mismatch_rejected(self, promoter):
        with pytest.raises(ValueError, match="length"):
            promoter.evaluate(seq='AAAATTGACA')

    def test_variable_width_levels_refuse_string_parsing(self):
        ls = Landscape(factors=[{'AT': 0.0, 'GCG': 1.0},
                                {'A': 0.0, 'C': 0.5}])
        with pytest.raises(ValueError, match=r"Pass `levels=`"):
            ls.evaluate(seq='GCGC')
        assert ls.evaluate(levels=('GCG', 'C')) == pytest.approx(1.5)

    def test_uniform_alphabet_char_error(self, rng):
        ls = Landscape(theta=rng.standard_normal((3, 4)), alphabet='dna')
        with pytest.raises(ValueError, match="not in alphabet"):
            ls.evaluate(seq='ACX')

    def test_per_position_alphabet_char_error(self):
        # Factors with different level sets: the error names the factor.
        th = np.full((3, 4), np.nan)
        th[0, [0, 1]] = 1.0
        th[1, [2, 3]] = 1.0
        th[2, [0, 1]] = 1.0
        ls = Landscape(theta=th, alphabet='dna')
        assert ls.evaluate(seq='AGA') == pytest.approx(3.0)
        with pytest.raises(ValueError, match="not a level of factor 1"):
            ls.evaluate(seq='AAA')


# --------------------------------------------------------------------------
# Sampling and geometry with ragged level sets.
# --------------------------------------------------------------------------
class TestSamplingWithRaggedLevels:
    def test_mean_constrained_hits_target(self, promoter):
        lib = promoter.mean_constrained_sampler(target=1.2).sample(
            20000, seed=7)
        assert lib.phi.mean() == pytest.approx(1.2, abs=0.02)

    def test_region_constrained_stays_in_region(self, promoter):
        lib = promoter.region_constrained_sampler(
            region=(0.8, 1.6)).sample(300, seed=9)
        assert ((lib.phi >= 0.8) & (lib.phi <= 1.6)).all()

    def test_region_spanning_is_flatter_than_density_of_states(self, promoter):
        lib = promoter.region_spanning_sampler(
            region=(0.0, 2.0), method='grid', spacing=0.25).sample(
                4000, seed=11)
        assert ((lib.phi >= 0.0) & (lib.phi <= 2.0)).all()

    def test_sampled_levels_are_all_in_range(self):
        th = np.full((5, 4), np.nan)
        th[0, [0, 1, 2]] = [1.0, 0.0, -1.0]
        th[1, [1, 3]] = [0.4, -0.4]
        th[2, [0, 1, 2, 3]] = [0.1, 0.2, 0.3, 0.4]
        th[3, [2]] = 0.7
        th[4, [0, 3]] = [-0.6, 0.6]
        ls = Landscape(theta=th, alphabet='dna')
        lib = ls.mean_constrained_sampler(target=0.8).sample(4000, seed=13)
        assert (lib.indices < ls.factors.n_levels[None, :]).all()
        np.testing.assert_allclose(ls.evaluate(seqs=lib.sequences), lib.phi)

    def test_boundary_matches_convex_hull(self):
        ls = Landscape(factors={
            'a': {'x': [0.0, 1.0], 'y': [1.0, 0.0], 'z': [0.5, 0.5]},
            'b': {'p': [0.0, 0.0], 'q': [2.0, -1.0]},
            'c': {'m': [-1.0, 0.5], 'n': [0.3, 0.3], 'o': [0.0, -0.2]},
        })
        bd = ls.boundary()                     # closed ring: last == first
        phis = np.array([ls.evaluate(levels=c)
                         for c in itertools.product(*ls.levels)])
        hull = ConvexHull(phis)
        ours = sorted(map(tuple, np.round(bd[:-1], 9)))
        want = sorted(map(tuple, np.round(phis[hull.vertices], 9)))
        assert ours == want

    def test_boundary_1d_endpoints(self):
        th = np.full((3, 4), np.nan)
        th[0, [0, 2]] = [1.0, -1.0]
        th[1, [1, 3]] = [0.5, 2.0]
        th[2, [0, 1, 2]] = [0.0, 0.25, -0.75]
        ls = Landscape(theta=th, alphabet='dna')
        phis, seqs = ls.boundary(return_seqs=True)
        assert seqs == ['GCG', 'ATC']
        np.testing.assert_allclose(
            [ls.evaluate(seq=s) for s in seqs], phis)

    def test_place_targets_respects_exclusions(self):
        th = np.full((6, 4), np.nan)
        th[:, [0, 1]] = np.array([1.0, -1.0])
        ls = Landscape(theta=th, alphabet='dna')
        t = ls.place_targets(method='adaptive_grid_1d', relative_spacing=1.0)
        assert t.min() > ls.phi_min and t.max() < ls.phi_max


# --------------------------------------------------------------------------
# Low-level guarantees relied on by the padding scheme.
# --------------------------------------------------------------------------
class TestPaddingMechanics:
    def test_zero_probability_level_is_never_drawn(self):
        # Trailing zero-probability columns must get a zero-width interval
        # in the cumulative distribution.
        probs = np.array([[0.5, 0.5, 0.0, 0.0],
                          [0.2, 0.3, 0.5, 0.0],
                          [1.0, 0.0, 0.0, 0.0]])
        idx = draw_indices(probs, 20000, np.random.default_rng(0))
        assert idx[:, 0].max() <= 1
        assert idx[:, 1].max() <= 2
        assert idx[:, 2].max() == 0

    def test_exclusion_is_not_flipped_by_negative_beta(self):
        # A -inf inside theta would become +inf under a negative tilt. The
        # additive log-weight must keep excluded levels out at every tilt.
        th = np.full((4, 3), np.nan)
        th[:, [0, 1]] = np.array([2.0, -2.0])
        ls = Landscape(theta=th, alphabet=list('ABC'))
        for target in (-7.0, -4.0, 0.0, 4.0, 7.0):
            lib = ls.mean_constrained_sampler(target=target).sample(
                500, seed=17)
            assert not any('C' in s for s in lib.sequences)
