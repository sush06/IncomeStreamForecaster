import math
import pytest
from income_stream_forecaster.evaluation import metrics2a as m

GOLD = {1: 'payroll', 2: 'payroll', 3: 'gig_payout', 4: 'transfer_own_account', 5: 'ambiguous'}
PRED = {1: 'payroll', 2: 'transfer_own_account', 3: 'gig_payout', 4: 'payroll', 5: 'ambiguous'}
CENTS = {1: 300000, 2: 100000, 3: 50000, 4: 20000, 5: 1000}


def test_per_class_scores_macro_f1_and_confusion():
    r = m.classification(GOLD, PRED)
    assert r['per_class']['payroll'] == pytest.approx({'precision': .5, 'recall': .5, 'f1': .5, 'support': 2})
    assert r['per_class']['gig_payout']['f1'] == 1.0
    assert r['per_class']['transfer_own_account']['f1'] == 0.0
    assert r['macro_f1'] == pytest.approx((.5 + 1 + 0 + 1) / 4)
    assert r['accuracy'] == pytest.approx(3 / 5)
    assert r['confusion'][('payroll', 'transfer_own_account')] == 1


def test_classification_requires_same_keys():
    with pytest.raises(ValueError, match='keys'):
        m.classification({1: 'payroll'}, {2: 'payroll'})


def test_binary_earned_detection():
    earned = {'payroll', 'gig_payout'}
    r = m.binary(GOLD, PRED, earned)
    # gold earned {1,2,3}; predicted earned {1,3,4}
    assert (r['tp'], r['fp'], r['fn']) == (2, 1, 1)
    assert r['precision'] == pytest.approx(2 / 3) and r['recall'] == pytest.approx(2 / 3)


def test_dollar_weighted_detection_weights_by_amount():
    r = m.dollar_weighted(GOLD, PRED, CENTS, {'payroll', 'gig_payout'})
    assert r['precision'] == pytest.approx(350000 / 370000)
    assert r['recall'] == pytest.approx(350000 / 450000)
    assert r['f1'] == pytest.approx(2 * r['precision'] * r['recall'] / (r['precision'] + r['recall']))


def test_dollars_by_confusion_pair_excludes_correct_rows():
    assert m.confusion_dollars(GOLD, PRED, CENTS) == {('payroll', 'transfer_own_account'): 100000,
                                                      ('transfer_own_account', 'payroll'): 20000}


def test_scores_are_zero_not_nan_when_nothing_is_predicted():
    r = m.binary({1: 'payroll'}, {1: 'ambiguous'}, {'payroll'})
    assert (r['precision'], r['recall'], r['f1']) == (0.0, 0.0, 0.0)


def test_expected_calibration_error_and_reliability_bins():
    probs = [.9, .9, .9, .9, .1, .1]
    correct = [1, 1, 1, 0, 0, 0]
    bins = m.reliability(probs, correct, bins=10)
    assert [(b['count'], b['confidence'], b['accuracy']) for b in bins] == [(2, pytest.approx(.1), 0.0),
                                                                            (4, pytest.approx(.9), .75)]
    assert m.ece(probs, correct, bins=10) == pytest.approx((2 * .1 + 4 * .15) / 6)


def test_brier_score():
    assert m.brier([1.0, 0.0, .5], [1, 0, 1]) == pytest.approx(.25 / 3)


def test_risk_coverage_curve_and_area():
    conf = [.9, .8, .7, .6]
    correct = [1, 1, 0, 1]
    curve = m.risk_coverage(conf, correct)
    assert curve == [(.25, 0.0), (.5, 0.0), (.75, pytest.approx(1 / 3)), (1.0, .25)]
    assert m.aurc(conf, correct) == pytest.approx((0 + 0 + 1 / 3 + .25) / 4)
    assert m.precision_at_coverage(conf, correct, .5) == 1.0


def test_risk_coverage_treats_tied_confidence_as_one_step():
    curve = m.risk_coverage([.9, .9, .1], [1, 0, 1])
    assert curve == [(pytest.approx(2 / 3), .5), (1.0, pytest.approx(1 / 3))]


def test_abstention_reports_coverage_and_selective_accuracy():
    r = m.abstention(GOLD, PRED, abstain='ambiguous')
    assert r['coverage'] == pytest.approx(4 / 5)
    assert r['selective_accuracy'] == pytest.approx(2 / 4)
    assert r['abstained_on_gold_ambiguous'] == 1 and r['abstained_on_gold_resolvable'] == 0


GS = {1: 'A', 2: 'A', 3: 'A', 4: 'B', 5: 'B'}
PS = {1: 'x', 2: 'x', 3: 'y', 4: 'y', 5: 'y'}


def test_pairwise_cluster_scores():
    r = m.pairwise(GS, PS)
    # gold pairs: (1,2)(1,3)(2,3)(4,5)=4; pred pairs: (1,2)(3,4)(3,5)(4,5)=4; shared (1,2)(4,5)=2
    assert (r['precision'], r['recall']) == (.5, .5)


def test_bcubed_scores():
    r = m.bcubed(GS, PS)
    # precision per item: 1:1,2:1,3:1/3,4:2/3,5:2/3 ; recall: 1:2/3,2:2/3,3:1/3,4:1,5:1
    assert r['precision'] == pytest.approx((1 + 1 + 1 / 3 + 2 / 3 + 2 / 3) / 5)
    assert r['recall'] == pytest.approx((2 / 3 + 2 / 3 + 1 / 3 + 1 + 1) / 5)


def test_adjusted_rand_index_is_one_for_identical_and_symmetric():
    assert m.ari(GS, GS) == pytest.approx(1.0)
    assert m.ari(GS, PS) == pytest.approx(m.ari(PS, GS))
    assert m.ari(GS, PS) < 1


def test_dollar_weighted_split_and_merge_rates():
    cents = {1: 100, 2: 100, 3: 200, 4: 50, 5: 50}
    r = m.split_merge(GS, PS, cents)
    # gold A=400: dominant pred y has 200 -> split 200; gold B=100 all in y -> 0.  split = 200/500
    # pred x=200 all A -> 0; pred y=300: A 200, B 100 -> merge 100. merge = 100/500
    assert (r['split_rate'], r['merge_rate']) == (pytest.approx(.4), pytest.approx(.2))


def test_stream_count_error_per_consumer():
    consumer = {1: 'c1', 2: 'c1', 3: 'c1', 4: 'c2', 5: 'c2'}
    r = m.stream_count_error(GS, {1: 'x', 2: 'x', 3: 'z', 4: 'y', 5: 'y'}, consumer)
    assert r['per_consumer'] == {'c1': 1, 'c2': 0}
    assert r['mean'] == .5 and r['mean_abs'] == .5


def test_clustering_scores_only_rows_present_in_both():
    r = m.pairwise({1: 'A', 2: 'A', 9: 'A'}, {1: 'x', 2: 'x'})
    assert r['n'] == 2 and r['precision'] == 1.0


def test_label_gap_and_share_closed_with_paired_bootstrap():
    ids = [1, 1, 2, 2, 3, 3]
    true_err = [10, 10, 20, 20, 30, 30]
    base_err = [30, 30, 40, 40, 50, 50]      # baseline gap 20
    cand_err = [20, 20, 30, 30, 40, 40]      # candidate gap 10
    r = m.label_gap(ids, cand_err, true_err, base_err)
    assert r['gap'] == pytest.approx(10) and r['baseline_gap'] == pytest.approx(20)
    assert r['share_closed'] == pytest.approx(.5)
    lo, hi = r['gap_ci']
    assert lo == pytest.approx(10) and hi == pytest.approx(10)
    assert r['consumers'] == 3


def test_share_closed_is_undefined_when_baseline_has_no_gap():
    r = m.label_gap([1, 2], [5, 5], [5, 5], [5, 5])
    assert r['share_closed'] is None


def test_calibration_summary_scores_probabilities_against_their_own_outcomes():
    r = m.calibration([.8, .8, .2], [1, 0, 0])
    assert r['n'] == 3 and r['brier'] == pytest.approx((.04 + .64 + .04) / 3)
    assert r['ece'] == pytest.approx(m.ece([.8, .8, .2], [1, 0, 0]))
    assert [b['count'] for b in r['reliability']] == [1, 2]
