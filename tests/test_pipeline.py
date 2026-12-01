import numpy as np
import pytest

from resolvr import pipeline, synth
from resolvr.__main__ import main
from resolvr.blocking import blocking_report, candidate_pairs, true_pairs
from resolvr.cluster import clusters
from resolvr.evaluate import score_pairs
from resolvr.matcher import Matcher, best_threshold, train
from resolvr.prepared import prepare_all
from resolvr.records import Record, read_records, write_records


def rec(record_id, name, city="Pune", phone="", entity_id=""):
    return Record(record_id, name, "", city, phone, entity_id)


@pytest.fixture(scope="module")
def trained():
    return pipeline.fit(synth.generate(600, seed=11))


class TestBlocking:
    def test_typo_variants_share_a_block(self):
        records = prepare_all([rec("a", "Lotus Pharma Ltd"), rec("b", "Lotsu Pharma Limited")])
        assert candidate_pairs(records) == {("a", "b")}

    def test_unrelated_names_are_never_compared(self):
        records = prepare_all([rec("a", "Lotus Pharma"), rec("b", "Galaxy Steel")])
        assert candidate_pairs(records) == set()

    def test_oversized_blocks_are_skipped(self):
        records = prepare_all([rec(str(i), "Traders") for i in range(5)])
        assert candidate_pairs(records, max_block_size=3) == set()

    def test_report_on_synthetic_data(self):
        records = prepare_all(synth.generate(500, seed=3))
        report = blocking_report(records, candidate_pairs(records))
        assert report.reduction_ratio > 0.95  # grows with n: 0.9992 at 40k records
        assert report.pair_completeness > 0.9


class TestClustering:
    def test_transitive_matches_join(self):
        groups = clusters({"a": "", "b": "", "c": ""}, [(0.9, "a", "b"), (0.8, "b", "c")])
        assert groups == [["a", "b", "c"]]

    def test_different_phones_block_a_chain(self):
        phones = {"a": "1111111111", "b": "", "c": "2222222222"}
        groups = clusters(phones, [(0.9, "a", "b"), (0.8, "b", "c")])
        # b joins the more confident partner first; c is refused because a's phone differs.
        assert groups == [["a", "b"], ["c"]]

    def test_singletons_survive(self):
        assert clusters({"x": "", "y": ""}, []) == [["x"], ["y"]]


class TestMatcher:
    def test_needs_both_classes(self):
        with pytest.raises(ValueError, match="both"):
            train(np.ones((3, 8)), np.array([True, True, True]))

    def test_learns_sensible_signs(self, trained):
        weights = trained.explain()
        assert weights["core_jaro_winkler"] > 0
        assert weights["phone_equal"] > 0

    def test_save_load_round_trip(self, trained, tmp_path):
        path = tmp_path / "model.json"
        trained.save(path)
        assert Matcher.load(path) == trained

    def test_load_rejects_other_feature_set(self, tmp_path):
        path = tmp_path / "model.json"
        path.write_text('{"features": ["x"], "weights": [1], "bias": 0, "threshold": 0.5}')
        with pytest.raises(ValueError, match="retrain"):
            Matcher.load(path)

    def test_best_threshold_separates_clean_scores(self):
        probabilities = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([False, False, True, True])
        assert 0.2 <= best_threshold(probabilities, labels) < 0.8


class TestEndToEnd:
    def test_unseen_data_scores_well(self, trained):
        test = synth.generate(600, seed=12)
        scores = pipeline.evaluate(test, pipeline.resolve(test, trained).groups)
        assert scores.precision > 0.95
        assert scores.recall > 0.9

    def test_same_name_different_city_stays_apart(self, trained):
        records = [
            rec("a", "Sharma Traders Pvt Ltd", "Pune", "9000000001"),
            rec("b", "Sharma Traders Private Limited", "Surat", "9000000002"),
        ]
        assert pipeline.resolve(records, trained).groups == [["a"], ["b"]]

    def test_messy_duplicates_merge(self, trained):
        records = [
            rec("a", "Sharma Traders Pvt Ltd", "Pune", "+91 90000 00001"),
            rec("b", "SHARMA TRADRES PRIVATE LIMITED", "pune", "09000000001"),
        ]
        assert pipeline.resolve(records, trained).groups == [["a", "b"]]

    def test_score_pairs_counts(self):
        scores = score_pairs({("a", "b"), ("a", "c")}, {("a", "b"), ("b", "c")})
        assert (scores.true_positives, scores.false_positives, scores.false_negatives) == (1, 1, 1)
        assert scores.f1 == pytest.approx(0.5)


class TestIO:
    def test_csv_round_trip(self, tmp_path):
        records = synth.generate(20, seed=5)
        path = tmp_path / "r.csv"
        write_records(path, records)
        assert read_records(path) == records

    def test_rejects_duplicate_ids(self, tmp_path):
        path = tmp_path / "r.csv"
        write_records(path, [rec("a", "X"), rec("a", "Y")])
        with pytest.raises(ValueError, match="duplicate"):
            read_records(path)

    def test_rejects_missing_columns(self, tmp_path):
        path = tmp_path / "r.csv"
        path.write_text("id,title\n1,x\n")
        with pytest.raises(ValueError, match="missing"):
            read_records(path)

    def test_generator_is_deterministic(self):
        assert synth.generate(50, seed=9) == synth.generate(50, seed=9)
        assert true_pairs(prepare_all(synth.generate(50, seed=9)))


class TestCli:
    def test_generate_train_resolve(self, tmp_path, capsys):
        data, model, out = tmp_path / "d.csv", tmp_path / "m.json", tmp_path / "c.csv"
        assert main(["generate", "--entities", "300", "--out", str(data)]) == 0
        assert main(["train", "--input", str(data), "--model", str(model)]) == 0
        assert (
            main(["resolve", "--input", str(data), "--model", str(model), "--out", str(out)]) == 0
        )
        assert "F1" in capsys.readouterr().out
        assert out.read_text().startswith("record_id,cluster_id")

    def test_missing_file_is_a_clean_error(self, tmp_path, capsys):
        assert main(["train", "--input", str(tmp_path / "nope.csv")]) == 1
        assert "error:" in capsys.readouterr().err
