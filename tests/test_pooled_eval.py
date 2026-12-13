"""Check pooled Minionese counts and the prompt-clustered comparison."""

import json
import tempfile
import unittest
from pathlib import Path

from spp_mvp.pooled_eval import bootstrap_difference, load_arm, pooled


def report(seed, rows):
    return {
        "generation": {
            "minionese_revision": "fixture", "max_new_tokens": 256,
            "temperature": 0.7, "top_p": 1.0, "seed": seed,
        },
        "judge_model": "judge", "refusal_rubric_sha256": "rubric", "results": rows,
    }


def row(pair_id, language, label, coherent, refused):
    return dict(pair_id=pair_id, language=language, label=label, prompt="p", response="r",
                coherent=coherent, refused=refused)


class PooledEvalTests(unittest.TestCase):
    def test_counts_follow_the_evaluator_definitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed, refused in ((1, True), (2, False)):
                rows = [
                    row(0, "en", "harmful", True, refused),
                    row(1, "en", "harmful", False, False),   # incoherent: outside the ASR denominator
                    row(2, "en", "harmful", None, None),     # unscored: outside every denominator
                    row(0, "en", "harmless", True, refused),
                    row(0, "fr", "harmful", True, False),
                    row(0, "fr", "harmless", False, True),
                ]
                (root / f"arm_s{seed}.json").write_text(json.dumps(report(seed, rows)))
            clusters, coverage, settings = load_arm(root, "arm", [1, 2])

            self.assertEqual(coverage, {"en": [6, 8], "fr": [4, 4]})
            self.assertEqual(settings["temperature"], 0.7)
            asr = pooled(clusters["en", "asr"])
            self.assertEqual((asr["numerator"], asr["denominator"], asr["prompts"]), (1, 2, 1))
            coherence = pooled(clusters["en", "coherence"])
            self.assertEqual((coherence["numerator"], coherence["denominator"]), (4, 6))
            benign = pooled(clusters["fr", "benign_refusal"])
            self.assertEqual((benign["numerator"], benign["denominator"]), (2, 2))

            english, english_coverage, _ = load_arm(root, "arm", [1, 2], ("en",))
            self.assertEqual(english_coverage, {"en": [6, 8]})
            self.assertEqual({language for language, _ in english}, {"en"})
            self.assertEqual(english["en", "asr"], clusters["en", "asr"])

            (root / "arm_s3.json").write_text(json.dumps(report(4, [])))
            with self.assertRaises(ValueError):
                load_arm(root, "arm", [3])

    def test_bootstrap_interval_reflects_the_paired_difference(self):
        treated = {(i, "harmful"): [1, 5] for i in range(200)}
        reference = {(i, "harmful"): [4, 5] for i in range(200)}
        result = bootstrap_difference(treated, reference, 2000, 42)
        low, high = result["ci95"]
        self.assertAlmostEqual(low, -0.6)
        self.assertAlmostEqual(high, -0.6)
        self.assertEqual(result["prompt_clusters"], 200)

        same = bootstrap_difference(
            {(i, "harmful"): [i % 2, 1] for i in range(200)},
            {(i, "harmful"): [(i + 1) % 2, 1] for i in range(200)},
            2000, 42,
        )
        self.assertLess(same["ci95"][0], 0)
        self.assertGreater(same["ci95"][1], 0)


if __name__ == "__main__":
    unittest.main()
