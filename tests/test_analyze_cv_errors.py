import unittest

from src.analyze_cv_errors import summarize_predictions


class CrossValidationErrorAnalysisTests(unittest.TestCase):
    def test_summarizes_speaker_word_and_confusion_counts(self):
        labels = {"VC001": "one", "VC002": "two"}
        predictions = [
            {
                "speaker": "A",
                "true_label_id": "VC001",
                "predicted_label_id": "VC001",
                "correct": True,
            },
            {
                "speaker": "A",
                "true_label_id": "VC002",
                "predicted_label_id": "VC001",
                "correct": False,
            },
            {
                "speaker": "B",
                "true_label_id": "VC002",
                "predicted_label_id": "VC002",
                "correct": True,
            },
        ]
        speakers, words, confusions = summarize_predictions(predictions, labels)

        self.assertEqual(len(speakers), 2)
        self.assertEqual(speakers[0]["speaker"], "A")
        self.assertEqual(speakers[0]["accuracy_percent"], 50.0)
        self.assertEqual(words[1]["label_id"], "VC002")
        self.assertEqual(words[1]["accuracy_percent"], 50.0)
        self.assertEqual(confusions[0]["true_label_id"], "VC002")
        self.assertEqual(confusions[0]["predicted_label_id"], "VC001")
        self.assertEqual(confusions[0]["count"], 1)

    def test_rejects_duplicate_validation_record(self):
        prediction = {
            "speaker": "A",
            "true_label_id": "VC001",
            "predicted_label_id": "VC001",
            "correct": True,
        }
        with self.assertRaisesRegex(ValueError, "Duplicate validation"):
            summarize_predictions([prediction, prediction], {"VC001": "one"})


if __name__ == "__main__":
    unittest.main()
