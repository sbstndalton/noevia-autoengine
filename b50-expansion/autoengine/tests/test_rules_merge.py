import json
import os
import tempfile
import unittest

from ae.rules import Rules, merge3


class MergeTest(unittest.TestCase):
    def test_merge3_keeps_concurrent_edits(self):
        base = {"mb": {"a": {"x": 1}, "b": {"x": 1}}, "obs": [1, 2], "t": 0}
        ours = {"mb": {"a": {"x": 2}, "b": {"x": 1}}, "obs": [1, 2, 3], "t": 0}
        disk = {"mb": {"a": {"x": 1}, "b": {"x": 9}, "c": {}}, "obs": [1, 2, 4], "t": 5}
        self.assertEqual(merge3(base, ours, disk),
                         {"mb": {"a": {"x": 2}, "b": {"x": 9}, "c": {}}, "obs": [1, 2, 4, 3], "t": 5})

    def test_merge3_deletes(self):
        self.assertEqual(merge3({"p": {"k": 1}}, {"p": {}}, {"p": {"k": 1}}), {"p": {}})       # ours deleted
        self.assertEqual(merge3({"p": {"k": 1}}, {"p": {"k": 1}}, {"p": {}}), {"p": {}})       # disk deleted
        self.assertEqual(merge3({"p": {"k": 1}}, {"p": {}}, {"p": {"k": 2}}), {"p": {"k": 2}})  # disk changed wins

    def test_save_does_not_revert_a_concurrent_edit(self):
        d = tempfile.mkdtemp(prefix="qa-rules-")
        p = os.path.join(d, "rules.json")
        with open(p, "w") as f:
            json.dump({"measured_best": {"m27": {"image": "old"}, "fn": {"v": 1}}, "observations": []}, f)
        long_job = Rules.load(p)                            # an ABAB loads at its start
        editor = Rules.load(p)
        editor.data["measured_best"]["m27"]["image"] = "live"
        editor.save()
        long_job.data["measured_best"]["fn"]["v"] = 2       # the job learns something else
        long_job.data["observations"].append({"o": 1})
        long_job.save()
        got = json.load(open(p))
        self.assertEqual(got["measured_best"]["m27"]["image"], "live")
        self.assertEqual(got["measured_best"]["fn"]["v"], 2)
        self.assertEqual(got["observations"], [{"o": 1}])


if __name__ == "__main__":
    unittest.main()
