import unittest

from jotnar_agent import doctor, runtime


class DoctorTest(unittest.TestCase):
    def test_report_shape(self):
        rep = doctor.report()
        for key in ("system", "runtime", "device", "model", "tts", "stt",
                    "sandbox", "audio"):
            self.assertIn(key, rep)

    def test_backend_is_known(self):
        info = runtime.detect_torch()
        self.assertIn(info.get("backend"),
                      ("rocm", "cuda", "mps", "cpu", "unavailable"))

    def test_model_path_override(self):
        p = runtime.model_path("/tmp/example-model")
        self.assertEqual(p, "/tmp/example-model")


if __name__ == "__main__":
    unittest.main()
