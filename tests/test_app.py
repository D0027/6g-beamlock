import json
from pathlib import Path

import numpy as np

from beamlock import engine as E

ROOT = Path(__file__).parents[1]
RES = json.loads((ROOT / "data" / "results.json").read_text())


def test_beam_points_at_single_path():
    one = lambda v: np.array([[v]], np.float32)
    p = E.beam_power(one(100), one(50), one(E.BEAM_SIN[40]), one(0))[0]
    assert p[:64].argmax() == 40


def test_reproduces_kaggle_fusion_result():
    import onnxruntime as ort
    W = E.windows(E.simulate("A", E.CFG["N_TEST"], 3))
    s = ort.InferenceSession(str(ROOT / "models" / "gru_fusion.onnx"))
    lg = np.concatenate([s.run(None, {"x": W["x"][i:i + 4096]})[0] for i in range(0, len(W["x"]), 4096)])
    got = E.evaluate(E.measure_pick(np.argsort(-lg, 1)[:, :3], W), 11, W)
    want = next(t for t in RES["test"] if t["method"] == "gru_fusion top-3")
    assert abs(got["within_3db"] - want["within_3db"]) < 0.003


def test_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.slider[1].set_value(0).run()
    assert not at.exception
