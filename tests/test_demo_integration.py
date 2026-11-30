"""
tests/test_demo_integration.py

Integration tests verifying alignment between Tuấn's trained checkpoints,
hyperparameters, and experimental artifacts (`results/`) with Minh's
FastAPI + HAREngine real-time demo pipeline.

Runnable via:
    .venv\\Scripts\\python.exe -m unittest tests/test_demo_integration.py -v
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestDemoIntegration(unittest.TestCase):
    def test_har_engine_import_does_not_require_ultralytics(self):
        sys.modules.pop("ultralytics", None)
        import app.api  # noqa: F401
        import app.engine.har_engine  # noqa: F401

        self.assertNotIn("ultralytics", sys.modules)

    def test_load_all_four_trained_checkpoints(self):
        from app.engine.har_engine import load_bilstm_model

        specs = [
            ("yolo", True, 178, "best_bilstm_yolo_fe.pt"),
            ("yolo", False, 102, "best_bilstm_yolo_no_fe.pt"),
            ("mediapipe", True, 338, "best_bilstm_mediapipe_fe.pt"),
            ("mediapipe", False, 198, "best_bilstm_mediapipe_no_fe.pt"),
        ]
        for model_type, use_fe, expected_dim, expected_ckpt in specs:
            with self.subTest(model_type=model_type, use_fe=use_fe):
                model, meta, loaded, ckpt_name = load_bilstm_model(
                    model_type=model_type,
                    use_fe=use_fe,
                    device="cpu",
                )
                self.assertTrue(loaded)
                self.assertEqual(ckpt_name, expected_ckpt)
                self.assertEqual(meta["model_type"], model_type)
                self.assertIs(meta["use_fe"], use_fe)
                self.assertEqual(meta["window_size"], 36)
                self.assertEqual(meta["input_dim"], expected_dim)
                self.assertIsNotNone(meta["epoch"])
                self.assertGreater(int(meta["epoch"]), 0)
                self.assertIsNotNone(meta["val_macro_f1"])
                self.assertGreater(float(meta["val_macro_f1"]), 0.65)
                hyper = meta["training_hyperparameters"]
                self.assertIsInstance(hyper, dict)
                self.assertAlmostEqual(float(hyper["lr"]), 0.003, places=6)
                self.assertEqual(model.input_dim, expected_dim)

    def test_online_inference_matches_offline_evaluation(self):
        from app.engine.har_engine import load_bilstm_model
        from preprocessing.feature_engineering import extract_features

        for model_type, combo_name in [("yolo", "yolo_fe"), ("mediapipe", "mediapipe_fe")]:
            with self.subTest(combo=combo_name):
                pred_csv = (
                    REPO_ROOT / "results" / "evaluation" / "predictions" / f"{combo_name}_test_predictions.csv"
                )
                df = pd.read_csv(pred_csv)
                row = df[(df["trial_key"] == "sub17_act01_trial02") & (df["start_frame"] == 45)].iloc[0]

                kps = np.load(
                    REPO_ROOT / "keypoints" / model_type / "test" / "sub17_act01_trial02" / "keypoints.npy"
                )
                feats = extract_features(kps[45:81], model_type=model_type, use_fe=True)

                model, _meta, loaded, _name = load_bilstm_model(
                    model_type=model_type, use_fe=True, device="cpu"
                )
                self.assertTrue(loaded)

                x = torch.from_numpy(feats).unsqueeze(0).float()
                with torch.no_grad():
                    logits, attn = model(x)
                    probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()

                self.assertIsNotNone(attn)
                self.assertEqual(tuple(attn.shape), (1, 36))
                self.assertEqual(int(np.argmax(probs)), 0)  # fall
                self.assertEqual(row["pred_class"], "fall")
                self.assertLess(abs(float(probs[0]) - float(row["prob_fall"])), 0.02)

    def test_online_skeleton_normalization(self):
        from app.engine.har_engine import fuse_pose_frame
        from preprocessing.normalize_skeleton import MP_INDICES, YOLO_INDICES, normalize_single_frame

        kp_yolo = np.zeros((17, 3), dtype=np.float32)
        kp_yolo[:, 0] = 320.0
        kp_yolo[:, 1] = 200.0
        kp_yolo[:, 2] = 0.9
        kp_yolo[YOLO_INDICES["left_hip"], :2] = [300.0, 240.0]
        kp_yolo[YOLO_INDICES["right_hip"], :2] = [340.0, 240.0]
        kp_yolo[YOLO_INDICES["left_shoulder"], :2] = [290.0, 170.0]
        kp_yolo[YOLO_INDICES["right_shoulder"], :2] = [350.0, 170.0]

        norm_yolo = normalize_single_frame(
            kp_yolo,
            YOLO_INDICES["left_hip"],
            YOLO_INDICES["right_hip"],
            YOLO_INDICES["left_shoulder"],
            YOLO_INDICES["right_shoulder"],
        )
        hip_mid = 0.5 * (
            norm_yolo[YOLO_INDICES["left_hip"], :2] + norm_yolo[YOLO_INDICES["right_hip"], :2]
        )
        sh_dist = float(
            np.linalg.norm(
                norm_yolo[YOLO_INDICES["left_shoulder"], :2]
                - norm_yolo[YOLO_INDICES["right_shoulder"], :2]
            )
        )
        self.assertTrue(np.allclose(hip_mid, [0.0, 0.0], atol=1e-5))
        self.assertAlmostEqual(sh_dist, 1.0, places=4)
        self.assertLess(float(np.max(np.abs(norm_yolo[:, :2]))), 5.0)

        fused_yolo = fuse_pose_frame(norm_yolo, cam2_norm=None, model_type="yolo")
        self.assertEqual(fused_yolo.shape, (34, 3))
        self.assertTrue(np.allclose(fused_yolo[17:], 0.0))

        kp_mp = np.zeros((33, 3), dtype=np.float32)
        kp_mp[:, 0] = 320.0
        kp_mp[:, 1] = 200.0
        kp_mp[:, 2] = 0.9
        kp_mp[MP_INDICES["left_hip"], :2] = [300.0, 240.0]
        kp_mp[MP_INDICES["right_hip"], :2] = [340.0, 240.0]
        kp_mp[MP_INDICES["left_shoulder"], :2] = [290.0, 170.0]
        kp_mp[MP_INDICES["right_shoulder"], :2] = [350.0, 170.0]

        norm_mp = normalize_single_frame(
            kp_mp,
            MP_INDICES["left_hip"],
            MP_INDICES["right_hip"],
            MP_INDICES["left_shoulder"],
            MP_INDICES["right_shoulder"],
        )
        fused_mp = fuse_pose_frame(norm_mp, cam2_norm=norm_mp, model_type="mediapipe")
        self.assertEqual(fused_mp.shape, (66, 3))
        self.assertTrue(np.allclose(fused_mp[:33], fused_mp[33:]))

    def test_fastapi_demo_and_experiment_endpoints(self):
        from app.api import app

        with TestClient(app) as client:
            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "ok")

            r_cat = client.get("/api/catalog")
            self.assertEqual(r_cat.status_code, 200)
            cat = r_cat.json()
            self.assertEqual(cat["recommended_combo_id"], "yolo_fe")
            self.assertEqual(cat["featured_trial_key"], "sub17_act01_trial02")
            self.assertEqual(len(cat["combos"]), 4)
            for combo in cat["combos"]:
                self.assertTrue(combo["checkpoint_exists"])
                self.assertIsNotNone(combo["benchmark"])
                self.assertGreater(combo["benchmark"]["macro_f1_pct"], 60.0)

            r_start = client.post(
                "/api/start",
                json={
                    "source_type": "upfall_trial",
                    "model_type": "yolo",
                    "use_fe": True,
                    "trial_key": "sub17_act01_trial02",
                    "split": "test",
                    "target_fps": 60.0,
                    "loop": False,
                },
            )
            self.assertEqual(r_start.status_code, 200)
            tel = r_start.json()["telemetry"]
            self.assertTrue(tel["checkpoint_loaded"])
            self.assertEqual(tel["checkpoint_name"], "best_bilstm_yolo_fe.pt")
            self.assertEqual(tel["checkpoint_meta"]["epoch"], 20)
            self.assertAlmostEqual(tel["checkpoint_meta"]["test_macro_f1_pct"], 89.4729, places=3)

            deadline = time.time() + 3.0
            polled = tel
            while time.time() < deadline:
                polled = client.get("/api/telemetry").json()
                if polled["buffer_size"] >= 36:
                    break
                time.sleep(0.1)

            self.assertIsNone(polled["last_error"])
            self.assertGreaterEqual(polled["buffer_size"], 1)

            r_stop = client.post("/api/stop")
            self.assertEqual(r_stop.status_code, 200)
            self.assertEqual(r_stop.json()["status"], "stopped")

            r_eval = client.get("/api/experiments/evaluation")
            self.assertEqual(r_eval.status_code, 200)
            ev = r_eval.json()
            self.assertTrue(ev["available"])
            self.assertEqual(len(ev["metrics_comparison"]), 4)
            self.assertEqual(len(ev["per_class_metrics"]), 28)
            self.assertIn("yolo_fe", ev["confusion_matrices_normalized"])
            self.assertIn("yolo_fe", ev["temporal_attention"])
            self.assertGreater(len(ev["ablation_markdown"]), 100)

            r_train = client.get("/api/experiments/training")
            self.assertEqual(r_train.status_code, 200)
            tr = r_train.json()
            self.assertTrue(tr["available"])
            self.assertGreater(len(tr["combos"]["yolo_fe"]["history"]), 0)

            r_tune = client.get("/api/experiments/tuning")
            self.assertEqual(r_tune.status_code, 200)
            tu = r_tune.json()
            self.assertTrue(tu["available"])
            self.assertEqual(tu["summary"]["selected_config"]["config_id"], "cfg3_lr_3e3")
            self.assertEqual(len(tu["ranking"]), 6)

            r_fig = client.get("/api/experiments/figure/confusion_matrices_2x2.png")
            self.assertEqual(r_fig.status_code, 200)
            self.assertTrue(r_fig.headers["content-type"].startswith("image/png"))

            r_lc = client.get("/api/experiments/figure/learning_curves_yolo_fe.png")
            self.assertEqual(r_lc.status_code, 200)
            self.assertTrue(r_lc.headers["content-type"].startswith("image/png"))

            self.assertEqual(
                client.get("/api/experiments/figure/nonexistent.png").status_code, 404
            )
            self.assertEqual(
                client.get("/api/experiments/figure/..%2F..%2Fconfig%2FConfig.py").status_code, 404
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
