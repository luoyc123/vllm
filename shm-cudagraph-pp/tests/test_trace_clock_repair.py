"""Causal alignment must preserve CPU timing and reject unrelated event chains."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "trace_clock", Path(__file__).resolve().parents[1] / "tools/repair_rocm_trace_clock.py")
clock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clock)


def chain(index, gpu_offset=1000.0):
    start = index * 100.0
    correlation = index * 3
    base = {"pid": 41, "tid": 41, "ph": "X", "cat": "cuda_runtime"}
    return [
        {**base, "name": "hipMemcpyAsync", "ts": start, "dur": 2.0,
         "args": {"correlation": correlation, "kind": "1", "bytes": "8192"}},
        {**base, "name": "hipEventRecord", "ts": start + 3, "dur": 1.0,
         "args": {"correlation": correlation + 1}},
        {**base, "tid": 42, "name": "hipEventSynchronize", "ts": start + 5,
         "dur": 15.0, "args": {"correlation": correlation + 2}},
        {"name": "Memcpy DtoD (Device -> Device)", "pid": 2, "tid": 0,
         "cat": "gpu_memcpy", "ph": "X", "ts": start + gpu_offset + 5,
         "dur": 5.0, "args": {"correlation": correlation, "bytes": 8192}},
    ]


class TraceClockTests(unittest.TestCase):
    def test_constant_shift_restores_copy_sync_causality_and_preserves_cpu(self):
        events = [event for i in range(32) for event in chain(i)]
        events.extend([
            {"cat": "ac2g", "ph": "s", "pid": 41, "tid": 41, "ts": 0.0},
            {"cat": "ac2g", "ph": "f", "pid": 2, "tid": 0, "ts": 1005.0},
            {"cat": "gpu_user_annotation", "ph": "X", "pid": 2, "tid": 0,
             "name": "generation", "ts": 1005.0, "dur": 50.0},
        ])
        original = json.loads(json.dumps(events))
        report = clock.estimate(clock.find_chains(events))
        self.assertEqual(report["feasible_shift_us"], [-1005.0, -990.0])
        clock.shift_gpu_events(events, report["applied_shift_us"])
        self.assertEqual(clock.estimate(clock.find_chains(events))["applied_shift_us"], 0.0)
        for before, after in zip(original, events):
            if before["pid"] == 41 or before["cat"] == "cuda_runtime":
                self.assertEqual(before, after)
            else:
                self.assertAlmostEqual(after["ts"] - before["ts"], -997.5)
                self.assertEqual(before.get("dur"), after.get("dur"))

    def test_clock_drift_with_no_single_feasible_offset_is_rejected(self):
        events = chain(0, 1000.0) + chain(1, 2000.0) + chain(2, 1000.0)
        with self.assertRaisesRegex(ValueError, "No constant shift"):
            clock.estimate(clock.find_chains(events), min_samples=3)

    def test_event_record_from_another_thread_is_not_an_anchor(self):
        events = chain(0)
        events[1]["tid"] = 999
        self.assertEqual(clock.find_chains(events), [])

    def test_explicit_probe_scopes_do_not_require_inferred_event_identity(self):
        events = []
        for i in range(8):
            copy, _, _, gpu = chain(i)
            copy["args"]["bytes"] = "65536"
            gpu["args"]["bytes"] = 65536
            events.extend([copy, gpu, {
                "cat": "user_annotation", "pid": 41, "tid": 41,
                "name": f"CLOCK_PROBE::start::{i}", "ph": "X",
                "ts": i * 100.0 - 1, "dur": 21.0,
            }])
        anchors = clock.find_probe_chains(events)
        self.assertEqual(len(anchors), 8)
        report = clock.estimate(anchors, min_samples=8)
        clock.shift_gpu_events(events, report["applied_shift_us"])
        self.assertEqual(clock.estimate(clock.find_probe_chains(events), 8)
                         ["applied_shift_us"], 0)

    def test_existing_output_and_double_correction_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json.gz"
            trace = {"roctracer_version": "4.1", "traceEvents": chain(0),
                     "gan_shm_clock_repair": {"applied_shift_us": -1000.0}}
            clock.write_trace(path, trace)
            with self.assertRaises(FileExistsError):
                clock.write_trace(path, trace)
            with self.assertRaisesRegex(ValueError, "already been repaired"):
                clock.read_trace(path)


if __name__ == "__main__":
    unittest.main()
