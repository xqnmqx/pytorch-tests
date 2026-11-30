from __future__ import annotations

import glob
import gzip
import json
import os
import sys
import tempfile

import torch
import torch_npu  # noqa: F401  # registers the Ascend PrivateUse1 backend
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
    schedule,
    tensorboard_trace_handler,
)

CHECKS = []
ACTIVITIES = [ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]


def ck(label, ok, detail=""):
    CHECKS.append((label, bool(ok)))
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", label,
                           (" - " + detail) if detail else ""))


def note(label, detail=""):
    print("  [NOTE] %s%s" % (label, (" - " + detail) if detail else ""))


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def build(device):
    """Create the network, optimiser, loss function and fixed input data."""
    import torch.nn as nn

    # nn.Sequential chains layers: each layer's output feeds the next.
    #   nn.Linear(512, 4096) - multiplies input by a learnable 512x4096 matrix.
    #                          This becomes a MatMulV2 kernel on the NPU.
    #   nn.ReLU()            - max(x, 0), makes the network non-linear.
    # .to(device) puts the weights in NPU memory. Without it everything runs on
    # the CPU and the profiler sees no device kernels.
    model = nn.Sequential(
        nn.Linear(512, 4096), nn.ReLU(), nn.Linear(4096, 512)).to(device)

    return (
        model,
        # Adam decides how to adjust weights from the gradients. Its update is
        # several elementwise ops per weight - the Foreach* kernels in the trace.
        torch.optim.Adam(model.parameters(), lr=1e-3),
        # Loss: one number saying how wrong the output was. MSE = mean squared error.
        nn.MSELoss(),
        # Fake data, random values, allocated straight on the NPU so no
        # host-to-device copies appear in the trace. 256 = batch size.
        torch.randn(256, 512, device=device),   # input
        torch.randn(256, 512, device=device),   # target
    )


def train(bundle, steps=5):
    """Run the workload being profiled. One step is about 22 NPU kernels."""
    model, opt, crit, x, y = bundle

    for _ in range(steps):
        opt.zero_grad()                    # gradients accumulate, so clear them
        crit(model(x), y).backward()       # forward pass, loss, then gradients
        opt.step()                         # apply the update to the weights

    # NPU work is asynchronous: the lines above only queue it. Without this the
    # profiler would stop while kernels are still running and lose them.
    # Once after the loop, not inside - per-step syncing would change the timings.
    torch.npu.synchronize()


# ------------------------------------------------------------- trace helpers

def read_trace(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        raw = fh.read()
    data = json.loads(raw)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    return data, events


def kernels(events):
    return [e for e in events
            if isinstance(e, dict) and str(e.get("cat", "")).lower() == "kernel"]


def annotations(events, name=None):
    out = []
    for e in events:
        if not isinstance(e, dict):
            continue
        if str(e.get("cat", "")).lower() != "user_annotation":
            continue
        if name is None or e.get("name") == name:
            out.append(e)
    return out


def sort_indices(events):
    out = {}
    for e in events:
        if isinstance(e, dict) and e.get("name") == "process_sort_index":
            out[e.get("pid")] = (e.get("args") or {}).get("sort_index")
    return out


# ------------------------------------------------------------------ sections

def check_setup():
    section("1. setup")
    print("  torch      :", torch.__version__)
    print("  torch_npu  :", getattr(torch_npu, "__version__", "?"))
    ck("NPU is available", torch.npu.is_available())
    ck("kineto is available", torch.profiler.kineto_available())
    supported = torch.profiler.supported_activities()
    print("  supported  :", supported)
    ck("PrivateUse1 is a supported activity",
       ProfilerActivity.PrivateUse1 in supported)
    ck("no other accelerator claims support",
       not any(getattr(ProfilerActivity, n, None) in supported
               for n in ("CUDA", "XPU", "MTIA", "HPU")))


def check_timeline(bundle, tmpdir):
    """One profiling window: device kernels, names, lane order."""
    section("2. timeline: device kernels reach the trace")
    path = os.path.join(tmpdir, "timeline.json")
    with profile(activities=ACTIVITIES) as prof:
        with record_function("training_step"):
            ### 10 steps
            train(bundle, steps=10)
    prof.export_chrome_trace(path)
    data, events = read_trace(path)

    ks = kernels(events)
    print("  events     : %d" % len(events))
    print("  kernels    : %d" % len(ks))
    if ks:
        print("  first three:")
        for k in ks[:3]:
            print("      %-52s %8.1f us" % (str(k.get("name"))[:52], k.get("dur", 0)))

    ck("device kernels are present", len(ks) > 0, "%d kernels" % len(ks))
    ck("kernel names are bare, with no mspti:: prefix",
       not any("mspti::" in str(e.get("name", "")) for e in events))
    ck("kernels carry stream and type arguments",
       all(isinstance(k.get("args"), dict) and "streamId" in k["args"] for k in ks))

    idx = sort_indices(events)
    kernel_pids = {k.get("pid") for k in ks}
    cpu_pids = {e.get("pid") for e in events
                if isinstance(e, dict) and str(e.get("cat", "")) == "cpu_op"}
    below = all(idx.get(kp, 0) > idx.get(cp, 0)
                for kp in kernel_pids for cp in cpu_pids)
    ck("the NPU lane sorts below the CPU lane", below, str(idx))
    return prof, events


def check_events(prof):
    """events() and key_averages() from the same profile."""
    section("3. in-memory events")
    evs = prof.events()
    device_events = [e for e in evs
                     if str(getattr(e, "device_type", "")).lower().endswith(".npu")]
    print("  FunctionEvents      : %d" % len(evs))
    print("  on the NPU device   : %d" % len(device_events))
    ck("events() returns results", len(evs) > 0)
    ck("events() includes NPU device events", len(device_events) > 0,
       "%d events" % len(device_events))

    averages = prof.key_averages()
    ck("key_averages() aggregates", len(averages) > 0, "%d rows" % len(averages))
    try:
        table = averages.table(sort_by="self_privateuse1_time_total", row_limit=10)
        ck("key_averages().table() renders with the NPU metric", True)
    except Exception as exc:
        table = ""
        ck("key_averages().table() renders with the NPU metric", False,
           str(exc)[:70])
    return table


def check_schedule(bundle, tmpdir):
    """schedule() drives the backend once per cycle; it must re-arm."""
    section("4. schedule: the backend re-arms every cycle")
    exported = []

    def handler(prof_inst):
        path = os.path.join(tmpdir, "cycle_%d.json" % len(exported))
        prof_inst.export_chrome_trace(path)
        exported.append(path)

    plan = schedule(wait=1, warmup=1, active=3, repeat=2)
    actions = [plan(step).name for step in range(12)]
    print("  actions    :", " ".join(actions))

    with profile(activities=ACTIVITIES, schedule=plan, on_trace_ready=handler) as prof:
        for _ in range(12):
            train(bundle, steps=1)
            prof.step()

    ck("every cycle exported a trace", len(exported) == 2,
       "%d of 2" % len(exported))
    for index, path in enumerate(exported, start=1):
        _, events = read_trace(path)
        ck("cycle %d collected kernels" % index, len(kernels(events)) > 0,
           "%d kernels" % len(kernels(events)))
        ck("cycle %d has no mspti:: prefix" % index,
           not any("mspti::" in str(e.get("name", "")) for e in events))


def check_annotations(bundle, tmpdir):
    """record_function, nested and repeated."""
    section("5. annotations")
    path = os.path.join(tmpdir, "annotated.json")

    @record_function("decorated_region")
    def decorated():
        train(bundle, steps=2)

    with profile(activities=ACTIVITIES) as prof:
        with record_function("outer"):
            train(bundle, steps=2)
            with record_function("inner"):
                train(bundle, steps=2)
        decorated()
        for _ in range(3):
            with record_function("repeated"):
                train(bundle, steps=1)
    prof.export_chrome_trace(path)
    _, events = read_trace(path)

    ck("context-manager form is recorded", len(annotations(events, "outer")) > 0)
    ck("decorator form is recorded", len(annotations(events, "decorated_region")) > 0)
    ck("three entries give three events",
       len(annotations(events, "repeated")) == 3,
       "%d events" % len(annotations(events, "repeated")))

    outer = annotations(events, "outer")
    inner = annotations(events, "inner")
    if outer and inner:
        o, i = outer[0], inner[0]
        contained = (o["ts"] <= i["ts"]
                     and i["ts"] + i.get("dur", 0) <= o["ts"] + o.get("dur", 0))
        ck("the nested scope lies inside the outer scope", contained)
    ck("device kernels are collected while annotating", len(kernels(events)) > 0)


def check_exports(bundle, tmpdir):
    """Both export paths must carry the same data."""
    section("6. export paths")
    with profile(activities=ACTIVITIES) as prof:
        train(bundle, steps=10)

    native = os.path.join(tmpdir, "native.json")
    python_plain = os.path.join(tmpdir, "python.json")
    python_gzip = os.path.join(tmpdir, "python.json.gz")

    prof.export_chrome_trace(native, use_python_export=False)
    prof.export_chrome_trace(python_plain, use_python_export=True)
    prof.export_chrome_trace(python_gzip, use_python_export=True)

    _, native_events = read_trace(native)
    _, plain_events = read_trace(python_plain)
    _, gzip_events = read_trace(python_gzip)

    def kernel_names(events):
        return sorted(str(k.get("name")) for k in kernels(events))

    print("  native      : %6d bytes, %d kernels"
          % (os.path.getsize(native), len(kernels(native_events))))
    print("  python      : %6d bytes, %d kernels"
          % (os.path.getsize(python_plain), len(kernels(plain_events))))
    print("  python gzip : %6d bytes, %d kernels"
          % (os.path.getsize(python_gzip), len(kernels(gzip_events))))

    ck("the python export carries the same kernels",
       kernel_names(plain_events) == kernel_names(native_events))
    ck("the gzip export carries the same kernels",
       kernel_names(gzip_events) == kernel_names(native_events))
    with open(python_gzip, "rb") as fh:
        ck("the gzip export is really gzip", fh.read(2) == b"\x1f\x8b")

    try:
        prof.export_chrome_trace(os.path.join(tmpdir, "again.json"),
                                 use_python_export=False)
        ck("the native exporter is single-use", False,
           "a second native export unexpectedly succeeded")
    except RuntimeError:
        ck("the native exporter is single-use", True,
           "a second call raises RuntimeError, the python path has no such limit")


def check_tensorboard(bundle, tmpdir):
    """tensorboard_trace_handler writes a file the viewer can open."""
    section("7. tensorboard handler")
    outdir = os.path.join(tmpdir, "tb")
    with profile(activities=ACTIVITIES,
                 on_trace_ready=tensorboard_trace_handler(outdir)):
        train(bundle, steps=10)

    files = glob.glob(os.path.join(outdir, "*.pt.trace.json*"))
    ck("the handler created a trace file", len(files) == 1,
       os.path.basename(files[0]) if files else "no file")
    if files:
        _, events = read_trace(files[0])
        ck("the handler's trace carries kernels", len(kernels(events)) > 0,
           "%d kernels" % len(kernels(events)))


def check_metadata_and_stacks(bundle, tmpdir):
    """add_metadata, add_metadata_json, preset_metadata_json, export_stacks."""
    section("8. metadata and stacks")
    path = os.path.join(tmpdir, "metadata.json")
    prof = profile(activities=ACTIVITIES)
    if hasattr(prof, "preset_metadata_json"):
        prof.preset_metadata_json("preset_key", '{"stage": "before_start"}')
    prof.start()
    prof.add_metadata("run_label", "integration check")
    prof.add_metadata_json("run_info", '{"run": 7, "tags": ["a", "b"]}')
    train(bundle, steps=5)
    prof.stop()
    prof.export_chrome_trace(path)

    data, _ = read_trace(path)
    top_level = sorted(k for k in data if k != "traceEvents")
    print("  top-level keys:", top_level)
    ck("add_metadata reaches the trace", "run_label" in data)
    ck("add_metadata_json keeps its structure",
       isinstance(data.get("run_info"), dict)
       and data["run_info"].get("run") == 7,
       repr(data.get("run_info"))[:60])
    if hasattr(prof, "preset_metadata_json"):
        ck("preset_metadata_json reaches the trace", "preset_key" in data)

    # export_stacks needs verbose as well as with_stack; without verbose no
    # event carries a stack and the file comes out empty
    from torch.profiler import _ExperimentalConfig
    with profile(activities=ACTIVITIES, with_stack=True,
                 experimental_config=_ExperimentalConfig(verbose=True)) as sprof:
        train(bundle, steps=5)

    stacked = sum(1 for e in sprof.events() if getattr(e, "stack", None))
    print("  events with a stack: %d" % stacked)
    ck("verbose enables stack capture", stacked > 0, "%d events" % stacked)

    for metric in ("self_cpu_time_total", "self_privateuse1_time_total"):
        out = os.path.join(tmpdir, "stacks_%s.txt" % metric)
        try:
            sprof.export_stacks(out, metric)
            with open(out) as fh:
                lines = [ln for ln in fh.read().splitlines() if ln.strip()]
            print("  %-28s %d folded lines" % (metric, len(lines)))
            ck("export_stacks writes lines for %s" % metric, len(lines) > 0,
               "%d lines" % len(lines))
        except Exception as exc:
            ck("export_stacks writes lines for %s" % metric, False,
               "%s: %s" % (type(exc).__name__, str(exc)[:60]))


def check_toggle(bundle):
    """toggle_collection_dynamic: works for CPU, skipped for PrivateUse1."""
    section("9. dynamic toggling")
    with profile(activities=ACTIVITIES) as prof:
        train(bundle, steps=2)
        prof.toggle_collection_dynamic(False, [ProfilerActivity.PrivateUse1])
        train(bundle, steps=2)
        prof.toggle_collection_dynamic(True, [ProfilerActivity.PrivateUse1])
    ck("toggling PrivateUse1 does not raise", True)
    note("PyTorch skips non-CPU/GPU activities in its dynamic-toggle path",
         "device collection continues regardless; see the test report")

def main():
    if not torch.npu.is_available():       # driver, CANN and torch_npu all working?
        print("FAIL: NPU not available")
        return 1

    check_setup()                          # section 1: is the profiler set up right

    device = torch.device("npu:0")         # first NPU on this machine
    bundle = build(device)

    # Warm-up. The first run of any operation does one-time work: kernel lookup,
    # memory pools, library loading. Doing it here keeps it out of the traces.
    train(bundle, steps=3)

    table = ""
    # Temp dir for the trace files; deleted automatically, even on failure.
    with tempfile.TemporaryDirectory(prefix="npu_profiler_check_") as tmpdir:
        # Ordered simplest first: if section 2 fails, the rest will too, and
        # section 2 is the one to investigate.
        prof, _ = check_timeline(bundle, tmpdir)      # do kernels reach the trace
        table = check_events(prof)                    # same data read from memory
        check_schedule(bundle, tmpdir)                # profiling across cycles
        check_annotations(bundle, tmpdir)             # user labels on code regions
        check_exports(bundle, tmpdir)                 # both writers, plus gzip
        check_tensorboard(bundle, tmpdir)             # the TensorBoard helper
        check_metadata_and_stacks(bundle, tmpdir)     # custom data, call stacks
        check_toggle(bundle)                          # switching collection mid-run

    if table:                              # which kernels took the most NPU time
        section("10. NPU time by kernel")
        print(table)

    section("result")                      # every ck() above appended to CHECKS
    passed = sum(1 for _, ok in CHECKS if ok)
    failed = [label for label, ok in CHECKS if not ok]
    print("  %d of %d checks passed" % (passed, len(CHECKS)))
    for label in failed:
        print("    FAILED: %s" % label)
    print("\nRESULT:", "PASS" if not failed else "FAIL")

    return 0 if not failed else 1          # 0/1 so CI can tell without reading output

if __name__ == "__main__":
    sys.exit(main())
