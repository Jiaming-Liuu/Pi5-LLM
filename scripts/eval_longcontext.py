"""
Long-context benchmark: prefill time, decode tok/s and RAM at different context sizes,
with CPU temperature, arm clock and throttle flags logged so hot runs can be spotted.
Results saved to results/longcontext/longcontext_<model>_<timestamp>.json

Usage:
  python scripts/eval_longcontext.py
  python scripts/eval_longcontext.py --n-ctx 2048 8192 --depths 0 1024 4096
  python scripts/eval_longcontext.py --model models/Qwen_Qwen3.5-2B-Q4_K_M.gguf --max-temp 75
"""

import argparse
import gc
import hashlib
import json
import platform
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil
from llama_cpp import Llama
import llama_cpp

# sysfs paths (module-level so they are easy to point somewhere else)
TEMP_PATH    = Path("/sys/class/thermal/thermal_zone0/temp")
# Note: scaling_cur_freq is the clock the kernel asked for. When the firmware throttles
# the chip it can stay at 2400 here, so the throttle flags and temperature are what
# really decide "thermally clean"; the clock check only catches the governor backing off.
CLOCK_PATH   = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
MAXCLK_PATH  = Path("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
GOV_PATH     = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")

N_GPU_LAYERS  = 0
SAMPLE_EVERY  = 1.0      # seconds between temp/clock samples
COOLDOWN_POLL = 5.0      # seconds between temp checks while cooling down
COOLDOWN_MAX  = 900.0    # give up waiting after this long (run is flagged)
RAMP_SKIP_S   = 2.0      # ignore clock samples this long after a run starts (governor ramp-up)
CLOCK_TOL     = 0.99     # clock must stay within 1% of the max clock to count as full speed
THROTTLE_NOW  = 0xF      # vcgencmd bits that mean "happening right now"
FILLER = (
    "The quick brown fox jumps over the lazy dog. A small board can run a language model "
    "if the weights are quantized and the context is kept short. Memory, not compute, "
    "is usually the first thing to run out. "
)

DEFAULT_MODEL = "models/Qwen_Qwen3.5-2B-Q4_K_M.gguf"


def read_cpu_temp() -> float | None:
    try:
        return round(float(TEMP_PATH.read_text()) / 1000, 1)
    except Exception:
        return None


def read_clock_mhz() -> float | None:
    try:
        return round(float(CLOCK_PATH.read_text()) / 1000, 1)
    except Exception:
        return None


def read_text(p: Path) -> str | None:
    try:
        return p.read_text().strip()
    except Exception:
        return None


def read_throttled() -> str | None:
    # "throttled=0x0" -> "0x0"; None if vcgencmd is missing
    if not shutil.which("vcgencmd"):
        return None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return out.strip().split("=")[-1]
    except Exception:
        return None


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def max_clock_mhz() -> float:
    v = read_text(MAXCLK_PATH)
    return float(v) / 1000 if v else 2400.0


class Sampler:
    """Background thread: temp, clock, throttle flags and RSS once per interval."""

    def __init__(self, interval: float = SAMPLE_EVERY):
        self.interval = interval
        self.proc = psutil.Process()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self.t0 = time.perf_counter()
        self.temps, self.clocks, self.rss, self.throttle_flags = [], [], [], []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def _sample(self):
        t = read_cpu_temp()
        if t is not None:
            self.temps.append(t)
        c = read_clock_mhz()
        if c is not None and time.perf_counter() - self.t0 >= RAMP_SKIP_S:
            self.clocks.append(c)
        self.rss.append(self.proc.memory_info().rss / 1024 / 1024)
        th = read_throttled()
        if th is not None:
            self.throttle_flags.append(int(th, 16))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()   # one last sample so very short runs still have data


def wait_for_cool(start_temp: float) -> tuple[bool, float]:
    """Block until CPU temp <= start_temp. Returns (reached, seconds waited)."""
    t0 = time.perf_counter()
    while True:
        temp = read_cpu_temp()
        if temp is None or temp <= start_temp:
            return True, round(time.perf_counter() - t0, 1)
        if time.perf_counter() - t0 > COOLDOWN_MAX:
            return False, round(time.perf_counter() - t0, 1)
        time.sleep(COOLDOWN_POLL)


def make_prompt_tokens(llm, depth: int) -> list[int]:
    """Exactly `depth` tokens of plain English (at least 1 token, so depth 0 means a 1-token prompt)."""
    want = max(depth, 1)
    reps = want // 40 + 2
    toks = llm.tokenize((FILLER * reps).encode(), add_bos=False)
    while len(toks) < want:
        toks = toks + toks
    return toks[:want]


def run_one(llm, n_ctx, depth, max_tokens, args, full_clock, sampler):
    reached, waited = wait_for_cool(args.start_temp)
    llm.reset()                       # n_tokens back to 0, so no prefix is reused
    tokens = make_prompt_tokens(llm, depth)
    temp_before = read_cpu_temp()
    th_before = read_throttled()

    sampler.start()
    t0 = time.perf_counter()
    t_first, n_gen = None, 0
    for chunk in llm(tokens, max_tokens=max_tokens, temperature=0.0, echo=False, stream=True):
        if chunk["choices"][0]["finish_reason"] is not None:
            continue                  # last chunk only carries the stop reason, it is not a token
        if t_first is None:
            t_first = time.perf_counter()
        n_gen += 1
    t_end = time.perf_counter()
    sampler.stop()
    th_after = read_throttled()

    ttft = t_first - t0 if t_first else None
    dec_time = t_end - t_first if t_first else 0
    decode = round((n_gen - 1) / dec_time, 2) if n_gen > 1 and dec_time > 0 else None
    max_temp = max(sampler.temps + [temp_before or 0])
    min_clock = min(sampler.clocks) if sampler.clocks else None
    flags_now = any(f & THROTTLE_NOW for f in sampler.throttle_flags)
    clock_ok = min_clock is None or min_clock >= full_clock * CLOCK_TOL
    clean = max_temp <= args.max_temp and clock_ok and not flags_now and reached

    return {
        "n_ctx":              n_ctx,
        "depth_tokens":       depth,
        "prompt_tokens":      len(tokens),
        "ttft_s":             round(ttft, 3) if ttft else None,
        "prefill_toks_per_s": round(len(tokens) / ttft, 1) if ttft else None,
        "decode_toks_per_s":  decode,
        "tokens_generated":   n_gen,
        "rss_peak_mb":        round(max(sampler.rss), 1),
        "start_temp_reached": reached,
        "cooldown_wait_s":    waited,
        "cpu_temp_before_c":  temp_before,
        "max_temp_c":         max_temp,
        "min_clock_mhz":      min_clock,
        "max_clock_mhz":      max(sampler.clocks) if sampler.clocks else None,
        "throttled_hex_before": th_before,
        "throttled_hex_after":  th_after,
        "throttled_now_seen": flags_now,
        "thermal_clean":      clean,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      default=DEFAULT_MODEL)
    parser.add_argument("--n-ctx",      type=int, nargs="+", default=[2048, 8192, 32768], help="Context sizes to load")
    parser.add_argument("--depths",     type=int, nargs="+", default=[0, 1024, 4096, 8192, 16384], help="Prompt lengths in tokens")
    parser.add_argument("--max-tokens", type=int, default=64, help="Tokens to generate per run")
    parser.add_argument("--threads",    type=int, default=4)
    parser.add_argument("--start-temp", type=float, default=58, help="Cool down to this temp (C) before each run")
    parser.add_argument("--max-temp",   type=float, default=78, help="Runs hotter than this are flagged unclean")
    parser.add_argument("--out-dir",    default="results/longcontext")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_clock = max_clock_mhz()
    print(f"Hashing {model_path.name} ...")
    environment = {
        "model_file":        model_path.name,
        "model_size_bytes":  model_path.stat().st_size,
        "model_sha256":      sha256_of(model_path),
        "llama_cpp_python":  llama_cpp.__version__,
        "python":            platform.python_version(),
        "kernel":            platform.release(),
        "cpu_governor":      read_text(GOV_PATH),
        "arm_max_clock_mhz": full_clock,
        "ram_total_mb":      round(psutil.virtual_memory().total / 1024 / 1024),
        "swap_total_mb":     round(psutil.swap_memory().total / 1024 / 1024),
    }

    sampler = Sampler()
    proc = psutil.Process()
    memory, runs = [], []

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out_dir / f"longcontext_{model_path.stem}_{ts}.json"

    def save():
        # rewritten after every run, so a crash or Ctrl-C keeps what was measured so far
        out.write_text(json.dumps({
            "model":        model_path.name,
            "model_family": "qwen" if "qwen" in model_path.name.lower() else "other",
            "timestamp":    datetime.now().isoformat(),
            "n_threads":    args.threads,
            "max_tokens":   args.max_tokens,
            "start_temp_c": args.start_temp,
            "max_temp_c":   args.max_temp,
            "environment":  environment,
            "memory":       memory,
            "runs":         runs,
        }, indent=2))

    for n_ctx in args.n_ctx:
        depths = [d for d in args.depths if d + args.max_tokens <= n_ctx]
        skipped = [d for d in args.depths if d not in depths]
        if skipped:
            print(f"n_ctx={n_ctx}: skipping depths {skipped} (need room for {args.max_tokens} new tokens)")
        if not depths:
            continue

        print(f"\nLoading {model_path.name} with n_ctx={n_ctx} ...")
        t0 = time.perf_counter()
        llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=args.threads,
                    n_gpu_layers=N_GPU_LAYERS, verbose=False)
        load_time = round(time.perf_counter() - t0, 2)
        rss_load = round(proc.memory_info().rss / 1024 / 1024, 1)

        # Warm-up: first request touches the weights and KV pages, so RSS is read after it.
        llm("Hi", max_tokens=4, echo=False)
        rss_first = round(proc.memory_info().rss / 1024 / 1024, 1)
        memory.append({"n_ctx": n_ctx, "load_time_s": load_time,
                       "rss_after_load_mb": rss_load, "rss_after_first_request_mb": rss_first})
        print(f"  load {load_time}s  rss after load {rss_load} MB, after first request {rss_first} MB")

        for depth in depths:
            rec = run_one(llm, n_ctx, depth, args.max_tokens, args, full_clock, sampler)
            runs.append(rec)
            save()
            print(f"  depth={depth:>6}  ttft={rec['ttft_s']}s  decode={rec['decode_toks_per_s']} tok/s  "
                  f"rss={rec['rss_peak_mb']:.0f}MB  max_temp={rec['max_temp_c']}C  "
                  f"min_clock={rec['min_clock_mhz']}MHz  clean={rec['thermal_clean']}")

        del llm
        gc.collect()

    n_unclean = sum(not r["thermal_clean"] for r in runs)
    print(f"\n{len(runs)} runs, {n_unclean} flagged as not thermally clean")
    print(f"Full results saved to {out}")


if __name__ == "__main__":
    main()
