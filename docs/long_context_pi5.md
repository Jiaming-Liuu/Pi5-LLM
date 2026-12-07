# Long-context memory and speed on the Pi 5

## Summary

The README numbers are measured at `n_ctx=2048`. I wanted to know what happens to RAM, prefill time and decode speed when the same model (Qwen3.5-2B Q4_K_M) gets a longer context on the 8 GB Pi 5. Two terms used below: *depth* is how many tokens are already in the prompt before generation starts, and `n_ctx` is the context window the model was loaded with, i.e. the maximum it can hold.

What I found:

- **Memory is not the limit.** Loading with `n_ctx=32768` takes about 3.1 GB of RSS, and with 8192 tokens actually in the prompt it peaks at 3.3 GB. Going from `n_ctx=2048` to 32768 adds only about 0.4 GB.
- **Time is the limit.** Prefill runs at roughly 47 tok/s at depth 1024 and falls to about 30 tok/s at depth 8192. Reading an 8192-token prompt took 278 s before the first token appeared.
- **Decode slows down gently** with depth: 7.4 tok/s with an empty prompt, 6.0 tok/s at depth 8192.
- **Heat gets in the way.** With 4 threads, any prefill of 1024 tokens or more pushed the CPU to 82-86 °C even with the fan at full speed, so those rows are marked as not thermally clean. With 2 threads it still reached 75 °C within 10-20 s of prefill starting.

Every run logs CPU temperature, clock and throttle flags once per second, because a hot run is not comparable to a cool one. Runs that were hot are kept in the data and marked.

## What was measured and how

Hardware: Raspberry Pi 5, 8 GB, stock clocks (2.4 GHz max), fan-cooled, fan forced to full speed during the runs (about 5600 rpm). Room temperature was not recorded.

Software: Raspberry Pi OS (Debian 13, kernel 6.12.47), Python 3.13.5, llama-cpp-python 0.3.38, CPU governor `ondemand`. The model is `Qwen_Qwen3.5-2B-Q4_K_M.gguf` from `bartowski/Qwen_Qwen3.5-2B-GGUF`, sha256 `57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8`. The same details are in the `environment` block of each result file.

For each `n_ctx` the model is loaded once, and RSS is read after load and after a short first request. Then, for each depth, the script resets the context, builds a prompt of exactly that many tokens from repeated plain English text, and generates 64 tokens at temperature 0. Time to first token is the prefill time for that depth. Decode speed is measured over the tokens after the first one. Depth 0 uses a one-token prompt, so its prefill speed means nothing and is left out below.

Thermal protocol: before every run the script waits until the CPU is at or below 58 °C (it gives up after 15 minutes and flags the run). A background thread samples temperature, clock and `vcgencmd get_throttled` once per second. A run is marked clean only if the temperature stayed at or below 78 °C, the clock stayed within 1% of the maximum, no throttle bit was active, and the start temperature was reached. One caveat: the clock is read from `scaling_cur_freq`, which is what the kernel asked for, and it stayed at 2400 MHz even in runs where the firmware reported throttling. So in practice the temperature and the throttle bits decide the flag, and the min-clock column below is not evidence that the chip really ran at full speed.

## Results

Qwen3.5-2B Q4_K_M, 4 threads. Memory is process RSS, so it includes the memory-mapped model file.

| n_ctx | Load time (s) | RSS after load (MB) | RSS after first request (MB) |
| ----: | ------------: | ------------------: | ---------------------------: |
| 2048  | 3.9 | 2694 | 2701 |
| 8192  | 3.9 | 2783 | 2789 |
| 32768 | 4.0 | 3096 | 3102 |

Prefill and decode by depth, loaded with `n_ctx=32768`, one run per row. Each row is a single generation of 64 tokens.

| Depth (tokens) | Prefill time (s) | Prefill tok/s | Decode tok/s | Peak RSS (MB) | Max temp (°C) | Thermally clean |
| -------------: | ---------------: | ------------: | -----------: | ------------: | ------------: | --------------- |
| 0    | 0.19 | n/a  | 7.38 | 3105 | 75.5 | yes |
| 1024 | 21.9 | 46.8 | 7.18 | 3160 | 84.2 | no  |
| 4096 | 111  | 36.8 | 6.58 | 3204 | 85.3 | no  |
| 8192 | 278  | 29.5 | 5.97 | 3279 | 86.5 | no  |

The same depths measured with `n_ctx=2048` and `n_ctx=8192` (where they fit) came out within about 1-2% on prefill and decode, so the window size itself costs very little speed. Those rows are in `results/longcontext/qwen3.5-2b-q4_k_m_t4.json`.

2 threads, `n_ctx=8192`, with the run aborted if the CPU reached 75 °C:

| Depth (tokens) | Decode tok/s | Max temp (°C) | Outcome |
| -------------: | -----------: | ------------: | ------- |
| 0    | 7.63 | 65.0 | clean |
| 1024 | n/a  | 75 | aborted during prefill |
| 4096 | n/a  | 75 | aborted during prefill |

Two threads decode slightly faster than four at depth 0 (7.63 against 7.4 tok/s), which fits decode being limited by memory bandwidth and not by cores. But two threads did not fix the heat: prefill reached 75 °C within 10-20 s. The aborted depths are listed under `skipped_runs` in the 2-thread JSON.

## Notes and limitations

- This is one model, one board and one quantization, and each row is a single run, so differences of a few percent are noise.
- The prompt is synthetic repeated text. The numbers say what long context costs, not how well the model answers at long context.
- Depths 16384 and above were not measured. The 4-thread run already took a long time at 8192, and I stopped pushing the board that hot. The script's default depth list includes 16384 if you want it.
- Repeating an identical 256-token prompt took about 5.0 s every time, whether or not the context was reset. So llama-cpp-python was not reusing a cached prefix for this model, and the depths above are real prefill times. The script still resets the context before each run as a safeguard.
- Generation can stop early if the model emits an end-of-sequence token; `tokens_generated` in the JSON shows when that happened.
- On this board, long prefill is hot work. An earlier full sweep without the fan forced to maximum reached 80-85 °C and 1500 MHz. Real use at long context will want either fewer threads, a shorter prompt, or better cooling than I had.

## How to reproduce

From the project root with the venv active and the model in `models/`:

```bash
python scripts/eval_longcontext.py \
    --model models/Qwen_Qwen3.5-2B-Q4_K_M.gguf
```

The defaults are `--n-ctx 2048 8192 32768`, `--depths 0 1024 4096 8192 16384`, `--max-tokens 64`, `--threads 4`, `--start-temp 58` and `--max-temp 78`. A smaller and cooler check:

```bash
python scripts/eval_longcontext.py --n-ctx 2048 8192 --depths 0 1024 --threads 2
```

Results go to `results/longcontext/longcontext_<model>_<timestamp>.json`. Depths that do not leave room for `--max-tokens` new tokens in a given `n_ctx` are skipped. Close other heavy processes first, and note your cooling setup, since it changes the thermal results.
