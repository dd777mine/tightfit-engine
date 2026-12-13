# tightfit-engine

![tightfit-engine runs Qwen4-35B-A3B on a Vega 8 integrated GPU](assets/banner.svg)

An inference engine for **Qwen4-35B-A3B** on an integrated **Vega 8** GPU (gfx90c), written in Rust with hand-written HIP kernels.

This is my personal solution for my own machine. It is published as is: one model, one GPU architecture, Linux only, no support promised.

## What it does

A 35B mixture-of-experts model (GSQ-RCO IQ3_XXS) on an APU with shared memory, with an OpenAI-compatible API, a web chat and an admin page. Context up to 262144 tokens.

### It does not read the same text twice

Reading the prompt is the slow part on a small GPU, and agents such as coding assistants send the whole history again on every turn. So the engine keeps what it has already read.

- **Live chats stay in GPU memory.** The next turn of a chat continues where it stopped.
- **Replies are remembered exactly as the model produced them.** A client sends a reply back as plain text, which does not always turn into the same tokens; the engine matches it to the stored tokens, so the cache is not lost after every answer.
- **A shared beginning is stored once.** Two programs or users with the same tool list and system prompt reuse each other's work. If two such requests with a long common start (512 tokens or more) arrive together, the second waits for the first to read the common part instead of reading it in parallel.
- **RAM and SSD levels.** Finished or idle chats move to RAM and then to SSD. A record on SSD holds only what is new compared with the record it continues, records are written in the background, survive a server restart and expire after 14 days or when the size limit is reached (15 GB in `run/serve.sh`).
- **Switching the reasoning effort** reuses a previously read prefix where it can.
- **Images too.** Chats with images are cached like text chats, and a recently encoded image is not encoded again.

In an earlier build an 8330-token prefix came back from SSD after a restart in 0.3 s, and a second request sharing a 4835-token beginning took 0.7 s instead of 17 s. A very long chat is large on disk (about 0.9 GB at 150K tokens) and takes much longer to load back.

### Several chats at once

- Chats are created on request and share one memory pool (`TIGHTFIT_KV_GB`); each grows as its history grows.
- The answers of all active chats are computed in **one batch**: the large matrices and experts run once per batch, and the number of GPU kernel launches does not grow with the number of chats.
- Short prompt tails are read inside the same batch; long prompts are read in pieces between batches, so one long prompt does not freeze the others.
- When memory or slots run out, the longest running reply is **paused and parked** (in RAM, then on SSD) and resumed later, so waiting requests are not stuck behind it.
- A client that disconnects stops using the GPU.

Measured in an earlier build (16 chats against one at a time, 128-token replies, median of 5 alternating runs, 25 W, a different fine-tune of the same model): total output 48.8 tokens/s against 18.0, and the first token after 9 s against 19 s. Several chats work, but this is the least polished part: long sessions that do not fit together take turns.

### Speed tricks

- **Draft model (DFlash2) with a tree of guesses.** The small model proposes several tokens ahead, including alternative branches, and the main model checks all of them in one pass. The main model checks every token itself, so the draft model is there for speed only.
- **Two memory zones.** The hottest data is placed in the faster part of RAM; with the tested setup all experts fit there.
- **The n-gram table stays on disk** (21.8 GB of the 38.9 GB of model files) and only the needed rows are read, so it does not have to fit in RAM. An NVMe SSD is assumed.
- **Compressed KV cache** (see Accuracy).
- Hand-written kernels for gfx90c.

### API, web chat, admin

- `/v1/chat/completions` with streaming, tool calls, reasoning effort (`off`, `low`, `high`, `xhigh`) and image input; `/v1/models`; `/health`; `/metrics`.
- **Web chat:** streaming replies with a stop button, reasoning effort and temperature, and a live panel: prompt and reply speed, speed history, GPU clock, temperature and power, memory use. Text only: send images through the API.
- **Admin page** (`/admin`): create, disable, reissue and delete keys; per key, limits on requests per minute, parallel requests, reply length and tokens per day, an expiry date and a forced reasoning effort; usage statistics for 30 days. Keys and the password are stored only as hashes.
- Both pages are in English and Russian.

## Requirements

| | |
|---|---|
| GPU | Vega 8 (gfx90c). Tested on a Ryzen 7 5700U. Other gfx90c APUs are untested; other GPUs are not supported. |
| RAM | 40 GB, dual channel, is what is tested. The start script refuses below 36 GiB. |
| OS | Linux with the `amdgpu` driver and `/dev/kfd`, Docker, `python3` |
| GPU memory limit | GTT of about 19 GB (kernel parameter `amdgpu.gttsize`) |
| Disk | An SSD, preferably NVMe: 38.9 GB for the model files, up to 15 GB of chat cache, plus the build image |

### Memory layout: read this if your RAM differs

With unequal memory modules, such as 8 + 32 GB, only part of the RAM runs in dual-channel mode and is noticeably faster. The engine places the weights there **by itself**: no setup is needed. At start it takes most of the free memory for a moment, looks at the physical addresses, keeps the fast pages for the model and gives the rest back (with the optional kernel parameter `numa=fake=8` it uses the memory nodes instead).

The built-in start of the fast area is for **8 + 32 GB** (physical address 24.75 GiB). For another configuration set it by hand, in GiB:

```bash
TIGHTFIT_FAST_FROM_GB=8.75 TIGHTFIT_ZONE=1 run/serve.sh
```

or put `TIGHTFIT_FAST_FROM_GB=8.75` into `tightfit.conf`.

- **Two equal modules** (all memory is dual-channel): set `0`.
- **Unequal modules:** a starting guess is *top of physical RAM minus twice the smaller module*; the top is usually a little above the installed amount (40.75 GiB for 40 GB here). For 8 + 16 GB that gives 8.75. This rule comes from one machine and is not verified on others.
- With `TIGHTFIT_ZONE=1` the start-up log shows how much fast memory was found. Compare the prompt speed of a few values to confirm.
- Do not use `numa=fake=8` with a hand-set value.

## Quick start

Download the model files (38.9 GB; the script shows the size and asks first):

```bash
run/download.sh
```

Build inside a container (nothing is installed on the host):

```bash
run/build.sh
```

Check the machine, then start the server:

```bash
run/serve.sh --check
run/serve.sh
```

The web chat is at `http://127.0.0.1:8090/`. On the first start an API key is written to `api_keys`; every API request needs it. Open `/admin` to set the administrator password (you will be asked for an existing key).

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Authorization: Bearer $(cut -d: -f2 api_keys | head -1)" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

To listen on your local network too: `TIGHTFIT_HOST=<your-LAN-address> run/serve.sh`.

## Speed

Measured on a Ryzen 7 5700U (Vega 8) with 8 + 32 GB DDR4: the regular GSQ-RCO model, the settings of `run/serve.sh`, 262144-token context, kernel parameter `numa=fake=8`, chip power limit raised to **25 W**.

The engine does not change power limits. At a stock limit (12 W on this laptop-class chip) expect less: an earlier build read a 4096-token prompt at 246 tokens/s at 12 W; this build has not been measured there.

Measured with the bundled `q4-bench` tool, not through the HTTP server.

Prompt reading, median of 5 runs:

| Prompt length | tokens/s |
|---|---|
| 512 | 283 |
| 4096 | 293 |
| 16384 | 271 |

Reply generation, greedy, 256 tokens. The draft model helps more the more predictable the text is:

| Text | with draft model (3 runs) | without (1 run) |
|---|---|---|
| Code | 30.2 | 13.9 |
| English prose | 23.2 | 14.0 |
| Russian prose | 20.4 | 14.0 |
| Code after 4.5K tokens of context | 21.6 | 12.9 |

## Accuracy

The engine trades precision for speed (packed activations, a compressed KV cache). Against llama.cpp on two reference texts, the greedy next token matched in 188 to 196 of 200 positions on the first and 184 to 189 of 196 on the second, across development builds. The exact settings of this release have not been re-checked. Long-context quality has not been checked against a reference.

The KV cache of the full-attention layers is rotated with a Hadamard transform (256) and then quantized. With `run/serve.sh`, keys take **4 bits** and values **3 bits** per number. `TIGHTFIT_K=8` keeps keys in 8 bits and `TIGHTFIT_V=4` gives values 4 bits, both at the cost of memory.

## Settings

All settings are `TIGHTFIT_*` environment variables or lines in `tightfit.conf` in the repository folder; the environment wins over the file. The full list with descriptions is in [crates/tightfit-hip/src/config.rs](crates/tightfit-hip/src/config.rs).

## Security

- The server listens on `127.0.0.1`. A second, local network address is added only if you set `TIGHTFIT_HOST`, and only with API keys.
- There is **no TLS**: keys and passwords travel in plain text. Do not expose the server to the internet; use a VPN or a reverse proxy with HTTPS.
- Downloading images by `http(s)` URL is off by default (`TIGHTFIT_IMAGE_URL`), so a client cannot make the server reach into your network.
- The container runs with `SYS_ADMIN` and without a seccomp profile: the engine reads physical page addresses to place the weights in the faster memory.

## Known limitations

- The install scripts have been tried on one machine only, with the model files already in place: the download of the full set has not been run end to end.
- With several chats in one batch, a few percent of tokens can differ from what a single chat would produce.
- The on-device test of the GPU vision encoder is not passing reliably and has not been investigated.

## License and credits

MIT, see [LICENSE](LICENSE). Third-party code and the sources of ideas are listed in [NOTICE](NOTICE): llama.cpp / ggml, stb_image, [Strata](https://github.com/Niko1221/Strata) and [GCNStrata](https://github.com/0FL01/GCNStrata).

The model weights are not part of this repository and have their own licenses (Apache-2.0 at the time of writing).
