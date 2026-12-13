# tightfit-engine

![tightfit-engine runs Qwen4-35B-A3B on a Vega 8 integrated GPU](assets/banner.svg)

An inference engine for **Qwen4-35B-A3B** on an integrated **Vega 8** GPU (gfx90c), written in Rust with hand-written HIP kernels.

This is my personal solution for my own machine. It is published as is: one model, one GPU architecture, Linux only, no support promised.

## What it does

- Runs a 35B mixture-of-experts model (GSQ-RCO IQ3_XXS quantization) with the DFlash2 draft model on an APU with shared memory.
- OpenAI-compatible API (`/v1/chat/completions` with streaming and tool calls, `/v1/models`).
- Image input (the model's vision encoder, on the GPU).
- Web chat with live metrics, and an admin page for API keys with limits and usage statistics. Both in English and Russian.
- Several chats at once; past chats are cached in RAM and on SSD, so a repeated prefix is not read again.
- Context up to 262144 tokens.

## Requirements

| | |
|---|---|
| GPU | Vega 8 (gfx90c). Tested on a Ryzen 7 5700U. Other gfx90c APUs are untested; other GPUs are not supported. |
| RAM | 40 GB, dual channel, is what is tested. The start script refuses below 36 GiB. |
| OS | Linux with the `amdgpu` driver and `/dev/kfd`, Docker, `python3` |
| GPU memory limit | GTT of about 19 GB (kernel parameter `amdgpu.gttsize`) |
| Disk | 38.9 GB for the model files, plus the build image |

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
