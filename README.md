# Proteus

An inference engine for GGUF models in C11, and a native X11 desktop app with a
chat tab and an agent tab. The weights are read from disk while the model runs,
so a 14B model runs in about 1.4 GB of RAM and a 24B file in 1.5 GB on this
15 GiB laptop. A model whose file fits in RAM is read once and kept whole, which
is faster. Every rate is in `BENCHMARK.md`.

There is no inference library here. The file reader, the tokenizer, the forward
pass and every kernel are in this tree.

## Requirements

- Linux on x86-64. The SIMD backends are x86; there is no aarch64 or RISC-V build yet.
- `cc` (gcc 13 or newer, or clang 16 or newer), `make`, and the libX11 headers.
- For `run_command` containment: a kernel with Landlock (5.13 or newer). Without
  it, commands are refused rather than run uncontained.

## Build

    make -j8            # ./proteus
    make check          # math, model, parser, paths, cage, agent surface
    make bench
    make repeatcheck    # 128 tokens per model, fails on a repeat loop
    make reasoncheck    # Kimi reasoning split: CLI and streaming chat (slow)

Each backend is one translation unit with exactly its own ISA flags. There is no
`-march=native` anywhere.

The floor is x86-64 with SSE2, so a Phenom II or an Athlon II from 2009 runs the
`sse2` backend, or `scalar` when even that is not there. The pick is CPUID at
start: sse2, sse41, avx, avx2 (with FMA) and avx512, each taken only when the
cpu and the OS report it. Objects that need a newer instruction set stay linked
in, so they must never be called on an older cpu: the AVX-VNNI entry check and
the AVX-512 one are reached only through the avx2 and avx512 backends, and
`--isa list` asks the chosen backend instead of calling them. The Q4_K int8
kernel exists on sse41, avx, avx2 and avx512, and in plain C on scalar. A sse2
cpu has no int8 kernel and runs the float Q4_K kernel, which every backend has.

## Run

    ./proteus -m Models/model.gguf -p "explain the rope scaling" -n 64
    ./proteus --gui -m Models/model.gguf
    ./proteus --agent "add a test for the parser" -m Models/model.gguf
    ./proteus --inspect Models/model.gguf
    ./proteus --help

`--agent` runs the tool loop without the window and prints every step. Add
`--agent-ro` for reads only, `--agent-no-cmd` to keep writes but stop commands,
or `--no-compact` to drop old steps instead of summarising them.

`--vault <name>=<folder>` gives the agent a memory vault: a folder of `.md`
notes, usually an Obsidian vault, outside the project. Give the option up to four
times. A tool call that adds `"vault": "<name>"` reads, lists or writes in that
folder; a call without it stays in the project. `..`, absolute paths and links
out of the vault are refused, as they are for the project, and `run_command`
stays in the project. The window has the same list: on the Agent tab, `+ folder`
adds a vault and a click on a vault name removes it. A name that is already in
the list is not used again: the program says so, and the first vault keeps its
folder. The list lives in `gui.conf`
as one `vault <name> <folder>` line each.

`--approve` asks on the terminal before every `write_file` and `run_command`, and
prints what the call would do first: the file and its byte count, or the command
line. Answer `y` to let it run. It is off unless you ask for it. The window has
the same check and starts with it on: `ask first` in the AGENT panel, and a
dialog that shows the same line with `Allow once` and `Refuse`. Escape refuses.
Read the line before you allow it: a page or a note can talk the model into a
call, and this dialog is what stops it.

`--chat` reads one line a turn from the input and prints the reply. The session
keeps the conversation, so the next line continues it. It takes `--image`,
`--audio` and `--video` too: every line is sent with those assets, and a line
without the matching markers gets them first. The assets are encoded again at
every turn, so each turn costs the extra seconds of one tower pass.

`--serve <port>` runs a local HTTP API on `127.0.0.1` only: `/health`,
`/v1/models`, `/completion` and `/v1/chat/completions`, with SSE token
streaming when `stream` is true. It uses one model and the same memory plan as
the CLI.

`--quantize <type> -m <src.gguf> --out <dst.gguf>` rewrites a GGUF file to
`f32`, `f16`, `bf16`, `q4_0`, `q8_0`, `q4_k`, `q5_k`, `q3_k` or `q2_k`. The
reader now runs Q5_K, Q3_K and Q2_K weights in every backend.

`--grammar <file>` constrains a reply with GBNF grammar text, and
`--json-schema <file>` converts a JSON schema to a grammar. Other sampling
controls are `--min-p`, `--presence-penalty`, `--frequency-penalty`,
`--typical`, `--stop` (up to 8 strings) and `--logit-bias id=value,...`.

A file that is larger than the memory plan can now keep a selective resident
part: output and token rows, attention weights, shared experts and hot routed
experts stay in RAM while the rest still streams. A light adaptive layer runs on
top of that static choice: it tracks reuse and observed disk wait for streamed
dense tensors, promotes hot ones into a small adaptive budget after two uses
with real wait, and demotes them after eight passes without a use. Routed expert
slices keep their own hot LRU set. The read queue uses six I/O slots and looks
up to eight cache entries ahead (four chunks in prefill, two in decode), and
k/v planning runs before selective residency: an explicit `--ctx` reserves its
context bytes first, while the default context reserves up to a quarter of the
plan so resident weights still get room. This keeps the low-RAM promise and cuts
disk reads.

The one-shot status line reports disk I/O seconds and GB/s, kernel and disk-wait
shares, the resident/cache/disk byte split, and the cache hit/miss counts.
`--diag` adds a per-run breakdown of tokenize, sampling, compute and disk wait;
in one-shot runs it also shows the adaptive segment count, promoted/demoted
counts, and the adaptive budget. The chat and image CLI runs print the same
tokenize/sampling/prefill/kernel/disk-wait and weight-share breakdown.

Model support now includes fused `attn_qkv`, yarn/llama3/dynamic rope scaling,
generic sliding-window attention, Gemma-style sandwich norms and soft cap, and
shape-driven support for newer dense and MoE layouts. The tokenizer reads
common `tokenizer.ggml.pre` split families, and a GGUF `tokenizer.chat_template`
is rendered with a small built-in Jinja subset before the built-in families
are used as a fallback.

The tools open a regular file only: a fifo, a socket or a device is refused, so
an unusual file in the project cannot stall the loop. `run_command` starts only
after Landlock is on; if a rule fails to install, the command is refused with
the path and the error, not run in a half-built cage.

## The window

Two tabs: chat, and agent. `Ctrl+1` and `Ctrl+2` switch, `Ctrl+O` opens the
project picker (type a new name and press Enter to make the folder). The stats
panel follows the active tab.

Settings live in `gui.conf` next to the binary:

    model <file in Models/>
    ctx 0                 # 0 means the model's own limit
    tools 1               # 0 makes the agent read-only
    steps 6               # agent steps per task
    tok 256               # tokens per reply
    temp 0.300
    topp 0.950
    greedy 0
    project <folder>      # where the tools work

## The agent tools

| tool | what it does |
| --- | --- |
| `read_file` | one file, optional start line and count |
| `list_dir` | a folder, one entry per line |
| `write_file` | replaces a file whole, 200 KB limit per call |
| `run_command` | one shell line, 15 s limit, output returned |

**Safety.** Paths are resolved with `realpath` and confined to the project: a
symlink inside the project that points outside is refused, and the tools open
the resolved path, not the text the model sent. `run_command` runs its shell
under a Landlock rule set: the project is writable, `/tmp` and `/dev` are
writable, the system folders are readable, and the home folder is not. Writes
replace a whole file with no confirmation and no diff, so keep the project in
version control.

**Compression.** When the conversation no longer fits the context, the model
summarises the older half into one line and the loop carries on. The summary
keeps the goal, the files and what failed; the exact wording goes. The chat tab
does the same.

**Context.** The context is the model's own limit by default, unless the plan
cannot hold that many tokens. The k/v cache is not reserved up front: it grows
as tokens arrive and may take at most 60% of the memory that is free at that
moment. The model's own widths say what one token costs (`--inspect` prints the
number), so when no length is asked for, open picks the longest context that
fits the plan and prints the choice. It counts the bytes the store will use: a
dense model on 16-bit rows needs two bytes per value, so the plan gives it twice
the context (BENCHMARK.md 9k). When even that choice cannot reach the
model's own limit, a latent model (deepseek2) stores its latent rows as q8: one
byte per value and one scale per 32 values, with the rope key left float. That
takes Kimi from 60.8 to 21.9 KiB per token, so its 131072 token context fits.
The store is chosen by the model and the plan, never by the file size; the
float rows stay the default everywhere else. `MH_KV_Q8=0` or `1` forces one
side for a comparison run. A k/v row is a latent plus a rope key for
deepseek2, and a k row plus a v row for the other models.

A second store cuts the other models. When one token's rows times the context
reach 16 MiB, a dense model keeps its k and v rows as 16-bit halves: the same
rows in the same places, two bytes per value, converted back on the read. A half
keeps 11 bits of mantissa, which is far more than attention needs, and the logits
stay inside 4e-4 of the largest against the float run. A latent model and gemma-4
(PLE) keep float rows, because their rows are not plain k and v. `MH_KV16=0` or
`1` forces the answer, and `--refcheck` always uses float rows so that it
measures the math and not the cache. Half the bytes is half the read: on the
1.3B at 600 positions a token falls from 147 to 120 ms, and the memory plan
counts two bytes per value, so the same memory holds about twice the context:
the 8B reaches 50688 tokens instead of 25088, and the 14B holds its whole 32768
(BENCHMARK.md 9k).

**Memory.** One plan divides one total. The total is 85% of free memory at load,
hard capped at the total ram less a 2 GiB reserve that stays with the system. Every large allocation also
checks the memory free at that moment, so memory another program takes later
makes the resident copy and the k/v growth smaller, and never feeds the OOM
killer. The resident copy of the weights
may take up to half of it, the block cache gets a quarter, and the k/v cache
grows into the rest, never over 60% of what is free at that moment. A growth
counts the old rows and the new rows together, because both are mapped while the
copy runs. The process also gets a hard cap on its address space (the total plus
512 MiB), so a request past the plan fails with a message and never feeds the
OOM killer. The load prints one line with the shares and the cap. `--mem <mib>`
and `MH_MEM_ALLOW_MB` pin the total; `MH_KV_ALLOW_MB` pins the k/v share, for
tests.

The read path has two choices, and a routed model gets the page cache when its
file fits in memory: it reads a part of the file per token, so the cache can
keep that part. A dense model reads its whole file every token and would push
the cache out, so it keeps O_DIRECT. On this laptop Kimi (9.8 GiB) goes through
the page cache and the dense 8B, 14B and 24B stream. The page cache costs no
RSS of this process.

A routed model gets a 2 MiB weight chunk instead of 16 MiB, because its expert
blocks are about 1.6 MiB and a smaller chunk holds far more of them in the same
cache. On Kimi that is 0.79 to 0.97 tok/s at the same RSS; `--chunk <mib>` sets
it by hand. A smaller cache means more disk reads on a streamed model. `--cache <mib>`
sets the cache by hand, and a size you name goes past the plan's own quarter.
The plan still keeps a tenth of the total for the k/v cache, so a larger cache
shortens the context. `BENCHMARK.md` §6b measures it on the 14B: about 1600 MiB
and 0.25 tok/s against 4000 MiB and 0.28, with the k/v cache down from 12800 to
6400 tokens. The same rule decides whether a file is held whole: a 4.7 GiB
model now streams on this laptop because it is over half of the plan, which
costs it decode speed. `--mem <mib>` raises the plan when the machine has room,
and a raised plan is what lets that file stay whole.

## Images, audio and video (multimodal models)

A multimodal model is two files: the text model, and its mmproj with the vision
and/or audio half. Give both, and put `<image>`, `<audio>` or `<video>` where
the asset belongs:

    ./proteus -m Models/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
        --mmproj Models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf \
        --image photo.jpg -p "<image> what is in this picture?" -n 128
    ./proteus -m Models/LFM3-Omni-2B-Q8_0.gguf \
        --mmproj Models/mmproj-LFM3-Omni-2B-F16.gguf \
        --audio talk.wav -p "Transcribe this audio." -n 128
    ./proteus -m Models/LFM3-Omni-2B-F16.gguf \
        --mmproj Models/mmproj-LFM3-Omni-2B-F16.gguf \
        --speech out.wav -p "Hello world."

Up to 16 assets can be attached. Give several paths with commas:
`--image a.png,b.png`, `--audio a.wav@0-3,b.wav@2.5-6.5` or
`--video clip.y4m@0.5-2.5` (an `@S-E` suffix selects an audio or video segment
in seconds). Markers are `<image>`, `<audio>`, `<video>`, or numbered
`<image:N>`, `<audio:N>`, `<video:N>` (1-based within that kind);
`<audio:N:S-E>` and `<video:N:S-E>` select a segment inline. A video segment
keeps the tower slices whose time span overlaps `[S,E)` and is an error when it
selects no slice. A marker without an asset is an error, and an attached asset
of a kind with no marker gets markers for all assets of that kind first.
Repeated markers reuse the same encoded rows. A chat history keeps each turn's
assets: the window and CLI bind old markers to the asset list that was current
when the turn was sent. `--max-pixels` caps the size sent to the vision tower
(default 589824, near 768x768) for each image or video frame; a larger image
takes longer.

Audio is a WAV file: PCM 8/16/24/32-bit, float 32/64-bit, mu-law, A-law,
`WAVE_FORMAT_EXTENSIBLE` with a PCM/float subformat, any channel count and
sample rate. Raw 16-bit mono 16 kHz `.pcm`/`.raw` files work, and `-` reads WAV
from stdin. It is mixed to mono and resampled to 16 kHz in this tree. The two
audio towers have their own mel frontends: `gemma4a` (128 bins, HTK mel, natural
log, 30 s chunks) and `lfm3a` (128 bins, Slaney mel, log10, floored). Input is
capped at 600 s, and malformed or truncated chunks are refused with a message.
An LFM3-Omni projector with `lfm3a_gen` can also speak: `--speech out.wav -p
text` runs the text model to make hidden rows, the depthformer samples 12 audio
codes per frame with MaskGIT, the LiquidCodec decoder turns them into six polar
spectra, and a host ISTFT (1280-point FFT, hop 320) emits 24 kHz PCM. The WAV is
16-bit mono. `--voice female|male`, `--lang <code>` (default `en` = American
English) and `--speech-frames <n>` (default 512) set the prompt voice and
language and the frame limit. This path needs a projector with `lfm3a_gen`; a
projector without it is refused with a message.

Video is a folder of images (natural name order), an 8-bit 4:2:0 `.y4m` file,
an AVI file with MJPEG frames, or one image as a one-frame video. Frames are
decoded one at a time and scaled while decoding to `--max-pixels`; at most 64
evenly spaced frames are kept by default (`--video-frames N`). FPS and frame
times are kept by the loader. An AVI with an audio track can also be passed to
`--audio` (PCM16 audio frame gathering is supported). `qwen3vl_merger` and
`lfm3vl` pair frames in twos and put the two temporal patches on two frames; an
odd last frame is paired with itself. `gemma4v` and `kimivl` encode each frame
on its own. `gemma4v` uses its image blocks for video, so the model sees image
tokens, not video tokens.

Encoded image, audio and video rows are cached in memory by path, size, mtime,
pixel budget and frame limit, so a repeated asset in a prompt or the next turn
does not run the tower again.

A projector must match its text model. The vision towers are
`qwen3vl_merger`, `gemma4v`, `kimivl` and `lfm3vl`; the audio towers are
`gemma4a` and `lfm3a`. Any other type is refused with a message that names it.

In the window, type `/mmproj <file>` and `/image <file>`, `/audio <file>` or
`/video <path>`, then a message. A message without markers gets the attached
assets first. `/noimage`, `/noaudio` and `/novideo` clear them. The projector,
image, audio and video paths and the video frame limit are written to
`gui.conf`. The status line shows the attachment name, file size and audio
length. Stop cancels a run between tower slices, so a slow multi-frame video
does not have to finish. Earlier turns keep their own media when a later turn
switches to another file.

What runs: four vision towers and two audio towers.

- `qwen3vl_merger`: the patch embedding (the two temporal halves of the conv3d,
  summed for one still image), the learned position grid read with bilinear
  weights, 27 pre-norm blocks with a fused qkv and 2D rope, the 2x2 merge, and
  the two matvecs into text space. The three deepstack mergers feed the model's
  first text layers, and every image token carries its own three rope
  positions: time, row and column. The text model turns each pair of a head
  with one of those three streams, interleaved as qwen3vl trains them (pair 0
  time, 1 row, 2 column, and the rest of the head time).
- `gemma4v`: the patch conv, two axial position tables looked up as they are,
  16 blocks with separate q/k/v, a norm on q and one on k, a weightless norm on
  v, an axial rope, and a norm before each residual. Every matvec clamps its
  input and its output between the limits the file keeps next to the weight.
  Then a 3x3 average pool, a scale of sqrt(768), one norm and one projection.
  The image turns are plain positions, so the marker tokens are `<|image>` and
  `<image|>` and each image row takes the per layer row of token 0.
- `kimivl` (MoonViT): the patch conv with its bias, the learned 64x64 position
  grid read with bilinear weights, 27 pre-norm blocks with separate q/k/v and a
  plain 2D rope, then a 2x2 merge, one norm per patch and a two matvec mlp into
  2048 wide rows. The marker tokens are `<|media_start|>`, `<|media_pad|>` and
  `<|media_end|>`.
- `lfm3vl`: the two patch convs (one per temporal slice, summed for one still
  image), one norm on the patch rows, 14 blocks that alternate a gated 3x3
  depthwise conv over the patch grid (8) with grouped attention (6) using a
  norm on q and k and an axial rope of theta 1e6 (row on the first quarter of
  the head, column on the next), a gated silu feed forward, then a plain layer
  norm, a 2x2 merge in raster order and two matvecs with a gelu between. The
  marker tokens are `<|vision_start|>`, `<|image|>` and `<|vision_end|>`, and
  the image rows take plain 1D positions.
- `gemma4a` (audio): the two conv stacks, the input projection, 12 Conformer
  blocks (feed forward, attention with relative position softmax and clamp,
  convolution module) with the stored clamp limits, then the projection to text
  width. The marker tokens are `<|audio>` and `<audio|>`, and the rows take
  plain 1D positions.
- `lfm3a` (audio): the conv frontend, 14 convolution blocks and 3 attention
  blocks, the final layer norm and the mlp into text width. The marker tokens
  are `<|vision_start|>`, `<|audio|>` and `<|vision_end|>`, and the rows take
  plain 1D positions.
- `lfm3a_gen` (speech output): the 3-layer depthformer over 12 codebooks with
  MaskGIT 4/4/4 sampling, the 12-code FSQ table, the LiquidCodec decoder
  (layers of short causal conv and sliding-window attention of 30 tokens), and
  the streaming host ISTFT.



Images may be PNG, JPEG, BMP, PPM or PGM. The decoding is in this tree: no
image library is used. A 384x384 image takes about 25 s with qwen3vl (144 rows),
40 s with kimivl (196 rows) and 5 s with gemma4v (64 rows) on an i7-1365U. A
tower that makes more rows does more work, and the text model sees that many
positions. lfm3vl took 78 to 100 s for a 768x768 image (576 rows) on the same
chip. An image turn makes the k/v cache start from zero.

The chat templates follow the arch and the vocabulary: gemma 4 uses
`<|turn>user` and `<turn|>`, older gemma uses `<start_of_turn>`, kimi uses
`<|im_user|>` and `<|im_middle|>`, lfm3 uses ChatML and opens the reply with
`assistant\n` and an empty ` thinking</think>` block, and a llama-arch file whose vocabulary holds
`[INST]` is a Mistral-family prompt (Devstral is one, and it used to get the
deepseek `### Instruction` form). `<turn|>` and `<|im_end|>` are stop tokens.
`--inspect` prints the template it picks, so the choice can be checked on any
file without a run.

Kimi-VL keeps its turns as `<|im_user|>user<|im_middle|>` + text + `<|im_end|>`,
and the template always opens with a system turn, so a turn without a system
text gets `<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>`. Its
reply lives in two blocks: `◁think▷` reasoning `◁/think▷` answer. Those markers are
plain text, not tokens, and the model writes the opening marker itself, as its
model card says. So the assistant turn ends at
`<|im_assistant|>assistant<|im_middle|>` and nothing may add the marker: a
prefill there hides a prompt that is one token off.

When a reply starts with `<think>` or `◁think▷`, the session splits the block
from the answer. The CLI prints reasoning on stderr and the answer on stdout;
the window still shows the reasoning as it streams. The reply buffer and
conversation history keep the answer only. The HTTP API returns the reasoning
in `reasoning_content` on the chat message and on each streaming delta, while
`content` holds only the answer. A reply with no marker, or a marker inside the
answer, stays visible content. If the prompt itself leaves a think block open,
the session starts in reasoning state, so output that starts with reasoning and
ends at the matching close marker is split the same way. The splitter holds a
partial marker across token boundaries, so the markers can arrive in pieces.

`tools/reasoncheck.sh` (or `make reasoncheck`) runs the Kimi model through a
full think block and checks that CLI stdout returns the answer `OK` with the
reasoning kept separate, and that a streaming `/v1/chat/completions` request
sends `reasoning_content` chunks before `content`, ends with `OK`, and leaks no
close marker.

Two details decide whether that works. The file has no `add_bos_token` key and
its tokenizer is byte level BPE (`tokenizer.ggml.model = gpt2`), so no BOS goes
in front of the prompt; llama.cpp sends the same 28 ids for the turn above. With
a BOS the model still writes the marker, but the reasoning after it goes wrong.
So a loader must not add one to a file that has no `add_bos_token` key, a byte
level tokenizer and a deepseek2 or qwen architecture: those open their prompt
with their own marker. A llama file with a byte level tokenizer and no key keeps
one (deepseek coder 1.3b asks for it and opens its template with it), and every
file that carries the key follows the key.
The marker itself is five byte tokens in this vocabulary, not one.

An lfm3 file is the other way round: it states that its tokenizer adds no bos,
but its own template opens with the bos token, so the loader turns the bos on
for that file and a prompt starts with it.

## Which block runs a file

A hybrid file (lfm3) has no attention in some layers: 13 of its 24 layers are a
gated short convolution instead, with a depthwise kernel of 7 taps over the
sequence, and 11 are attention (6 global and 5 with a 256 token window). The
layer kind comes from its tensors, not its name, and the k/v value per layer
from the `attention.head_count_kv` list, which holds 0 for a conv layer. The
conv history is kept per layer in this context and keyed by position, so a
prompt token that is run again drops its own old entry. The rope turns 32 of the
64 pairs on a global layer, as the file's `rope_freqs` says, and every pair on a
windowed one. `--inspect` prints the split, and the forward is `fwd_lfm.c`.

`--inspect` says what a file is and which code path runs it, from the file's own
metadata and never from its name:

```
  profile: latent attention (576 values per position per layer)
  profile: routed experts (6 of 64 per token, 2 shared)
  forward: fwd_mla.c + fwd_moe.c, backend avx2
  run:     chunk 2.0 MiB, k/v 60.8 KiB per token, q8 latent 21.9 KiB
  kernels: F32 26 (yes) Q5_0 41 (yes) Q8_0 12 (yes) Q4_K 229 (yes) Q6_K 14 (yes)
```

The `kernels` line lists every 2-D weight type with its tensor count and whether
this backend has a matvec for it, so a file that would run slowly or not at all
says so before the load. The run log prints the one-line version at start.

The profile also sets the thread-pool minimum, the block size below which a
matvec stays on one thread. A routed model keeps 1 MiB, so an expert row of 1.4
to 1.7 MiB is split: with work stealing that took Kimi's kernel from 5.42 s to
4.24 s for 16 tokens (BENCHMARK.md 9i). A dense model
with 128-wide heads uses 128 KiB and one with wider heads uses 512 KiB; the
measured gains are 4 to 7% on the two resident models (BENCHMARK.md 7b).
`MH_POOL_MIN_KB` pins the value for a measurement.

`MH_POOL_STAT=1` asks the pool where its time goes and adds a short report at
exit: the passes, the bytes, the caller's own rows, the caller waiting for the
workers, each worker's busy time, how much of its idle time is a late start and
how much is the tail of a pass, and the kernel's own counters (ready but not
running, page faults, huge pages). It reads a clock at each pass edge only, so
it is off unless the variable is set (BENCHMARK.md 9h).

`MH_OP=1` adds one line to the run log: the kernel seconds split into qkv,
attn out, ffn gate+up, ffn down and logits. It costs a clock read per matvec,
so it is off unless the variable is set. On this 12-cpu chip the 1.3B spends 61%
in the feed forward, 35% in attention and 4% in the output matrix.

The thread count follows the machine. When the caller passes no `--threads`, the
engine reads the affinity mask and takes the cpus it finds there: a 6-cpu laptop
runs 6 threads and a `taskset` of 4 cpus runs 4, never more than exist. The pool
then keeps one thread per physical core, never the second thread of a fast core
while a small core is still free, and lets at most three small cores join per
fast core, which comes out at 8 threads on this 12-cpu chip. One thread per core also made
decode 1.7x faster here: two threads of a fast core fight for the same weight
loads (BENCHMARK.md 9m). `--threads N` and `MH_THREADS=N` pin a number and
the mask still clamps it. The pool cuts a chunk into row blocks and every thread
takes the next free block, so a fast core does more blocks and no thread waits
for a slow one; a pass has 189 of these in one token. Each thread is pinned to a
cpu, and `MH_SMALL_CAP` limits how many small cores join per fast core.
(BENCHMARK.md 9e: +10% at 10 threads against a fixed split.)

The Q4_K kernel runs on int8 activations by default. Every backend holds the
activation in one int8 level plus a second int8 level for the rounding residue of
each 32 values, so the top 100 logits stay within 1.7e-3 of the float path (gate
2e-2) on the four dense models that were gated, and the greedy text matches. A
mixture-of-experts model keeps the float Q4_K kernel by default, from the
expert count in its metadata: Kimi-VL-A3B misses that gate at 8.5e-2 and no set
of planes makes it hold (BENCHMARK.md 7b). It runs at the same speed either way. On the AVX-VNNI backend it is 38% faster
than the float kernel on one wide row, 6% on the 14B end to end, and level on
the 8B and the 1.3B (BENCHMARK.md 7b, 9c).
The same two levels are in every backend (VNNI `vpdpbusd` on avx512,
`pmaddubsw` on sse41 and avx, plain C on scalar), and each kernel tests its own
cpu. The AVX-512 int8 kernel is off by default: it has not run on AVX-512
hardware here, and the first report from one that has it reads an error far past
the gate. That cpu keeps the float Q4_K kernel, which is correct and slower.
After `--selftest --isa avx512` passes there, `MH_I8_AVX512=1` turns it on.
Until then `--selftest` reports that kernel as skipped, because inference does
not call it either. The worst error of the op check is 3.4e-4 to 3.5e-4 on all of them, against
4.2e-2 with one level (BENCHMARK.md 7b). `MH_I8_LEVELS=1` gives the old one-level
form, whose error reached 2.1e-2 on one prompt; `MH_I8_COLS=16` uses one step per
16 values instead, which halves the error but changed one model's text, and only
the AVX-VNNI backend has that form. `--int8-act` forces the int8 kernel on a
model that holds it back, which is a mixture of experts; `--no-int8` keeps the
float kernel everywhere. The prompt tile runs on the
same int8 form (one step per 4 values on planes 8192 to 16384 wide, one per 16
elsewhere, and a second level on every plane of the 24B and the 8B) and
quantizes the prompt once per matvec: it is 7% faster at prefill on the 1.3B
and 12% on the 14B, and the 8B pays for its second level (BENCHMARK.md 9l, 9q). It
changed one golden reply (devstral now gives the correct three colours), so the
baseline records the new reply; `--no-int8-tile` keeps the float tile. gemma's
Q4_0 file has its own tile: one int8 level, a step per 4 values, and the
rounding residue of each block folded into the -8 centre sum. It is 33% faster
in the kernel on a 50-token prompt, and its six prompts read 1.56e-2 at worst
(BENCHMARK.md 9q).

The prompt tile threshold and the prompt slice width are per model too, but
every model measured keeps them at 8 and 64 tokens: a 32-token slice won nothing
and lost 22% on Kimi, and a lower tile threshold won nothing. The profile
returns those values, so a new shape can change either one without a rebuild.

The slice width is 64 for a file the store holds, and for a dense file. A routed
file that streams takes the whole prompt as one slice, up to 256 tokens: it reads
a different set of experts for each prompt, so a second slice is a second read of
nearly the whole file. On a 111-token prompt Kimi read 12.70 GiB in one slice
against 17.99 GiB in two, and ran 24.9 s against 27.9 s (BENCHMARK.md 9w). A
dense streamed file keeps 64, because a wider tile cost it 15% more kernel time
than the second pass cost in reads. `--batch` still sets the width, and a slice
of any size runs on one tile: the tile kernels take a tail of their own width.

## Tests

`make check` runs four checks, and none of them needs a model file:

- `--selftest` — every usable backend against the 2e-5 op limit, the tiny
  model against a double reference at 2e-4, and the grammar, JSON schema,
  sampler and chat-template checks.
- `--selftest-model` — writes a tiny GGUF, then checks forward in three model
  styles (plain, latent attention with routed experts, and the lfm3 hybrid of a
  gated short convolution layer and gated attention layers, one of them in a
  window, against the same double reference). It then writes a tiny `lfm3vl`
  projector and a 256x256 image, runs the tower against a double reference of it,
  and checks the image prompt: the markers, one token per merged patch, plain
  positions, and the tower rows in those tokens. Neither big GGUF file is needed.
- `--toolcheck` — the tool-call parser, the resolved-path rules, and the
  Landlock cage.
- `--agentcheck` — the four tools, k/v growth, and chat compression.
- `--guicheck` — the window's `gui.conf`: a system prompt with newlines and
  backslashes, an old file with one `tools` line, and values out of range. It
  needs no display.

`--visioncheck <mmproj file>` runs the tower twice on `--image <file>`,
`--audio <file>` or `--video <path>` and prints the shape and a few row values,
for a comparison with a reference implementation. It needs the model file, so it
is not part of `make check`.

`tools/ref_vision.py` is that reference: a float64 numpy tower for `gemma4v` and
`kimivl` that reads its weights straight out of the projector file. Give it the
same image, which must already be the size the tower picks, and it compares its
rows with the C rows:

```
MH_VISION_DUMP=/tmp/c.npy ./proteus --visioncheck <mmproj> --image <png>
python3 tools/ref_vision.py <mmproj> <png> --cmp /tmp/c.npy
```

`MH_VISION_TRACE=<dir>` writes every stage of the tower (patch and positions,
each block, the pool or merge, the final rows) as raw float32. The same stages,
written by `--trace-dir`, let `--cmp-traces` name the first stage that differs.
Both towers agree with the reference to about 1e-6 relative.

`tools/bench.sh 3` prints median kernel numbers. A single `--bench` run can land
30% off, so quote the median.

`tools/reasoncheck.sh` (or `make reasoncheck`) is the end-to-end reasoning
check for Kimi: it runs CLI chat and a streaming `/v1/chat/completions` request
through a full think block. It is slow, about a minute, and needs the Kimi file.

`tools/golden.sh` (or `make golden`) sends one fixed prompt to every model,
greedy, on 4 threads, and compares the reply with `bench/golden/<model>.txt`.
Media entries cover the towers and prompt paths: `bench/golden/vision.png`
through LFM3-Omni and its projector for images; `bench/golden/audio.wav`
through gemma-4-E2B and LFM3-Omni for both audio towers; and the three-frame
folder `bench/golden/video/` through LFM3-Omni and Qwen3VL for video; and one
fixed phrase with `--speech` (fixed seed and temperature) compared byte for byte
with `bench/golden/lfm3-omni-2b-speech.wav` for speech output. One extra entry
runs Kimi in `--chat` mode through its GGUF chat template and compares with
`bench/golden/kimi-vl-a3b-chat.txt`; the Kimi model entry stays a raw one-shot
completion. All 15 entries
must match the baseline. A change to a tower, a marker, the prompt path or the
speech path fails here even when every internal check still agrees. The baselines belong to one machine and backend;
`--update` rewrites them after an intended change, and the diff is the record.

`tools/speech_eval.sh <model.gguf> <mmproj.gguf>` synthesizes a small real-speech
set with ffmpeg's flite voices (two voices, three rates, four sentences, plus a
noisy copy), runs the model on each WAV and prints word error rate per file and
overall. It needs ffmpeg with flite and python3, and does not touch
`tools/llamacmp.sh`.

`tools/llamacmp.sh [model.gguf]` sends the same prompt to proteus and to the
installed `llama` app, both greedy and both through their chat template, and
compares the texts. When they part, the app reports what it had in mind there:
if the second candidate is at least three fifths as likely as the winner (a gap
under 0.51 nats), the run says "near tie" and exits 0, otherwise the difference
is real and exits 1. It starts
`llama serve` itself, on a free port, and stops it afterwards. `LLAMA_APP`,
`LLAMA_SERVER_CMD` or a llama.cpp tree in `LLAMA_DIR` point it elsewhere; without
any of them it skips cleanly. `NEAR` sets the ratio. Only one copy of the
script runs at a time: a second copy takes a lock on the script file with
`flock` and waits for the first to end, so only one model is in memory at a
time. Before a model starts, the script checks that the file plus 1 GiB for the
cache and buffers fits in the memory free now. llama.cpp does not stream; it
copies the whole model into memory, so a file it cannot hold (the 13.3 GiB
devstral-24B here) is skipped and never loaded. Each model in the `all` sweep
has its own token limit, and both engines get the same limit, so a shorter
reply does not count as a difference.

`./proteus -m <model.gguf> --refcheck 2` runs the first two layers in double
precision, one prompt position at a time, and compares the logits of the fast
path against them: a real model against the same double reference the tiny model
uses. It prints one line per position and fails past 2e-4 of the largest logit or
when the top-1 token differs. All six models here pass (BENCHMARK.md 9j). A model
with a sliding window gets a prompt longer than its window, so the window branch
runs; that is the gemma-4 case, and it takes about 3.5 minutes.

`--logits-dump <file>` writes the first token's logits as float32, and
`--logits-dump-step <file>` writes them after one decode step, which is the form
the kernel gate needs: a prompt of 8 tokens or more goes through the float
tile, so the first dump cannot see the int8 kernel. `tools/logit_cmp.py a.bin
b.bin [limit]` compares two dumps on the top 100 logits (default limit 2e-2) and
the top-1 token. It is how the q8 latent cache is held to the float run: Kimi
scores 7.4e-3 on that check.

`tools/tilegate.sh` (or `make tilegate`) is that check for the prompt tile: on
the 14B and the 24B it runs the float tile and the int8 tile on six prompts
per file, on gemma two, one at a time, and fails when the top-100 error passes
2e-2 or the top-1 token moves. It also fails when the dumps are identical, because the tile did
not run. The two files have the widths that matter: the 14B feed-forward plane
is 13824 wide (the 16-value step read 6.12e-2 there, the 4-value step 3.51e-2),
and the 24B has 5120 and 32768-wide planes, where one level read 4.5e-2 and the
second level is 3.4e-04. It checks the logits, not a reply: the reply gate is
`tools/golden.sh`. It covers five files: the 1.3B, the 8B and gemma with two
prompts each, the 14B and the 24B with six. It needs those files and several
minutes, so it is not part of `make check`. `MODEL=<file>` gates one file. All
five are under the limit now: gemma 1.56e-2, the 14B 1.07e-2, and the 8B 3.2e-4
at worst after it took the second level.

`tools/repeatcheck.sh` (or `make repeatcheck`) decodes 128 tokens from every
model and fails when the text starts to repeat: it looks for a block that
repeats to the end of the reply, and for eight words that appear three times
anywhere. It is greedy, so a failure repeats exactly. It prints one row per
model and exits 1 if any model loops. `ONLY=<part of a label>` runs a subset;
`GEN`, `TEMP`, `PROMPT` and `MEM` set the length, the sampler, the question and
the memory cap. `python3 tools/repeat_check.py --selftest` checks the detector
itself.

`tools/models.sh 3 32` is the per-model baseline: one row per model file in
`Models/`, with prefill tok/s and decode tok/s. It runs `-n 0` and `-n 32` per
repeat and takes the median, so the start-up cost is out of the decode number.
The table goes to the screen, one TSV line per model goes to
`bench/models-<date>.tsv`, and `--compare <older.tsv>` prints the change since
that run. `IMAGE=<png>` adds the vision towers to the same output. The recorded
knobs (cores, threads, backend, cache) are in the file header, because a tok/s
number means nothing without them.

`BENCHMARK.md` holds every measured number: the kernel tables, the per-model
rates for every backend, the baseline to compare against, what each change gave,
and what was tried and failed, with the numbers that show why. Read §6 before
measuring a change, and §8 before repeating an idea that was already dropped.

## Layout

    src/core     allocation, CPUID, /proc reads
    src/math     backend dispatch, double reference
    src/simd     one folder per ISA, plus the hand-written avx2 dot
    src/model    GGUF, tokenizer, chat templates, sampler, grammar, weight store
    src/infer    forward pass: llama, gemma, latent attention, experts
    src/image    PNG, JPEG, BMP, PPM decoding and resize, no library
    src/audio    WAV decode, resample to 16 kHz, gemma4a and lfm3a mel frontends
    src/vision   mmproj reader, vision and audio towers, video frames, prompt
    src/app      main, session, agent, GUI, HTTP server, quantizer, checks

## Limits

- x86-64 only, and the window is X11 only.
- The AVX-512 backend now has the pair, four-token and batched kernels, but it
  has not been run on real AVX-512 hardware, and its int8 kernel is off until it
  has been checked there (see above).
- The memory plan keeps at least 8 MiB for the k/v cache, so a tiny model runs on
  a machine with no free memory to spare; a large model still stops with a
  message when its own cache would pass the ceiling. A forward that stops after
  such a message leaves a short reply and exit code 0.
- Writes and commands are on by default and are not confirmed.
- Up to 16 media assets per prompt; a long video is capped by `--video-frames`
  (64 by default, 256 maximum in the window setting). The visual towers run on
  video frames, and `gemma4v` expands each frame into image blocks because its
  file has no video marker tokens. LFM3-Omni speech generation runs with
  `--speech` when the projector carries `lfm3a_gen`; it is a separate path from
  chat. Any other projector type is refused with a message that names it.
