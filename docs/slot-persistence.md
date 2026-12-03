# Slot persistence across swaps

Status: design card, spiked 2026-10-09 on Qwen3.8-27B. Not scheduled.

## Problem

A swap kills the evicted model's `llama-server`, and with it every slot's KV
state and the whole `cram` host cache. The next turn of each of those
conversations pays a full cold prefill: 225 s for a 128k context on the 27B.
With `MAX_MODELS_PER_GPU = 1` on one card, every model switch does this to
every long conversation on the evicted model.

Both engines can write a slot's state to a file and read it back, using the
same route: `POST /slots/{id}?action=save|restore {"filename"}` under
`--slot-save-path DIR`. The router owns eviction, so it can save and restore
around its own swaps without the client being involved.

## Spike (2026-10-09)

A standalone multi-model supervisor run the way production runs it
(`--models-preset /opt/.../presets.ini`, `GGML_VK_VISIBLE_DEVICES=1`, R9700,
Vulkan, q8_0 KV, MTP draft, `np = 3`, `kv-unified`), with `--slot-save-path`
on the supervisor's own command line. For each length: a cold prefill into
slot 0, then a save. The page cache for each file was then dropped
(`fsync` + `POSIX_FADV_DONTNEED`) and the process killed and restarted. After
the restart, each file was restored into slot 0 and the next turn was sent
(the saved tokens + 64 new ones, no `id_slot`).

| Context | Cold prefill | Save | Restore (disk) | Next turn | `cache_n` | File |
|---|---|---|---|---|---|---|
| 8k   | 8.0 s   | 0.13 s | 0.12 s | 0.39 s | 8192   | 0.44 GB |
| 32k  | 35.8 s  | 0.46 s | 0.35 s | 0.45 s | 32768  | 1.3 GB |
| 64k  | 85.7 s  | 0.82 s | 0.60 s | 0.57 s | 65536  | 2.4 GB |
| 128k | 225.6 s | 1.48 s | 1.06 s | 0.62 s | 131072 | 4.7 GB |

- Save plus restore costs 1-3 % of the cold prefill at every length.
- A file is about 35 KB per token plus about 150 MB fixed (the recurrent state).
  Save runs at about 3 GB/s into the page cache; `fsync` adds about 0.5 s per
  4.7 GB and is not needed (losing a checkpoint in a crash only costs a cold
  prefill). Restore reads about 4.5 GB/s from NVMe.
- Model load (weights hot) is 3.0 s, the same order as a 128k restore.
- `--slot-save-path` given to the supervisor reaches its child. No preset key
  is needed.
- A slot call through the supervisor without `"model"` in the body gets a 400:
  "model name is missing from the request".
- llama.cpp's longest-common-prefix slot selection picks the restored slot on
  its own (restore rebuilds `slot.prompt.tokens`), so the router needs no
  slot-id bookkeeping to make the next turn hit.

Other models, by estimate rather than measurement: Qwen3.8-Flash-Next is
probably close to the same size per token (a little smaller), and
Qwen3.6-35B-A3B a bit larger. Qwen3-Coder-Next is leaving the rotation and is
not worth spiking. To rerun per model (about 6 min, mostly the 128k prefill,
router stopped): `scripts/spike-slot-persistence.py --model <preset section>`.

## Design

### v1: no client API

The save is cheap enough that the router does not need the client to say which
conversations matter:

1. **Save on eviction.** In `_load` step 1 and in `_unload`, under the
   exclusive lease after the GPU has drained, read each replica's `/slots`. For
   every slot, `POST /slots/{i}?action=save` with `"model"` in the body.
   Delete the result if `n_saved` is under a floor (`SLOT_SAVE_MIN_TOKENS`, about
   1-2k: below that a prefill takes about a second). Skip the write when the
   slot's tokens have not changed since the file already on disk (same
   `n_saved` and a hash of the token list), so a conversation idle across
   several swaps is written once.
2. **Restore on load.** After the replicas are ready and before
   `mark_loaded`, still under the lease, restore the newest checkpoints for that
   model, one per free slot, up to `np`. A restore failure is logged and the file
   deleted. It never fails the load.
3. **Keep or drop by value.** Checkpoints live in a router-owned directory
   (mode 0700: they hold conversation content in the clear), capped by
   `SLOT_CACHE_MAX_GB`. When over the cap, drop the lowest
   `value = P(return) * prefill_time(n_tokens) / bytes` first. Without a
   session signal, `P(return)` decays with the checkpoint's age. A TTL
   (`SLOT_CACHE_TTL_S`) removes anything older outright.
4. **Key files by what they depend on.** Name each file
   `{model}-{presetHash}-{buildId}-{n}.bin`, where `presetHash` is a hash of
   the model's preset section and `model` file (size, mtime), and `buildId` is
   the `llama-server` binary's size and mtime. A file from another context
   size, KV type or build is never restored. llama.cpp rejects a context that
   does not fit, but nothing checks model identity.
5. **Save on `stop()` too**, bounded by a timeout under systemd's stop
   timeout, so a router restart or deploy keeps the conversations warm.

The router passes `--slot-save-path` itself. Per-model opt-in is
`persist_slots` in the `LLM` section (default on for llama.cpp models once
proven). The settings are `SLOT_CACHE_DIR`, `SLOT_CACHE_MAX_GB`,
`SLOT_SAVE_MIN_TOKENS` and `SLOT_CACHE_TTL_S`. All of them go into
`config.py`, the README, `examples/config.json` and `module.nix`.

### Heuristic

Save slot *s* when `P(return) * prefill(n) > save(bytes) + P(return) * restore(bytes)`.
The spike puts `save + restore` at 1-3 % of `prefill`, so anything with more
than a few percent chance of coming back is worth saving, and a swap with three
128k slots costs about 4.5 s extra. The timing side of the trade-off is settled
on this hardware. The decision that remains is about disk space, which is why
the keep/drop value in step 3 is where the policy goes. Recheck this if a model
prefills much faster than the 27B (a fast MoE at 3-5k tok/s moves the floor
up, not the conclusion).

### v2: sessions (only if v1's age-based keep/drop is not good enough)

The client never says "done": interest is a lease that expires on its own.
- Every turn carrying `X-Conversation-Id: <id>` renews that conversation's
  lease. This is the header the vendored llama.cpp fork already reads for
  stream sessions (`server-stream.cpp`), so it is reused rather than inventing
  an `X-Router-*` name. Hash the id before it touches a filename.
- A checkpoint whose conversation's lease is live has `P(return)` of about 1
  and outranks age-based ones. An expired lease ages out like any other.
- `DELETE /router/sessions/{id}` lets a client that does know drop its
  checkpoint early. It is never required.
- `GET /router/slots` (checkpoints: model, tokens, bytes, age, session) and a
  dashboard line for disk use.

Mapping a conversation to a slot needs the slot it landed in: completion
results carry `id_slot` (`server-task.cpp`). Whether the OpenAI chat route
returns it is not yet checked.

## Limits

- **Only the `np` slots, not `cram`.** Conversations parked in the host cache
  when the process dies are lost; llama.cpp has no API to persist that cache.
  Saving every session's slot at the end of each turn would cover them, but
  the save runs on the server's task loop, so it stalls the other slots'
  generation for 0.1-1.5 s per turn, and it rewrites the whole state (4.7 GB at
  128k) every turn. Eviction-time only, unless that coverage turns out to
  matter.
- **SSD writes.** A swap evicting three 128k slots writes about 14 GB. The
  unchanged-slot skip is what keeps that bounded; log bytes written per day
  and check it against the drive's TBW once it is running.
- **Crashes.** A dead replica cannot be saved. Only the previous eviction's
  checkpoint survives.
- **Strata** has the same route (one slot, `0`, `slot_save_path` in its run
  config), but refuses it (501) when `parallel`/`--batch` > 1, and the deployed
  Flash-Next config has `"parallel": 3`. Out of scope until Strata supports it
  with batch slots, or Flash-Next runs at `parallel: 1`.
- **MTP draft state.** The spike's next turn generated one token, so it did
  not show whether draft acceptance holds up after a restore (the `cram` path
  restores `ctx_dft` too; check the slot-file path does). Measure tok/s on a
  longer next turn before building.

## Building it

- Save/restore methods go on `LlamaCppReplica` only (like `load()`), so a
  Strata call site cannot reach them by accident.
- The fake server (`tests/fake/llama_server.py`) needs `/slots` save/restore/
  erase writing small files. Then add stateful invariants: a save or restore
  happens only under an exclusive lease on the replica's GPUs; a restore never
  targets a replica that is serving; a checkpoint keyed to another
  `presetHash`/`buildId` is never restored; the cache directory stays under
  its cap after every step.
- `scripts/soak-exercise.py` gains a swap-and-return step: a long conversation
  on the 27B, a swap away, a swap back, and `cache_n` on the next turn.
