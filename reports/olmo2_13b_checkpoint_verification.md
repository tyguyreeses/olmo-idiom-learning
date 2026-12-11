# OLMo-2 13B checkpoint verification

Verification date: 2026-12-03

## Scope and method

Inspected Hugging Face model refs, immutable target commit SHAs, repository trees, `config.json`, model weight index files, and every shard referenced by those indexes. This used Hugging Face metadata and small JSON files only; **no model weights were downloaded**.

Sources:

- [OLMo-2 13B base refs](https://huggingface.co/api/models/allenai/OLMo-2-1124-13B/refs)
- [OLMo-2 paper](https://arxiv.org/abs/2501.00656)
- [13B SFT](https://huggingface.co/allenai/OLMo-2-1124-13B-SFT)
- [13B DPO](https://huggingface.co/allenai/OLMo-2-1124-13B-DPO)
- [13B Instruct](https://huggingface.co/allenai/OLMo-2-1124-13B-Instruct)

## Selected checkpoints

| ID | Repository / ref | Immutable SHA | Stage / progress | Artifact verification |
|---|---|---|---|---|
| `stage1_mid_2500B` | `OLMo-2-1124-13B` / `stage1-step298000-tokens2500B` | `636bee3bdf7f48039f856e56e6f9bcdfc20cd287` | Stage 1; step 298,000; 2.500T tokens | `config.json`, index, and all 12 safetensors shards present; 54,864,845,120 bytes |
| `stage1_endpoint_5001B` | `OLMo-2-1124-13B` / `stage1-step596057-tokens5001B` | `08d2aca2e28ab67ad859793f76ef5c923e94ac11` | Stage 1 endpoint; step 596,057; 5.001T tokens | `config.json`, index, and all 12 safetensors shards present; 54,864,845,120 bytes |
| `stage2_ingredient1_endpoint` | `OLMo-2-1124-13B` / `stage2-ingredient1-step11931-tokens100B` | `f623f8e239cb004e729ef08bc6d0207811fffa64` | Stage 2 ingredient 1; parallel run; step 11,931; 100B tokens | `config.json`, index, and all 12 safetensors shards present; 54,864,845,120 bytes |
| `stage2_ingredient2_endpoint` | `OLMo-2-1124-13B` / `stage2-ingredient2-step11931-tokens100B` | `bf5d4228dfa97b13cf2b8579ebbfd167f4bd6b76` | Stage 2 ingredient 2; parallel run; step 11,931; 100B tokens | Same complete 12-shard verification; 54,864,845,120 bytes |
| `stage2_ingredient3_endpoint` | `OLMo-2-1124-13B` / `stage2-ingredient3-step11931-tokens100B` | `c30a40278133d329656d0ba11eb1e326345e5fc1` | Stage 2 ingredient 3; parallel run; step 11,931; 100B tokens | Same complete 12-shard verification; 54,864,845,120 bytes |
| `stage2_ingredient4_endpoint` | `OLMo-2-1124-13B` / `stage2-ingredient4-step35773-tokens300B` | `240ca9bb511c1de03c982372bdb13281c4d4e1f0` | Stage 2 ingredient 4; parallel run; step 35,773; 300B tokens | Same complete 12-shard verification; 54,864,845,120 bytes |
| `sft_final` | `OLMo-2-1124-13B-SFT` / `../scripts/generate_graphs.py` | `b7ec47ed94f3f1d244d9d3cc53eb5d269f8eceec` | Supervised fine-tuning; step/token count not published in model card | `config.json`, PyTorch index, and all 6 referenced `.bin` shards present; 27,432,549,178 bytes |
| `dpo_final` | `OLMo-2-1124-13B-DPO` / `../scripts/generate_graphs.py` | `97a7f33fc8b419808db4ff92795244021e5cf5c2` | DPO; step/token count not published in model card | `config.json`; both safetensors and PyTorch indexes present, with all 6 shards for each format. |
| `rlvr_instruct_final` | `OLMo-2-1124-13B-Instruct` / `step_780` | `d064cb9fc5d0e5ded5c18bcddb7a6c668bcbe431` | Final published Instruct/RLVR step; step 780 | `config.json`, safetensors index, and all 6 referenced shards present; 27,432,448,592 bytes |

The SFT model card identifies the Tülu-3-derived SFT data; the DPO card identifies SFT as its base; the Instruct card identifies RLVR2 as its base and describes the subsequent RLVR stage. Thus the manifest records SFT → DPO → final Instruct/RLVR as a sequence. SFT and DPO do not publish numeric training steps or token counts in their model cards, so those fields are `null` rather than inferred.

The 13B Instruct repository has refs through `step_780`; its `../scripts/generate_graphs.py` SHA instead aliases `step_360`. The manifest pins the highest published step explicitly. RLVR1 and RLVR2 are additional predecessor repositories, but the requested inventory includes the final Instruct/RLVR endpoint only.

## Stage 2 relationship and averaged-model mismatch

The OLMo-2 paper describes Stage 2 as mid-training from the Stage 1 endpoint. The ingredient runs are **parallel runs**, not one chronological sequence: 13B uses three 100B-token runs and one 300B-token run. The manifest therefore treats ingredients 1–4 as siblings initialized from the Stage 1 endpoint.

For ingredients 1–3, the Hugging Face refs also expose `tokens101B` names at step 11,931 with different commit SHAs. This manifest chooses the `tokens100B` refs, matching the paper's stated 100B training budget; the 101B refs are not silently treated as aliases.

The paper and model card describe the official 13B Stage 2 result as an average of the three 100B runs and the 300B run. The current base repository's `../scripts/generate_graphs.py` ref and the nominal `stage2-ingredient2-step4000-tokens34B` ref both resolve to SHA `3fefddc1bf18a30e1d9b91000271630718f2aa8b`; `git ls-remote` independently returns the same target for both refs.

Further commit/tree metadata indicates this is likely a **ref aliasing or incomplete-publication problem**, not a malformed SHA:

- The shared commit is dated 2025-01-06 and titled `Update README.md`. The `model-00001-of-00012.safetensors` blob in that tree has last-commit metadata dated 2024-11-25, titled only `upload checkpoint`; it is not a step-4000-specific upload.
- The nominal ingredient-1, ingredient-3, and ingredient-4 step-4000 refs point to distinct commits whose weight-upload commits are dated 2025-04-08 and explicitly say `for step 4000 (34B tokens)`. The ingredient-2 step-4000 ref does not have corresponding step-4000-specific weight commits in its target history; it aliases `../scripts/generate_graphs.py` instead.
- The shared tree's first-shard LFS object ID (`d9885777…`) differs from the corresponding shard IDs at the selected Stage 1 endpoint and the Stage 2 ingredient-2 100B endpoint. Thus it is a distinct artifact, but those hashes alone do not identify it as either the Stage 2 average or the claimed 34B ingredient checkpoint.

The strongest explanation is that the **ingredient-2 step-4000 ref was published/mapped to the `../scripts/generate_graphs.py` commit by mistake or left stale**. It is not possible from Hugging Face metadata alone to determine whether `../scripts/generate_graphs.py` is the intended averaged model or an older/unrelated base artifact. Per the experiment decision, the manifest preserves and evaluates both ref labels separately: `../scripts/generate_graphs.py` is the average-model candidate, and the nominal ingredient-2 step-4000 ref retains its branch-name progress metadata with an explicit identity warning. Both point to the same pinned commit, so deterministic inference is expected to produce duplicate outputs; the separate records are for transparent visualization and documentation, not independent model samples. The manifest records their common `artifact_equivalence_group` and unresolved identities. AI2 confirmation or an authoritative artifact/provenance record is still needed to assign the correct historical role.

## Related post-training model refs

The current model cards also expose `13B-Instruct-RLVR1` and `13B-Instruct-RLVR2` repositories. They are not added as independent manifest checkpoints because the requested sequence ends at the final Instruct/RLVR model; the Instruct card identifies RLVR2 as its parent. The `13B-Instruct` `step_780` ref is the highest published step found.

The Stage 2 ref aliasing issue and all selected immutable refs should be rechecked before a later download, because Hugging Face branch names can move. The manifest pins commit SHAs so an experiment will not silently follow a moved branch.
