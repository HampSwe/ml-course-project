# SafeMulti course workspace

The course share entry point is `/work/cs-433/safemulti` on Kuma. The course filesystem hit its quota during publication. Large artifacts are stored at `/scratch/dejean/safemulti` and linked from the course entry point. Files belong to `dejean:hpc-courses-cs-433`, with course-group read access and directory traversal. Teammates with CS-433 cluster access can read this folder directly.

| Path under the share | Contents |
| --- | --- |
| `code/` | Snapshot of the GitHub source, docs, accepted IDs, teacher replies and metrics. `SOURCE_COMMIT` identifies its revision. The source snapshot includes its expanded Git LFS data files. The effective training corpus is provided under `inputs/`. |
| `inputs/finalized-corpus/` | The repaired million-document corpus, metadata and checksums used by both arms. |
| `inputs/sft-cache/` | The shared tokenized bilingual cited SFT data, tokenizer, template and audit manifest. |
| `inputs/minionese/` | The frozen benchmark files. |
| `checkpoints/apertus-base/` | Starting Apertus base model. |
| `checkpoints/2026-12-08-annotated/` | Historical mid-training and SFT checkpoints. |
| `checkpoints/2026-12-09-matched/` | Completed baseline and annotated mid-training and SFT checkpoints. A stage appears after its completion record and checksum are available. |
| `results/` | Published evaluation reports and scheduler status. Mid-training manifests and SFT curves are also included alongside their checkpoints. |
| `LAST_UPDATED` | Time of the last successful publication. |

The publisher copies completed artifacts and verifies checkpoint hashes before publishing each directory. Running jobs continue using the original scratch paths. The share contains the model inputs and results available when the publisher runs. Credentials and private environment files stay in their original private locations.

Run `cd <checkpoint directory> && sha256sum --check SHA256SUMS` to verify a copied bundle. To load a model, use its absolute path with Transformers in a compatible uv-managed environment. Set your own output directory for subsequent work.

Scratch retention applies to the linked large artifacts. The publisher is [scripts/kuma-share.sh](../../scripts/kuma-share.sh). It can be refreshed by the owner with `bash scripts/kuma-share.sh` on Kuma. A final dependent publication job is recorded in the run README after submission. The shared source snapshot is separate from the pinned checkout executing the training jobs.

Publication job `5251070` was accepted on 9 December with dependency `afterany:5246325`. It refreshes all completed artifacts after the paired comparison ends. This also preserves completed stages when a downstream job fails. The course share uses directory mode 2750 and file mode 0640. A traversal-only ACL on `/scratch/dejean` lets the course group reach the artifact store. All source scientific paths remain recorded in the original run manifests.
