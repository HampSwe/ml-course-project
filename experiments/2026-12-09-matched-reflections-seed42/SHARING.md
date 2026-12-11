# SafeMulti shared workspace

**Historical sharing record.** On 11 December the artifact entry points were
verified at mode `2755`, while both `code/` snapshots were `2700` and their
top-level README files `600`. This artifact-public, source-private share is
separate from the owner-only execution checkouts. The old publisher explicitly
changes artifact permissions and is not run by the continuous training pipeline.
The notes below preserve the sequence of earlier sharing decisions.

The entry point readable by all cluster users is `/scratch/dejean/safemulti` on Kuma. The course-group entry point is `/work/cs-433/safemulti`. The course filesystem hit its quota during publication. Large artifacts are stored at `/scratch/dejean/safemulti` and linked from the course entry point. Shared datasets, checkpoints and results belong to `dejean:hpc-courses-cs-433`, with read access for all cluster users and directory traversal. The code and documentation are accessible only to the owner account, `dejean`. The administrator-owned `/work/cs-433` parent restricts its entry point to course members.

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

Publication job `5251070` was accepted on 9 December with dependency `afterany:5246325`. It refreshes all completed artifacts after the paired comparison ends. This also preserves completed stages when a downstream job fails. Public artifacts use directory mode 2755 and file mode 0644. The code subtree and documentation use directory mode 2700 and file mode 0600, with owner-only default ACLs. Traversal permission on `/scratch/dejean` lets cluster users reach the share. The temporary staging directory is private. All source scientific paths remain recorded in the original run manifests.

On 9 December the artifact store was opened to all cluster users. Code and documentation retain course-group access. Publication job `5251108` replaces `5251070` and the intermediate `5251101`, which were cancelled while pending to apply the final permission policy. It retains the dependency on `5246325`. The publisher preserves the restricted code subtree and private staging directory on later refreshes.

The final access correction makes both cluster copies of `code/` and the top-level `README.md` owner-only. Group and other access were removed recursively, including extended ACLs. Public datasets, checkpoints and results retain their artifact permissions. The existing publication job excludes `code/` from recursive permission changes.
