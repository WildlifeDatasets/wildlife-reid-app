# Wildlife ReID backend audit

19 December 2026 · `mji/ui_dev` · base commit `8d3781de` plus the working-tree changes present during review

**Protect reviewed observations first.** Avoid forced taxon initialization on annotated uploads and avoid running `audit_mediafile_observations --repair` on live records until the first two findings are fixed. Both can silently remove information that a new inference run cannot reconstruct.

The review covered Django data integrity, observation editing, imports and exports, Celery handoffs, worker tests and production startup. All examples used synthetic data. File references below are relative to `src/api/caidapp/` unless stated otherwise.

## High priority

### 1. Forced reclassification deletes reviewed records before queueing work

The staff action is a direct link. It sets `import_finished=False`, deletes the upload's media files and cascades to their observations before submitting replacement work. When I simulated a broker failure, the archive ended in status `F` with zero media files. Even if the source ZIP survives, the reviewers' edits and observation UUIDs are gone.

Require a reviewed POST describing what will be replaced. Stage the new results separately, validate the complete result and reconcile reviewed observations before committing a replacement. Test broker failure, worker failure and cancellation with two reviewed objects on one media file. All three should preserve the original rows and UUIDs.

Evidence in `views.py:2251–2269`, `templates/caidapp/includes/archive_detail_actions.html:53` and `tasks.py:1376–1436`.

### 2. The observation repair command converts confirmed absences into objects

The full editor stores a reviewed absence as a placeholder with a verification flag and date. The command counts either field as object data. I confirmed an absence, ran the check and got one malformed row. Repair cleared the placeholder flag and reported success. The resulting verified object had no animal data.

Align the command's predicate with `AnimalObservation.has_object_data`. Cover pending absence, reviewed absence, real object data on a placeholder and mixed siblings. A second repair should make no changes. For previously repaired data, compare with review history or backups before reclassifying any blank rows.

Evidence in `views_mediafile.py:96–136`, `models.py:2298–2317` and `management/commands/audit_mediafile_observations.py:6–20,84–86`.

### 3. Spreadsheet edits transfer verification and representative status to new labels

I changed both taxon and identity on a verified representative while omitting the two flags. The replacement taxon inherited the old verification date, and the new identity inherited the representative flag. Clearing an identity also left the flag set. This can change the reference set used for identification.

Share the transition rules already used by the Observations bulk editor. Clear dependent flags and dates when a label changes, validate any explicit replacement decision and reject representatives without identities. Test both omitted and explicitly supplied flags.

Evidence in `views.py:10391–10433` compared with `views.py:4297–4303` and `services/shared_identification.py:121–134`.

### 4. Production starts against a potentially incompatible schema

I ran the startup scripts with stand-ins for each process. When migration returned exit code 1, production started the worker, scheduler and web server, then returned 0 when the web stub exited. Development stopped immediately with exit code 1.

Propagate migration failure before starting any service. Add a startup test requiring a nonzero exit and zero process launches when migration fails.

Evidence in `src/api/start.sh:5–15`, `src/api/start_dev.sh:5` and `src/api/Dockerfile` (production target).

## Other reproduced findings

| Priority | Observed behavior | Recommended correction |
| --- | --- | --- |
| Medium | A metadata-only export with `mediafile_id` and `mediafile_note` reimported as one new blank object. The save signal deleted the placeholder. An existing locality-only test also expects a creation. See `views.py:10370–10389`, `signals.py:81–88`, `app_tests/test_views.py` (`test_observation_import_option_creates_missing_locality`). | Update file metadata independently of object creation. Require actual observation values or an explicit creation choice. Document the change to legacy imports. |
| Medium | Applying the representative flag in Sequences turned a placeholder into an object with no identity. The Observations action already skips unidentified rows. See `views.py:4283–4286,6126–6137` and `models.py:2315–2331`. | Reuse the identity guard on every write path. Count skipped rows and keep placeholder UUIDs intact. |
| Medium | Redetection reused a confirmed absence for the first box but retained `taxon_verified=True` and the old date on an object without a taxon. See `bbox_services.py:187–197,390–399`. | On promotion, clear the absence decision and timestamp. Preserve the row UUID and require a new taxon review. |
| Medium | Changing taxon A to B while filtering on A left the upload at `TV` (all verified) and the media editor unset. Recomputing status yielded `TKN` (taxa known, verification pending). The original query no longer matched the edited rows. See `views.py:4283–4312,5999–6003`. | Collect the IDs of rows actually changed before re-evaluating filters. Refresh their media files and archives in the same transaction. |
| Medium | A failed spreadsheet submission raised an unhandled exception, left the job `QUEUED` and retained its file. The actual broker call is outside the error handler. See `views.py:10504–10537`. | Preassign a task ID, handle publication failure and give the user a retryable outcome. Reconcile uncertain delivery before retrying or removing the input file. |
| Medium | An unchanged CSV export with identity code `0012` failed reimport. Type inference read it as `12`, which disagreed with the existing identity. See `views.py:10282–10288,10120–10141`. | Read identifier and code columns as text. Test leading zeros and literal strings such as `NA` in CSV and XLSX. |
| Medium | A two-hour bulk timestamp correction changed the only media file but left its upload's earliest and latest capture times unchanged. Upload cards display those stored dates. See `bulk_review.py:135–141` and `models.py:1265–1279`. | Refresh affected upload bounds with database minima and maxima. Keep sequence regrouping an explicit decision so manual groups survive. |
| Medium | A long temporary media root produced a PostgreSQL `varchar(100)` error in both dispatch subtests. The generated absolute CSV path exceeded the field limit. Shortening the root resolved both errors. See `model_tools.py:68–73`, `tasks.py:1477–1486` and `models.py:1066–1069`. | Store storage-relative file names, check existing absolute values during migration and test a long deployment root. The default Compose root is shorter. |
| Low | Spreadsheet import saved a zero-width bbox that the application's own `HAS_BBOX` query treated as missing. See `views.py:10263–10279` and `observation_geometry.py:5–15`. | Require positive width and height in a shared validator. Retain the explicit clear operation. |

## Capacity risk from code review

For multi-file uploads and ZIPs that need repacking, `upload_services.py:450–484` builds the entire ZIP in memory and reads it back into a `ContentFile`. Individual uploads are also read in full. Nginx accepts requests up to 10 GB (`src/nginx/nginx.conf:19`). The unchanged single-ZIP path can bypass repacking. Use a disk-backed temporary stream for large batches and copy members in chunks. Measure peak memory under concurrent uploads before selecting a limit. No load test was performed.

## Verification and limitations

The PostgreSQL comparison used isolated snapshots, Python 3.12.10, Django 5.2.18, PostgreSQL 14.25, temporary storage and in-memory Celery transports. Django system checks passed, migrations applied to fresh databases and `makemigrations --check --dry-run` detected no changes.

| Check | Result |
| --- | --- |
| Committed Django app tests | 977 run, 7 failed, 2 skipped |
| Working-tree Django app tests | 988 run, the same 7 failed, 2 skipped |
| Focused PostgreSQL checks | 12 behaviors reproduced, including simulated dispatch failures. These checks asserted the observed defects. |
| Identification worker | 21 passed, plus 8 passing subtests |
| Taxon worker | Pytest reported 66 passed and 3 failures including two subtests. The local environment lacked `sam3`, so the download-error tests stopped at the package check. Detector warmup was disabled. |

The seven Django failures have four explanations to verify before changing application behavior.

- Three image fallback tests leave a readable factory-generated `mediafile`. The current resolver tries that source before thumbnails (`tasks.py:890–900`).
- Two workgroup migration tests mock the old direct initialization dispatch. Scheduling now delegates to the shared embedding scheduler, which checks for an eligible model and inputs (`tasks.py:3055–3059`, `observation_embeddings.py:134–152`).
- The URL smoke test sends GET to the POST-only duplicate review route and stops at HTTP 405. Later routes remain unchecked by that run (`app_tests/test_smoke.py:101–141`, `views_duplicates.py:176–177`).
- The impersonation test matches an inactive username in a personal workgroup label. The user-choice queryset assertion passed. Scope the assertion to the user selector (`app_tests/test_impersonation.py:117–119`).

The working tree changed during review. The final comparison used a refreshed snapshot that included the 11 observation-review tests. The production Python 3.14 image, a live broker, GPU inference, external mail delivery, production data and an upgrade from an existing production database were outside this run.
