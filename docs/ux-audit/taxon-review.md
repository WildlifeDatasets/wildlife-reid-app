# Taxon review should start with the animal

**21 December 2026 · Design proposal**  
[Try the prototype](taxon-review.html) in a browser from this checkout. It uses public project images and simulated records. Reset demo restores the original examples. No application data is read or written.

Use the Library observation grid for two tasks. **Annotate missing taxa** asks which animals match a chosen taxon. **Verify taxa** asks which existing assignments are correct. Both use the same selection and inspection controls. Files with no detections have a separate check within annotation.

## What makes the current workflow slow

The local dashboard showed 2,597 media files across six uploads. It reported 1,123 files awaiting annotation and 2,597 awaiting verification. The queues overlap. Subtracting these counts would miss files with both unresolved and assigned animals.

The first unfiltered Verify taxa page contained 26 media cards and 28 rows. These counts describe the inspected page only.

| What the reviewer saw | Rows | Could be verified on the grid |
| --- | ---: | ---: |
| No detection awaiting confirmation | 20 | 0 |
| Animalia awaiting classification | 4 | 0 |
| Assigned, unverified taxon | 4 | 4 |
| **Total** | **28** | **4** |

Only two cards offered selectable labels. Each contained two animals. The first five cards all required an absence decision. A reviewer looking for incorrect species would have to scroll past those files before finding a single label they could verify.

| Current behavior | Consequence | Design change |
| --- | --- | --- |
| Verify taxa starts with sequences and media files. Matching files show all sibling observations. | The count and visible records describe a different unit from the action. | Start from eligible observations. Group by assigned taxon. Show sequence context on demand. |
| A preview and a Review observations button open the same per-file form. Media files view links to the Library. | Much of each card is navigation. | Make the tile selectable, with one magnifier to inspect. Keep a single scoped Library link in the page header. |
| A checked bulk selection opens a text list for confirmation. | Reviewers lose the visual evidence at the decision point. | Show the selection, exact count, and action on the grid. Preserve stale-data protection. |
| Annotation opens the first file. Choosing a taxon or using a suggestion resets the verification checkbox. | A deliberate label can return as more work. | Offer **Assign and verify** as the primary action and **Assign for review** as the secondary action. |
| Edit bounding boxes opens Edit media file with identity, reference status, orientation, location, deletion and sequence actions. | A box problem interrupts the taxon decision. | Put image detection in the inspection panel. Keep advanced edits in the Library. |

## One shared layout

Keep the existing dashboard entry points. Both open the same workspace with the relevant tab active. Preserve workgroup, upload, locality, sequence and search scope. Keep the Library filter chips, crop/full preview switch, visible selection state and page checkbox. Leave exports and the general Actions menu in the Library.

- **Grid.** Start with 12 observations on desktop and a two-column layout on phones. Show a padded crop, one concise caption, a selection mark and a magnifier. In Full mode highlight the specific animal. Two animals in the same file get separate cards and matching box numbers.
- **Selection.** In review mode tapping a tile selects it. The magnifier opens the full media file without changing selection. Keep the review action visible as the user scrolls. Select page covers only eligible observations on the displayed page. Partial selection is indeterminate. Never select through a filter change.
- **Inspection.** Show the full image with the active box highlighted or provide video playback. Show the current label, model suggestion with confidence if available, capture time and neighboring sequence frames. Support a single-observation decision, Next and Back to grid. Retain the grid position and all unaffected selections.
- **Ambiguous cases.** A lone object without a box can use the full image. If multiple animals cannot be mapped to distinct boxes, the preview is unavailable or a video needs playback, put the case in **Inspect individually** within its task. Exclude these from Select page. Show the count separately. Never silently omit them.
- **After a decision.** Remove only completed items and retain the other tiles in order. Offer Undo for the last batch. Refill on Next batch to avoid moving targets while a reviewer is clicking. Unselected means pending. Never infer a negative example from a skipped tile.

## Annotate missing taxa

**Select every observation showing [Fire salamander ▾]** is the whole task. Start with a frequent model suggestion if available. Allow taxon search by scientific and available common names, recent taxa and a route to records without a prediction. A prediction can help order a batch but never preselects a tile.

Try the first grid. One lynx has an incorrect salamander suggestion and one salamander has no suggestion. Select the five salamanders and choose **Assign and verify (5)**. The lynx and bear remain available. Change the target to label them without opening another file. Choosing **Assign for review** instead sends only the selected observations to Verify taxa. Projects requiring an independent reviewer should retain that requirement.

**Check no detection** shows full media files, counted separately. Select only files judged empty and choose **Confirm no detection**. The sample contains a missed bear. Inspect it, run detection and accept the suggested box. The resulting observation needs a taxon. The same operation must never confirm absence for files containing real observations.

## Verify taxa

Open one assigned taxon at a time, with its remaining count. Let reviewers switch taxa or sort by model disagreement when available. Put confidence in the inspector so the first decision is visual.

In the sample, five observations are labeled Fire salamander. Use **Select page**, deselect the lynx, then **Verify (4)**. Select the remaining lynx and choose **Change taxon → Eurasian lynx → Correct and verify (1)**. The inverse workflow also works. Correct the mistakes first and then verify the remaining matches. There is no implicit approval of the remaining tiles.

When correction is uncertain, leave the observation pending or explicitly return it to annotation. A disputed detection goes to inspection. An incorrect species label alone never justifies deleting the observation.

## Where each control belongs

| Review grid | Inspect media file | Library and full editor |
| --- | --- | --- |
| Choose taxon, select observations, assign, verify, correct, undo | Large preview, numbered boxes, playback, neighboring frames, model details, run detection on this image | Manual geometry, add or delete observations, destructive absence replacement, apply taxon to sequence, identity, representative status, orientation, location, dates, tags, downloads and batch jobs |

**Run detection on image** runs once for the image. Keep the current boxes visible and render proposed boxes with a different line style and text legend. A reviewer can use a proposal for a specified observation, add a missed animal or discard. Preserve other observations and reviewed annotations. Make a missing-box manual fix available through the full editor when detection fails. Keep replacement of reviewed geometry explicit. Never treat a zero-result prediction as a confirmed absence. Do not offer image detection on video. Detection proposes geometry and reclassification predicts a taxon for existing geometry. Keep those actions distinct.

## Implementation and acceptance checks

1. **Share the queue rules.** Derive counts and cards from the same access-scoped, review-ready queries. Use the existing missing-taxon predicate for real observations and bulk-verifiable, unverified assignments for verification. Split out unconfirmed placeholders, legacy Nothing records and files without rows. Treat unverified Animalia as unresolved. Keep confirmed absences out of both animal grids. Count observations for the two tasks and media files for absence. A file can contribute different animals to both tasks.
2. **Reuse Library components selectively.** Extract the crop, selection, filter, pagination and preview components. Keep the current focused-review URLs as deep links. Do not embed the entire Library toolbar. Confirm that read-only users see no write controls, private mode conceals sensitive metadata and changing a filter clears hidden selection.
3. **Protect the exact decisions.** Bind the displayed observation IDs, taxon, geometry, scope and revisions to the reviewer in a signed snapshot. On submission recheck access, eligibility and locks. Reject stale or out-of-scope edits. Preserve the existing confirmation step until equivalent protection is implemented. Update verification timestamps, attribution and affected upload status. Undo must check revisions before restoring prior labels and verification. Keep destructive replacement behind explicit confirmation.
4. **Use image proposals.** Reuse the image-scoped proposal job and its existing snapshot checks. Reuse the placeholder for the first accepted detection and create a separate observation per additional animal. A prior confirmation of absence never verifies a new object. Preserve identities, reviewed siblings and unmatched boxes. Allow cancel, retry and return to the same selection.
5. **Keep the handoff independent.** The existing identification handoff can accept eligible uploads with known taxa before every assignment is verified. Keep its current eligibility checks. Do not infer readiness from either tab count alone.
6. **Test with mixed files and real batches.** Include a file with one verified sibling, one unlabeled animal and one assigned animal. Verify only the last, then label the second. Compare completion time, actions per reviewed animal, accidental approvals, corrections and unresolved cases against the current flow. Test keyboard operation, touch, narrow widths, changing filters, last-page removal and concurrent edits.

The prototype demonstrates the two grids, selection, full-image inspection, tentative assignment, correction, simulated detection and one-step undo. It uses a small fixed taxon list, illustrative crops and one batch per group. Live inference, filters, multi-animal overlays, video, persistence, permission checks and concurrent edits remain application work.

### Source references

- [Current annotation](../../src/api/caidapp/templates/caidapp/taxon_review.html), [verification](../../src/api/caidapp/templates/caidapp/taxon_verification.html), [selection behavior](../../src/api/caidapp/static/caidapp/js/taxon_review.js) and [full editor](../../src/api/caidapp/templates/caidapp/media_file_update.html)
- [Library](../../src/api/caidapp/templates/caidapp/observations.html) and [observation cards](../../src/api/caidapp/templates/caidapp/includes/observation_card.html)
- [Queue predicates and handoff](../../src/api/caidapp/models.py), [verification groups and writes](../../src/api/caidapp/views.py), [focused review](../../src/api/caidapp/views_mediafile.py), [signed reviews](../../src/api/caidapp/observation_review.py) and [image proposals](../../src/api/caidapp/views_bbox.py)
