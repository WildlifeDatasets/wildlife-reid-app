# Wildlife ReID UX and UI audit

**20 December 2026 · Current working tree · Desktop, tablet and phone**

The visual system is coherent enough to keep. The most consequential problems occur when a user moves between screens. A collection can look empty after a successful import, a filtered export can include unseen observations, and a saved album can look like a failed save. Prioritize those transitions before a visual redesign.

## What to fix first

| Priority | Finding | User consequence | First change |
| --- | --- | --- | --- |
| High | [1. Counts change between tabs](#1-camera-trap-checks) | A reviewer may upload the same files again | Give tabs a common set of uploads |
| High | [2. Filtered export expands scope](#2-observation-exports) | A spreadsheet can include an unintended animal | Put exact matches first and show row counts |
| High | [3. Album creation fails after saving](#3-albums) | A retry can create a duplicate | Correct the redirect before exposing the form |
| High for restricted networks | [4. Mobile navigation depends on external assets](#4-navigation-and-network-failure) | Users can lose access to the menu | Serve essential controls locally |
| Medium | [5–9. Recovery, editing and review](#5-first-use-and-sample-data) | Users lose context or miss side effects | Explain scope and show the next action |
| Medium | [10. Accessibility](#10-accessibility-and-keyboard-use) | Some controls are hard to target or identify | Repair the rendered controls and retest |

The priorities weigh consequences and availability of a workaround. Frequency is unknown. These are inspection findings without user interviews or usage analytics.

## 1. Camera trap checks

**Reproduced.** In a workgroup with one undated identification upload, open Taxon classification, follow Camera trap checks, then choose No check date. The three screens report **6 media files in 1 upload → no checks → 1 check**. The middle screen invites a first upload. The narrower tab recovers the missing archive.

| Taxon classification | All checks | No check date |
| --- | --- | --- |
| ![Six media files and one upload](member-taxon_processing390.jpg) | ![Empty All checks tab](member-uploads390.jpg) | ![Undated tab containing the upload](member-check_date390.jpg) |

The dashboard uses general totals. `views.py::uploads_species` excludes some identification and single-taxon archives. `views_uploads.py::camera_trap_check_date_view` applies a different filter. The test archive had identification enabled and no selected archive taxon.

Use the same accessible collection for counts, All checks, and date tabs. If workflow separation is intentional, label the subset “Taxon classification uploads” and link to Identification uploads with its count. Reserve first-upload guidance for a genuinely empty collection.

**Acceptance** Every date tab is a subset of All checks. Test mixed, single-taxon, reference and undated uploads, including a member who cannot upload.

## 2. Observation exports

**Reproduced.** One media file contained two observations. Only one was assigned to Lynx 07. Filtering by that identity showed **1 of 1 observation**. Quick CSV produced **two data rows**, excluding the header. The [export menu](filtered.jpg) explicitly describes the expansion. The risk is that the shortest familiar action bypasses the visible observation scope. The only direct option under matching observations was a specialist ZIP. Quick XLSX uses the same media-file query according to source.

- Offer “CSV · 1 matching observation” and “XLSX · 1 matching observation” first. Keep “All observations in matching media files · 2 rows” available for full-file round trips. Retain the explicit selection option.
- Show a filter value such as “Identity · Lynx 07” in place of “Identity”. Apply this to taxa, date ranges, sequences and localities, respecting private mode. The chip currently discards the value in `views.py::observations`.
- Verify both siblings, filtered and selected scopes, matching records beyond page one, read-only access and no-detection rows. With one sibling selected, the exact export must contain only that observation. The wider export should name the extra row before download.

See `templates/caidapp/observations.html` lines 127–145 and `views.py` lines 4126–4193. The existing [selection count](selected.jpg) distinguishes observations, files and sequences well. Preserve it.

## 3. Albums

**Reproduced on a directly accessed route.** The [empty collection](member-albums390.jpg) says “No albums found” and gives no creation path. The [New Album page](member-new_album390.jpg) at `/caidapp/new_album/` shows an Uploads link, upload consent about model training and an upload icon for a name and description. Two JavaScript listeners fail because the expected fields are absent. A valid POST returned HTTP 500 and left one saved album in the isolated database.

`views.py::new_album` saves before reversing the nonexistent `album_detail`. The registered detail route is `caidapp:album` with `album.hash` in `urls.py`. Use a dedicated album form with Create album and Cancel. Then provide an entry point for permitted users or direct them to the intended selection workflow. If this route is obsolete, retire it and direct old links to Albums.

**Acceptance** A single valid submit reaches the saved album. Refresh keeps one record. An invalid submit preserves input and displays an inline error. No upload consent or upload scripts appear.

## 4. Navigation and network failure

**Reproduced by blocking only cdn.jsdelivr.net in Chrome.** On [normal mobile Home](member-home390.jpg), the menu opens and Escape returns focus to the trigger. In the [blocked state](cdn.jpg), the hamburger, help, account and notification icons disappear. Clicking the Open navigation button leaves the drawer closed. The app itself remains reachable.

`templates/base.html` loads Bootstrap JS and icons externally. Package these with the app’s static assets and provide a normal navigation link if initialization fails. Load annotation dependencies on editing pages and pin their versions. Test with a cold cache, the CDN blocked and only the app origin available. Users should reach Observations, account settings and sign out.

## 5. First use and sample data

**Reproduced on a migrated database without sample content.** The empty checks screen offers Download sample data. The account menu points to the same route. Both lead to HTTP 404 when `views.py::sample_data` cannot find the named ArchiveCollection. The route normally renders a page, so “Browse sample data” better describes the action. Hide unavailable links or provide a useful empty page and a return path. Check installations with and without the collection.

**Design recommendation.** On [first sign-in](empty-home390.jpg) two large workflow cards precede the action needed to populate either workflow. Lead with Upload media and a one-line choice guide. Keep the two cards as secondary destinations. For returning members, put the suggested queue and its count above the cards. The [upload setup](setup.jpg) already expresses the workflow choice clearly. Reuse its language.

## 6. Bulk editing and mobile review

**Reproduced and traced in source.** Select an assigned reference observation, open Actions → Edit metadata, leave Identity blank and press Apply. The [confirmation](clear.jpg) names the identity removal. It omits the loss of representative status. In `views.py::observations`, changing identity also clears `identity_is_representative`. The preview should say “Clear identity on 1 observation. This will also remove its reference status.” Include affected counts for mixed selections. Use an explicit Clear identity option and a matching confirmation verb. Retain the current Cancel-first focus and sibling protection.

At 390 × 844, the [Actions menu](actions.jpg) held 892 px of content in about 455 px of visible height. The tooltip covered the selected counts. Scrolling works, but file and sequence actions are below the visible portion. Put the counts in a persistent header and separate observation, containing media file and complete sequence actions into named groups in a mobile sheet. Move import outside the selection menu. Make pair annotation a clearly named review action and use one spelling for β-Stability.

The [desktop grid](member-observations1440.jpg) now has compact summaries. Selecting one of two expanded siblings correctly made both page and group checkboxes indeterminate. Keep this behavior. Label page-limited groups where pagination can split them. Never count a placeholder as an animal or infer a shared identity from sequence membership.

## 7. Identification and reference counts

**Reproduced with the default Animalia setting and a Lynx lynx reference.** [Identity detail](member-individual_identity-1390.jpg) showed one reference file. [Individual identification](member-dash_identities1440.jpg) showed zero representative media files. The dashboard counts files eligible for model use, which can depend on exact taxon matching. See `services/identification_dashboard.py` and `models.py::mediafiles_for_train_or_init_identification`.

Show “1 reference file · 0 eligible for this model” with a link to the filtered list and the reason. Standardize on “reference” in the UI. Keep the underlying eligibility rules intact. Validate with matching, excluded and unassigned taxa.

## 8. Task status and recovery

[Task history](member-tasks390.jpg) announces a scheduled refresh above “No tasks yet”. The timestamp uses a different format from Home and ends with doubled punctuation. Data cleaning simultaneously shows Scheduled, Awaiting results and Check files. These states leave a user unsure whether to wait or start work.

Show scheduled work in a separate Upcoming row with a consistent local time and zone. Use “No runs have started” where appropriate. Label a manual override “Run now” if that is its behavior. Preserve the existing automatic updates and the protection against replacing focused controls in `static/caidapp/js/workspace-refresh.js`. Test scheduled, queued, running, delayed, failed, retried and completed jobs with real workers.

## 9. Visual hierarchy and consistency

- **Keep** the forest palette, recognizable public landing page, readable card titles, active navigation, and three-step upload flow. Light and dark themes maintain a clear hierarchy on the main screens. On dark desktop pages the white partner-logo footer is conspicuous. Use a smaller neutral backing that preserves logo legibility.
- **Review work** should keep the selected animal visible. In the [phone editor](member-mediafile-1-update390.jpg), the first observation begins at the bottom of the viewport. Preserve the Preview and Observations jump links and add a compact crop or box number beside the active fields. Pair box colors with numbers in the preview so two animals remain distinguishable without color.
- **Use consistent terms and dates.** Choose “Review identity” for the action and put the explanation in help. Expand “BBox” to “Bounding box” in user-facing commands. Use “media file” for cross-format actions. Keep “image” for image-specific operations. Align dates across results, editor, tasks and exports while preserving machine-readable export values.
- **Settings and import** already explain coordinate precision, revision checks and the effects of changing metadata. Bring that level of specificity to bulk confirmations. Keep the workgroup and personal scopes visible on long forms.

## 10. Accessibility and keyboard use

| Evidence | Change and retest |
| --- | --- |
| [Annotate missing taxa](member-missing_taxon_annotation390.jpg) at 390 and 1440 px. Axe flagged the Select2 element `#select2-id_taxa-0-taxon-container` for a missing accessible name. | Associate the visible label with the rendered widget. Check the spoken name, current value and expanded state for each observation. |
| [Editor map toggle](member-mediafile-1-update390.jpg) measured 14.4 × 21.6 px. The identity catalog’s Select page checkbox measured about 13 × 13 px on mobile. Axe flagged spacing as well. | Increase the actual click area to at least 24 × 24 px, aiming for 44 px on touch. Make the visible label clickable. |
| [Taxa](member-show_taxons390.jpg) produced three label/name warnings on preview links. The fallback says “Preview unavailable” beneath the loaded image. | Inspect with images loaded and failed before classifying this as a user-facing defect. Hide inactive fallback content and give the link one consistent name. |
| Source review of `static/caidapp/js/pair_review.js` lines 50–53. Unmodified 1, 2 and 3 trigger decisions at document level. | Scope shortcuts to the active review. Ignore editable targets and open drawers, dialogs or menus. Allow disabling shortcuts. Verify that typing while navigation is open saves nothing. |

Axe checks are signals, not an accessibility certification. Test with a screen reader, keyboard alone, zoom and a real touch device before closing these items.

## Coverage and limits

Ran the current Django code with an isolated, migrated SQLite database, synthetic users and local sample media. The fixture contained five images, one video, seven observations including one no-detection placeholder, two siblings in one file, one sequence, two localities and one named identity. Media illustrate layout only. The assigned taxa and boxes are synthetic.

- **53 successful page and role combinations** in Chrome at widths 320, 390, 820 and 1440 px, including repeated routes for different roles and a redirected pair-review entry. Axe ran at 390 and 1440. Eleven desktop states were also checked in dark mode. A transient 31 px overflow during Home resizing did not persist on a settled recheck.
- **Public and workspace** covered landing, both sign-in views, Home, navigation, notifications, personal settings, members, invitations, workflow permissions, workgroup settings and email import settings.
- **Collection and processing** covered upload selection and setup, archive detail, check dates, classification queues, taxon annotation and verification, observation cards and list, media files, sequences, image and video editors, identities, reference detail, merge suggestions, comparison, taxa, localities, albums, spreadsheets and CSV output.
- **Operations** covered task history, cleaning, duplicate overview, cleaning history and pair-review history. The observer upload route and member management routes returned 403 as expected. Administration requires PostgreSQL DISTINCT ON and could not render on SQLite. This is a test limitation.
- **Still unverified** are real worker progress and retries, completed production imports, large multipage collections, live pair decisions, merge and deletion outcomes, email delivery, external sign-in, private-mode leakage checks and other browser engines. No live collection was changed.

## Suggested acceptance session

Ask a new member to upload a mixed batch and find it again without guidance. Ask a reviewer to select one animal in a two-animal file, predict the row count, export and inspect it, then change its identity and explain what happens to its reference status. Ask an observer to locate and export an allowed subset. Ask an administrator to find a delayed task and decide whether to wait or retry. Record wrong turns, unexpected row counts, duplicate attempts and where help was required.
