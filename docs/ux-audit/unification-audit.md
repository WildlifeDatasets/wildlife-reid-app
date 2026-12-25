# What to remove, merge, clarify and unify

**24 December 2026 · Branch `mji/ui_dev` at `04efb4df` plus local working tree · Follows the [20 December audit](README.md)**

The app has one good visual language and one old one, and several screens mix them. Colour is consistent; shape, size and spacing are not. The larger usability cost is repetition: the same destination, action or number is offered several times under different names. Remove and merge first, then unify the styling, so the unification work touches fewer screens.

## Broken now

| Finding | Evidence | Fix |
| --- | --- | --- |
| Home never shows suggested next steps | Home rendered no suggestion with 1,153 observations awaiting annotation. `views.py:568` sets `home_next_step`; `home.html:27` reads `home_next_steps`. The merge `c342280f` dropped the view half of `49b2d7e5`. | Restore `_home_next_steps` in `views.py`. `test_home_dashboard_queries.py:56` and `test_views.py:156,204` already expect it and fail until then. |
| A past time is shown as upcoming | Home and Task history showed "Upcoming · Identification refresh scheduled for 21 Dec" on 24 Dec. | Hide or relabel a schedule whose time has passed ("Delayed since 21 Dec"). |
| A missing precondition is shown as "Failed" | Data cleaning → Similar identities shows a red Failed badge with "At least two different identities … are required". | Show "Not available yet" with the requirement. Keep Failed for errors. |

## Remove

1. **Repeated links to Upload media and Uploads.** Upload media appears in the sidebar and in six page headers. Uploads appears in the sidebar and five other places, including two buttons on the media editor. Keep the sidebar items, the Home button and the empty states.
2. **Home workflow tiles.** The two photo cards take about 180 px to repeat two sidebar items. Once next steps work, replace the tiles with the next-step row and its counts.
3. **Hero banners on Taxon classification and Individual identification.** Each spends a quarter of the screen on one number and one link ("2597 media files · Uploads"). Move the number into the page header.
4. **Home figures that repeat each other.** Media files 2597, Images 2597, Videos 0 is one fact. Each chart also has an open data table with the same numbers. A one-bar "Monthly Images vs Videos" chart adds nothing until there are two months.
5. **The workgroup name under every page title.** It is shown on about seven pages and missing on others. Show it once in the top bar.
6. **Developer detail in everyday screens.** The observation details dialog has 16 rows including raw ids, box coordinates and "No-detection placeholder: Yes/No". Workgroup settings exposes detection model architecture, model path and two raw regex fields. Staff see four "Get … image" links in the media editor. Move these to Administration or an Advanced section.
7. **β-Stability as a primary button** on Individual identification for anyone who can edit identities. It is unexplained research jargon in two spellings. Put it behind a flag or rename it "Guided pair review".
8. **Dead code.** About 16 templates, 20 URL names, `grouped-cards.css`, `media-selection.js`, `main.js`, and 62 unused CSS classes (mostly `media-workspace.css` and the old `taxon-verify-*` rules) have no references. `sequences.html` is rendered only for old POSTs. Confirm each by search before deleting.

## Merge

1. **Library Actions menu: 14 items.** Four are bounding-box actions and six end in "…containing media files" under a header that already says so. Group as Edit, Bounding boxes…, Tags…, Date and time…, Sequence, Delete…, with scope chosen inside each dialog.
2. **Library Export menu: 9 items.** CSV and XLSX each appear twice ("Quick CSV", "CSV including all siblings") and Sequence export twice. Use one Export dialog with scope and format. Upload and locality exports are the same export with a filter.
3. **Three places to clean up identities.** Identities → Identity tools (Merge identities, Code suggestions, Review suggestions), Data cleaning (Similar identities, Identity outliers), and identity detail (Merge with another). "Merge identities" and "Similar identities" both propose merges. Put all review queues in Data cleaning.
4. **"Compare" means three features.** "Compare observations" starts an identification task, whose queue label is "Run identification". "Compare 2 selected observations" is a side-by-side viewer. "Compare identities" is a third. Rename the first "Run identification".
5. **Upload detail recovery actions.** Re-run classification, Reclassify and Restart import appear as a button and again in the More menu. Use one "Reprocess…" dialog.
6. **Task status in four places.** Home task activity, Task history, Notifications and the identification progress ring. Keep Task history as the record and link to it.
7. **Default taxon for identification** exists in both Personal and Workgroup settings, and changing the workgroup value resets the personal one. Keep the workgroup setting.

## Clarify

1. **The Library counts in two units.** The first tab is "Detections" while the status line and selection bar count "observations". The status line also repeats the active tab: "1–24 of 1734 sequences · 4528 observations · Sequences · Captured: oldest". Use Observations for the tab and drop the echo.
2. **One term per concept.** Follow `AGENTS.md`.

| Use | Retire |
| --- | --- |
| Reference | representative, init |
| Bounding box | bbox |
| No detection | empty, absence, unclassified |
| Upload (batch), Camera trap check (visit) | archive; "check" for scans or verification |
| Verify (taxon), Confirm (identity, no detection) | approve; annotate for pairs |
| Delete (permanent), Remove (detach) | "Remove copies" for deletion |
| Task | run, job, worker |

3. **Tags cannot be found.** There is no navigation item. The page is reachable only from "Manage tags" while a tag filter is active. The Taxa item uses a tag icon. Add Tags under Collection and give Taxa a different icon.
4. **The collapsed sidebar is 13 unlabeled icons.** Add tooltips, or keep labels at desktop width.
5. **Selection checkboxes differ on the same grid.** Grouped cards say "Select group"; single cards show a bare checkbox.
6. **Top-bar icons move.** The help icon is present on Home, Library and the editor and absent on Data cleaning, Taxa, Localities and Tasks, so the other icons shift.
7. **Confirmations vary with no relation to risk.** About 26 browser `confirm()` dialogs sit beside dedicated review pages. Deleting from `update_form.html:111` says only "Delete X?". Train and "Reset image features" do not state their effect.
8. **Dates and numbers.** 22 date formats in two families (`2026-12-21 10:32` and `21 Dec 2026, 10:32`), no thousands separators, about 60 hard-coded plurals ("Deleted 1 identities"). Use `j M Y, H:i`, `intcomma` and `pluralize`.
9. **Button wording.** Save has 10 variants and Apply has 8. The per-page selector has four wordings.

## Unify the visuals

Colour is tokenised: 1,183 `var()` uses against 185 literals. Everything else is set by hand per page.

| Property | Distinct values | Target |
| --- | ---: | --- |
| border-radius | 48 | 4 tokens: 6, 10, 14 px, pill |
| font-size | 75 (16 between 12 and 14.4 px) | 6 steps |
| gap | 86 | 0.25 rem grid |
| padding | 154 | same grid |
| box-shadow | 28 | 2 elevations |
| font-weight | 8 | 400, 600, 700 |

What a user sees:

1. **Two button systems.** New screens use the rounded 2.65 rem buttons. The media editor, bulk dialogs and generic forms use small square Bootstrap buttons with native checkboxes and selects. The media editor is the most-used editing screen and looks the least like the rest. Migrate it first.
2. **Content width changes between pages.** Home, Taxon classification, Individual identification and Upload are centred at 1180 px. Uploads, Library, Identities, Taxa, Localities, Data cleaning, Tasks and Settings are left-aligned to 1380 px or unbounded. The title jumps sideways on navigation. Define three widths (wide, standard, form) and one alignment.
3. **Page headers are arranged differently.** On Library, "Uploads" floats mid-header and "Import observation metadata" is plain text. Identities puts tools before the primary button; Localities puts them after. Localities uses a "▸ Filters" disclosure where Library and Identities use a Filters button. Use one header: title, secondary actions, one primary action on the right.
4. **The same component under many names.** About 14 panel classes with radii from 13 to 16 px. 14 status-chip classes plus Bootstrap badges. 12 aliases for one button. 18 empty-state classes. Seven treatments for destructive buttons. Cancel is filled in seven places and outlined in three. Build `.panel`, `.chip`, one button class with `is-primary` / `is-danger`, `.empty-state`, `.stat-tile`, `.action-bar`, then delete the aliases.
5. **Thumbnail placeholders.** Library and Taxa use near-black blocks before images load; Localities uses white. A page of black rectangles reads as broken. Use one neutral tint with a fixed aspect ratio.
6. **Dark mode.** Only three stylesheets have dark overrides. Likely leaks: white sidebar footer (`app-shell.css:145`), white text on the light-green accent (`observations.css:496`), fixed reds (`task_workspace.css:76`). The dark-green overlay colour exists in eight spellings.
7. **Small leftovers.** Text arrows (→ ✓ ×) used as icons in seven templates, two Font Awesome icons, about 20 Title Case labels ("Top Taxa by Media Files", "Stop Impersonation").

## Suggested order

1. Restore Home next steps and fix the two status labels.
2. Delete dead templates, routes and CSS. Remove repeated header links, banners and the workgroup subtitle.
3. Rework the Library Actions and Export menus and apply the glossary.
4. Add radius, type, spacing and shadow tokens. Build the six shared components.
5. Migrate the media editor, bulk dialogs and generic forms to the shared button and form styles. Apply the three page widths and one header layout.
6. Dark-mode pass and date, number and plural formatting.

## Coverage and limits

- **Rendered:** landing, sign-in, Home, Library (selection, Actions, View options), Uploads, Upload media, Taxon classification, Annotate missing taxa, Individual identification, Data cleaning, Identities, Taxa, Localities, Task history, Workgroup and Personal settings, Administration, media editor. Desktop 1440 px as a staff administrator on a local stack with 2,597 media files and no identities. Library and the editor were also viewed in dark mode, and Library at 375 px.
- **Not rendered:** identity detail and review queues (no identities in the data), upload detail, duplicates review, member and observer roles, videos. Workers were stopped, so long "Processing" states are expected locally.
- **From source only:** counts of CSS values, class and template usage, menu contents, wording and date formats. Unused-code lists come from name search and need a check before deletion. Dark-mode leaks are inferred from the CSS except where seen.
- Thumbnails did not finish loading in the test browser on some pages; treat placeholder colour as observed and image loading as unverified.
