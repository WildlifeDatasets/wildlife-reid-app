# Individual identification · compared with Taxon classification

**21 December 2026 · Current working tree · Local smoke stack (dev-admin), desktop and 375 px**

Taxon classification answers one question: *what should I work on next, and how much of it is there?* It shows one collection summary, one ordered list of queues with counts, and an **Up next** marker. Individual identification answers that question too, but also shows model statistics, eligibility rules, configuration, and a live task console on the same page. The structure should match Taxon classification. Information about the model and its configuration belongs in admin tools.

| Taxon classification | Individual identification |
| --- | --- |
| ![Taxon classification](live-taxon_processing1211.jpg) | ![Individual identification](live-dash_identities1211.jpg) |

At 375 px the Taxon classification page fits on one screen: 812 px, 5 controls, about 50 words. The Individual identification page in the *empty* state is 1232 px, with 20 controls and about 90 words. With populated data and the admin Actions menu, it grows further: four statistic tiles, two queue cards, and 8 menu items.

**Status · 21 December 2026.** The proposed structure is implemented. One queue function, `views.py::_identification_workflow_queues`, now defines the identification queues for both the dashboard and Home's review step. The dashboard shows a collection hero, a single queue list with an **Up next** marker, and a status line for suggestion refreshes. Model settings and the Refresh and Stop controls now sit in the admin Actions menu. Identity maintenance tasks, such as code and merge suggestions, are no longer shown on the dashboard; they remain in the Identities tools menu. Reference counts still come from the snapshot, while identity and queue counts are live. One difference remains: for admins, Home can suggest *Run identification* when there are unidentified images, and the dashboard has no matching queue row for that.

## Side by side

| Element | Taxon classification | Individual identification |
| --- | --- | --- |
| Collection summary | One hero: *2597 media files · 6 uploads → Uploads* | Four tiles with long labels, for example *Media files with known identity in those archives*. Hidden entirely when all are 0 |
| Work queues | One ordered list (`queue-row`): count, unit, arrow. Empty queues are hidden | Two separate cards with different units. The **Up next** badge appears only on Manual identification |
| Next step | First non-empty queue, marked inline | A separate dark **Suggested next step** banner, an *Other suggested tasks* disclosure, and an inline badge |
| Upload | Header button | Header button, plus the banner's *Upload media* button in the same view |
| Configuration | None | Selected model, default taxon, eligibility rule text |
| Processing | None (runs in Tasks) | Refresh/Stop, progress ring, init/run spinners, status text, Active tasks, Workgroup settings |
| Admin tools | None | Actions menu: compare, run steps, train, reset features, CSVs, delete queue |
| Freshness | All counts live | Suggestions count is live. Manual count and all tiles come from a snapshot that can be up to 3 h old |

## Findings

### 1. Two "next step" systems that disagree — High

Three places compute the next step for identification:

- **Home** (`views.py::_home_next_step`) puts *Confirm identification* (review suggestions) first, unless nothing is identified yet.
- **Dashboard banner** (`services/workgroup_next_steps.py::build_next_steps`) puts *Manual identification* first. It never suggests reviewing suggestions, even though that is the model-assisted path.
- **Dashboard badge** (`dash_identities.html`) marks *Manual identification* as **Up next** only when the banner chose it, and the banner is hidden in that case.

In a workgroup that has some identities, pending suggestions, and unidentified files, Home sends the user to review suggestions. The dashboard says manual assignment is *Up next*. Taxon classification avoids this because Home and the dashboard both use `_taxon_workflow_queues`.

**Change.** Add `_identification_workflow_queues(caiduser)`, parallel to `_taxon_workflow_queues`, and have Home and the dashboard both read from it. *Up next* is the first non-empty queue.

### 2. The queues overlap but the page doesn't say so, and the units differ — High

Every observation in `get_pending_identification_reviews` is unidentified, so its media file is also counted in `get_mediafiles_with_missing_identity`. The two cards therefore count partly the same work. One counts **observations** ("to review") and the other counts **media files** ("awaiting assignment"). Taxon classification states the equivalent overlap: *A media file can appear in both annotation and verification queues.*

Under AGENTS.md, the observation is the atomic unit and a media file can hold several. Count both queues in observations. Either state the overlap, or define manual identification as *unidentified observations without a pending suggestion*. Defining it that way makes the queues disjoint and the totals add up.

### 3. Snapshot and live counts sit next to each other — Medium

`n_for_confirmation` is live (`_single_species_button_style`). `manual_identification_count` and every tile come from `IdentificationDashboardSnapshot`, which refreshes every 3 h. After someone assigns 20 identities, one card updates and the other does not. The *Statistics updated at…* line is the only hint. Queue counts are what users act on, so compute both live, the way Taxon classification does. The snapshot can stay for the expensive collection statistics, if they remain on the page.

### 4. Statistics and rules that most members can't act on — Medium

- *Media files in uploads with a selected taxon* and *Media files with known identity in those archives* describe how the pipeline filters data, not something the user does. Users who see "0" cannot tell what to fix. The [main audit §7](README.md#7-identification-and-reference-counts) already found that the reference counts mislead users.
- *Only finished uploads with an assigned identity qualify. The observation taxon must match Animalia exactly.* is an eligibility rule. It matters only when a count is unexpectedly low.
- *Selected model* and *Default identification taxon* are workgroup settings. Only admins can change them.

**Change.** Replace the tiles with one hero line in the Taxon style: *N identities · M identified observations → Identities*. Show eligibility only where it explains a gap, as the references queue description: *1 reference file · 0 eligible for this model*. Link that description to the filtered list and the reason. Show the model and taxon in the Actions menu header, or in Identification information.

### 5. Processing controls are exposed to every member — Medium

The **Processing** card shows its description, settings, Active tasks, and progress status to all members. Only the buttons are restricted to admins. A non-admin sees model internals and a *Generating identification suggestions* spinner, but has no action to take. Taxon classification leaves this to Task history.

**Change.** For everyone: a single status line under the queues *only while a run is active*, for example *Updating suggestions · step 3 of 6 → details*. For admins: move **Refresh suggestions / Stop** into the Actions menu (or keep one compact button beside it in the header). Delete the separate init/run spinners. The progress ring already covers them.

### 6. Repeated and stray controls — Low

- In the empty state, *Upload media* appears in both the header and the banner. The two buttons link to different URLs. For `no_identities`, when the member cannot upload reference files, the banner falls back to the bare `/caidapp/upload/new/` and drops `?upload_target=identification`. This was observed live.
- When there are no queues, a lone **Identification uploads** button renders between the banner and *Identity collection* (the `{% else %}` branch). It is the only button on the page that is not inside a section. Taxon classification puts the equivalent link in the hero.
- *View all references* and *View eligible references* sit side by side without saying how they differ.

### 7. Identity hygiene mixed into the identification queue — Low

*Other suggested tasks* can include *N identities contain a code that can be extracted*, *N identity merge suggestions*, and *N identities do not have any media files*. These are maintenance tasks on the identity catalogue, not identification work. They fit **Data cleaning**, which already handles duplicates and keeps a review history, or the Identities page. Keep only the references task here, because it directly improves matching.

## Proposed structure

Mirror `taxon_processing.html` and reuse its `queue-row` markup and CSS:

```
Individual identification                      [Upload media] [Actions ▾]   ← Actions: admin only
Bohemian Forest Monitoring

┌ 14 identities · 312 identified observations ─────────── [Identities →] ┐   ← hero, live
└─────────────────────────────────────────────────────────────────────────┘

Identification queues                                  Identification uploads →
 ▸ Review suggestions    Up next  Confirm or reject model matches.    42 observations  →
 ▸ Assign identities              Observations without a suggestion.  118 observations →
 ▸ Mark references                3 identities have no reference.     3 identities     →
   (1 reference file · 0 eligible for this model)                     ← only when they differ

 ⟳ Updating suggestions · step 3 of 6 → details                       ← only while active
```

- Hide empty queue rows, as on the Taxon page. When there are no uploads, the hero becomes the empty-state message with one *Upload media* action. Remove the banner.
- Queue order: review suggestions → assign the rest manually → add references. Settle this order once in the shared queue function (finding 1). Suggestions-first matches Home and gives the user the cheapest confirmations first. It does mean a brand-new workgroup sees *Assign identities* first, because it has no suggestions yet.
- Read-only members see the same rows. Rows they cannot act on are labelled as states rather than verbs, for example *Unreviewed suggestions*, and have no arrow. This is how `taxon_processing` already handles `can_annotate`.

## Verification notes

- Compared source (`views.py::dash_identities`, `_home_next_step`, `_single_species_button_style`, `services/identification_dashboard.py`, `services/workgroup_next_steps.py`, both templates) and the running smoke stack at desktop width and 375 px. The smoke data had no identities, so the populated layout was read from source and the earlier screenshot [member-dash_identities1440.jpg](member-dash_identities1440.jpg).
- Not checked: a read-only member's view, a populated workgroup with live suggestions, or how the conflict between Home and the dashboard looks in the browser. The conflict was traced in code only.
