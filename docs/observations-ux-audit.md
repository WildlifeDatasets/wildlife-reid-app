# Observations UX audit

The biggest opportunity is to make the grid easy to scan across a row. A reviewer should be able to locate the animal, read the taxon and identity, and tell what a click or checkbox will affect. Today the position and meaning of those cues change between single observations, collapsed groups and expanded groups.

## Evidence and limits

I inspected the empty state and filters live with the regular development account. For populated results I reviewed the current Django templates, grouping logic and styles alongside earlier 375 × 812 mobile QA captures (`nine-observations.png`, `nine-observations-selected.png`, `nine-observations-opts.png`). The captures show placeholder previews and predate the latest toggle change. Measurements below describe those captures. Recommendations assume visual review is the main grid task. They have not been tested with reviewers.

## Highest priority

### 1. Give grouped and individual cards the same reading order

A collapsed group opens its summary by default. It can show a group title, summary heading, page-scope explanation, up to eight metadata rows and a separate “First observation details” disclosure. A media file group can spend a line reporting that it contains one media file. Taxa and identities appear late, and variable-length lists can stretch the entire grid row.

Expanding the group closes the summary and opens the first observation details. The lead card retains both disclosures and the group label while its neighbors use plain cards. When grouped by media file, the filename can appear twice on that first card.

- Keep the preview, taxon or concise mix of taxa, identity summary and capture context in consistent positions. For a mixed group, show “2 taxa” or “3 identities” instead of implying the first animal represents everyone.
- Put group statistics behind one closed “Group details” control. Expanding the group should reveal ordinary, equally styled observation cards under one shared group heading. Remove the special first-observation disclosure.
- Preserve the visible expansion action. Groups are built **after pagination**, so “Show all 3” can imply more than the button delivers. Use “Show 3 observations” with a nearby “On this page” cue when the group may be partial. Explain page scope once above the grid. Keep media file counts distinct.

### 2. Reduce repeated controls and metadata

A single card can have five icon-led fields followed by five controls including “Review identity suggestions”, Edit, sequence, information and More. The long review label competes with the taxon and can wrap on narrow cards. The preview and Edit lead to the same editor. The info tooltip repeats much of the details dialog.

- Keep taxon prominent and identity directly below it. Combine locality and captured time into one quiet line. Move filename to Details unless sorting by filename or using it as the group label. Keep the private-mode locality name.
- Keep a visible Edit affordance and a short “Review identity” action where eligible. Use the existing More menu for Details, Show sequence and Compare. Keep the copyable details dialog and retire the long hover tooltip.
- Show a single “No detection · Awaiting confirmation” or “No detection · Confirmed” line for placeholders. A real observation missing a bounding box needs its own distinct status. Never offer identity review for a placeholder.

### 3. Make selection scope predictable

The collapsed group checkbox sits beside the expand button on the left. On expansion it disappears and an individual checkbox appears on the right. A similar-looking checkbox now affects a different set of observations. Opening the cover preview also takes the reviewer directly to the first observation.

Keep individual checkboxes in one corner. Label the group checkbox “Select group” in a separate group heading and retain it when expanded. Show partial selection and count only editable observations in the displayed group. Make the collapsed preview expand the group, with explicit access to the first observation through its own card. Preserve the distinction between actions on selected observations and actions on their containing media files.

## Next priorities

| Area | Finding | Recommendation |
| --- | --- | --- |
| Mobile results | The first preview starts around 473 px down an 812 px screen, around 576 px after selection and around 780 px with View options open. | Move Camera trap checks into secondary navigation. Combine search and filters in one row. Keep the count and view controls compact. Use a contextual selection bar that preserves access to page and all-matching selection. |
| Filters | The live panel offers 15 criteria. “Identity”, “Has identity” and mentions in media file notes answer separate questions. Several fields use a dashed empty option. | Group common filters first, put note and count criteria under Advanced, use “Any” for unrestricted choices and show removable active filters above results. |
| List | Grouped mode renders an open summary and a nested eight-column table even for a group of one. | Render single observations directly. Use one compact expandable row for multi-observation groups and align the same fields under shared headers. |
| View options | Grouping, sort order and preview mode sit inside a panel with layout and page size. | Surface the active grouping and sort beside the count. Keep secondary settings in the panel. Explain when sorting changes grouping. |

## Suggested validation

1. Compare a single observation, two animals in one media file and a sequence across several media files side by side. Verify the taxon and identity are easy to find without opening details.
2. Expand, select one member, collapse and reopen. Check partial selection, read-only members, keyboard focus and the selected observation count. Repeat with a group split across pages.
3. Check long filenames, multiple taxa, video, no detection, missing bounding boxes and private localities at phone and desktop widths. At 375 × 812 aim to see the first preview, taxon and identity without scrolling in the default view.
4. Ask reviewers to find an unassigned animal, review its identity and compare two observations. Compare time and mistaken selections against the current grid before moving any frequent action into a menu.

## Implementation references

- [Cards and details](../src/api/caidapp/templates/caidapp/includes/observation_card.html)
- [Group summary](../src/api/caidapp/templates/caidapp/includes/observation_group_summary.html) and [shared fields](../src/api/caidapp/templates/caidapp/includes/group_summary_fields.html)
- [Toolbar, list and expansion behavior](../src/api/caidapp/templates/caidapp/observations.html)
- [Pagination and grouping](../src/api/caidapp/views.py#L4478)
- [Card layout](../src/api/caidapp/static/caidapp/css/observations.css) and [selection toolbar](../src/api/caidapp/static/caidapp/css/browser-toolbar.css)
