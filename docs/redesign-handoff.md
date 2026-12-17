# Wildlife ReID redesign handoff

Start with the signed-in **Dashboard → Taxon → Processing → Camera Trap Checks** journey. The redesigned Camera Trap Checks page includes the linked year and date views. The next screen is the list of archives ready for identification.

## Get oriented

- [PR #39](https://github.com/WildlifeDatasets/wildlife-reid-app/pull/39) merged the signed-in redesign into **`mji/ui_dev`**. Start further redesign work from the latest `mji/ui_dev`.
- Some links below point to the original reviewed snapshot at [commit a7226a0e](https://github.com/WildlifeDatasets/wildlife-reid-app/tree/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1). Use the current branch for implementation.
- Read [AGENTS.md](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/AGENTS.md) for domain rules and the [README](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/README.md) for development setup. The product is a Django application. The relevant code is under [src/api/caidapp](https://github.com/WildlifeDatasets/wildlife-reid-app/tree/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp).
- Check for local work before switching branches. Run the following from the repository root to update the development branch.

```sh
git status -sb
git fetch origin
git switch mji/ui_dev
git merge --ff-only origin/mji/ui_dev
```

## What is already implemented

| Screen | Start here | Preserve |
| --- | --- | --- |
| [Public landing](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/landing.html) and [sign-in](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/account/login.html) | [Public styles](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/public/site.css) | Public research and funding credits, password and Google sign-in |
| [Dashboard](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/home.html) · `/caidapp/home/` | [Dashboard service](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/services/home_dashboard.py) and [chart code](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/js/home.js) | Personal vs workgroup scope, live totals, chart source and timestamp, accessible table fallback |
| [Welcome](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/wellcome.html) · `/caidapp/wellcome/` | Optional password sign-in preferences | Existing spelling in routes and fields, saved workflow preferences |
| [Upload](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/new_upload.html) · `/caidapp/upload/new/` | [Upload styles](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/css/upload.css) and [wizard](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/new_upload.js) | Folder paths, spreadsheet mapping, workflow defaults, consent, retry without losing files |
| [Taxon Processing](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/taxon_processing.html) · `/caidapp/taxon_processing` | [View](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/views_uploads.py) and [queue styles](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/css/taxon_processing.css) | File counts for annotation and verification, archive counts for identification, permission-aware next step |

The public redesign predates PR #39. The signed-in commits are `c9b46762` (dashboard and welcome), `7aa45cd5` (upload) and `a7226a0e` (taxon processing).

On Upload media, **Selected files** starts collapsed and pages through the selection. Each ZIP can show its internal paths without adding those entries to the upload payload. Folder selection skips temporary Office lock files, while the one-spreadsheet limit still applies to actual metadata spreadsheets.

The [Taxons catalog](../src/api/caidapp/templates/caidapp/show_taxons.html) provides cards and a compact list, with name and media-file-count sorting. Counts include each media file once per assigned taxon. Cards pick a static preview from the current collection, preferring verified observations. The list skips preview queries and image requests.

## Reuse the signed-in layout

[dashboard_base.html](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/dashboard_base.html) extends [base.html](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/base.html). It supplies the dashboard body class, local DM Sans font, favicon and [home.css](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/css/home.css). Keep the shared navigation, notifications, impersonation indicator, theme switch and workgroup controls. Use the existing Bootstrap icons.

A minimal page looks like this. The stylesheet path and wrapper class are illustrative. Create the page stylesheet before using the example.

```django
{% extends 'caidapp/dashboard_base.html' %}
{% load static %}

{% block title %}Camera Trap Checks · Wildlife ReID{% endblock %}
{% block head %}
    {{ block.super }}
    <link rel="stylesheet" href="{% static 'caidapp/css/camera_checks.css' %}">
{% endblock %}
{% block body %}
<div class="camera-checks">
    <header class="dashboard-title">
        <h1>Camera Trap Checks</h1>
    </header>
    {# Preserve the existing filters, archive list, actions and pagination here. #}
</div>
{% endblock %}
```

- **Layout.** Keep one page title and a clear primary action. Put the workgroup name near the title when relevant. Scope new rules to the page wrapper. The shared `#appbody` resets heading and paragraph margins, so check spacing in the rendered page.
- **Colour and type.** Use `--paper` for the page, `--surface` for panels, `--ink` and `--muted` for text, `--rule` for dividers and `--accent`, `--tint`, `--leaf` for emphasis. Use `--gap` for panel spacing. Dark mode follows `data-bs-theme` on the document root. Pair status colours with words or icons.
- **Photography.** The [public asset folder](https://github.com/WildlifeDatasets/wildlife-reid-app/tree/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/public) contains the brand mark, fonts, wildlife photographs and license notes. Reserve decorative photography for orientation. Archive thumbnails should show the actual record or an explicit fallback. Keep private media and location data out of public assets and review screenshots.
- **Language.** Use “media file” for operations covering images and videos. Use “observation” for the editable object. Distinguish model predictions from human verification. Keep primary actions visible without hover.

## Camera Trap Checks

Open `/caidapp/uploads/` via `caidapp:uploads`. The archive list uses [uploads_species.html](../src/api/caidapp/templates/caidapp/uploads_species.html), [camera_check_row.html](../src/api/caidapp/templates/caidapp/includes/camera_check_row.html) and [camera_checks.css](../src/api/caidapp/static/caidapp/css/camera_checks.css). The [year index](../src/api/caidapp/templates/caidapp/check_dates.html) shares the date navigation and dashboard header. The list shows the locality and check date separately from the capture range. The archive thumbnail comes from the earliest media file with an available static preview. The saved cover and archive icon provide fallbacks. The list selects previews together for the visible page.

1. All checks, No check date and By year use the existing routes. Years lead to a list of distinct dates by month, newest first. Pagination retains query parameters, and changing the date scope clears the page number. Sorting and page size use the existing session preferences.
2. The media-file count links to the media browser after import, alongside direct observation and sequence links and the existing next-step action. The archive menu keeps metadata, exports, identification, verification, delete confirmation and staff processing controls. Permission checks, processing rules, and workgroup scoping use the existing backend. Private mode displays locality aliases and reserves the full list of place names for regular mode.
3. Keep the live status hooks in [uploads.js](../src/api/caidapp/static/caidapp/uploads.js) and [upload_progress.html](../src/api/caidapp/templates/caidapp/upload_progress.html). Progress and status update in place. The media links and suggested next action are rendered on page load.
4. The dashboard shell omits legacy page libraries. The list loads the Django static jQuery asset before [download_button.js](../src/api/caidapp/static/caidapp/download_button.js) so media ZIP exports can start and poll. [The archive menu](../src/api/caidapp/templates/caidapp/upload_species_card_dropdown.html) uses Bootstrap icons.
5. Run `caidapp.app_tests.test_review_list_performance.CameraTrapCheckQueryTest` and `caidapp.app_tests.test_taxon_progress.TaxonProgressApiTest` along with the suites below. Use local synthetic workgroups for browsing, role checks and exports.

## Next screen

Redesign [archives ready for identification](../src/api/caidapp/templates/caidapp/uploads_ready_for_identification.html) next. It is the boundary between the taxon queues and the [identification dashboard](../src/api/caidapp/templates/caidapp/dash_identities.html). Carry forward the archive layout where it helps users compare records, and show each archive's verification state and eligibility for identification. Coordinate with anyone changing eligibility or permissions before editing the view.

## Data and access rules

- A media file can contain multiple observations. A no-detection placeholder records absence and must never count as a detected animal. Visual grouping must preserve observation-level selection and editing.
- A sequence groups related media files. An individual identity can span sequences and locations. Keep these concepts separate. See AGENTS.md before changing data handling.
- Use the existing scoped querysets and permission helpers. Test an observer, a member, a workgroup administrator and a user with only one workflow enabled. Enforce restrictions on the server as well as in the interface.
- Annotation and verification queues can overlap. Adding their counts does not yield a total. Preserve the dashboard’s distinction between current totals and daily chart snapshots.

## Verify the change

With a configured development stack running, these commands exercise the relevant Django views. Run them from the repository root.

```sh
docker compose -f docker-compose.dev.yml exec api_dev python manage.py test \
  caidapp.app_tests.test_views.IdentificationUploadsViewTest \
  caidapp.app_tests.test_views.HomeDashboardSnapshotTest \
  caidapp.app_tests.test_new_upload \
  caidapp.app_tests.test_authentication
git diff --check
```

- Check 320 and 390 px phones, an 820 px tablet, and 1024 and 1440 px desktops. Try both themes, the collapsed sidebar, mobile navigation, keyboard focus, menus and long labels. Check console errors, failed assets and horizontal scrolling.
- Exercise filtering, sorting, pagination, archive navigation, status polling and download completion with safe development data. Confirm another workgroup’s records stay hidden. Check production static asset collection in an isolated development environment.
- Record screenshots, tests and remaining limitations in the PR. The companion screenshot bundle uses sample data. Its numbers are examples, never production results.

**Known baseline issues.** Earlier checks reproduced a changed-crop observation review failure (HTTP 404 instead of 409) and an impersonation test matching an inactive username in a personal workgroup name. Existing formatting and docstring findings also occur in untouched code. Compare failures against your starting commit. One ZIP integration test requires `WRAP_TEST_DATA_DIR`. Previous browser checks used local sample accounts and mocked background prediction. Live Google authentication and full inference still need a configured environment.
