# Wildlife ReID redesign handoff

Start with the signed-in **Dashboard → Taxon → Processing → Camera Trap Checks** journey. The first two screens have the new design. Camera Trap Checks still uses the previous layout and is the recommended next screen.

## Get oriented

- [Draft PR #39](https://github.com/WildlifeDatasets/wildlife-reid-app/pull/39) carries the signed-in redesign on `codex/signed-in-dashboard`. The development branch and PR target is **`mji/ui_dev`**.
- This guide describes [commit a7226a0e](https://github.com/WildlifeDatasets/wildlife-reid-app/tree/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1). Local work on permissions, upload handling, identification and deployment was in progress when this was written. Check the latest branch before editing. The source links below point to the reviewed snapshot.
- Read [AGENTS.md](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/AGENTS.md) for domain rules and the [README](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/README.md) for development setup. The product is a Django application. The relevant code is under [src/api/caidapp](https://github.com/WildlifeDatasets/wildlife-reid-app/tree/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp).
- For a fresh checkout while the PR is open, run the following from the repository root. In an existing checkout, check for local work before switching branches. If the PR has merged, start from the updated development branch.

```sh
git status -sb
git fetch origin
git switch --track origin/codex/signed-in-dashboard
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

## Recommended next change — Camera Trap Checks

Open `/caidapp/uploads/` via `caidapp:uploads`. Trace [views.uploads_species](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/views.py) into [uploads_species.html](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/uploads_species.html). First capture the current behavior with an empty collection and a populated workgroup.

1. Keep the date filters, missing-date option, sorting and pagination together. Preserve query parameters when navigating. Make it easy to return to Taxon Processing.
2. Give each archive a readable name, locality, check date and processing state. Keep the media browser link distinct from the archive menu. Test long names, missing thumbnails and missing dates.
3. Inspect [upload_card_body.html](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/upload_card_body.html), [upload_progress.html](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/upload_progress.html) and [the action menu](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/upload_species_card_dropdown.html). Search for other callers before changing shared partials. Check the identification upload lists if a shared partial changes.
4. Preserve live updates. [uploads.js](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/uploads.js) reads `.upload-progress[data-archive-id]`, `status-<id>`, `.badge-status-text`, `progress-<id>` and `.upload-progress-value`. Keep the existing `checkStatuses` call and test a status transition without refreshing.
5. **Watch the library block.** The dashboard shell overrides `page_libraries`. The existing [download script](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/static/caidapp/download_button.js) calls `$.get`. Load jQuery explicitly on this page before that script or migrate the dependency and test download polling. Audit Font Awesome and Annotorious dependencies as well. Keep the existing script block when migrating the template.

After Camera Trap Checks, follow the handoff into [archives ready for identification](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/uploads_ready_for_identification.html) and [the identification dashboard](https://github.com/WildlifeDatasets/wildlife-reid-app/blob/a7226a0ea0ee7f3fc6741ef08dac823e3e87b5e1/src/api/caidapp/templates/caidapp/dash_identities.html). Coordinate with anyone changing eligibility or permissions before touching those views.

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
