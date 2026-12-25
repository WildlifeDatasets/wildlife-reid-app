from django.urls import path
from django.views.generic import RedirectView

from . import (
    views,
    views_admin,
    views_automation_rules,
    views_bbox,
    views_beta_stability,
    views_comparison,
    views_data_cleaning,
    views_duplicates,
    views_email_import,
    views_embedding_runs,
    views_general,
    views_locality,
    views_mediafile,
    views_note_mentions,
    views_pair_review,
    views_uploads,
)

# from rest_framework import routers


def trigger_error(request):
    """Trigger an error for Sentry testing purposes."""
    division_by_zero = 1 / 0
    return division_by_zero


# router = routers.DefaultRouter()
# router.register(r"localities", views.LocalitiesViewSet)


app_name = "caidapp"
urlpatterns = [
    path(
        "observations/<uuid:observation_uuid>/identity-suggestions/",
        views.get_individual_identity_from_foridentification,
        name="observation_identity_suggestions",
    ),
    path("data-cleaning/", views_data_cleaning.dashboard, name="data_cleaning"),
    path("data-cleaning/history/", views_data_cleaning.history, name="cleaning_history"),
    path(
        "data-cleaning/history/<int:pk>/undo-identity/",
        views_data_cleaning.undo,
        {"identity": True},
        name="undo_identity_decision",
    ),
    path("data-cleaning/history/<int:pk>/undo-duplicate/", views_data_cleaning.undo, name="undo_duplicate_decision"),
    path("duplicates/", views_duplicates.duplicate_list, name="duplicates"),
    path("duplicates/jobs/<uuid:run_uuid>/", views_duplicates.duplicate_job, name="duplicate_job"),
    path("duplicate-scans/", views_duplicates.scan_start, name="duplicate_scan_start"),
    path("duplicate-scans/<uuid:scan_uuid>/", views_duplicates.scan_detail, name="duplicate_scan"),
    path("duplicate-scans/<uuid:scan_uuid>/status/", views_duplicates.scan_status, name="duplicate_scan_status"),
    path("duplicate-scans/<uuid:scan_uuid>/matches/", views_duplicates.scan_matches, name="duplicate_scan_matches"),
    path("duplicate-matches/<uuid:proposal_uuid>/review/", views_duplicates.review, name="duplicate_review"),
    path("tasks/<uuid:run_uuid>/download/", views_embedding_runs.task_download, name="task_download"),
    path("tasks/<uuid:run_uuid>/manifest/", views_embedding_runs.task_manifest, name="task_manifest"),
    path(
        "tasks/<uuid:run_uuid>/retry-embeddings/", views_embedding_runs.retry_embedding_run, name="retry_embedding_run"
    ),
    path("embedding-runs/", views_embedding_runs.embedding_run_start, name="embedding_run_start"),
    path(
        "embedding-runs/workgroup/",
        views_embedding_runs.manage_workgroup_embeddings,
        name="manage_workgroup_embeddings",
    ),
    path("tasks/", views_embedding_runs.task_list, name="task_list"),
    path("tasks/<uuid:run_uuid>/apply-note-review/", views_note_mentions.apply_review, name="apply_note_review"),
    path("media_files/note-identity-suggestions/", views_note_mentions.suggestions, name="note_identity_suggestions"),
    path("administration/", views_admin.administration, name="administration"),
    path("tasks/model-weights/", views_admin.download_model_weights, name="download_model_weights"),
    path(
        "tasks/compare-observations/",
        views_embedding_runs.start_observation_comparison,
        name="start_observation_comparison",
    ),
    path(
        "tasks/<uuid:run_uuid>/group-pair/", views_embedding_runs.group_observation_pair, name="group_observation_pair"
    ),
    path("tasks/<uuid:run_uuid>/", views_embedding_runs.task_detail, name="task_detail"),
    path("tasks/<uuid:run_uuid>/status/", views_embedding_runs.task_status, name="task_status"),
    path("tasks/<uuid:run_uuid>/result/", views_embedding_runs.task_status, name="task_result"),
    path("bbox-detection/start/", views_bbox.start_redetection, name="bbox_redetection_start"),
    path("bbox-detection/fill-missing/", views_bbox.start_fill_missing, name="bbox_fill_missing_start"),
    path("bbox-detection/<uuid:batch>/", views_bbox.detection_status, name="bbox_detection_status"),
    path("bbox-proposal/<int:mediafile_id>/", views_bbox.propose_bbox, name="bbox_proposal"),
    path("bbox-proposal/status/<int:job_id>/", views_bbox.proposal_status, name="bbox_proposal_status"),
    path("comparison/", views_comparison.comparison, name="comparison"),
    path("comparison/source/", views_comparison.comparison_source, name="comparison_source"),
    path("comparison/search/", views_comparison.comparison_search, name="comparison_search"),
    path("", views.login, name="index"),
    path("djangologin/", views.MyLoginView.as_view(), name="djangologin"),
    path("logout/", views.logout_view, name="logout_view"),
    path("user_settings/", views.CaIDUserSettingsView.as_view(), name="update_caiduser"),
    path("workgroup-users/", views.WorkgroupMemberListView.as_view(), name="workgroup_members"),
    path(
        "workgroup-users/<int:pk>/settings/",
        views.WorkgroupMemberUpdateView.as_view(),
        name="workgroup_member_update",
    ),
    # path("rest_api/", include(router.urls)), # not used any more
    path("workgroup-invitations/create/", views.WorkGroupInvitationCreateView.as_view(), name="workgroup_invitation"),
    path("workgroup-invitations/", views.WorkGroupInvitationListView.as_view(), name="workgroup_invitations"),
    path(
        "workgroup-invitations/for_user/",
        views.WorkGroupInvitationForUserListView.as_view(),
        name="workgroup_invitations_for_user",
    ),
    path(
        "workgroup-invitations/<int:pk>/",
        views.WorkGroupInvitationDetailView.as_view(),
        name="workgroup_invitation_detail",
    ),
    path(
        "workgroup-invitations/<int:pk>/accept/",
        views.WorkGroupInvitationAcceptView.as_view(),
        name="workgroup_invitation_accept",
    ),
    path(
        "workgroup-invitations/<int:pk>/decline/",
        views.WorkGroupInvitationDeclineView.as_view(),
        name="workgroup_invitation_decline",
    ),
    path("upload/new/", views.NewUploadView.as_view(), name="new_upload"),
    # TODO remove legacy upload routes after the new upload has been stable in production for one month.
    path("upload/", views.upload_archive, name="upload_archive"),
    # path("user_settings/", views.update_caiduser, name="update_caiduser"),
    path(
        "upload/contains_single_taxon/",
        views.upload_archive,
        {"contains_single_taxon": True},
        name="upload_archive_contains_single_taxon",
    ),
    path(
        "upload/contains_identities/",
        views.upload_archive,
        {"contains_identities": True, "contains_single_taxon": True},
        name="upload_archive_contains_identities",
    ),
    # Uploads
    path("uploads/", views.uploads_species, name="uploads"),
    path(
        "uploads/ready_for_identification/",
        views_uploads.uploads_ready_for_identification,
        name="uploads_ready_for_identification",
    ),
    path("uploads_identities/", views.uploads_identities, name="uploads_identities"),
    path("uploads_known_identities/", views.uploads_known_identities, name="uploads_known_identities"),
    path(
        "uploadedarchive_mediafiles/<int:uploadedarchive_id>",
        # views.uploadedarchive_mediafiles,
        views.legacy_media_files_redirect,
        name="uploadedarchive_mediafiles",
    ),
    path(
        "uploadedarchive_detail/<int:uploadedarchive_id>",
        # views.uploadedarchive_mediafiles,
        views_uploads.uploadedarchive_detail,
        name="uploadedarchive_detail",
    ),
    # path("media_files/", views.media_files, name="media_files"),
    path(
        "<int:uploadedarchive_id>/delete_upload/<str:next_page>/",
        views.delete_upload,
        name="delete_upload",
    ),
    path(
        "update_uploadedarchive/<int:uploadedarchive_id>/",
        views.update_uploadedarchive,
        name="update_uploadedarchive",
    ),
    path(
        "uploadedarchive/<int:uploadedarchive_id>/apply_filename_metadata/",
        views.apply_filename_metadata_to_uploadedarchive,
        name="apply_filename_metadata_to_uploadedarchive",
    ),
    path(
        "<int:uploadedarchive_id>/run_processing/",
        views.run_taxon_classification,
        name="run_processing",
    ),
    path(
        "<int:uploadedarchive_id>/reclassify/",
        views.start_upload_reclassification,
        name="start_reclassification",
    ),
    path(
        "<int:uploadedarchive_id>/reclassify/status/",
        views.upload_reclassification_status,
        name="reclassification_status",
    ),
    path("<int:uploadedarchive_id>/capture-times/", views.start_upload_capture_times, name="start_capture_times"),
    path(
        "<int:uploadedarchive_id>/run_taxon_classification_force_init/",
        views.run_taxon_classification,
        name="run_taxon_classification_force_init",
    ),
    path("refresh_data/", views_admin.do_admin_stuff, {"process_name": "refresh_data"}, name="refresh_data"),
    path(
        "<int:uploadedarchive_id>/export_original_media/",
        views.export_original_media,
        name="export_original_media",
    ),
    path(
        "<int:uploadedarchive_id>/reset_taxon_processing/",
        views.reset_taxon_processing,
        name="reset_taxon_processing",
    ),
    # Localities
    # TODO remove manage_localities
    # path("manage_localities/", views_locality.manage_localities, name="manage_localities"),
    # TODO turn id into pk because of generic views
    path("delete_locality/<int:locality_id>/", views_locality.delete_locality, name="delete_locality"),
    path(
        "update_locality/<int:locality_id>/",
        views_locality.update_locality,
        name="update_locality",
    ),
    path(
        "update_locality/",
        views_locality.update_locality,
        name="update_locality",  # TODO rename to locality_create
    ),
    # path("taxon/<int:taxon_id>", views.legacy_media_files_redirect, name="taxon"),
    # Media Files
    path("media_files/", views.legacy_media_files_redirect, name="media_files"),
    path("sequences/", views.sequences, name="sequences"),
    path("identification/beta-stability/", views.observations, {"beta_review": True}, name="beta_review"),
    path("library/", views.observations, name="library"),
    path("observations/", views.legacy_library_redirect, name="observations_legacy"),
    path("observations/annotate-pairs/", views_pair_review.review, name="pair_review"),
    path(
        "observations/export/beta-stability/", views_beta_stability.beta_stability_export, name="beta_stability_export"
    ),
    path("observations/export/csv", views.download_csv_for_observations_view, name="download_csv_for_observations"),
    path("observations/export/xlsx", views.download_xlsx_for_observations_view, name="download_xlsx_for_observations"),
    path(
        "media_files/apply_filename_metadata/",
        views.apply_filename_metadata_to_mediafiles,
        name="apply_filename_metadata_to_mediafiles",
    ),
    path(
        "mediafile/<int:pk>/update/",
        views_mediafile.MediaFileUpdateView.as_view(),
        name="media_file_update",
    ),
    path(
        "mediafile/<int:mediafile_id>/original/",
        views_mediafile.download_original_media,
        name="download_original_media",
    ),
    path(
        "manual_identification/",
        views_mediafile.start_manual_identification,
        name="manual_identification",
    ),
    path(
        "manual_identification/mediafile/<int:pk>/",
        views_mediafile.MediaFileManualIdentificationView.as_view(),
        name="manual_identification_mediafile",
    ),
    # path(
    #     "media_file_update/<int:media_file_id>/",
    #     views_mediafile.media_file_update,
    #     name="media_file_update",
    # ),
    path(
        "media_files/locality/<str:locality_hash>",
        views.legacy_media_files_redirect,
        name="media_files_locality",
    ),
    path(
        "representative_mediafiles/",
        views.representative_mediafiles_redirect,
        name="representative_mediafiles",
    ),
    path(
        "individual_identity_mediafiles/<int:individual_identity_id>",
        views.legacy_media_files_redirect,
        name="individual_identity_mediafiles",
    ),
    path(
        "delete_mediafile/<int:mediafile_id>/",
        views.delete_mediafile,
        name="delete_mediafile",
    ),
    path(
        "observation/<int:pk>/delete/",
        views_mediafile.delete_observation,
        name="observation_delete",
    ),
    # Tags
    path("tags/", views.tags, name="tags"),
    path("tag/<str:tag_hash>", views.legacy_media_files_redirect, name="tag"),
    # Albums became tags with the same hashes; keep old bookmarks working.
    path("albums/", RedirectView.as_view(pattern_name="caidapp:tags")),
    path("album/<str:tag_hash>", views.legacy_media_files_redirect),
    path("album/<str:tag_hash>/", views.legacy_media_files_redirect),
    path("tag_update/<str:tag_hash>/", views.tag_update, name="tag_update"),
    path("delete_tag/<str:tag_hash>/", views.delete_tag, name="delete_tag"),
    path("new_tag/", views.new_tag, name="new_tag"),
    # Identity
    path("identities/export_csv", views.export_identities_csv, name="export_identities_csv"),
    path("identities/export_xlsx", views.export_identities_xlsx, name="export_identities_xlsx"),
    path("identities/import", views.import_identities_view, name="import_identities"),
    path("observations/import", views.import_observations_view, name="import_observations"),
    path("observations/import/<int:pk>/", views.observation_import_status_view, name="observation_import_status"),
    path(
        "individual_identity_create/",
        views.individual_identity_create,
        name="individual_identity_create",
    ),
    # path(
    #     "individual_identity_update/<int:individual_identity_id>",
    #     views.individual_identity_update,
    #     name="individual_identity_update",
    # ),
    path(
        "individual_identity_update/<int:pk>",
        views.IndividualIdentityUpdateView.as_view(),
        name="individual_identity_update",
    ),
    path("individual_identity/<int:pk>/", views.individual_identity_detail, name="individual_identity_detail"),
    path(
        "individual_identity/share/<str:identity_hash>",
        views.shared_individual_identity_view,
        name="shared_individual_identity",
    ),
    path(
        "delete_individual_identity/<int:individual_identity_id>",
        views.delete_individual_identity,
        name="delete_individual_identity",
    ),
    # path(
    #     "individual_identities/",
    #     views.individual_identities,
    #     name="individual_identities",
    # ),
    path(
        "individual_identities/",
        views.IdentityListView.as_view(),
        name="individual_identities",
    ),
    path("dash_identities/", views.dash_identities, name="dash_identities"),
    path(
        "identification_information/",
        views.identification_information,
        name="identification_information",
    ),
    path("identification_progress_api/", views.identification_progress_api, name="identification_progress_api"),
    path(
        "download_init_identification_csv/",
        views.download_init_identification_csv,
        name="download_init_identification_csv",
    ),
    path(
        "download_run_identification_csv/",
        views.download_run_identification_csv,
        name="download_run_identification_csv",
    ),
    path("init_identification/", views.init_identification_view, name="init_identification"),
    path("train_identification/", views.train_identification, name="train_identification"),
    path("stop_init_identification/", views.stop_init_identification, name="stop_init_identification"),
    path(
        "run_identification/<int:uploadedarchive_id>/",
        views.run_identification_view,
        name="run_identification",
    ),
    path(
        "run_identification_on_unindentified/",
        views.run_identification_on_unidentified,
        name="run_identification_on_unidentified",
    ),
    path(
        "get_individual_identity_zoomed/<int:foridentification_id>/<int:reid_suggestion_id>",
        views.get_individual_identity_zoomed,
        name="get_individual_identity_zoomed",
    ),
    path(
        "get_individual_identity_zoomed_by_identity/<int:foridentification_id>/<int:identity_id>",
        views.get_individual_identity_zoomed_by_identity,
        name="get_individual_identity_zoomed_by_identity",
    ),
    path(
        "get_individual_identity_zoomed_paired_points/<int:foridentification_id>/<int:reid_suggestion_id>",
        views.get_individual_identity_zoomed_paired_points,
        name="get_individual_identity_zoomed_paired_points",
    ),
    path(
        "get_individual_identity/",
        views.get_individual_identity_from_foridentification,
        name="get_individual_identity",
    ),
    path(
        "get_individual_identity/<int:foridentification_id>",
        views.get_individual_identity_from_foridentification,
        name="get_individual_identity",
    ),
    path(
        "get_individual_identity/media_file/<int:media_file_id>",
        views.get_individual_identity_from_foridentification,
        name="get_individual_identity_by_media_file",
    ),
    path(
        "remove_foridentification/<int:foridentification_id>",
        views.remove_foridentification,
        name="remove_foridentification",
    ),
    path(
        "set_individual_identity/" + "<int:mediafiles_for_identification_id>/<int:individual_identity_id>",
        views.set_individual_identity,
        name="set_individual_identity",
    ),
    path(
        "not_identified_mediafiles/",
        views.not_identified_mediafiles,
        name="not_identified_mediafiles",
    ),
    path("show_log/", views.show_log, name="show_log"),
    path("show_taxons/", views.show_taxons, name="show_taxons"),
    # path(
    #     "workgroup_update/<str:workgroup_hash>/",
    #     views.workgroup_update,
    #     name="workgroup_update",
    # ),
    path(
        "missing_taxon_annotation",
        views_mediafile.start_missing_taxon_annotation,
        name="missing_taxon_annotation",
    ),
    path(
        "missing_taxon_annotation/uploaded_archive/<int:uploaded_archive_id>",
        views_mediafile.start_missing_taxon_annotation,
        name="missing_taxon_annotation_in_uploadedarchive",
    ),
    path(
        "missing_taxon_annotation_for_mediafile/mediafile/<int:pk>",
        # views_mediafile.missing_taxon_annotation_for_mediafile,
        views_mediafile.MediaFileGetMissingTaxonView.as_view(),
        name="missing_taxon_annotation_for_mediafile",
    ),
    # path(
    #     "missing_taxon_annotation_for_mf/mediafile/<int:mediafile_id>/uploaded_archive/<int:uploaded_archive_id>",
    #     views_mediafile.missing_taxon_annotation_for_mediafile,
    #     name="missing_taxon_annotation_for_mediafile_in_uploadedarchive",
    # ),
    path("sample_data/", views.sample_data, name="sample_data"),
    path(
        "download_csv_for_mediafiles/",
        views.download_csv_for_mediafiles_view,
        name="download_csv_for_mediafiles",
    ),
    path(
        "download_zip_for_mediafiles/",
        views.download_zip_for_mediafiles_view,
        name="download_zip_for_mediafiles",
    ),
    path(
        "download_zip_for_mediafiles/<int:uploadedarchive_id>/",
        views.download_zip_for_mediafiles_view,
        name="download_zip_for_mediafiles",
    ),
    path(
        "download_xlsx_for_mediafiles/",
        views.download_xlsx_for_mediafiles_view,
        name="download_xlsx_for_mediafiles",
    ),
    path("download_sequences/", views.download_sequences_view, name="download_sequences"),
    path(
        "download_csv_for_sequences/",
        views.download_csv_for_sequences_view,
        name="download_csv_for_sequences",
    ),
    path(
        "download_xlsx_for_sequences/",
        views.download_xlsx_for_sequences_view,
        name="download_xlsx_for_sequences",
    ),
    path(
        "download_zip_for_sequences/",
        views.download_zip_for_sequences_view,
        name="download_zip_for_sequences",
    ),
    path("prepare_observation_download/", views.prepare_observation_download, name="prepare_observation_download"),
    path("download_observations/", views.download_observations_view, name="download_observations"),
    path(
        "download_csv_for_observations_selection/",
        views.download_csv_for_observations_selection_view,
        name="download_csv_for_observations_selection",
    ),
    path(
        "download_xlsx_for_observations_selection/",
        views.download_xlsx_for_observations_selection_view,
        name="download_xlsx_for_observations_selection",
    ),
    path(
        "download_zip_for_observations/",
        views.download_zip_for_observations_view,
        name="download_zip_for_observations",
    ),
    path(
        "download_uploadedarchive_csv/<int:uploadedarchive_id>",
        views.download_csv_for_mediafiles_view,
        name="download_uploadedarchive_csv",
    ),
    path(
        "download_uploadedarchive_xlsx/<int:uploadedarchive_id>",
        views.download_xlsx_for_mediafiles_view,
        name="download_uploadedarchive_xlsx",
    ),
    path(
        "download_xlsx_for_mediafiles_NDOP/",
        views.download_xlsx_for_mediafiles_view_NDOP,
        name="download_xlsx_for_mediafiles_NDOP",
    ),
    path("check_zip_status/<str:task_id>/", views.check_zip_status_view, name="check_zip_status"),
    path("mediafiles_stats/", views.mediafiles_stats_view, name="mediafiles_stats"),
    path(
        "change_mediafiles_datetime",
        views.change_mediafiles_datetime,
        name="change_mediafiles_datetime",
    ),
    path(
        "select_taxon_for_identification/<int:uploadedarchive_id>/",
        views.select_taxon_for_identification,
        name="select_taxon_for_identification",
    ),
    # path("localities/", views_locality.localities_view, name="localities"),
    path("localities/", views_locality.LocalityListView.as_view(), name="localities"),
    path("localities/export/", views_locality.export_localities_view, name="export_localities"),
    path(
        "localities/export_xls/",
        views_locality.export_localities_view_xls,
        name="export_localities_xls",
    ),
    path("localities/import/", views_locality.import_localities_view, name="import_localities"),
    path(
        "localities/checks/<str:locality_hash>/",
        views_locality.uploads_of_locality,
        name="uploads_of_locality",
    ),
    path(
        "localities/download_records_csv/<str:locality_hash>/",
        views_locality.download_records_from_locality_csv_view,
        name="download_records_from_locality_csv",
    ),
    path(
        "localities/download_records_xls/<str:locality_hash>/",
        views_locality.download_records_from_locality_xls_view,
        name="download_records_from_locality_xls",
    ),
    path(
        "uploaded_archives/set_sort_by/<str:sort_by>/",
        views.set_sort_uploaded_archives_by,
        name="set_sort_uploaded_archives_by",
    ),
    path(
        "uploaded_archives/set_item_number/<int:item_number>/",
        views.set_item_number_uploaded_archives,
        name="set_item_number_uploaded_archives",
    ),
    path(
        "set_item_number/<str:name_plural>/<int:item_number>/",
        views_general.set_item_number_anything,
        name="set_item_number_anything",
    ),
    path(
        "set_sort_by/<str:name_plural>/<str:sort_by>/",
        views_general.set_sort_anything_by,
        name="set_sort_anything_by",
    ),
    # path(
    #     "identities/set_sort_by/<str:sort_by>/",
    #     views.set_sort_uploaded_archives_by,
    #     name="set_sort_uploaded_archives_by",
    # ),
    path("stream_video/<int:mediafile_id>/", views_mediafile.stream_video, name="stream_video"),
    path(
        "mediafiles/verify_taxa/mediafile/<int:pk>/",
        views_mediafile.MediaFileGetMissingTaxonView.as_view(),
        name="verify_taxon_mediafile",
    ),
    path("mediafiles/verify_taxa/", views_mediafile.verify_taxa_view, name="verify_taxa"),
    path(
        "mediafiles/verify_taxa/uploaded_archive/<int:uploaded_archive_id>",
        views_mediafile.verify_taxa_view,
        name="verify_taxa",
    ),
    path(
        "mediafiles/taxons_on_page_are_overviewed/",
        views_mediafile.taxons_on_page_are_verified,
        name="taxons_on_page_are_overviewed",
    ),
    path(
        "mediafiles/set_mediafiles_order_by/<str:order_by>/",
        views_mediafile.set_mediafiles_order_by,
        name="set_mediafiles_order_by",
    ),
    path(
        "mediafiles/set_mediafiles_records_per_page/<int:records_per_page>/",
        views_mediafile.set_mediafiles_records_per_page,
        name="set_mediafiles_records_per_page",
    ),
    path("impersonate/", views.impersonate_user, name="impersonate_user"),
    path("stop-impersonation/", views.stop_impersonation, name="stop_impersonation"),
    path("switch_private_mode/", views.switch_private_mode, name="switch_private_mode"),
    path("update_taxon/<int:taxon_id>/", views.update_taxon, name="update_taxon"),
    path("add_taxon/", views.update_taxon, name="add_taxon"),
    path(
        "confirm_prediction/<int:mediafile_id>",
        views_mediafile.confirm_prediction,
        name="confirm_prediction",
    ),
    path("taxon_processing", views_uploads.taxon_processing, name="taxon_processing"),
    path("check_dates/", views_uploads.camera_trap_check_dates_view, name="check_dates"),
    path(
        "check_dates/<int:year>/",
        views_uploads.camera_trap_check_dates_view,
        name="check_dates_with_year",
    ),
    path("check_date/<str:date>/", views_uploads.camera_trap_check_date_view, name="check_date"),
    path("check_date/", views_uploads.camera_trap_check_date_view, name="check_date_empty"),
    # urls.py
    path(
        "users_stats/",
        views_admin.installation_admin_required(views.ImageUploadGraphView.as_view()),
        name="users_stats",
    ),
    # path("select_reid_model/", views.select_reid_model, name="select_reid_model"),
    path(
        "merge_identities/<int:individual_identity_from_id>/<int:individual_identity_to_id>/",
        views.MergeIdentitiesWithPreview.as_view(),
        name="merge_identities",
    ),
    path(
        "merge_identities_no_preview/<int:individual_identity_from_id>/<int:individual_identity_to_id>/",
        views.MergeIdentitiesNoPreview.as_view(),
        name="merge_identities_no_preview",
    ),
    path(
        "merge_identities/<int:individual_identity1_id>/",
        views.select_second_id_for_identification_merge,
        name="merge_identities",
    ),
    path(
        "suggest_merge_identities/",
        views.suggest_merge_identities_view,
        name="suggest_merge_identities",
    ),
    path(
        "refresh_merge_identities_suggestions/",
        views.refresh_identities_suggestions_view,
        name="refresh_merge_identities_suggestions",
    ),
    path(
        "merge_identity_suggestions_status/",
        views.merge_identity_suggestions_status,
        name="merge_identity_suggestions_status",
    ),
    path(
        "start_merge_identity_suggestions/",
        views.start_merge_identity_suggestions,
        name="start_merge_identity_suggestions",
    ),
    path(
        "cancel_merge_identity_suggestions/",
        views.cancel_merge_identity_suggestions,
        name="cancel_merge_identity_suggestions",
    ),
    path(
        "exclude_merge_identity_suggestion/",
        views.exclude_merge_identity_suggestion,
        name="exclude_merge_identity_suggestion",
    ),
    path(
        "clear_identity_suggestions/",
        views.clear_identity_suggestions_view,
        name="clear_identity_suggestions",
    ),
    path(
        "identification_outliers/run/",
        views.run_identification_outlier_detection_view,
        name="run_identification_outlier_detection",
    ),
    path(
        "identification_outliers/",
        views.identification_outlier_suggestions_view,
        name="identification_outlier_suggestions",
    ),
    path(
        "identification_outliers/<int:result_id>/",
        views.identification_outlier_suggestions_view,
        name="identification_outlier_suggestions_result",
    ),
    path(
        "identification_outliers/accept/",
        views.accept_identification_outlier_suggestion_view,
        name="accept_identification_outlier_suggestion",
    ),
    path("similar_identity_pairs/run/", views.run_similar_identity_pairs_view, name="run_similar_identity_pairs"),
    path("similar_identity_pairs/", views.similar_identity_pairs_view, name="similar_identity_pairs"),
    path(
        "similar_identity_pairs/<int:result_id>/exclude/",
        views.exclude_similar_identity_pairs_view,
        name="exclude_similar_identity_pairs",
    ),
    path(
        "similar_identity_pairs/<int:result_id>/merge/",
        views.merge_similar_identity_pairs_view,
        name="merge_similar_identity_pairs",
    ),
    path(
        "similar_identity_pairs/<int:result_id>/",
        views.similar_identity_pairs_view,
        name="similar_identity_pairs_result",
    ),
    path(
        "similar_identity_pairs/<int:result_id>/download/<str:kind>/",
        views.download_similar_identity_pairs_csv,
        name="download_similar_identity_pairs_csv",
    ),
    path(
        "update_uploaded_archive_with_spreadsheet/<int:uploaded_archive_id>/",
        views.UpdateUploadedArchiveBySpreadsheetFile.as_view(),
        name="update_uploaded_archive_with_spreadsheet",
    ),
    path("pygwalker_mediafiles/", views.MyPygWalkerView.as_view(), name="pygwalker_mediafiles"),
    path(
        "pygwalker_localities/",
        views.PygWalkerLocalitiesView.as_view(),
        name="pygwalker_localities",
    ),
    # path("generic/locality/", ListView.as_view(model=models.Locality), name="generic_localities"),
    # path("generic/locality/", views_locality.LocalityListView.as_view(), name="generic_locality_list"),
    # path(
    #     "generic/locality/<int:pk>/",
    #     DetailView.as_view(model=models.Locality, template_name="caidapp/generic_detail.html"),
    #     name="generic_locality_detail",
    # ),
    path(
        "suggest_merge_localities/",
        views_locality.suggest_merge_localities_view,
        name="suggest_merge_localities",
    ),
    path(
        "refresh_merge_localities_suggestions/",
        views_locality.refresh_merge_localities_suggestions,
        name="refresh_merge_localities_suggestions",
    ),
    path(
        "merge_localities/<int:locality_from_id>/<int:locality_to_id>/",
        views_locality.merge_localities_view,
        name="merge_localities",
    ),
    path(
        "merge_selected_identities/",
        views.merge_selected_identities_view,
        name="merge_selected_identities",
    ),
    path("do_admin_stuff/<str:process_name>/", views_admin.do_admin_stuff, name="do_admin_stuff"),
    path(
        "show_identity_code_suggestions",
        views.show_identity_code_suggestions,
        name="show_identity_code_suggestions",
    ),
    path(
        "identity_code_suggestions_status/",
        views.identity_code_suggestions_status,
        name="identity_code_suggestions_status",
    ),
    path(
        "start_identity_code_suggestions/",
        views.start_identity_code_suggestions,
        name="start_identity_code_suggestions",
    ),
    path(
        "cancel_identity_code_suggestions/",
        views.cancel_identity_code_suggestions,
        name="cancel_identity_code_suggestions",
    ),
    path(
        "apply_identity_code_suggestion/<int:identity_id>/",
        views.apply_identity_code_suggestion,
        name="apply_identity_code_suggestion",
    ),
    path(
        "apply_selected_identity_code_suggestions/",
        views.apply_selected_identity_code_suggestions,
        name="apply_selected_identity_code_suggestions",
    ),
    # path("uploads_status_api/<bool:species>/", views.uploads_status_api, name="uploads_status_api"),
    path("uploads_status_api/<str:group>/", views.uploads_status_api, name="uploads_status_api"),
    path("sentry-debug/", trigger_error),
    path("home/checklist/", views.checklist_visibility, name="checklist_visibility"),
    path("home/", views.home_view, name="home"),
    path("wellcome/", views.WellcomeView.as_view(), name="wellcome"),
    path("pre_identify/", views.pre_identify_view, name="pre_identify"),
    path(
        "assign_unidentified_to_identification/",
        views_admin.do_admin_stuff,
        {"process_name": "assign_unidentified"},
        name="assign_unidentified_to_identification",
    ),
    path(
        "ajax/identity-card/<int:foridentification_id>/<int:identity_id>/",
        views.get_individual_identity_remaining_card_content,
        name="ajax_identity_card",
    ),
    path(
        "mediafile/<int:mediafile_id>/toggle-representative/",
        views.toggle_identity_representative,
        name="toggle_identity_representative",
    ),
    path("workgroups/<int:pk>/update/", views.WorkgroupUpdateView.as_view(), name="workgroup-update"),
    path("workgroups/email-import/", views_email_import.email_import_settings, name="email_import_settings"),
    path("workgroups/automation-rules/", views_automation_rules.automation_rule_list, name="automation_rules"),
    path(
        "workgroups/automation-rules/new/", views_automation_rules.automation_rule_edit, name="automation_rule_create"
    ),
    path(
        "workgroups/automation-rules/<int:rule_id>/",
        views_automation_rules.automation_rule_edit,
        name="automation_rule_edit",
    ),
    path(
        "workgroups/automation-rules/<int:rule_id>/test/",
        views_automation_rules.automation_rule_test,
        name="automation_rule_test",
    ),
    # notifications
    path("notifications/create/", views.NotificationCreateView.as_view(), name="notification-create"),
    path("notifications/", views.NotificationListView.as_view(), name="notifications"),
    path(
        "notifications/mark-all-as-read/",
        views.mark_all_notifications_as_read,
        name="notifications-mark-all-as-read",
    ),
    path(
        "notifications/<int:pk>/",
        views.NotificationDetailView.as_view(),
        name="notification-detail",
    ),
    path(
        "notifications/<int:pk>/update/",
        views.NotificationUpdateView.as_view(),
        name="notification-update",
    ),
    path(
        "notifications/<int:pk>/delete/",
        views.remove_notification,
        name="notification-delete",
    ),
]

# if settings.DEBUG:
