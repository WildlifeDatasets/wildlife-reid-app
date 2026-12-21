"""
URL configuration for CarnivoreIDApp project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/4.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""

from caidapp import operations_admin, original_media_admin, views
from caidapp.media_access import protected_media
from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

admin.site.index_template = "admin/operations_index.html"

urlpatterns = [
    path("admin/operations/", admin.site.admin_view(operations_admin.dashboard), name="operations_dashboard"),
    path("admin/operations/data/", admin.site.admin_view(operations_admin.data), name="operations_data"),
    path("admin/original-media/", admin.site.admin_view(original_media_admin.dashboard), name="original_media_admin"),
    path("admin/", admin.site.urls),
    path("caidapp/", include("caidapp.urls")),
    path("accounts/", include("allauth.urls")),  # <--
    # path("accounts/", include("allauth.socialaccount.urls")),  # <--
    path("", views.landing, name="landing"),
]

if settings.DEBUG_TOOLBAR:

    # urlpatterns = [
    #     *urlpatterns,
    # ] + debug_toolbar.debug_toolbar_urls()
    urlpatterns = [
        # path("__debug__/", include(debug_toolbar.urls)),
        path("__debug__/", include("debug_toolbar.urls")),
    ] + urlpatterns
    print(f"{urlpatterns=}")

urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
urlpatterns += [
    path(f"{settings.MEDIA_URL.strip('/')}/<path:path>", protected_media, name="protected_media"),
]
