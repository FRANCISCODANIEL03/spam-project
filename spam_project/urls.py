from django.urls import path
from detector.views import api_train
from django.views.generic import TemplateView

urlpatterns = [
    # Ruta para obtener los datos JSON
    path('api/train/', api_train, name='api_train'),
    
    # Ruta para ver la página
    path('', TemplateView.as_view(template_name='index.html')),
]