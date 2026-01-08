from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
from .utils import train_spam_model, generate_iris_plot
from .utils import train_spam_model, generate_notebook_plots 

@csrf_exempt
def api_train(request):
    if request.method == 'POST':
        try:
            body = json.loads(request.body)
            n_samples = int(body.get('n_samples', 100))
            
            # 1. Entrenar modelo de SPAM (lógica de negocio)
            results = train_spam_model(n_samples)
            
            if "error" in results:
                return JsonResponse(results, status=404)

            # 2. Generar las gráficas visuales del Notebook (Iris)
            plots = generate_notebook_plots()

            return JsonResponse({
                "success": True,
                "metrics": results["metrics"],
                "plots": plots # Enviamos el diccionario completo
            })

        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
            
    return JsonResponse({'error': 'Método no permitido'}, status=405)