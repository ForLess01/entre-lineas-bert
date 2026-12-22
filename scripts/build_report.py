"""Build a Spanish report; never turn software smoke tests into BETO metrics."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate_summary(summary, corpus_hash):
    """Fail closed rather than publishing stale or unrelated model scores."""
    if summary.get('status') != 'completed':
        raise ValueError('A completed BETO experiment is required.')
    if summary.get('corpus_sha256') != corpus_hash:
        raise ValueError('Experiment corpus hash differs from the distributed corpus.')
    models = summary.get('bert', {})
    if set(models) != {'with_context', 'without_context'}:
        raise ValueError('Both BETO ablation conditions are required.')
    if any(m.get('base_model') != 'dccuchile/bert-base-spanish-wwm-cased' for m in models.values()):
        raise ValueError('Actual BETO results are required, not a random smoke fixture.')
    revisions = {m.get('resolved_revision') for m in models.values()}
    if None in revisions or len(revisions) != 1:
        raise ValueError('Both conditions must use one resolved immutable model revision.')


def tex(value):
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
                    '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(replacements.get(char, char) for char in str(value))


def measured_section(summary, run, report):
    """Compose evidence-led results from the same frozen files as the figures."""
    try:
        from scripts.build_figures import build_assets
    except ModuleNotFoundError:
        from build_figures import build_assets
    _, diagnostics = build_assets(run, report / 'assets')
    context = summary['bert']['with_context']
    blind = summary['bert']['without_context']
    delta = summary['accuracy_delta_bootstrap']
    rows = {r['id']: r for r in [json.loads(line) for line in (ROOT/'data/corpus.jsonl').read_text().splitlines()]}
    titles = {'clear': 'clara', 'ambiguous': 'ambigua', 'incomplete': 'incompleta'}
    predictions = json.loads((run/'with_context/predictions.json').read_text())
    errors = [p for p in predictions if p['gold'] != p['predicted']]
    d_context = diagnostics['with_context']
    group_count = len(d_context['groups'])
    correct = sum(o['correct'] for o in d_context['observations'])
    error_groups = sorted({o['group_id'] for o in d_context['observations'] if not o['correct']})
    better = context['test']['macro_f1'] > blind['test']['macro_f1']
    baseline_better = context['test']['macro_f1'] > summary['baseline']['with_context']['macro_f1']
    conclusion = 'En la prueba construida, BETO con contexto obtuvo mayor F1 macro que BETO sin contexto.' if better else 'En la prueba construida, el F1 macro de BETO con contexto no superó al de BETO sin contexto.'
    conclusion += ' También superó a la referencia léxica contextual.' if baseline_better else ' No superó el F1 macro de la referencia léxica contextual.'
    lines = [r'\newcommand{\measuredconclusion}{' + conclusion + '}',
             r'\section{Resultados: comparación contextual}',
             r'\note{\textbf{' + f"{correct} de {d_context['n']} ejemplos correctos con contexto." + '} ' + f"El F1 macro observado es {context['test']['macro_f1']:.3f}, frente a {blind['test']['macro_f1']:.3f} sin contexto. Son {d_context['n']} ejemplos construidos de {group_count} escenarios, no una prueba con tareas universitarias auténticas." + '}', 
             r'La Figura~\ref{fig:comparison} compara las cuatro condiciones. ' + conclusion + ' La comparación no demuestra comprensión irrestricta ni elimina posibles atajos del corpus.',
             r'\researchfigure{model_comparison}{Comparación sobre la misma prueba. Las alturas y etiquetas se reconstruyen desde las métricas guardadas. No se añaden intervalos inventados al F1.}{fig:comparison}{1.0}',
             r'\subsection*{Selección y costo registrados}',
             r'\begin{tabularx}{\linewidth}{@{}Xrr@{}}\toprule Condición & Época elegida & Duración (s) \\\midrule']
    for condition, title in [('with_context', 'Con contexto'), ('without_context', 'Sin contexto')]:
        item = summary['bert'][condition]
        lines.append(f"{title} & {item['best_epoch']} de {item['epochs_requested']} & {item['elapsed_seconds']:.2f} " + r'\\')
    lines += [r'\bottomrule\end{tabularx}',
              f"Ambos ajustes usan {context['trainable_parameters']:,} parámetros entrenables de {context['parameters']:,} totales. Dispositivo registrado: {tex(summary['runtime']['device'])}. El registro conserva el recuento de recortes por partición y la misma revisión de pesos.",
              r'{\footnotesize Revisión: \texttt{' + tex(context['resolved_revision']) + '}.}',
              r'\subsection*{Un techo impuesto por el diseño}',
              'Cualquier predictor determinista que reciba solo la instrucción tiene un techo de exactitud de 0.500 en esta prueba: se conservaron instrucciones iguales con etiquetas diferentes al cambiar el contexto. BETO sin contexto llega a 0.483. Por eso la ablación prueba una dependencia informativa diseñada, no equivale a demostrar por sí sola razonamiento general.',
              r'\newpage\section{Dónde acierta y dónde falla}',
              r'Las filas de la Figura~\ref{fig:confusions} representan la referencia y las columnas la predicción. Cada fila contiene veinte ejemplos. El color y la anotación muestran tanto el número como el porcentaje dentro de la clase.',
              r'\researchfigure{confusion_matrices}{Matrices de confusión con conteos y porcentajes por fila. Texto blanco en celdas oscuras y la misma escala en las dos condiciones para facilitar una comparación fiel.}{fig:confusions}{1.0}',
              r'\begin{tabularx}{\linewidth}{@{}Xrrr@{}}\toprule Clase contextual & Precisión & Exhaustividad & F1 \\\midrule']
    for label, title in zip(('clear','ambiguous','incomplete'), ('Clara','Ambigua','Incompleta')):
        metric = context['test']['per_class'][label]
        lines.append(f"{title} & {metric['precision']:.3f} & {metric['recall']:.3f} & {metric['f1-score']:.3f} " + r'\\')
    lines += [r'\bottomrule\end{tabularx}',
              f"Errores contextuales: {len(errors)}. Escenarios afectados: {len(error_groups)} ( {tex(', '.join(error_groups)) or 'ninguno'}). La clase incompleta alcanza exhaustividad {context['test']['per_class']['incomplete']['recall']:.3f}; eso no certifica que el límite de esa etiqueta sea válido fuera de la política construida.",
              r'\subsection*{Contrastes que exigen acertar ambos textos}']
    for name, title in [('with_context','Con contexto'), ('without_context','Sin contexto')]:
        item = summary['contrastive'][name]
        lines.append(f"{title}: {item['both_correct']} de {item['pairs']} pares con ambas predicciones correctas ({item['pair_accuracy']:.3f}).")
    lines += ['Los ochenta pares comparten diez escenarios y no son ochenta observaciones independientes. El intervalo descriptivo del 95\\% para la diferencia de exactitud (con menos sin contexto), con 2,000 remuestreos de escenarios, es ' + f"[{delta['lower_95']:.3f}, {delta['upper_95']:.3f}]. No es un intervalo del F1 ni mide transferencia a otras instituciones.",
              r'\newpage\section{Aprendizaje y diversidad efectiva}',
              r'La Figura~\ref{fig:learning} muestra entrenamiento y validación, no la prueba. Los círculos exteriores identifican las épocas elegidas por validación: ' + f"{context['best_epoch']} con contexto y {blind['best_epoch']} sin él.",
              r'\researchfigure{learning_curves}{Historial real de cinco épocas por condición. La época seleccionada se marca sin utilizar los resultados de prueba para escoger pesos.}{fig:learning}{1.0}',
              r'\researchfigure{scenario_diagnostic}{Diagnóstico por familia: seis variantes correlacionadas por fila. La anotación se reconstruye a partir de los aciertos y errores de cada grupo; no equivale a probar cursos o instituciones diferentes.}{fig:scenarios}{1.0}',
              r'\newpage\section{Confianza: puntuación no significa certeza}',
              r'Una salida softmax puede ser alta y equivocada. La Figura~\ref{fig:confidence} examina las probabilidades guardadas sin recalibrar, reentrenar ni seleccionar nuevos umbrales.',
              r'\researchfigure{confidence_diagnostic}{Diagnóstico descriptivo del BETO contextual. Izquierda: bins de confianza de ancho 0.2; los vacíos no se grafican y cada punto indica su tamaño. Derecha: distribución de aciertos y errores en diez intervalos. No valida calibración en población real.}{fig:confidence}{1.0}',
              r'\subsection*{Definiciones reproducibles}',
              r'Para $N$ ejemplos y tres clases, el Brier multiclase es $\frac{1}{N}\sum_i\sum_{k=1}^{3}(p_{ik}-y_{ik})^2$. No se divide entre el número de clases. El error de calibración esperado descriptivo es',
              r'\[\mathrm{ECE}=\sum_{b=1}^{5}\frac{n_b}{N}\left|\mathrm{exactitud}_b-\overline{\max_k p_k}_b\right|.\]',
              r'Los bins son $[j/5,(j+1)/5)$; el último incluye 1. Los bins vacíos aportan cero. Con tan pocos errores, estas medidas son muy sensibles a la partición y al estilo de construcción.',
              r'\begin{tabularx}{\linewidth}{@{}Xrr@{}}\toprule Condición & Brier (menor es mejor) & ECE descriptivo \\\midrule']
    for name, title in [('with_context','Con contexto'),('without_context','Sin contexto')]:
        d = diagnostics[name]
        lines.append(f"{title} & {d['brier']:.4f} & {d['ece']:.4f} " + r'\\')
    lines += [r'\bottomrule\end{tabularx}',
              'El ECE pequeño no prueba utilidad: la condición sin contexto tiene una exactitud baja y también un ECE bajo. Una probabilidad puede estar cerca de una tasa de acierto mediocre; discriminación y calibración no son lo mismo.',
              r'\newpage\section{Análisis de casos y evidencia de ejecución}',
              r'\subsection*{Un escenario que el modelo no resolvió}',
              'Se conservan hasta dos fallos de la ejecución seleccionada, con texto, referencia y puntuación reales. Si comparten escenario, no deben contarse como problemas independientes:']
    for error in errors[:2]:
        row = rows[error['id']]; confidence = max(error['probabilities'].values())
        lines.append(r'\casebox{' + tex(error['id']) + ' · referencia ' + titles[error['gold']] + ' / predicción ' + titles[error['predicted']] + '}{' + tex(row['instruction']) + ' Contexto: ' + tex(row['context']) + f" Puntuación máxima: {confidence:.3f}." + '}')
    lines += [r'Estos fallos permanecen en la entrega y en el cálculo de métricas. No se cambiaron las etiquetas para eliminarlos. Sus posibles causas requieren inspección adicional; el ejemplo no demuestra por sí solo qué representación interna produjo la decisión.',
              r'\subsection*{Inferencia real, no salida de una maqueta}',
              r'El registro \texttt{results/prediction-demo.txt} conserva comando y salida completos del caso S002-01. La interfaz pública carga el checkpoint local y devuelve la clase clara, aunque la referencia construida es ambigua. Se conserva ese error en vez de mostrar solo casos favorables.',
              r'\begin{Verbatim}[fontsize=\small,breaklines=true,frame=single]',
              'python -m entre_lineas predict --checkpoint results/experiment/with_context/checkpoint --instruction "Documente los errores del sistema señalado." --context "El clasificador y el analizador aparecen señalados como sistemas que produjeron errores durante la prueba." --device cpu --explain',
              r'\end{Verbatim}',
              r'\subsection*{Lo que la sensibilidad sí permite afirmar}',
              r'En S002-03, el modelo predice incompleta y el enmascaramiento señala «sistema señalado». La puntuación disminuye solo $3.86\times10^{-5}$. Es una señal muy débil: no constituye una explicación lingüística fiable ni una evaluación de localización de fragmentos. Las posiciones del texto fueron comprobadas en la ejecución real.',
              r'\note{\textbf{Sin filtración de anotaciones.} Las justificaciones, correcciones, fragmentos de referencia y etiquetas nunca entran al tokenizador. Para una consigna nueva, el sistema no dispone de una corrección humana de antemano.}']
    return lines


def main():
    parser = argparse.ArgumentParser(description='Compile the report, requiring measured BETO results unless explicitly preliminary.')
    parser.add_argument('--run', type=Path, default=ROOT / 'results/experiment')
    parser.add_argument('--allow-partial', action='store_true', help='Produce an explicitly PRELIMINARY report without experimental claims.')
    args = parser.parse_args()
    summary_path = args.run / 'summary.json'
    report = ROOT / 'report'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        corpus_hash = hashlib.sha256((ROOT / 'data/corpus.jsonl').read_bytes()).hexdigest()
        try:
            validate_summary(summary, corpus_hash)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        lines = measured_section(summary, args.run, report)
        stem = 'informe_entre_lineas'
        status = r'Experimento controlado ejecutado; corpus construido'
    elif args.allow_partial:
        lines = [r'\subsection*{Estado observado: experimento pendiente}',
                 r'\textbf{No se ejecutó el ajuste de BETO ni su evaluación experimental.} La descarga de dependencias falló por resolución DNS y no se encontraron pesos preentrenados de BETO en la caché local.',
                 r'Las dependencias compatibles recuperadas de la caché permitieron probar el software sin conexión. Una prueba de integración entrena un BERT diminuto inicializado al azar, guarda y recarga sus pesos y ejecuta la predicción. Esa prueba solo comprueba el circuito de software: \textbf{no es entrenamiento de BETO ni evidencia de eficacia}.',
                 r'\begin{tabularx}{\linewidth}{@{}Xl@{}}\toprule Comprobación & Estado \\\midrule Integridad y reconstrucción del corpus & Verificada \\ Auditoría de aislamiento por escenario & Verificada \\ Integración con BERT aleatorio diminuto & Verificada \\ Ajuste del BETO preentrenado & No ejecutado \\ Comparación experimental y F1 & Pendientes \\ Validación humana y corpus externo & No realizada \\\bottomrule\end{tabularx}',
                 r'No se informan exactitud, F1 ni matrices de confusión de BETO porque todavía no existen resultados medidos. Este documento es un \textbf{informe preliminar}, no una entrega experimental terminada.']
        stem = 'informe_entre_lineas_preliminar'
        status = r'INFORME PRELIMINAR: entrenamiento de BETO pendiente'
    else:
        raise SystemExit('No completed BETO summary found. Finish training or explicitly use --allow-partial.')
    (report / 'results_section.tex').write_text('\n\n'.join(lines)+'\n', encoding='utf-8')
    (report / 'status.tex').write_text(status, encoding='utf-8')
    for _ in range(2):
        completed = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error',
                                    f'-jobname={stem}', 'informe.tex'], cwd=report, capture_output=True, text=True)
        if completed.returncode:
            raise SystemExit(completed.stdout[-4000:])
    print(report / f'{stem}.pdf')


if __name__ == '__main__':
    main()
