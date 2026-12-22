"""Recompute diagnostics and generate editable, provenance-bound research figures.

No inference, label construction, training or checkpoint mutation occurs here.
"""
import argparse
import hashlib
import json
import math
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('clear', 'ambiguous', 'incomplete')
TITLES = ('Clara', 'Ambigua', 'Incompleta')
INK, TEAL, AMBER, MUTED, PALE = '#193544', '#087F83', '#9A581B', '#617482', '#EDF4F5'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute_diagnostics(rows, predictions, bins=5):
    """Brier = mean(sum_k (p_k-y_k)^2); ECE uses fixed confidence bins.

    Bins are [j/B,(j+1)/B), except the final bin includes 1. The chosen
    class is argmax; missing bins contribute zero and are shown as empty.
    """
    if not isinstance(bins, int) or bins < 1:
        raise ValueError('positive integer bin count required')
    test = {r['id']: r for r in rows if r.get('split') == 'test'}
    if not test or len(predictions) != len(test) or {p['id'] for p in predictions} != set(test):
        raise ValueError('prediction IDs must match the complete test partition')
    matrix = [[0] * 3 for _ in LABELS]
    grouped, observations = defaultdict(list), []
    bin_rows = [[] for _ in range(bins)]
    brier = 0.0
    for prediction in predictions:
        row = test[prediction['id']]
        if prediction['gold'] != row['label'] or prediction['group_id'] != row['group_id']:
            raise ValueError('prediction reference/group differs from corpus')
        p = [prediction['probabilities'][label] for label in LABELS]
        if not all(isinstance(x, (float, int)) and math.isfinite(x) and 0 <= x <= 1 for x in p) or abs(sum(p) - 1) > 1e-5:
            raise ValueError('invalid probability vector')
        gold, chosen = LABELS.index(row['label']), max(range(3), key=lambda i: p[i])
        if prediction['predicted'] != LABELS[chosen]:
            raise ValueError('prediction label is not probability argmax')
        matrix[gold][chosen] += 1
        correct, confidence = int(gold == chosen), p[chosen]
        grouped[row['group_id']].append(correct)
        observation = dict(id=row['id'], group_id=row['group_id'], gold=row['label'], predicted=prediction['predicted'], confidence=confidence, correct=correct)
        observations.append(observation)
        bin_rows[min(int(confidence * bins), bins - 1)].append(observation)
        brier += sum((prob - int(i == gold)) ** 2 for i, prob in enumerate(p))
    f1 = []
    for k in range(3):
        tp = matrix[k][k]
        denominator = sum(matrix[k]) + sum(row[k] for row in matrix)
        f1.append(2 * tp / denominator if denominator else 0)
    reliability, ece = [], 0.0
    for j, related in enumerate(bin_rows):
        n = len(related)
        confidence = sum(r['confidence'] for r in related) / n if n else None
        accuracy = sum(r['correct'] for r in related) / n if n else None
        if n:
            ece += n / len(predictions) * abs(accuracy - confidence)
        reliability.append(dict(low=j / bins, high=(j + 1) / bins, n=n, confidence=confidence, accuracy=accuracy))
    return dict(n=len(predictions), accuracy=sum(matrix[i][i] for i in range(3)) / len(predictions),
                macro_f1=sum(f1) / 3, confusion_matrix=matrix, brier=brier / len(predictions), ece=ece,
                bin_count=bins, bins=reliability, observations=observations,
                groups=[dict(id=group, n=len(values), correct=sum(values), accuracy=sum(values) / len(values)) for group, values in sorted(grouped.items())])


def configure_style():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager
    font = ROOT / 'report/fonts/Montserrat-Regular.otf'
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        font_manager.fontManager.addfont(str(ROOT / 'report/fonts/Montserrat-Bold.otf'))
    matplotlib.rcParams.update({'font.family': 'Montserrat' if font.exists() else 'DejaVu Sans',
                               'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
                               'axes.edgecolor': '#CBD6DC', 'xtick.color': MUTED, 'ytick.color': MUTED,
                               'axes.spines.top': False, 'axes.spines.right': False,
                               'axes.titleweight': 'bold', 'figure.facecolor': 'white',
                               'svg.fonttype': 'none', 'svg.hashsalt': 'entre-lineas-fixed-visuals',
                               'pdf.fonttype': 42, 'savefig.facecolor': 'white'})


def save(fig, folder, name):
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'svg', 'png'):
        metadata = {'CreationDate': None, 'ModDate': None} if extension == 'pdf' else {'Date': None} if extension == 'svg' else None
        fig.savefig(folder / f'{name}.{extension}', dpi=200, bbox_inches='tight', pad_inches=.12, metadata=metadata)
    plt.close(fig)


def box(ax, x, y, width, height, text, color=PALE, edge=TEAL, fontsize=10):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0.012,rounding_size=0.025', facecolor=color, edgecolor=edge, linewidth=1.1))
    ax.text(x + width / 2, y + height / 2, text, ha='center', va='center', fontsize=fontsize, linespacing=1.5)


def arrow(ax, start, end, color=TEAL):
    ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='-|>', color=color, lw=1.25, mutation_scale=12))


def render_context_storyboard(rows, output):
    import matplotlib.pyplot as plt
    candidates = [r for r in rows if r['group_id'] == 'S001' and r['id'] in ('S001-01', 'S001-03', 'S001-05')]
    candidates.sort(key=lambda r: LABELS.index(r['label']))
    fig, ax = plt.subplots(figsize=(7.2, 3.8)); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    ax.text(.02, .94, 'UNA MISMA INSTRUCCIÓN', fontsize=10, weight='bold', color=TEAL)
    ax.text(.02, .81, '"' + candidates[0]['instruction'] + '"', fontsize=13, weight='bold')
    colors = [TEAL, AMBER, MUTED]
    for j, row in enumerate(candidates):
        x = .02 + j * .33
        box(ax, x, .15, .295, .50, textwrap.fill(row['context'], 20), edge=colors[j], fontsize=9)
        ax.text(x + .147, .05, TITLES[LABELS.index(row['label'])], color=colors[j], ha='center', weight='bold', fontsize=12)
        arrow(ax, (x + .147, .75), (x + .147, .68), colors[j])
    save(fig, output, 'context_storyboard')


def render_bert_architecture(config, metadata, output):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 5.3)); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    box(ax, .07, .85, .86, .10, '[CLS]  consigna  [SEP]  contexto  [SEP]', fontsize=13)
    box(ax, .07, .68, .86, .10, 'Embedding de token  +  posición  +  segmento\n' + str(config['hidden_size']) + ' componentes por token', fontsize=11)
    arrow(ax, (.5, .84), (.5, .79))
    layers = config['num_hidden_layers']; fine = metadata['train_layers']
    box(ax, .07, .43, .48, .17, f'Capas 1–{layers-fine}: congeladas\nAutoatención + red feed-forward\nPesos sin actualización', edge=MUTED, color='#F1F4F6')
    box(ax, .59, .43, .34, .17, f'Capas {layers-fine+1}–{layers}: ajustadas\nAutoatención + FFN\nGradiente activo', edge=TEAL)
    arrow(ax, (.5, .67), (.3, .61)); arrow(ax, (.56, .515), (.58, .515))
    ax.text(.30, .362, f"{config['num_attention_heads']} cabezas por capa\nFFN: {config['hidden_size']} → {config['intermediate_size']} → {config['hidden_size']}", ha='center', va='center', fontsize=9, linespacing=1.4)
    box(ax, .30, .17, .63, .12, '[CLS] final → pooler → capa lineal de 3 salidas\nsoftmax: clara / ambigua / incompleta', fontsize=11)
    arrow(ax, (.76, .42), (.76, .30))
    ax.text(.16, .22, 'Pooler y cabeza\najustados', fontsize=9, color=TEAL, ha='center')
    arrow(ax, (.25, .23), (.29, .23))
    ax.text(.5, .06, 'Esquema conceptual; no representa mapas de atención medidos.', ha='center', color=MUTED, fontsize=9)
    save(fig, output, 'bert_architecture')


def render_group_split(rows, output):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 3.5)); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    box(ax, .29, .77, .42, .16, f"{len(rows)} ejemplos · {len({r['group_id'] for r in rows})} escenarios\n6 variantes por escenario", fontsize=11)
    for i, (split, title, color) in enumerate([('train', 'Entrenamiento', TEAL), ('validation', 'Validación', AMBER), ('test', 'Prueba', MUTED)]):
        subset = [r for r in rows if r['split'] == split]; x = .03 + i * .33
        box(ax, x, .27, .28, .35, f"{title}\n{len({r['group_id'] for r in subset})} escenarios\n{len(subset)} ejemplos\n{Counter(r['label'] for r in subset)['clear']} por clase", edge=color, fontsize=10)
        arrow(ax, (.5, .75), (x + .14, .635), color)
    ax.text(.5, .10, 'Las variantes de un escenario nunca cruzan particiones.\nLa separación no elimina plantillas compartidas ni valida las etiquetas.', ha='center', va='center', color=MUTED, fontsize=9.5, linespacing=1.55)
    save(fig, output, 'group_split')


def render_model_comparison(summary, output):
    import matplotlib.pyplot as plt
    names = ['BETO\ncon contexto', 'BETO\nsin contexto', 'TF-IDF\ncon contexto', 'TF-IDF\nsin contexto']
    scores = [summary['bert']['with_context']['test'], summary['bert']['without_context']['test'], summary['baseline']['with_context'], summary['baseline']['without_context']]
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    x = list(range(4)); width = .32
    for offset, metric, color, title in [(-width / 2, 'accuracy', MUTED, 'Exactitud'), (width / 2, 'macro_f1', TEAL, 'F1 macro')]:
        bars = ax.bar([i + offset for i in x], [s[metric] for s in scores], width, color=color, label=title)
        ax.bar_label(bars, fmt='%.3f', fontsize=9, padding=5)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.13), ylabel='Puntuación (0–1)')
    ax.set_yticks([0, .25, .5, .75, 1]); ax.grid(axis='y', alpha=.17); ax.set_axisbelow(True)
    ax.legend(loc='upper right', ncols=2, frameon=False); fig.tight_layout()
    save(fig, output, 'model_comparison')


def render_confusions(diagnostics, output):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.8))
    cmap = LinearSegmentedColormap.from_list('research_teal', ['#F2F7F7', '#07696D', INK])
    for ax, name, title in zip(axes, ('with_context', 'without_context'), ('BETO con contexto', 'BETO sin contexto')):
        matrix = diagnostics[name]['confusion_matrix']; ax.imshow(matrix, cmap=cmap, vmin=0, vmax=20)
        for i, row in enumerate(matrix):
            for j, number in enumerate(row):
                percent = number / sum(row) * 100 if sum(row) else 0
                ax.text(j, i, f'{number}\n{percent:.0f} %', ha='center', va='center', fontsize=11, color='white' if number >= 8 else INK, weight='bold' if number >= 8 else 'normal')
        ax.set(xticks=range(3), xticklabels=TITLES, yticks=range(3), yticklabels=TITLES,
               xlabel='Predicción', ylabel='Etiqueta de referencia', title=title)
        ax.tick_params(axis='both', length=0, pad=8)
    fig.tight_layout(w_pad=2.0); save(fig, output, 'confusion_matrices')


def render_learning(histories, summary, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.7))
    for name, title, color in [('with_context', 'Con contexto', TEAL), ('without_context', 'Sin contexto', AMBER)]:
        history = histories[name]; epochs = [h['epoch'] for h in history]
        axes[0].plot(epochs, [h['train_loss'] for h in history], '-o', color=color, label=title, lw=2, ms=5)
        axes[1].plot(epochs, [h['validation']['macro_f1'] for h in history], '-o', color=color, label=title, lw=2, ms=5)
        best = summary['bert'][name]['best_epoch']; item = next(h for h in history if h['epoch'] == best)
        axes[1].scatter([best], [item['validation']['macro_f1']], s=150, facecolors='none', edgecolors=color, linewidths=1.4, zorder=5)
    axes[0].set(ylabel='Entropía cruzada de entrenamiento', title='Ajuste de parámetros')
    axes[1].set(ylabel='F1 macro de validación', ylim=(0, 1.08), title='Selección sin observar la prueba')
    for ax in axes:
        ax.set(xlabel='Época', xticks=[1, 2, 3, 4, 5]); ax.grid(alpha=.16); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(w_pad=2); save(fig, output, 'learning_curves')


def render_scenarios(diagnostics, output):
    import matplotlib.pyplot as plt
    import numpy as np
    groups = diagnostics['with_context']['groups']; ids = [r['id'] for r in groups]
    matrix = [[next(g['correct'] / g['n'] for g in diagnostics[name]['groups'] if g['id'] == group) for name in ('with_context', 'without_context')] for group in ids]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5), gridspec_kw={'width_ratios': [1.5, 1]})
    y = np.arange(len(ids)); width = .34
    axes[0].barh(y - width/2, [r[0] for r in matrix], height=width, color=TEAL, label='Con contexto')
    axes[0].barh(y + width/2, [r[1] for r in matrix], height=width, color=AMBER, label='Sin contexto')
    axes[0].set(yticks=y, yticklabels=ids, xlim=(0, 1.08), xlabel='Fracción correcta (6 variantes por escenario)')
    axes[0].invert_yaxis(); axes[0].grid(axis='x', alpha=.16)
    contextual = diagnostics['with_context']; errors = [o for o in contextual['observations'] if not o['correct']]
    axes[1].axis('off')
    error_groups = sorted({o['group_id'] for o in errors})
    group_label = ', '.join(error_groups) if len(error_groups) <= 2 else str(len(error_groups)) + ' familias'
    box(axes[1], .03, .56, .91, .34, f"{contextual['n']-len(errors)} / {contextual['n']} aciertos\n{sum(g['correct']==g['n'] for g in groups)} / {len(groups)} familias sin fallos\nErrores: {group_label}", fontsize=11)
    axes[1].text(.07, .46, 'La unidad de diversidad es el escenario,\nno cada variante ni cada par de contraste.', va='top', fontsize=10, linespacing=1.7)
    axes[1].text(.07, .29, 'No equivale a evaluar diez cursos\no diez instituciones diferentes.', va='top', color=MUTED, fontsize=9.5, linespacing=1.7)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, frameon=False, fontsize=9, loc='lower left', bbox_to_anchor=(.03, .02))
    fig.tight_layout(w_pad=1.5); save(fig, output, 'scenario_diagnostic')


def render_confidence(diagnostics, output):
    import matplotlib.pyplot as plt
    import numpy as np
    values = diagnostics['with_context']; fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.8))
    nonempty = [b for b in values['bins'] if b['n']]
    axes[0].plot([0, 1], [0, 1], '--', color=MUTED, lw=1.1, label='Coincidencia ideal')
    axes[0].scatter([b['confidence'] for b in nonempty], [b['accuracy'] for b in nonempty],
                    s=[60 + b['n']*5 for b in nonempty], color=TEAL, alpha=.85, edgecolors='white', zorder=4)
    for b in nonempty:
        axes[0].annotate(f"n={b['n']}", (b['confidence'], b['accuracy']), xytext=(-8, 10), textcoords='offset points', ha='right', fontsize=9)
    axes[0].set(xlim=(0, 1.04), ylim=(-.05, 1.08), xlabel='Puntuación máxima media del bin', ylabel='Fracción correcta del bin', title='Fiabilidad descriptiva: 5 bins fijos')
    axes[0].legend(frameon=False, fontsize=8, loc='lower right'); axes[0].grid(alpha=.16)
    correct = [o['confidence'] for o in values['observations'] if o['correct']]
    wrong = [o['confidence'] for o in values['observations'] if not o['correct']]
    axes[1].hist([correct, wrong], bins=np.linspace(0, 1, 11), stacked=True, color=[TEAL, AMBER], label=['Acierto', 'Error'], edgecolor='white')
    axes[1].set(xlim=(0, 1), xlabel='Puntuación softmax máxima', ylabel='Número de ejemplos', title='Una puntuación alta también puede fallar')
    axes[1].legend(frameon=False, fontsize=9); axes[1].grid(axis='y', alpha=.16)
    fig.tight_layout(w_pad=2); save(fig, output, 'confidence_diagnostic')


def build_assets(run, output, root=ROOT):
    run, output, root = Path(run), Path(output), Path(root)
    corpus = root / 'data/corpus.jsonl'
    sources = [corpus, root/'data/manifest.json', run/'summary.json']
    summary = json.loads((run/'summary.json').read_text())
    if summary.get('status') != 'completed' or summary.get('corpus_sha256') != sha(corpus):
        raise ValueError('completed summary must match distributed corpus hash')
    rows = [json.loads(line) for line in corpus.read_text().splitlines()]
    diagnostics, histories = {}, {}
    for name in ('with_context', 'without_context'):
        pp, hp = run/name/'predictions.json', run/name/'history.json'
        sources += [pp, hp]
        diagnostics[name] = compute_diagnostics(rows, json.loads(pp.read_text()))
        histories[name] = json.loads(hp.read_text())
        for key in ('accuracy', 'macro_f1'):
            if abs(diagnostics[name][key] - summary['bert'][name]['test'][key]) > 1e-10:
                raise ValueError(f'stored {name} {key} differs from recomputed predictions')
        if diagnostics[name]['confusion_matrix'] != summary['bert'][name]['test']['confusion_matrix']:
            raise ValueError('stored confusion matrix differs from predictions')
    model_config = run/'with_context/checkpoint/config.json'
    if not model_config.exists():
        model_config = root/'report/assets/model_config.json'
    config_bytes = model_config.read_bytes(); config = json.loads(config_bytes)
    sources.append(model_config)
    source_hashes = {str(path.relative_to(root)) if path.is_relative_to(root) else str(path): sha(path) for path in sources}
    output.mkdir(parents=True, exist_ok=True)
    configure_style()
    render_context_storyboard(rows, output)
    render_bert_architecture(config, summary['bert']['with_context'], output)
    render_group_split(rows, output)
    render_model_comparison(summary, output)
    render_confusions(diagnostics, output)
    render_learning(histories, summary, output)
    render_scenarios(diagnostics, output)
    render_confidence(diagnostics, output)
    (output/'model_config.json').write_bytes(config_bytes)
    (output/'diagnostics.json').write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2)+'\n')
    assets = {p.name: sha(p) for p in sorted(output.iterdir()) if p.suffix in ('.pdf', '.svg', '.png')}
    for path in sources:
        key = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        if sha(path) != source_hashes[key]:
            raise ValueError('source changed while generating figures')
    manifest = dict(version='2.0', source_sha256=source_hashes, assets_sha256=assets,
                    architecture=config, conditions={name: {k: d[k] for k in ('n', 'accuracy', 'macro_f1', 'brier', 'ece', 'bin_count')} for name, d in diagnostics.items()},
                    caveat='Descriptive diagnostics on constructed test examples; not independent human or external validation.')
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    return manifest, diagnostics


def main():
    parser = argparse.ArgumentParser(description='Generate provenance-bound scientific figures without training or inference.')
    parser.add_argument('--run', type=Path, default=ROOT/'results/experiment')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'report/assets')
    args = parser.parse_args()
    manifest, _ = build_assets(args.run, args.output_dir)
    print(json.dumps(dict(figures=len(manifest['assets_sha256'])//3, formats=['pdf', 'svg', 'png'], conditions=manifest['conditions']), indent=2))


if __name__ == '__main__':
    main()
